/* NemoChonk native decode and prefill kernels; see runtime/kernels.hpp.
 *
 * The BF16 dense projection kernels are adapted from the Gufo DeepSeek V4.1
 * Flash runtime (ds41_v41.hip.cpp): three-term BF16 WMMA keeps FP32
 * activation precision while using the matrix cores. */
#include "src/models/nemochonk/runtime/kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "src/families/qwen/qwen4exp_mmq/ggml-common.h"
#include "src/models/nemochonk/kernels/rocm/dense_f16.hip.hpp"
#include "src/models/nemochonk/kernels/rocm/nemo_routed_iq.hip.hpp"
#include "src/models/nemochonk/kernels/rocm/w8a8.hip.hpp"

namespace {

constexpr uint32_t kThreads = 256;

int launch_ok(const char* what) {
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "nemochonk: %s launch failed: %s\n", what,
          hipGetErrorString(err));
  return 1;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
  return __uint_as_float((uint32_t)v << 16);
}

__device__ __forceinline__ float f16_to_f32(uint16_t v) {
  __half h;
  memcpy(&h, &v, sizeof(h));
  return __half2float(h);
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float x) {
  const __half h = __float2half_rn(x);
  uint16_t bits;
  memcpy(&bits, &h, sizeof(bits));
  return bits;
}

__device__ __forceinline__ float silu_f(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
  return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float block_sum(float v) {
  __shared__ float partial[32];
  for (int o = warpSize / 2; o > 0; o >>= 1)
    v += __shfl_xor(v, o);
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0)
    partial[warp] = v;
  __syncthreads();
  const int warps = (blockDim.x + warpSize - 1) / warpSize;
  float total = 0.0f;
  for (int i = 0; i < warps; i++)
    total += partial[i];
  return total;
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = warpSize / 2; o > 0; o >>= 1)
    v += __shfl_xor(v, o);
  return v;
}

constexpr uint32_t kTokenTile = 8;

template<typename W>
__global__ void matmul_kernel(const W* w, const float* x, float* out,
                              uint32_t rows, uint32_t k, uint32_t n) {
  const uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= rows)
    return;
  const uint32_t t0 = blockIdx.y * kTokenTile;
  const uint32_t tn = min(kTokenTile, n - t0);
  const W* r = w + (uint64_t)row * k;
  float acc[kTokenTile] = {};
  for (uint32_t i = threadIdx.x % warpSize; i < k; i += warpSize) {
    float wv;
    if constexpr (std::is_same_v<W, uint16_t>)
      wv = bf16_to_f32(r[i]);
    else
      wv = (float)r[i];
#pragma unroll
    for (uint32_t j = 0; j < kTokenTile; j++)
      if (j < tn)
        acc[j] += wv * x[(uint64_t)(t0 + j) * k + i];
  }
#pragma unroll
  for (uint32_t j = 0; j < kTokenTile; j++) {
    float v = acc[j];
    for (int o = warpSize / 2; o > 0; o >>= 1)
      v += __shfl_xor(v, o);
    if (j < tn && threadIdx.x % warpSize == 0)
      out[(uint64_t)(t0 + j) * rows + row] = v;
  }
}

template<uint32_t kTT>
__global__ void matmul_f32_row_token_kernel(const float* w, const float* x,
                                            float* out, uint32_t rows,
                                            uint32_t k, uint32_t n) {
  const uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= rows)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t0 = blockIdx.y * kTT;
  const uint32_t tn = min(kTT, n - t0);
  const float* r = w + (uint64_t)row * k;
  float acc[kTT] = {};
#pragma unroll 4
  for (uint32_t i = lane; i < k; i += warpSize) {
    const float wv = r[i];
#pragma unroll
    for (uint32_t t = 0; t < kTT; t++)
      if (t < tn)
        acc[t] += wv * x[(uint64_t)(t0 + t) * k + i];
  }
#pragma unroll
  for (uint32_t t = 0; t < kTT; t++) {
    if (t >= tn)
      continue;
    float v = acc[t];
    for (int o = warpSize / 2; o > 0; o >>= 1)
      v += __shfl_xor(v, o);
    if (lane == 0)
      out[(uint64_t)(t0 + t) * rows + row] = v;
  }
}

static __device__ __forceinline__ float bf16_dot8_fma(float acc,
                                                      const float wv[8],
                                                      float4 a, float4 b) {
  acc = fmaf(wv[0], a.x, acc);
  acc = fmaf(wv[1], a.y, acc);
  acc = fmaf(wv[2], a.z, acc);
  acc = fmaf(wv[3], a.w, acc);
  acc = fmaf(wv[4], b.x, acc);
  acc = fmaf(wv[5], b.y, acc);
  acc = fmaf(wv[6], b.z, acc);
  acc = fmaf(wv[7], b.w, acc);
  return acc;
}

__global__ void matmul_bf16_vec8_kernel(const uint16_t* w, const float* x,
                                        float* out, uint32_t rows, uint32_t k) {
  const uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= rows)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t = blockIdx.y;
  const uint4* r = reinterpret_cast<const uint4*>(w + (uint64_t)row * k);
  const float4* xt = reinterpret_cast<const float4*>(x + (uint64_t)t * k);
  float acc = 0.0f;
#pragma unroll 4
  for (uint32_t i = lane; i < k / 8; i += warpSize) {
    const uint4 packed = r[i];
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float wv[8];
#pragma unroll
    for (uint32_t e = 0; e < 4; e++) {
      wv[2 * e] = __uint_as_float(words[e] << 16);
      wv[2 * e + 1] = __uint_as_float(words[e] & 0xffff0000u);
    }
    const float4 a = xt[2 * i], b = xt[2 * i + 1];
    acc = bf16_dot8_fma(acc, wv, a, b);
  }
  for (int o = warpSize / 2; o > 0; o >>= 1)
    acc += __shfl_xor(acc, o);
  if (lane == 0)
    out[(uint64_t)t * rows + row] = acc;
}

template<uint32_t kTT>
__global__ void matmul_bf16_vec8_tokens_kernel(const uint16_t* w,
                                               const float* x, float* out,
                                               uint32_t rows, uint32_t k,
                                               uint32_t n) {
  const uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= rows)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t0 = blockIdx.y * kTT;
  const uint32_t tn = min(kTT, n - t0);
  const uint4* r = reinterpret_cast<const uint4*>(w + (uint64_t)row * k);
  float acc[kTT] = {};
#pragma unroll 4
  for (uint32_t i = lane; i < k / 8; i += warpSize) {
    const uint4 packed = r[i];
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float wv[8];
#pragma unroll
    for (uint32_t e = 0; e < 4; e++) {
      wv[2 * e] = __uint_as_float(words[e] << 16);
      wv[2 * e + 1] = __uint_as_float(words[e] & 0xffff0000u);
    }
#pragma unroll
    for (uint32_t t = 0; t < kTT; t++) {
      if (t >= tn)
        continue;
      const float4* xt =
          reinterpret_cast<const float4*>(x + (uint64_t)(t0 + t) * k);
      const float4 a = xt[2 * i], b = xt[2 * i + 1];
      acc[t] = bf16_dot8_fma(acc[t], wv, a, b);
    }
  }
#pragma unroll
  for (uint32_t t = 0; t < kTT; t++) {
    if (t >= tn)
      continue;
    float v = acc[t];
    for (int o = warpSize / 2; o > 0; o >>= 1)
      v += __shfl_xor(v, o);
    if (lane == 0)
      out[(uint64_t)(t0 + t) * rows + row] = v;
  }
}

constexpr uint32_t kBf16Tile = 64, kBf16K = 32, kBf16Pitch = kBf16K + 8;
__device__ __forceinline__ uint32_t bf16_rn_bits(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
typedef short bf16x16 __attribute__((ext_vector_type(16)));
typedef float bf16_acc __attribute__((ext_vector_type(8)));
using f16_t = _Float16;
typedef f16_t f16x16 __attribute__((ext_vector_type(16)));
typedef float f16_acc __attribute__((ext_vector_type(8)));

__device__ __forceinline__ f16x16 f16_exchange(uint4 own) {
  uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
  for (int i = 0; i < 4; i++)
    v[4 + i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u,
                                            0xfedcba98u, true, true);
  return __builtin_bit_cast(f16x16, v);
}
__device__ __forceinline__ f16x16 f16_fragment(const uint16_t* rows,
                                               uint32_t pitch, uint32_t lane) {
  return f16_exchange(*reinterpret_cast<const uint4*>(
      rows + (lane % 16) * pitch + 8 * (lane / 16)));
}
__device__ __forceinline__ bf16x16 bf16_exchange(uint4 own) {
  uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
  for (int i = 0; i < 4; i++)
    v[4 + i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u,
                                            0xfedcba98u, true, true);
  return __builtin_bit_cast(bf16x16, v);
}
__device__ __forceinline__ bf16x16 bf16_fragment(const uint16_t* rows,
                                                 uint32_t pitch,
                                                 uint32_t lane) {
  return bf16_exchange(*reinterpret_cast<const uint4*>(
      rows + (lane % 16) * pitch + 8 * (lane / 16)));
}

template<uint32_t kRowTile>
__global__ __launch_bounds__(256) void matmul_bf16_wmma_kernel(
    const uint16_t* w, const float* x, float* out, uint32_t rows, uint32_t k,
    uint32_t n) {
  constexpr int kFr = kRowTile / 32;
  __shared__ uint16_t w_sh[kRowTile * kBf16Pitch];
  __shared__ uint16_t x_sh[3][kBf16Tile * kBf16Pitch];
  const uint32_t tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const uint32_t r0 = blockIdx.x * kRowTile, t0 = blockIdx.y * kBf16Tile;
  const uint32_t wr = (wave % (kRowTile / 16)) * 16,
                 wt = (wave / (kRowTile / 16)) * 16 * kFr;
  float s[kFr][8] = {};
  for (uint32_t k0 = 0; k0 < k; k0 += kBf16K) {
    bf16_acc c[kFr];
#pragma unroll
    for (int f = 0; f < kFr; f++)
      c[f] = bf16_acc{};
#pragma unroll
    for (uint32_t r = tid / 4; r < kRowTile; r += 64) {
      const uint32_t c = (tid % 4) * 8;
      *reinterpret_cast<uint4*>(&w_sh[r * kBf16Pitch + c]) =
          *reinterpret_cast<const uint4*>(w + (uint64_t)(r0 + r) * k + k0 + c);
    }
    for (uint32_t i = tid; i < kBf16Tile * kBf16K / 4; i += 256) {
      const uint32_t t = i / (kBf16K / 4), c = (i % (kBf16K / 4)) * 4;
      float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (t0 + t < n)
        v = *reinterpret_cast<const float4*>(x + (uint64_t)(t0 + t) * k + k0 +
                                             c);
      const float in[4] = {v.x, v.y, v.z, v.w};
      uint32_t hi[4], mid[4], lo[4];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        hi[e] = bf16_rn_bits(in[e]);
        const float r1 = in[e] - __uint_as_float(hi[e] << 16);
        mid[e] = bf16_rn_bits(r1);
        lo[e] = bf16_rn_bits(r1 - __uint_as_float(mid[e] << 16));
      }
      *reinterpret_cast<uint2*>(&x_sh[0][t * kBf16Pitch + c]) =
          make_uint2(hi[0] | hi[1] << 16, hi[2] | hi[3] << 16);
      *reinterpret_cast<uint2*>(&x_sh[1][t * kBf16Pitch + c]) =
          make_uint2(mid[0] | mid[1] << 16, mid[2] | mid[3] << 16);
      *reinterpret_cast<uint2*>(&x_sh[2][t * kBf16Pitch + c]) =
          make_uint2(lo[0] | lo[1] << 16, lo[2] | lo[3] << 16);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t kk = 0; kk < kBf16K; kk += 16) {
      const bf16x16 a =
          bf16_fragment(w_sh + wr * kBf16Pitch + kk, kBf16Pitch, lane);
#pragma unroll
      for (int part = 2; part >= 0; part--) {
#pragma unroll
        for (int f = 0; f < kFr; f++) {
          const bf16x16 b = bf16_fragment(
              x_sh[part] + (wt + 16 * f) * kBf16Pitch + kk, kBf16Pitch, lane);
          c[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c[f]);
        }
      }
    }
#pragma unroll
    for (uint32_t e = 0; e < 8; e++)
#pragma unroll
      for (int f = 0; f < kFr; f++)
        s[f][e] += c[f][e];
    __syncthreads();
  }
#pragma unroll
  for (uint32_t e = 0; e < 8; e++) {
    const uint32_t row = r0 + wr + 2 * e + lane / 16;
#pragma unroll
    for (int f = 0; f < kFr; f++) {
      const uint32_t t = t0 + wt + 16 * f + lane % 16;
      if (t < n)
        out[(uint64_t)t * rows + row] = s[f][e];
    }
  }
}

constexpr uint32_t kBf16NarrowTokens = 16, kBf16NarrowWaves = 4,
                   kBf16NarrowSteps = 4;
template<uint32_t kTokens, uint32_t kWaves, uint32_t kSteps>
__global__ __launch_bounds__(32 * kWaves) void matmul_bf16_wmma_narrow_kernel(
    const uint16_t* w, const float* x, float* out, uint32_t rows, uint32_t k,
    uint32_t n) {
  constexpr int kFr = kTokens / 16;
  constexpr uint32_t kThreadsN = 32 * kWaves, kGroupK = kBf16K * kSteps,
                     kPitch = kGroupK + 8;
  constexpr uint32_t kXLoads = kTokens * kGroupK / 8 / kThreadsN;
  constexpr uint32_t kWLoads = kGroupK / 16;
  static_assert(kXLoads * kThreadsN * 8 == kTokens * kGroupK);
  __shared__ __attribute__((aligned(16))) uint16_t x_sh[3][kTokens * kPitch];
  const uint32_t tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const uint32_t r0 = blockIdx.x * 16 * kWaves, t0 = blockIdx.y * kTokens;
  const uint16_t* wr =
      w + (uint64_t)(r0 + wave * 16 + lane % 16) * k + 8 * (lane / 16);
  const auto load_w = [&](uint32_t k0, uint4(&v)[kWLoads]) {
#pragma unroll
    for (uint32_t i = 0; i < kWLoads; i++)
      v[i] = *reinterpret_cast<const uint4*>(wr + k0 + 16 * i);
  };
  struct Eight {
    float4 a, b;
  };
  const auto load_x = [&](uint32_t k0, Eight(&v)[kXLoads]) {
#pragma unroll
    for (uint32_t i = 0; i < kXLoads; i++) {
      const uint32_t q = tid + kThreadsN * i, t = q / (kGroupK / 8),
                     c = (q % (kGroupK / 8)) * 8;
      const float4* p =
          reinterpret_cast<const float4*>(x + (uint64_t)(t0 + t) * k + k0 + c);
      const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      v[i] = t0 + t < n ? Eight{p[0], p[1]} : Eight{zero, zero};
    }
  };
  uint4 wv[kWLoads], wn[kWLoads];
  Eight xv[kXLoads];
  load_w(0, wn);
  load_x(0, xv);
  float s[kFr][8] = {};
  for (uint32_t k0 = 0; k0 < k; k0 += kGroupK) {
#pragma unroll
    for (uint32_t i = 0; i < kWLoads; i++)
      wv[i] = wn[i];
#pragma unroll
    for (uint32_t i = 0; i < kXLoads; i++) {
      const uint32_t q = tid + kThreadsN * i, t = q / (kGroupK / 8),
                     c = (q % (kGroupK / 8)) * 8;
      const float in[8] = {xv[i].a.x, xv[i].a.y, xv[i].a.z, xv[i].a.w,
                           xv[i].b.x, xv[i].b.y, xv[i].b.z, xv[i].b.w};
      uint32_t hi[8], mid[8], lo[8];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        hi[e] = bf16_rn_bits(in[e]);
        const float r1 = in[e] - __uint_as_float(hi[e] << 16);
        mid[e] = bf16_rn_bits(r1);
        lo[e] = bf16_rn_bits(r1 - __uint_as_float(mid[e] << 16));
      }
      const auto pack = [](const uint32_t (&v)[8]) {
        return make_uint4(v[0] | v[1] << 16, v[2] | v[3] << 16,
                          v[4] | v[5] << 16, v[6] | v[7] << 16);
      };
      *reinterpret_cast<uint4*>(&x_sh[0][t * kPitch + c]) = pack(hi);
      *reinterpret_cast<uint4*>(&x_sh[1][t * kPitch + c]) = pack(mid);
      *reinterpret_cast<uint4*>(&x_sh[2][t * kPitch + c]) = pack(lo);
    }
    __syncthreads();
    if (k0 + kGroupK < k) {
      load_w(k0 + kGroupK, wn);
      load_x(k0 + kGroupK, xv);
    }
#pragma unroll
    for (uint32_t step = 0; step < kSteps; step++) {
      bf16_acc c[kFr];
#pragma unroll
      for (int f = 0; f < kFr; f++)
        c[f] = bf16_acc{};
#pragma unroll
      for (uint32_t kk = step * kBf16K; kk < (step + 1) * kBf16K; kk += 16) {
        const bf16x16 a = bf16_exchange(wv[kk / 16]);
#pragma unroll
        for (int part = 2; part >= 0; part--) {
#pragma unroll
          for (int f = 0; f < kFr; f++) {
            const bf16x16 b =
                bf16_fragment(x_sh[part] + 16 * f * kPitch + kk, kPitch, lane);
            c[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c[f]);
          }
        }
      }
#pragma unroll
      for (uint32_t e = 0; e < 8; e++)
#pragma unroll
        for (int f = 0; f < kFr; f++)
          s[f][e] += c[f][e];
    }
    __syncthreads();
  }
#pragma unroll
  for (uint32_t e = 0; e < 8; e++) {
    const uint32_t row = r0 + wave * 16 + 2 * e + lane / 16;
#pragma unroll
    for (int f = 0; f < kFr; f++) {
      const uint32_t t = t0 + 16 * f + lane % 16;
      if (t < n)
        out[(uint64_t)t * rows + row] = s[f][e];
    }
  }
}

__global__ void rms_norm_kernel(const float* x, const float* weight, float* out,
                                uint32_t n, float eps) {
  const float* r = x + (uint64_t)blockIdx.x * n;
  float* o = out + (uint64_t)blockIdx.x * n;
  auto cached = [&](auto count) {
    constexpr int kPer = decltype(count)::value;
    float v[kPer];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
      const uint32_t i = threadIdx.x + 256 * k;
      v[k] = r[i];
      ss += v[k] * v[k];
    }
    const float scale = rsqrtf(block_sum(ss) / (float)n + eps);
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
      const uint32_t i = threadIdx.x + 256 * k;
      o[i] = (weight ? weight[i] : 1.0f) * (v[k] * scale);
    }
  };
  if (n == 3072) {
    cached(std::integral_constant<int, 12>{});
    return;
  }
  if (n == 768) {
    cached(std::integral_constant<int, 3>{});
    return;
  }
  float ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    ss += r[i] * r[i];
  const float scale = rsqrtf(block_sum(ss) / (float)n + eps);
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    o[i] = (weight ? weight[i] : 1.0f) * (r[i] * scale);
}

__global__ void layer_norm_kernel(const float* x, const float* weight,
                                  const float* bias, float* out, uint32_t n,
                                  float eps) {
  const float* r = x + (uint64_t)blockIdx.x * n;
  float* o = out + (uint64_t)blockIdx.x * n;
  if (n == 3072) {
    float v[12];
    float sum = 0.0f, ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      const uint32_t i = threadIdx.x + 256 * k;
      v[k] = r[i];
      sum += v[k];
      ss += v[k] * v[k];
    }
    sum = block_sum(sum);
    ss = block_sum(ss);
    const float mean = sum / (float)n;
    const float var = fmaxf(ss / (float)n - mean * mean, 0.0f);
    const float scale = rsqrtf(var + eps);
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      const uint32_t i = threadIdx.x + 256 * k;
      float xv = (v[k] - mean) * scale;
      if (weight)
        xv *= weight[i];
      if (bias)
        xv += bias[i];
      o[i] = xv;
    }
    return;
  }
  float sum = 0.0f, ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = r[i];
    sum += v;
    ss += v * v;
  }
  sum = block_sum(sum);
  ss = block_sum(ss);
  const float mean = sum / (float)n;
  const float var = fmaxf(ss / (float)n - mean * mean, 0.0f);
  const float scale = rsqrtf(var + eps);
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    float v = (r[i] - mean) * scale;
    if (weight)
      v *= weight[i];
    if (bias)
      v += bias[i];
    o[i] = v;
  }
}

__global__ void hc_read_norm_kernel(const float* s0, const float* s1,
                                    const float* s2, const float* read_w,
                                    const float* norm_w, float* out, uint32_t n,
                                    float eps) {
  const uint64_t base = (uint64_t)blockIdx.x * n;
  const float w0 = read_w[0], w1 = read_w[1], w2 = read_w[2];
  if (n == 3072) {
    float r[12];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      const uint32_t i = threadIdx.x + 256 * k;
      const float v = w0 * s0[base + i] + w1 * s1[base + i] + w2 * s2[base + i];
      r[k] = v;
      ss += v * v;
    }
    const float scale = rsqrtf(block_sum(ss) / (float)n + eps);
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      const uint32_t i = threadIdx.x + 256 * k;
      const float v = r[k];
      out[base + i] = (norm_w ? norm_w[i] : 1.0f) * (v * scale);
    }
    return;
  }
  float ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = w0 * s0[base + i] + w1 * s1[base + i] + w2 * s2[base + i];
    out[base + i] = v;
    ss += v * v;
  }
  const float scale = rsqrtf(block_sum(ss) / (float)n + eps);
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    out[base + i] = (norm_w ? norm_w[i] : 1.0f) * (out[base + i] * scale);
}

__global__ void hc_read_norm2_kernel(const float* s0, const float* s1,
                                     const float* s2, const float* read_w1,
                                     const float* norm_w1, float* out1,
                                     const float* read_w2, const float* norm_w2,
                                     float* out2, uint32_t n, float eps) {
  const uint64_t base = (uint64_t)blockIdx.x * n;
  const float a0 = read_w1[0], a1 = read_w1[1], a2 = read_w1[2];
  const float b0 = read_w2[0], b1 = read_w2[1], b2 = read_w2[2];
  float r1[12], r2[12];
  float ss1 = 0.0f, ss2 = 0.0f;
  const bool cached = n == 3072;
  if (cached) {
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      const uint32_t i = threadIdx.x + 256 * k;
      const float x0 = s0[base + i], x1 = s1[base + i], x2 = s2[base + i];
      const float v1 = a0 * x0 + a1 * x1 + a2 * x2;
      const float v2 = b0 * x0 + b1 * x1 + b2 * x2;
      r1[k] = v1;
      r2[k] = v2;
      ss1 += v1 * v1;
      ss2 += v2 * v2;
    }
  } else {
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
      const float x0 = s0[base + i], x1 = s1[base + i], x2 = s2[base + i];
      const float v1 = a0 * x0 + a1 * x1 + a2 * x2;
      const float v2 = b0 * x0 + b1 * x1 + b2 * x2;
      out1[base + i] = v1;
      out2[base + i] = v2;
      ss1 += v1 * v1;
      ss2 += v2 * v2;
    }
  }
  __shared__ float partial1[32], partial2[32];
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  for (int o = warpSize / 2; o > 0; o >>= 1) {
    ss1 += __shfl_xor(ss1, o);
    ss2 += __shfl_xor(ss2, o);
  }
  __syncthreads();
  if (lane == 0) {
    partial1[warp] = ss1;
    partial2[warp] = ss2;
  }
  __syncthreads();
  const int warps = (blockDim.x + warpSize - 1) / warpSize;
  float total1 = 0.0f, total2 = 0.0f;
  for (int i = 0; i < warps; i++) {
    total1 += partial1[i];
    total2 += partial2[i];
  }
  const float scale1 = rsqrtf(total1 / (float)n + eps);
  const float scale2 = rsqrtf(total2 / (float)n + eps);
  if (cached) {
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      const uint32_t i = threadIdx.x + 256 * k;
      const float v1 = r1[k];
      const float v2 = r2[k];
      out1[base + i] = (norm_w1 ? norm_w1[i] : 1.0f) * (v1 * scale1);
      out2[base + i] = (norm_w2 ? norm_w2[i] : 1.0f) * (v2 * scale2);
    }
    return;
  }
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    out1[base + i] = (norm_w1 ? norm_w1[i] : 1.0f) * (out1[base + i] * scale1);
    out2[base + i] = (norm_w2 ? norm_w2[i] : 1.0f) * (out2[base + i] * scale2);
  }
}

__global__ void hc_write_kernel(float* s0, float* s1, float* s2,
                                const float* mix_diag, const float* write_w,
                                const float* update, uint32_t n, uint32_t dim) {
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t count = (uint64_t)n * dim;
  if (idx >= count)
    return;
  (void)dim;
  const float u = update[idx];
  s0[idx] = mix_diag[0] * s0[idx] + write_w[0] * u;
  s1[idx] = mix_diag[1] * s1[idx] + write_w[1] * u;
  s2[idx] = mix_diag[2] * s2[idx] + write_w[2] * u;
}

__global__ void hc_write_add_kernel(float* s0, float* s1, float* s2,
                                    const float* mix_diag, const float* write_w,
                                    const float* u, const float* v, uint32_t n,
                                    uint32_t dim) {
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t count = (uint64_t)n * dim;
  if (idx >= count)
    return;
  const float add = u[idx] + v[idx];
  s0[idx] = mix_diag[0] * s0[idx] + write_w[0] * add;
  s1[idx] = mix_diag[1] * s1[idx] + write_w[1] * add;
  s2[idx] = mix_diag[2] * s2[idx] + write_w[2] * add;
}

template<bool kSecondRead>
__global__ __launch_bounds__(256) void hc_write_read_norm_kernel(
    float* __restrict__ s0, float* __restrict__ s1, float* __restrict__ s2,
    const float* __restrict__ mix_diag, const float* __restrict__ write_w,
    const float* __restrict__ update, const float* __restrict__ update2,
    const float* __restrict__ read_w1, const float* __restrict__ norm_w1,
    float* __restrict__ out1, const float* __restrict__ read_w2,
    const float* __restrict__ norm_w2, float* __restrict__ out2, uint32_t n,
    float eps) {
  if (n != 3072)
    return;
  const uint64_t base = (uint64_t)blockIdx.x * n;
  const float m0 = mix_diag[0], m1 = mix_diag[1], m2 = mix_diag[2];
  const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
  const float a0 = read_w1[0], a1 = read_w1[1], a2 = read_w1[2];
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
  if constexpr (kSecondRead) {
    b0 = read_w2[0];
    b1 = read_w2[1];
    b2 = read_w2[2];
  }
  float r1[12], r2[12];
  float ss1 = 0.0f, ss2 = 0.0f;
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    const uint32_t i = threadIdx.x + 256 * k;
    const uint64_t idx = base + i;
    float add = update[idx];
    if (update2 != nullptr)
      add += update2[idx];
    const float x0 = m0 * s0[idx] + w0 * add;
    const float x1 = m1 * s1[idx] + w1 * add;
    const float x2 = m2 * s2[idx] + w2 * add;
    s0[idx] = x0;
    s1[idx] = x1;
    s2[idx] = x2;
    const float v1 = a0 * x0 + a1 * x1 + a2 * x2;
    r1[k] = v1;
    ss1 += v1 * v1;
    if constexpr (kSecondRead) {
      const float v2 = b0 * x0 + b1 * x1 + b2 * x2;
      r2[k] = v2;
      ss2 += v2 * v2;
    }
  }
  const float total1 = block_sum(ss1);
  const float scale1 = rsqrtf(total1 / (float)n + eps);
  float scale2 = 0.0f;
  if constexpr (kSecondRead)
    scale2 = rsqrtf(block_sum(ss2) / (float)n + eps);
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    const uint32_t i = threadIdx.x + 256 * k;
    out1[base + i] = (norm_w1 ? norm_w1[i] : 1.0f) * (r1[k] * scale1);
    if constexpr (kSecondRead)
      out2[base + i] = (norm_w2 ? norm_w2[i] : 1.0f) * (r2[k] * scale2);
  }
}

__global__ void streams_init_kernel(const float* x, float* s0, float* s1,
                                    float* s2, uint64_t count) {
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) {
    const float v = x[idx];
    s0[idx] = v;
    s1[idx] = v;
    s2[idx] = v;
  }
}

__global__ void embed_gather_kernel(const uint16_t* table,
                                    const int32_t* tokens, float* out,
                                    uint32_t n, uint32_t dim) {
  const uint32_t t = blockIdx.x;
  if (t >= n)
    return;
  const int32_t tok = tokens[t];
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x)
    out[(uint64_t)t * dim + d] = bf16_to_f32(table[(uint64_t)tok * dim + d]);
}

__global__ void embed_gather_streams_kernel(const uint16_t* table,
                                            const int32_t* tokens, float* s0,
                                            float* s1, float* s2, uint32_t n,
                                            uint32_t dim) {
  const uint32_t t = blockIdx.x;
  if (t >= n)
    return;
  const int32_t tok = tokens[t];
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = bf16_to_f32(table[(uint64_t)tok * dim + d]);
    const uint64_t i = (uint64_t)t * dim + d;
    s0[i] = v;
    s1[i] = v;
    s2[i] = v;
  }
}

__global__ void relu_sqr_clamp_kernel(float* x, uint64_t count, float limit) {
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count)
    return;
  float v = fmaxf(x[idx], 0.0f);
  if (limit > 0.0f) {
    v = limit * tanhf(v / limit);
  }
  x[idx] = v * v;
}

__global__ void scale_inplace_kernel(float* x, uint64_t count, float scale) {
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count)
    x[idx] *= scale;
}

__global__ void add_inplace_kernel(float* dst, const float* src,
                                   uint64_t count) {
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count)
    dst[idx] += src[idx];
}

constexpr uint32_t kModelDim = 3072;
constexpr uint32_t kGdpQDim = 3072;  // 24 heads * 128 (same width as model dim)
constexpr uint32_t kGdpKDim = 9216;  // 24 heads * 3 steps * 128
constexpr uint32_t kGdpVDim = 4608;  // 24 heads * 3 steps * 64
constexpr uint32_t kGdpHeads = 24;
constexpr uint32_t kGdpD = 128;
constexpr uint32_t kGdpV = 64;
constexpr uint32_t kGdpR = 3;
constexpr uint32_t kGdpChannels = kModelDim + kGdpKDim + kGdpVDim;  // 16896

__global__ void qkv_pack_kernel(const float* q, const float* k, const float* v,
                                float* qkv, uint32_t n) {
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t count = (uint64_t)n * kGdpChannels;
  if (idx >= count)
    return;
  const uint64_t t = idx / kGdpChannels;
  const uint32_t c = (uint32_t)(idx % kGdpChannels);
  float value;
  if (c < kModelDim)
    value = q[(uint64_t)t * kModelDim + c];
  else if (c < kModelDim + kGdpKDim)
    value = k[(uint64_t)t * kGdpKDim + (c - kModelDim)];
  else
    value = v[(uint64_t)t * kGdpVDim + (c - kModelDim - kGdpKDim)];
  qkv[idx] = value;
}

__global__ void conv1d_silu_state_kernel(const float* qkv, const float* weight,
                                         float* state, float* out, uint32_t n,
                                         uint32_t channels, float* snapshots,
                                         uint64_t snapshot_stride,
                                         uint32_t capture_tokens) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels)
    return;
  float w[4];
#pragma unroll
  for (int j = 0; j < 4; j++)
    w[j] = weight[c * 4 + j];
  float h0 = state[0 * channels + c];
  float h1 = state[1 * channels + c];
  float h2 = state[2 * channels + c];
  for (uint32_t t = 0; t < n; t++) {
    const float h3 = qkv[(uint64_t)t * channels + c];
    const float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * h3;
    out[(uint64_t)t * channels + c] = silu_f(acc);
    h0 = h1;
    h1 = h2;
    h2 = h3;
    if (snapshots != nullptr && t < capture_tokens) {
      float* slot = snapshots + (uint64_t)t * snapshot_stride;
      slot[0 * channels + c] = h0;
      slot[1 * channels + c] = h1;
      slot[2 * channels + c] = h2;
    }
  }
  state[0 * channels + c] = h0;
  state[1 * channels + c] = h1;
  state[2 * channels + c] = h2;
}

__device__ __forceinline__ float gdp_raw_at(const float* q, const float* k,
                                            const float* v, const float* state,
                                            int row, uint32_t c,
                                            uint32_t channels) {
  if (row < 0)
    return state[(uint64_t)(3 + row) * channels + c];
  if (c < kModelDim)
    return q[(uint64_t)row * kModelDim + c];
  if (c < kModelDim + kGdpKDim)
    return k[(uint64_t)row * kGdpKDim + (c - kModelDim)];
  return v[(uint64_t)row * kGdpVDim + (c - kModelDim - kGdpKDim)];
}
__global__ __launch_bounds__(256) void gdp_conv_direct_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ weight,
    const float* __restrict__ state, float* __restrict__ out, uint32_t n,
    uint32_t channels, float* __restrict__ snapshots, uint64_t snapshot_stride,
    uint32_t capture_tokens) {
  const uint32_t t = blockIdx.x;
  if (t >= n)
    return;
  for (uint32_t c = threadIdx.x; c < channels; c += blockDim.x) {
    const float w0 = weight[c * 4 + 0];
    const float w1 = weight[c * 4 + 1];
    const float w2 = weight[c * 4 + 2];
    const float w3 = weight[c * 4 + 3];
    const int tr = (int)t;
    const float h0 = gdp_raw_at(q, k, v, state, tr - 3, c, channels);
    const float h1 = gdp_raw_at(q, k, v, state, tr - 2, c, channels);
    const float h2 = gdp_raw_at(q, k, v, state, tr - 1, c, channels);
    const float h3 = gdp_raw_at(q, k, v, state, tr, c, channels);
    const float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * h3;
    out[(uint64_t)t * channels + c] = silu_f(acc);
    if (snapshots != nullptr && t < capture_tokens) {
      float* slot = snapshots + (uint64_t)t * snapshot_stride;
      slot[0 * channels + c] = h1;
      slot[1 * channels + c] = h2;
      slot[2 * channels + c] = h3;
    }
  }
}
__global__ __launch_bounds__(256) void gdp_conv_state_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ state,
    float* __restrict__ new_state, uint32_t n, uint32_t channels) {
  for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < channels;
       c += gridDim.x * blockDim.x) {
    const int tn = (int)n;
    const float r0 = gdp_raw_at(q, k, v, state, tn - 3, c, channels);
    const float r1 = gdp_raw_at(q, k, v, state, tn - 2, c, channels);
    const float r2 = gdp_raw_at(q, k, v, state, tn - 1, c, channels);
    new_state[0 * channels + c] = r0;
    new_state[1 * channels + c] = r1;
    new_state[2 * channels + c] = r2;
  }
}

__global__ void gdp_prep_kernel(const float* mixed, const float* alpha,
                                const float* beta_logits, const float* dt_bias,
                                const float* ssm_a, float* q_buf, float* k_buf,
                                float* v_buf, float* g_buf, float* beta_buf,
                                uint32_t n, float decay_min,
                                int has_decay_min) {
  const uint32_t warps_per_block = blockDim.x / warpSize;
  const uint32_t idx = blockIdx.x * warps_per_block + threadIdx.x / warpSize;
  if (idx >= n * kGdpHeads)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t = idx / kGdpHeads;
  const uint32_t head = idx % kGdpHeads;
  const float* base = mixed + (uint64_t)t * kGdpChannels;

  // q norm
  float qv[4];
  float qss = 0.0f;
  {
    const float* src = base + head * kGdpD;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t d = lane + 32 * k;
      qv[k] = src[d];
      qss += qv[k] * qv[k];
    }
    qss = warp_sum(qss);
    const float scale = rsqrtf(qss + 1e-6f);
    float* dst = q_buf + ((uint64_t)t * kGdpHeads + head) * kGdpD;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t d = lane + 32 * k;
      dst[d] = qv[k] * scale;
    }
  }

  // k norm for each step
  for (uint32_t s = 0; s < kGdpR; s++) {
    const float* src =
        base + kModelDim + (uint64_t)s * kGdpHeads * kGdpD + head * kGdpD;
    float kv[4];
    float kss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t d = lane + 32 * k;
      kv[k] = src[d];
      kss += kv[k] * kv[k];
    }
    kss = warp_sum(kss);
    const float scale = rsqrtf(kss + 1e-6f);
    float* dst =
        k_buf + (((uint64_t)(t * kGdpR + s)) * kGdpHeads + head) * kGdpD;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t d = lane + 32 * k;
      dst[d] = kv[k] * scale;
    }
  }

  // v copy (padded to 128)
  for (uint32_t s = 0; s < kGdpR; s++) {
    const float* src = base + kModelDim + kGdpKDim +
                       (uint64_t)s * kGdpHeads * kGdpV + head * kGdpV;
    float* dst =
        v_buf + (((uint64_t)(t * kGdpR + s)) * kGdpHeads + head) * kGdpD;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t d = lane + 32 * k;
      dst[d] = d < kGdpV ? src[d] : 0.0f;
    }
  }

  if (lane == 0) {
    const float a = alpha[(uint64_t)t * kGdpHeads + head] + dt_bias[head];
    float g = softplus_f(a) * ssm_a[head];
    if (has_decay_min) {
      g = fminf(fmaxf(g, decay_min), 0.0f);
    }
    g_buf[(uint64_t)t * kGdpHeads + head] = expf(g);
    for (uint32_t s = 0; s < kGdpR; s++) {
      const float raw =
          beta_logits[(uint64_t)t * (kGdpHeads * kGdpR) + s * kGdpHeads + head];
      beta_buf[((uint64_t)(t * kGdpR + s)) * kGdpHeads + head] = sigmoid_f(raw);
    }
  }
}

__global__ void gdp_prep_fused_kernel(
    const float* __restrict__ q_raw, const float* __restrict__ k_raw,
    const float* __restrict__ v_raw, const float* __restrict__ conv_weight,
    const float* __restrict__ conv_state, const float* __restrict__ alpha,
    const float* __restrict__ beta_logits, const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a, float* __restrict__ q_buf,
    float* __restrict__ k_buf, float* __restrict__ v_buf,
    float* __restrict__ g_buf, float* __restrict__ beta_buf, uint32_t n,
    float decay_min, int has_decay_min, float* __restrict__ snapshots,
    uint64_t snapshot_stride, uint32_t capture_tokens) {
  const uint32_t warps_per_block = blockDim.x / warpSize;
  const uint32_t idx = blockIdx.x * warps_per_block + threadIdx.x / warpSize;
  if (idx >= n * kGdpHeads)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t = idx / kGdpHeads;
  const uint32_t head = idx % kGdpHeads;
  const int tri = (int)t;
  const auto raw_q = [&](int row, uint32_t d, uint32_t c) -> float {
    if (row < 0)
      return conv_state[(uint64_t)(3 + row) * kGdpChannels + c];
    return q_raw[(uint64_t)row * kModelDim + head * kGdpD + d];
  };
  const auto raw_k = [&](int row, uint32_t s, uint32_t d, uint32_t c) -> float {
    if (row < 0)
      return conv_state[(uint64_t)(3 + row) * kGdpChannels + c];
    return k_raw[(uint64_t)row * kGdpKDim +
                 ((uint64_t)s * kGdpHeads + head) * kGdpD + d];
  };
  const auto raw_v = [&](int row, uint32_t s, uint32_t d, uint32_t c) -> float {
    if (row < 0)
      return conv_state[(uint64_t)(3 + row) * kGdpChannels + c];
    return v_raw[(uint64_t)row * kGdpVDim +
                 ((uint64_t)s * kGdpHeads + head) * kGdpV + d];
  };
  const auto conv_at = [&](uint32_t c, float h0, float h1, float h2,
                           float h3) -> float {
    const float w0 = conv_weight[(uint64_t)c * 4 + 0];
    const float w1 = conv_weight[(uint64_t)c * 4 + 1];
    const float w2 = conv_weight[(uint64_t)c * 4 + 2];
    const float w3 = conv_weight[(uint64_t)c * 4 + 3];
    const float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * h3;
    return silu_f(acc);
  };
  const bool cap = snapshots != nullptr && t < capture_tokens;

  // q: causal conv + norm.
  float qv[4];
  float qss = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const uint32_t d = lane + 32 * k;
    const uint32_t c = head * kGdpD + d;
    const float h0 = raw_q(tri - 3, d, c);
    const float h1 = raw_q(tri - 2, d, c);
    const float h2 = raw_q(tri - 1, d, c);
    const float h3 = raw_q(tri, d, c);
    qv[k] = conv_at(c, h0, h1, h2, h3);
    qss += qv[k] * qv[k];
    if (cap) {
      float* slot = snapshots + (uint64_t)t * snapshot_stride;
      slot[0 * kGdpChannels + c] = h1;
      slot[1 * kGdpChannels + c] = h2;
      slot[2 * kGdpChannels + c] = h3;
    }
  }
  qss = warp_sum(qss);
  {
    const float scale = rsqrtf(qss + 1e-6f);
    float* dst = q_buf + ((uint64_t)t * kGdpHeads + head) * kGdpD;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t d = lane + 32 * k;
      dst[d] = qv[k] * scale;
    }
  }

  // k: causal conv + norm for each Householder step.
  for (uint32_t s = 0; s < kGdpR; s++) {
    float kv[4];
    float kss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t d = lane + 32 * k;
      const uint32_t c = kModelDim + s * kGdpHeads * kGdpD + head * kGdpD + d;
      const float h0 = raw_k(tri - 3, s, d, c);
      const float h1 = raw_k(tri - 2, s, d, c);
      const float h2 = raw_k(tri - 1, s, d, c);
      const float h3 = raw_k(tri, s, d, c);
      kv[k] = conv_at(c, h0, h1, h2, h3);
      kss += kv[k] * kv[k];
      if (cap) {
        float* slot = snapshots + (uint64_t)t * snapshot_stride;
        slot[0 * kGdpChannels + c] = h1;
        slot[1 * kGdpChannels + c] = h2;
        slot[2 * kGdpChannels + c] = h3;
      }
    }
    kss = warp_sum(kss);
    const float scale = rsqrtf(kss + 1e-6f);
    float* dst =
        k_buf + (((uint64_t)(t * kGdpR + s)) * kGdpHeads + head) * kGdpD;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t d = lane + 32 * k;
      dst[d] = kv[k] * scale;
    }
  }

  // v: causal conv, only the 64 real channels (the padded 64 are unused).
  for (uint32_t s = 0; s < kGdpR; s++) {
    float* dst =
        v_buf + (((uint64_t)(t * kGdpR + s)) * kGdpHeads + head) * kGdpD;
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const uint32_t d = lane + 32 * k;
      const uint32_t c =
          kModelDim + kGdpKDim + s * kGdpHeads * kGdpV + head * kGdpV + d;
      const float h0 = raw_v(tri - 3, s, d, c);
      const float h1 = raw_v(tri - 2, s, d, c);
      const float h2 = raw_v(tri - 1, s, d, c);
      const float h3 = raw_v(tri, s, d, c);
      dst[d] = conv_at(c, h0, h1, h2, h3);
      if (cap) {
        float* slot = snapshots + (uint64_t)t * snapshot_stride;
        slot[0 * kGdpChannels + c] = h1;
        slot[1 * kGdpChannels + c] = h2;
        slot[2 * kGdpChannels + c] = h3;
      }
    }
  }

  if (lane == 0) {
    const float a = alpha[(uint64_t)t * kGdpHeads + head] + dt_bias[head];
    float g = softplus_f(a) * ssm_a[head];
    if (has_decay_min) {
      g = fminf(fmaxf(g, decay_min), 0.0f);
    }
    g_buf[(uint64_t)t * kGdpHeads + head] = expf(g);
    for (uint32_t s = 0; s < kGdpR; s++) {
      const float raw =
          beta_logits[(uint64_t)t * (kGdpHeads * kGdpR) + s * kGdpHeads + head];
      beta_buf[((uint64_t)(t * kGdpR + s)) * kGdpHeads + head] = sigmoid_f(raw);
    }
  }
}

__global__ __launch_bounds__(256) void gdp_prep_tiled_kernel(
    const float* __restrict__ q_raw, const float* __restrict__ k_raw,
    const float* __restrict__ v_raw, const float* __restrict__ conv_weight,
    const float* __restrict__ conv_state, const float* __restrict__ alpha,
    const float* __restrict__ beta_logits, const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a, float* __restrict__ q_buf,
    float* __restrict__ k_buf, float* __restrict__ v_buf,
    float* __restrict__ g_buf, float* __restrict__ beta_buf, uint32_t n,
    float decay_min, int has_decay_min) {
  constexpr int kTile = 8;
  constexpr int kRows = kTile + 3;
  const int head = blockIdx.x;
  const int t0 = blockIdx.y * kTile;
  const int tid = threadIdx.x;
  const int warp = tid / 32, lane = tid % 32;
  __shared__ float rq[kRows][128];
  __shared__ float rk[kRows][3][128];
  __shared__ float rv[kRows][3][64];
  const int len = min(kTile, static_cast<int>(n) - t0);
  const int rn = len + 3;
  for (int idx = tid; idx < rn * 128; idx += 256) {
    const int sr = idx / 128, d = idx % 128;
    const int row = t0 - 3 + sr;
    const uint32_t c = static_cast<uint32_t>(head) * 128 + d;
    rq[sr][d] =
        row < 0
            ? conv_state[static_cast<uint64_t>(3 + row) * kGdpChannels + c]
            : q_raw[static_cast<uint64_t>(row) * kModelDim + head * 128 + d];
  }
  for (int idx = tid; idx < rn * 384; idx += 256) {
    const int sr = idx / 384, rem = idx % 384, step = rem / 128, d = rem % 128;
    const int row = t0 - 3 + sr;
    const uint32_t c =
        kModelDim + (static_cast<uint32_t>(step) * kGdpHeads + head) * 128 + d;
    rk[sr][step][d] =
        row < 0
            ? conv_state[static_cast<uint64_t>(3 + row) * kGdpChannels + c]
            : k_raw[static_cast<uint64_t>(row) * kGdpKDim +
                    (static_cast<uint64_t>(step) * kGdpHeads + head) * 128 + d];
  }
  for (int idx = tid; idx < rn * 192; idx += 256) {
    const int sr = idx / 192, rem = idx % 192, step = rem / 64, d = rem % 64;
    const int row = t0 - 3 + sr;
    const uint32_t c = kModelDim + kGdpKDim +
                       (static_cast<uint32_t>(step) * kGdpHeads + head) * 64 +
                       d;
    rv[sr][step][d] =
        row < 0
            ? conv_state[static_cast<uint64_t>(3 + row) * kGdpChannels + c]
            : v_raw[static_cast<uint64_t>(row) * kGdpVDim +
                    (static_cast<uint64_t>(step) * kGdpHeads + head) * 64 + d];
  }
  __syncthreads();
  if (warp >= len)
    return;
  const int t = t0 + warp;
  const int sr = warp;  // input history rows sr .. sr + 3
  const auto conv_at = [&](uint32_t c, float h0, float h1, float h2,
                           float h3) -> float {
    const float w0 = conv_weight[static_cast<uint64_t>(c) * 4 + 0];
    const float w1 = conv_weight[static_cast<uint64_t>(c) * 4 + 1];
    const float w2 = conv_weight[static_cast<uint64_t>(c) * 4 + 2];
    const float w3 = conv_weight[static_cast<uint64_t>(c) * 4 + 3];
    const float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * h3;
    return silu_f(acc);
  };
  {
    float qv[4];
    float qss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t d = lane + 32 * k;
      const uint32_t c = head * 128 + d;
      qv[k] =
          conv_at(c, rq[sr][d], rq[sr + 1][d], rq[sr + 2][d], rq[sr + 3][d]);
      qss += qv[k] * qv[k];
    }
    qss = warp_sum(qss);
    const float scale = rsqrtf(qss + 1e-6f);
    float* dst = q_buf + ((static_cast<uint64_t>(t) * kGdpHeads + head) * 128);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t d = lane + 32 * k;
      dst[d] = qv[k] * scale;
    }
  }
  for (uint32_t step = 0; step < kGdpR; ++step) {
    float kv[4];
    float kss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t d = lane + 32 * k;
      const uint32_t c = kModelDim + (step * kGdpHeads + head) * 128 + d;
      kv[k] = conv_at(c, rk[sr][step][d], rk[sr + 1][step][d],
                      rk[sr + 2][step][d], rk[sr + 3][step][d]);
      kss += kv[k] * kv[k];
    }
    kss = warp_sum(kss);
    const float scale = rsqrtf(kss + 1e-6f);
    float* dst =
        k_buf +
        (((static_cast<uint64_t>(t) * kGdpR + step) * kGdpHeads + head) * 128);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t d = lane + 32 * k;
      dst[d] = kv[k] * scale;
    }
  }
  for (uint32_t step = 0; step < kGdpR; ++step) {
    float* dst =
        v_buf +
        (((static_cast<uint64_t>(t) * kGdpR + step) * kGdpHeads + head) * 128);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const uint32_t d = lane + 32 * k;
      const uint32_t c =
          kModelDim + kGdpKDim + (step * kGdpHeads + head) * 64 + d;
      dst[d] = conv_at(c, rv[sr][step][d], rv[sr + 1][step][d],
                       rv[sr + 2][step][d], rv[sr + 3][step][d]);
    }
  }
  if (lane == 0) {
    const float a =
        alpha[static_cast<uint64_t>(t) * kGdpHeads + head] + dt_bias[head];
    float g = softplus_f(a) * ssm_a[head];
    if (has_decay_min)
      g = fminf(fmaxf(g, decay_min), 0.0f);
    g_buf[static_cast<uint64_t>(t) * kGdpHeads + head] = expf(g);
    for (uint32_t step = 0; step < kGdpR; ++step) {
      const float raw =
          beta_logits[static_cast<uint64_t>(t) * (kGdpHeads * kGdpR) +
                      step * kGdpHeads + head];
      beta_buf[((static_cast<uint64_t>(t) * kGdpR + step) * kGdpHeads + head)] =
          sigmoid_f(raw);
    }
  }
}

__global__ __launch_bounds__(512) void gdp_recurrence_kernel(
    const float* __restrict__ q_buf, const float* __restrict__ k_buf,
    const float* __restrict__ v_buf, const float* __restrict__ g_buf,
    const float* __restrict__ beta_buf, float* __restrict__ state,
    float* __restrict__ out_raw, uint32_t n, float* __restrict__ snapshots,
    uint64_t snapshot_stride, uint32_t capture_tokens) {
  constexpr uint32_t kWarps = 16;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t j = blockIdx.x * kWarps + warp;
  if (j >= kGdpV)
    return;
  const uint32_t head = blockIdx.y;
  __shared__ float sk[2][kGdpR][kGdpD];
  __shared__ float sq[2][kGdpD];
  __shared__ float smeta[2][kGdpR + 1];
  float* state_row = state + (((uint64_t)head * kGdpV + j) * kGdpD);
  float st[4];
#pragma unroll
  for (int k = 0; k < 4; k++)
    st[k] = state_row[lane + 32 * k];

  const uint32_t tid = threadIdx.x;
  const bool is_sk = tid < kGdpR * kGdpD;
  const uint32_t s_idx = tid / kGdpD;
  const uint32_t d_idx = tid % kGdpD;
  const auto load_scalar = [&](uint32_t t) -> float {
    if (is_sk) {
      const uint64_t kb =
          ((uint64_t)(t * kGdpR + s_idx) * kGdpHeads + head) * kGdpD;
      return k_buf[kb + d_idx];
    }
    const uint32_t d = tid - kGdpR * kGdpD;
    return q_buf[((uint64_t)t * kGdpHeads + head) * kGdpD + d];
  };
  const auto load_meta = [&](uint32_t t) -> float {
    if (tid < kGdpR)
      return beta_buf[(uint64_t)(t * kGdpR + tid) * kGdpHeads + head];
    return g_buf[(uint64_t)t * kGdpHeads + head];
  };
  const auto store_scalar = [&](uint32_t buf, float v, float meta) {
    if (is_sk)
      sk[buf][s_idx][d_idx] = v;
    else
      sq[buf][tid - kGdpR * kGdpD] = v;
    if (tid < kGdpR + 1)
      smeta[buf][tid] = meta;
  };
  float cur_v[kGdpR];
  if (lane == 0) {
#pragma unroll
    for (uint32_t ss = 0; ss < kGdpR; ss++)
      cur_v[ss] =
          v_buf[(((uint64_t)(0 * kGdpR + ss)) * kGdpHeads + head) * kGdpD + j];
  }
  store_scalar(0, load_scalar(0), tid < kGdpR + 1 ? load_meta(0) : 0.0f);
  __syncthreads();

  constexpr float scale = 0.08838834764831845f;  // 1/sqrt(128)
  for (uint32_t t = 0; t < n; t++) {
    const uint32_t buf = t & 1;
    float next_scalar = 0.0f;
    float next_meta = 0.0f;
    const bool has_next = t + 1 < n;
    if (has_next) {
      next_scalar = load_scalar(t + 1);
      if (tid < kGdpR + 1)
        next_meta = load_meta(t + 1);
    }
    float next_v[kGdpR];
    if (has_next && lane == 0) {
#pragma unroll
      for (uint32_t ss = 0; ss < kGdpR; ss++)
        next_v[ss] = v_buf[(
            ((uint64_t)((t + 1) * kGdpR + ss) * kGdpHeads + head) * kGdpD + j)];
    }
    const float decay = smeta[buf][kGdpR];
#pragma unroll
    for (int k = 0; k < 4; k++)
      st[k] *= decay;
#pragma unroll
    for (uint32_t ss = 0; ss < kGdpR; ss++) {
      float dot = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; k++)
        dot += st[k] * sk[buf][ss][lane + 32 * k];
      dot = warp_sum(dot);
      float vj = __shfl(cur_v[ss], 0);
      const float delta = (vj - dot) * smeta[buf][ss];
#pragma unroll
      for (int k = 0; k < 4; k++)
        st[k] += delta * sk[buf][ss][lane + 32 * k];
      if (ss == kGdpR - 1) {
        float o = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++)
          o += st[k] * sq[buf][lane + 32 * k];
        o = warp_sum(o);
        if (lane == 0)
          out_raw[((uint64_t)t * kGdpHeads + head) * kGdpV + j] = o * scale;
      }
    }
    if (snapshots != nullptr && t < capture_tokens) {
      float* slot = snapshots + (uint64_t)t * snapshot_stride +
                    ((uint64_t)head * kGdpV + j) * kGdpD;
#pragma unroll
      for (int k = 0; k < 4; k++)
        slot[lane + 32 * k] = st[k];
    }
    if (has_next) {
      store_scalar(1 - buf, next_scalar, next_meta);
#pragma unroll
      for (uint32_t ss = 0; ss < kGdpR; ss++)
        cur_v[ss] = next_v[ss];
      __syncthreads();
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++)
    state_row[lane + 32 * k] = st[k];
}

constexpr int kNanoRecurLanes = 8;
constexpr int kNanoRecurKeys = kGdpD / kNanoRecurLanes;  // 16
constexpr int kNanoRecurAhead = 3;
constexpr int kNanoRecurRowsPerBlock = 32 / kNanoRecurLanes;

template<bool kSnap>
__global__ __launch_bounds__(32) void gdp_recurrence_nano_kernel(
    const float* __restrict__ q_buf, const float* __restrict__ k_buf,
    const float* __restrict__ v_buf, const float* __restrict__ decay_buf,
    const float* __restrict__ beta_buf, float* __restrict__ state,
    float* __restrict__ out_raw, int rows, float* __restrict__ snapshots,
    uint64_t snapshot_stride, uint32_t capture_tokens) {
  const int h = blockIdx.x;
  const int j =
      blockIdx.y * kNanoRecurRowsPerBlock + threadIdx.x / kNanoRecurLanes;
  const int sub = threadIdx.x % kNanoRecurLanes;
  __shared__ __attribute__((aligned(16))) float red[32];
  constexpr int kKeys = kNanoRecurKeys;
  using f4 = float __attribute__((ext_vector_type(4)));
  const auto row_sum = [&](float v) __attribute__((always_inline)) {
    red[threadIdx.x] = v;
    const f4* r = reinterpret_cast<const f4*>(red + (threadIdx.x & ~7));
    const f4 a = r[0], c = r[1];
    return ((a.x + c.x) + (a.z + c.z)) + ((a.y + c.y) + (a.w + c.w));
  };
  float* st =
      state + (static_cast<std::size_t>(h) * kGdpV + j) * kGdpD + sub * kKeys;
  float s[kKeys];
#pragma unroll
  for (int i = 0; i < kKeys; ++i)
    s[i] = st[i];
  const float qscale = 1.0f / sqrtf(static_cast<float>(kGdpD));
  struct In {
    float k[kGdpR][kKeys];
    float q[kKeys];
    float v[kGdpR];
    float b[kGdpR];
    float g;
  };
  const auto load = [&](int t, In& in) {
    const uint64_t qb =
        (static_cast<uint64_t>(t) * kGdpHeads + h) * kGdpD + sub * kKeys;
    const float4* qr = reinterpret_cast<const float4*>(q_buf + qb);
#pragma unroll
    for (int i = 0; i < kKeys / 4; ++i) {
      const float4 v = qr[i];
      in.q[4 * i] = v.x;
      in.q[4 * i + 1] = v.y;
      in.q[4 * i + 2] = v.z;
      in.q[4 * i + 3] = v.w;
    }
#pragma unroll
    for (int step = 0; step < kGdpR; ++step) {
      const uint64_t kb =
          ((static_cast<uint64_t>(t * kGdpR + step) * kGdpHeads + h) * kGdpD) +
          sub * kKeys;
      const float4* kr = reinterpret_cast<const float4*>(k_buf + kb);
#pragma unroll
      for (int i = 0; i < kKeys / 4; ++i) {
        const float4 v = kr[i];
        in.k[step][4 * i] = v.x;
        in.k[step][4 * i + 1] = v.y;
        in.k[step][4 * i + 2] = v.z;
        in.k[step][4 * i + 3] = v.w;
      }
      const uint64_t vb =
          ((static_cast<uint64_t>(t * kGdpR + step) * kGdpHeads + h) * kGdpD) +
          j;
      in.v[step] = v_buf[vb];
      in.b[step] =
          beta_buf[static_cast<uint64_t>(t * kGdpR + step) * kGdpHeads + h];
    }
    in.g = decay_buf[static_cast<uint64_t>(t) * kGdpHeads + h];
  };
  In buf[kNanoRecurAhead];
  if (rows <= 0)
    return;
#pragma unroll
  for (int d = 0; d < kNanoRecurAhead; ++d)
    load(min(d, rows - 1), buf[d]);
  for (int t0 = 0; t0 < rows; t0 += kNanoRecurAhead) {
#pragma unroll
    for (int d = 0; d < kNanoRecurAhead; ++d) {
      const int t = t0 + d;
      if (t < rows) {
        const In& cur = buf[d];
        const float decay = cur.g;
#pragma unroll
        for (int i = 0; i < kKeys; ++i)
          s[i] *= decay;
#pragma unroll
        for (int step = 0; step < kGdpR; ++step) {
          float dot = 0.0f;
#pragma unroll
          for (int i = 0; i < kKeys; ++i)
            dot = __fmaf_rn(s[i], cur.k[step][i], dot);
          dot = row_sum(dot);
          const float delta = (cur.v[step] - dot) * cur.b[step];
#pragma unroll
          for (int i = 0; i < kKeys; ++i)
            s[i] = __fmaf_rn(cur.k[step][i], delta, s[i]);
        }
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < kKeys; ++i)
          o = __fmaf_rn(s[i], cur.q[i], o);
        o = row_sum(o);
        if (sub == 0)
          out_raw[static_cast<std::size_t>(t) * kGdpHeads * kGdpV + h * kGdpV +
                  j] = o * qscale;
        if constexpr (kSnap) {
          if (static_cast<uint32_t>(t) < capture_tokens) {
            float* sn = snapshots + static_cast<uint64_t>(t) * snapshot_stride +
                        (static_cast<std::size_t>(h) * kGdpV + j) * kGdpD +
                        sub * kKeys;
#pragma unroll
            for (int i = 0; i < kKeys; ++i)
              sn[i] = s[i];
          }
        }
      }
      load(min(t + kNanoRecurAhead, rows - 1), buf[d]);
    }
  }
#pragma unroll
  for (int i = 0; i < kKeys; ++i)
    st[i] = s[i];
}

__device__ __forceinline__ float gdp_row_sum8(float v) {
  const float a = v + __shfl_xor(v, 4);
  const float p = a + __shfl_xor(a, 2);
  const float q = __shfl_xor(p, 1);
  return p + q;
}

__global__ __launch_bounds__(256) void gdp_recurrence_shared_kernel(
    const float* __restrict__ q_buf, const float* __restrict__ k_buf,
    const float* __restrict__ v_buf, const float* __restrict__ decay_buf,
    const float* __restrict__ beta_buf, float* __restrict__ state,
    float* __restrict__ out_raw, int rows, float* __restrict__ snapshots,
    uint64_t snapshot_stride, uint32_t capture_tokens) {
  constexpr int kChunk = 8;
  const int h = blockIdx.x;
  const int row0 = blockIdx.y * 32;
  const int tid = threadIdx.x;
  const int j = row0 + tid / 8;
  const int sub = tid % 8;
  __shared__ float qs[kChunk][128];
  __shared__ float ks[kChunk][3][128];
  __shared__ float vs[kChunk][3][64];
  __shared__ float betas[kChunk][3];
  __shared__ float gs[kChunk];
  constexpr int kKeys = 16;
  float s[kKeys];
  float* st =
      state + (static_cast<std::size_t>(h) * kGdpV + j) * kGdpD + sub * kKeys;
#pragma unroll
  for (int i = 0; i < kKeys; ++i)
    s[i] = st[i];
  const float qscale = 1.0f / sqrtf(static_cast<float>(kGdpD));
  if (rows <= 0)
    return;
  for (int t0 = 0; t0 < rows; t0 += kChunk) {
    const int len = min(kChunk, rows - t0);
    for (int idx = tid; idx < len * 128; idx += 256) {
      const int tt = idx / 128, d = idx % 128;
      qs[tt][(d & 15) * 8 + (d >> 4)] =
          q_buf[((uint64_t)(t0 + tt) * kGdpHeads + h) * kGdpD + d];
    }
    for (int idx = tid; idx < len * 384; idx += 256) {
      const int tt = idx / 384, rem = idx % 384, step = rem / 128,
                d = rem % 128;
      ks[tt][step][(d & 15) * 8 + (d >> 4)] =
          k_buf[(((uint64_t)((t0 + tt) * kGdpR + step) * kGdpHeads + h) *
                 kGdpD) +
                d];
    }
    for (int idx = tid; idx < len * 192; idx += 256) {
      const int tt = idx / 192, rem = idx % 192, step = rem / 64, jj = rem % 64;
      vs[tt][step][jj] =
          v_buf[(((uint64_t)((t0 + tt) * kGdpR + step) * kGdpHeads + h) *
                 kGdpD) +
                jj];
    }
    if (tid < len * 3) {
      const int tt = tid / 3, step = tid % 3;
      betas[tt][step] =
          beta_buf[(uint64_t)((t0 + tt) * kGdpR + step) * kGdpHeads + h];
    }
    if (tid < len)
      gs[tid] = decay_buf[(uint64_t)(t0 + tid) * kGdpHeads + h];
    __syncthreads();
    for (int tt = 0; tt < len; ++tt) {
      const int t = t0 + tt;
      const float decay = gs[tt];
#pragma unroll
      for (int i = 0; i < kKeys; ++i)
        s[i] *= decay;
#pragma unroll
      for (int step = 0; step < kGdpR; ++step) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kKeys; ++i)
          dot = __fmaf_rn(s[i], ks[tt][step][i * 8 + sub], dot);
        dot = gdp_row_sum8(dot);
        const float delta = (vs[tt][step][j] - dot) * betas[tt][step];
#pragma unroll
        for (int i = 0; i < kKeys; ++i)
          s[i] = __fmaf_rn(ks[tt][step][i * 8 + sub], delta, s[i]);
      }
      float o = 0.0f;
#pragma unroll
      for (int i = 0; i < kKeys; ++i)
        o = __fmaf_rn(s[i], qs[tt][i * 8 + sub], o);
      o = gdp_row_sum8(o);
      if (sub == 0)
        out_raw[static_cast<std::size_t>(t) * kGdpHeads * kGdpV + h * kGdpV +
                j] = o * qscale;
      if (snapshots != nullptr && static_cast<uint32_t>(t) < capture_tokens) {
        float* sn = snapshots + static_cast<uint64_t>(t) * snapshot_stride +
                    (static_cast<std::size_t>(h) * kGdpV + j) * kGdpD +
                    sub * kKeys;
#pragma unroll
        for (int i = 0; i < kKeys; ++i)
          sn[i] = s[i];
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < kKeys; ++i)
    st[i] = s[i];
}

__global__ void gdp_gate_epilogue_kernel(const float* raw, const float* gate,
                                         const float* norm_w, float* out,
                                         uint32_t n, uint32_t dim, float eps) {
  // One warp per (token, head), head_dim=64 (2 elements per lane).
  const uint32_t warps_per_block = blockDim.x / warpSize;
  const uint32_t idx = blockIdx.x * warps_per_block + threadIdx.x / warpSize;
  const uint32_t heads = dim / 64;
  if (idx >= n * heads)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t = idx / heads;
  const uint32_t head = idx % heads;
  const uint64_t base = ((uint64_t)t * heads + head) * 64;
  float v0 = raw[base + lane] * silu_f(gate[base + lane]);
  float v1 = raw[base + lane + 32] * silu_f(gate[base + lane + 32]);
  const float ss = warp_sum(v0 * v0 + v1 * v1);
  const float scale = rsqrtf(ss / 64.0f + eps);
  const float w0 = norm_w[head * 64 + lane];
  const float w1 = norm_w[head * 64 + lane + 32];
  out[base + lane] = v0 * scale * w0;
  out[base + lane + 32] = v1 * scale * w1;
}

__global__ __launch_bounds__(256) void route_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int32_t* __restrict__ ids, float* __restrict__ weights, uint32_t n,
    uint32_t n_experts, uint32_t k, float route_scale, int norm_w) {
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t = blockIdx.x * (blockDim.x / warpSize) + warp;
  if (t >= n)
    return;
  const float* row = logits + (uint64_t)t * n_experts;
  constexpr uint32_t kMaxPerLane = 16;
  float score[kMaxPerLane];
  float prob[kMaxPerLane];
  const uint32_t cnt =
      (n_experts > lane) ? ((n_experts - 1 - lane) / warpSize + 1) : 0;
  for (uint32_t i = 0; i < cnt; i++) {
    const uint32_t e = lane + i * warpSize;
    const float p = sigmoid_f(row[e]);
    prob[i] = p;
    score[i] = p + (bias ? bias[e] : 0.0f);
  }
  for (uint32_t j = 0; j < k; j++) {
    float best = -INFINITY;
    int32_t bid = 0x7fffffff;
    float bprob = 0.0f;
    for (uint32_t i = 0; i < cnt; i++) {
      const int32_t id = static_cast<int32_t>(lane + i * warpSize);
      if (score[i] > best || (score[i] == best && id < bid)) {
        best = score[i];
        bid = id;
        bprob = prob[i];
      }
    }
#pragma unroll
    for (int o = warpSize / 2; o > 0; o >>= 1) {
      const float ov = __shfl_xor(best, o);
      const int32_t oid = __shfl_xor(bid, o);
      const float op = __shfl_xor(bprob, o);
      if (ov > best || (ov == best && oid < bid)) {
        best = ov;
        bid = oid;
        bprob = op;
      }
    }
    if (lane == 0) {
      ids[(uint64_t)t * k + j] = bid;
      weights[(uint64_t)t * k + j] = bprob;
    }
    for (uint32_t i = 0; i < cnt; i++)
      if (static_cast<int32_t>(lane + i * warpSize) == bid)
        score[i] = -INFINITY;
  }
  if (lane == 0) {
    float sum = 0.0f;
    for (uint32_t j = 0; j < k; j++)
      sum += weights[(uint64_t)t * k + j];
    const float denom = norm_w ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
    for (uint32_t j = 0; j < k; j++)
      weights[(uint64_t)t * k + j] =
          weights[(uint64_t)t * k + j] / denom * route_scale;
  }
}

__device__ __forceinline__ float mxfp4_scale(uint32_t e) {
  const uint32_t bits = e < 2u ? (0x00200000u << e) : ((e - 1u) << 23);
  return __uint_as_float(bits);
}

__device__ __forceinline__ float mxfp4_e2m1(uint32_t c) {
  const uint32_t m = c & 7u;
  float v;
  switch (m) {
    case 0:
      v = 0.0f;
      break;
    case 1:
      v = 1.0f;
      break;
    case 2:
      v = 2.0f;
      break;
    case 3:
      v = 3.0f;
      break;
    case 4:
      v = 4.0f;
      break;
    case 5:
      v = 6.0f;
      break;
    case 6:
      v = 8.0f;
      break;
    default:
      v = 12.0f;
      break;
  }
  return (c & 8u) ? -v : v;
}

__global__ void mxfp4_gemv_experts_kernel(const uint8_t* w,
                                          uint64_t expert_bytes,
                                          const int32_t* ids, uint32_t slots,
                                          const float* x, uint32_t x_slot,
                                          uint32_t slots_per_x, float* y,
                                          uint32_t m, uint32_t k) {
  __shared__ float table[16];
  if (threadIdx.x < 16)
    table[threadIdx.x] = mxfp4_e2m1(threadIdx.x);
  __syncthreads();
  if (blockIdx.y >= slots)
    return;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  constexpr uint32_t kRowsPerWarp = 4;
  const uint32_t row_base =
      (blockIdx.x * (blockDim.x / warpSize) + warp) * kRowsPerWarp;
  if (row_base >= m)
    return;
  const uint32_t slot = blockIdx.y;
  const int32_t expert = ids[slot];
  if (expert < 0)
    return;
  const uint32_t row_count = min(kRowsPerWarp, m - row_base);
  const uint32_t per_x = slots_per_x ? slots_per_x : 1u;
  const float* x_row = x + (uint64_t)(slot / per_x) * x_slot;
  const uint32_t blocks = k / 32;
  const uint32_t row_bytes = blocks * 17;
  const uint8_t* expert_base = w + (uint64_t)expert * expert_bytes;
  const uint8_t* wp[kRowsPerWarp];
  float acc[kRowsPerWarp] = {};
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; r++)
    if (r < row_count)
      wp[r] = expert_base + (uint64_t)(row_base + r) * row_bytes;
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    const float* xb = x_row + (uint64_t)b * 32;
    float xv[32];
#pragma unroll
    for (uint32_t j = 0; j < 32; j++)
      xv[j] = xb[j];
#pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; r++) {
      if (r >= row_count)
        continue;
      const uint8_t* blk = wp[r] + (uint64_t)b * 17;
      const float scale = mxfp4_scale(blk[0]);
      const uint8_t* qs = blk + 1;
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; j++) {
        const uint8_t q = qs[j];
        sum += table[q & 0x0fu] * xv[j];
        sum += table[q >> 4] * xv[j + 16];
      }
      acc[r] += scale * sum;
    }
  }
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; r++) {
    if (r >= row_count)
      continue;
    acc[r] = warp_sum(acc[r]);
    if (lane == 0)
      y[(uint64_t)slot * m + row_base + r] = acc[r];
  }
}

__global__ void moe_reduce_kernel(const float* down_slots, const float* weights,
                                  float* out, uint32_t n_tokens, uint32_t k,
                                  uint32_t width) {
  const uint32_t t = blockIdx.x;
  if (t >= n_tokens)
    return;
  for (uint32_t d = threadIdx.x; d < width; d += blockDim.x) {
    float acc = 0.0f;
    for (uint32_t j = 0; j < k; j++) {
      const uint64_t slot = (uint64_t)t * k + j;
      acc += weights[slot] * down_slots[slot * width + d];
    }
    out[(uint64_t)t * width + d] = acc;
  }
}

__global__ void moe_reduce_f16_kernel(const uint16_t* down_slots,
                                      const float* weights, float* out,
                                      uint32_t n_tokens, uint32_t k,
                                      uint32_t width) {
  const uint32_t t = blockIdx.x;
  if (t >= n_tokens)
    return;
  for (uint32_t d = threadIdx.x; d < width; d += blockDim.x) {
    float acc = 0.0f;
    for (uint32_t j = 0; j < k; j++) {
      const uint64_t slot = (uint64_t)t * k + j;
      acc += weights[slot] * f16_to_f32(down_slots[slot * width + d]);
    }
    out[(uint64_t)t * width + d] = acc;
  }
}

__global__ void kv_store_f16_kernel(const float* k, const float* v,
                                    uint16_t* k_cache, uint16_t* v_cache,
                                    uint32_t pos0, uint32_t n, uint32_t dim) {
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t count = (uint64_t)n * dim;
  if (idx >= count)
    return;
  const uint32_t t = idx / dim;
  const uint32_t d = idx % dim;
  const uint64_t src = (uint64_t)t * dim + d;
  const uint64_t dst = (uint64_t)(pos0 + t) * dim + d;
  k_cache[dst] = f32_to_f16_bits(k[src]);
  v_cache[dst] = f32_to_f16_bits(v[src]);
}

__global__ void indexer_k_store_f16_kernel(const float* ik, uint16_t* cache,
                                           uint32_t pos0, uint32_t n,
                                           uint32_t dim) {
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t count = (uint64_t)n * dim;
  if (idx >= count)
    return;
  const uint32_t t = idx / dim;
  const uint32_t d = idx % dim;
  cache[(uint64_t)(pos0 + t) * dim + d] =
      f32_to_f16_bits(ik[(uint64_t)t * dim + d]);
}

__global__ void attention_dense_kernel(const float* q, const uint16_t* k_cache,
                                       const uint16_t* v_cache, float* out,
                                       uint32_t pos0, uint32_t n,
                                       uint32_t heads, uint32_t head_dim,
                                       float scale) {
  const uint32_t warps_per_block = blockDim.x / warpSize;
  const uint32_t idx = blockIdx.x * warps_per_block + threadIdx.x / warpSize;
  if (idx >= n * heads)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t = idx / heads;
  const uint32_t head = idx % heads;
  constexpr uint32_t kElemsPerLane = 8;  // head_dim 256 / 32
  float qv[kElemsPerLane];
  float acc[kElemsPerLane] = {};
  const float* qp = q + ((uint64_t)t * heads + head) * head_dim;
#pragma unroll
  for (uint32_t k = 0; k < kElemsPerLane; k++)
    qv[k] = qp[lane + 32 * k];
  float m = -INFINITY;
  float l = 0.0f;
  const uint32_t pos = pos0 + t;
  for (uint32_t j = 0; j <= pos; j++) {
    const uint16_t* kp = k_cache + (uint64_t)j * head_dim;
    const uint16_t* vp = v_cache + (uint64_t)j * head_dim;
    float dot = 0.0f;
    float kv[kElemsPerLane];
    float vv[kElemsPerLane];
#pragma unroll
    for (uint32_t k = 0; k < kElemsPerLane; k++) {
      const uint32_t d = lane + 32 * k;
      kv[k] = f16_to_f32(kp[d]);
      vv[k] = f16_to_f32(vp[d]);
      dot += qv[k] * kv[k];
    }
    dot = warp_sum(dot);
    const float score = dot * scale;
    const float new_m = fmaxf(m, score);
    const float alpha = m == -INFINITY ? 0.0f : expf(m - new_m);
    const float p = expf(score - new_m);
    l = l * alpha + p;
#pragma unroll
    for (uint32_t k = 0; k < kElemsPerLane; k++)
      acc[k] = acc[k] * alpha + p * vv[k];
    m = new_m;
  }
  const float inv = 1.0f / l;
  float* op = out + ((uint64_t)t * heads + head) * head_dim;
#pragma unroll
  for (uint32_t k = 0; k < kElemsPerLane; k++)
    op[lane + 32 * k] = acc[k] * inv;
}

constexpr uint32_t kIndexerHeads = 4;
constexpr uint32_t kIndexerDim = 128;
constexpr uint32_t kIndexerKeyTile = 256;

__device__ __forceinline__ uint32_t ordered_float_bits(float value) {
  const uint32_t bits = __float_as_uint(value);
  return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
}

__global__ void indexer_scores_kernel(const float* q, const uint16_t* ik_cache,
                                      const float* weights, float* scores,
                                      uint32_t pos0, uint32_t n,
                                      uint32_t stride) {
  const uint32_t t = blockIdx.x;
  if (t >= n)
    return;
  const uint32_t p = pos0 + t;
  const uint32_t key_begin = blockIdx.y * kIndexerKeyTile;
  if (key_begin > p)
    return;
  const uint32_t key_end = min(key_begin + kIndexerKeyTile, p + 1);
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t warps = blockDim.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const float* q_row = q + (uint64_t)t * kIndexerHeads * kIndexerDim;
  const float* w_row = weights + (uint64_t)t * kIndexerHeads;
  float qv[kIndexerHeads][4];
#pragma unroll
  for (uint32_t h = 0; h < kIndexerHeads; ++h)
#pragma unroll
    for (uint32_t e = 0; e < 4; ++e)
      qv[h][e] = q_row[h * kIndexerDim + lane + 32 * e];
  float wv[kIndexerHeads];
#pragma unroll
  for (uint32_t h = 0; h < kIndexerHeads; ++h)
    wv[h] = w_row[h];
  float* score_row = scores + (uint64_t)t * stride;
  for (uint32_t j = key_begin + warp; j < key_end; j += warps) {
    const uint16_t* kp = ik_cache + (uint64_t)j * kIndexerDim;
    float kv[4];
#pragma unroll
    for (uint32_t e = 0; e < 4; ++e)
      kv[e] = f16_to_f32(kp[lane + 32 * e]);
    float score = 0.0f;
#pragma unroll
    for (uint32_t h = 0; h < kIndexerHeads; ++h) {
      float dot = 0.0f;
#pragma unroll
      for (uint32_t e = 0; e < 4; ++e)
        dot = fmaf(qv[h][e], kv[e], dot);
      dot = warp_sum(dot);
      score += fmaxf(dot, 0.0f) * wv[h];
    }
    if (lane == 0)
      score_row[j] = score;
  }
}

__global__ void indexer_topk_kernel(const float* scores, uint32_t pos0,
                                    uint32_t n, uint32_t stride,
                                    int32_t* indices, uint32_t* counts,
                                    uint32_t k) {
  const uint32_t t = blockIdx.x;
  if (t >= n)
    return;
  const uint32_t p = pos0 + t;
  const uint32_t visible = p + 1;
  int32_t* out = indices + (uint64_t)t * k;
  if (visible <= k) {
    for (uint32_t j = threadIdx.x; j < visible; j += blockDim.x)
      out[j] = static_cast<int32_t>(j);
    if (threadIdx.x == 0)
      counts[t] = visible;
    return;
  }
  __shared__ uint32_t histogram[256];
  __shared__ uint32_t prefix;
  __shared__ uint32_t mask;
  __shared__ uint32_t rank;
  __shared__ uint32_t out_count;
  const float* score_row = scores + (uint64_t)t * stride;
  if (threadIdx.x == 0) {
    prefix = 0;
    mask = 0;
    rank = k;
  }
  __syncthreads();
  for (uint32_t pass = 0; pass < 4; ++pass) {
    const uint32_t shift = 24 - 8 * pass;
    for (uint32_t b = threadIdx.x; b < 256; b += blockDim.x)
      histogram[b] = 0;
    __syncthreads();
    for (uint32_t j = threadIdx.x; j < visible; j += blockDim.x) {
      const uint32_t u = ordered_float_bits(score_row[j]);
      if ((u & mask) == prefix)
        atomicAdd(&histogram[(u >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t acc = 0;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = histogram[b];
        if (acc + c >= rank) {
          prefix |= static_cast<uint32_t>(b) << shift;
          rank -= acc;
          break;
        }
        acc += c;
      }
      mask |= 0xffu << shift;
    }
    __syncthreads();
  }
  const uint32_t threshold = prefix;
  if (threadIdx.x == 0)
    out_count = 0;
  __syncthreads();
  for (uint32_t j = threadIdx.x; j < visible; j += blockDim.x) {
    const uint32_t u = ordered_float_bits(score_row[j]);
    if (u > threshold) {
      const uint32_t pos = atomicAdd(&out_count, 1u);
      if (pos < k)
        out[pos] = static_cast<int32_t>(j);
    }
  }
  __syncthreads();
  for (uint32_t j = threadIdx.x; j < visible; j += blockDim.x) {
    const uint32_t u = ordered_float_bits(score_row[j]);
    if (u == threshold) {
      const uint32_t pos = atomicAdd(&out_count, 1u);
      if (pos < k)
        out[pos] = static_cast<int32_t>(j);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0)
    counts[t] = k;
}

__global__ void attention_indexed_kernel(
    const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
    const int32_t* indices, const uint32_t* counts, float* out, uint32_t pos0,
    uint32_t n, uint32_t heads, uint32_t head_dim, uint32_t k_stride,
    float scale) {
  const uint32_t warps_per_block = blockDim.x / warpSize;
  const uint32_t idx = blockIdx.x * warps_per_block + threadIdx.x / warpSize;
  if (idx >= n * heads)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t = idx / heads;
  const uint32_t head = idx % heads;
  constexpr uint32_t kElemsPerLane = 8;
  float qv[kElemsPerLane];
  float acc[kElemsPerLane] = {};
  const float* qp = q + ((uint64_t)t * heads + head) * head_dim;
#pragma unroll
  for (uint32_t k = 0; k < kElemsPerLane; k++)
    qv[k] = qp[lane + 32 * k];
  const int32_t* ids = indices + (uint64_t)t * k_stride;
  const uint32_t count = counts[t];
  const uint32_t limit = pos0 + t;
  float m = -INFINITY;
  float l = 0.0f;
  for (uint32_t c = 0; c < count; c++) {
    const uint32_t j = static_cast<uint32_t>(ids[c]);
    if (j > limit)
      continue;
    const uint16_t* kp = k_cache + (uint64_t)j * head_dim;
    const uint16_t* vp = v_cache + (uint64_t)j * head_dim;
    float dot = 0.0f;
    float kv[kElemsPerLane];
    float vv[kElemsPerLane];
#pragma unroll
    for (uint32_t k = 0; k < kElemsPerLane; k++) {
      const uint32_t d = lane + 32 * k;
      kv[k] = f16_to_f32(kp[d]);
      vv[k] = f16_to_f32(vp[d]);
      dot = fmaf(qv[k], kv[k], dot);
    }
    dot = warp_sum(dot);
    const float score = dot * scale;
    const float new_m = fmaxf(m, score);
    const float alpha = m == -INFINITY ? 0.0f : expf(m - new_m);
    const float p = expf(score - new_m);
    l = l * alpha + p;
#pragma unroll
    for (uint32_t k = 0; k < kElemsPerLane; k++)
      acc[k] = acc[k] * alpha + p * vv[k];
    m = new_m;
  }
  const float inv = 1.0f / l;
  float* op = out + ((uint64_t)t * heads + head) * head_dim;
#pragma unroll
  for (uint32_t k = 0; k < kElemsPerLane; k++)
    op[lane + 32 * k] = acc[k] * inv;
}

constexpr uint32_t kVisionPatch = 14;
constexpr uint32_t kVisionPatchCols = kVisionPatch * kVisionPatch * 3;  // 588
constexpr uint32_t kVisionPatchStride = 608;  // padded to kThreads-32 multiple

__global__ void vision_im2col_kernel(const float* __restrict__ pixels,
                                     float* __restrict__ patches,
                                     uint32_t height, uint32_t width,
                                     uint32_t grid_w, uint32_t grid_h) {
  const uint64_t count = (uint64_t)grid_w * grid_h * kVisionPatchStride;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < count; idx += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t token = static_cast<uint32_t>(idx / kVisionPatchStride);
    const uint32_t col = static_cast<uint32_t>(idx % kVisionPatchStride);
    const uint32_t py = token / grid_w;
    const uint32_t px = token % grid_w;
    float value = 0.0f;
    if (col < kVisionPatchCols) {
      const uint32_t c = col / (kVisionPatch * kVisionPatch);
      const uint32_t rem = col % (kVisionPatch * kVisionPatch);
      const uint32_t ky = rem / kVisionPatch;
      const uint32_t kx = rem % kVisionPatch;
      const uint32_t y = py * kVisionPatch + ky;
      const uint32_t x = px * kVisionPatch + kx;
      if (y < height && x < width)
        value = pixels[((uint64_t)y * width + x) * 3 + c];
    }
    patches[idx] = value;
  }
}

__global__ void vision_rope2d_kernel(float* __restrict__ q,
                                     float* __restrict__ k, uint32_t grid_w,
                                     uint32_t tokens, uint32_t heads,
                                     uint32_t head_dim) {
  const uint32_t pair_total = head_dim / 2;
  const uint64_t count = (uint64_t)tokens * pair_total;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < count; idx += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t t = static_cast<uint32_t>(idx / pair_total);
    const uint32_t pair = static_cast<uint32_t>(idx % pair_total);
    const uint32_t y = t / grid_w;
    const uint32_t x = t % grid_w;
    float theta;
    if (pair < pair_total / 2) {
      const float freq = expf(-logf(10000.0f) * (4.0f * pair / head_dim));
      theta = static_cast<float>(y) * freq;
    } else {
      const uint32_t odd = pair - pair_total / 2;
      const float freq =
          expf(-logf(10000.0f) * ((4.0f * odd + 2.0f) / head_dim));
      theta = static_cast<float>(x) * freq;
    }
    const float c = cosf(theta);
    const float s = sinf(theta);
    const uint64_t base = (uint64_t)t * heads * head_dim + 2 * pair;
    for (uint32_t h = 0; h < heads; ++h) {
      const uint64_t offset = base + (uint64_t)h * head_dim;
      const float q0 = q[offset];
      const float q1 = q[offset + 1];
      q[offset] = q0 * c - q1 * s;
      q[offset + 1] = q0 * s + q1 * c;
      const float k0 = k[offset];
      const float k1 = k[offset + 1];
      k[offset] = k0 * c - k1 * s;
      k[offset + 1] = k0 * s + k1 * c;
    }
  }
}

__global__ void vision_attention_kernel(const float* __restrict__ q,
                                        const float* __restrict__ k,
                                        const float* __restrict__ v,
                                        float* __restrict__ out, uint32_t n,
                                        uint32_t heads, uint32_t head_dim) {
  const uint32_t warps_per_block = blockDim.x / warpSize;
  const uint32_t idx = blockIdx.x * warps_per_block + threadIdx.x / warpSize;
  if (idx >= n * heads)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t = idx / heads;
  const uint32_t head = idx % heads;
  const uint32_t elems = head_dim / 32;  // 4 for head_dim=128
  float qv[8];
  float acc[8] = {};
  const float* qp = q + ((uint64_t)t * heads + head) * head_dim;
  for (uint32_t e = 0; e < elems; ++e)
    qv[e] = (lane + 32 * e < head_dim) ? qp[lane + 32 * e] : 0.0f;
  float m = -INFINITY;
  float l = 0.0f;
  const float scale = 1.0f / sqrtf((float)head_dim);
  for (uint32_t j = 0; j < n; ++j) {
    const uint64_t off = ((uint64_t)j * heads + head) * head_dim;
    float dot = 0.0f;
    float kv[8];
    float vv[8];
    for (uint32_t e = 0; e < elems; ++e) {
      const uint32_t d = lane + 32 * e;
      kv[e] = k[off + d];
      vv[e] = v[off + d];
      dot = fmaf(qv[e], kv[e], dot);
    }
    dot = warp_sum(dot);
    const float score = dot * scale;
    const float new_m = fmaxf(m, score);
    const float alpha = m == -INFINITY ? 0.0f : expf(m - new_m);
    const float p = expf(score - new_m);
    l = l * alpha + p;
    for (uint32_t e = 0; e < elems; ++e)
      acc[e] = acc[e] * alpha + p * vv[e];
    m = new_m;
  }
  const float inv = 1.0f / l;
  float* op = out + ((uint64_t)t * heads + head) * head_dim;
  for (uint32_t e = 0; e < elems; ++e) {
    const uint32_t d = lane + 32 * e;
    if (d < head_dim)
      op[d] = acc[e] * inv;
  }
}

__global__ void vision_gelu_tanh_kernel(float* x, uint64_t count) {
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += (uint64_t)gridDim.x * blockDim.x) {
    const float v = x[i];
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    x[i] = 0.5f * v * (1.0f + tanhf(inner));
  }
}

__global__ void vision_swiglu_kernel(float* gate, const float* up,
                                     uint64_t count) {
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += (uint64_t)gridDim.x * blockDim.x) {
    const float g = gate[i];
    gate[i] = silu_f(g) * up[i];
  }
}

__global__ void vision_patch_merge_kernel(const float* __restrict__ normed,
                                          float* __restrict__ out,
                                          uint32_t grid_w, uint32_t tok_w,
                                          uint32_t tok_h) {
  constexpr uint32_t kHidden = 2048;
  constexpr uint32_t kMerged = kHidden * 4;
  const uint64_t count = (uint64_t)tok_w * tok_h * kMerged;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < count; idx += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t tile = static_cast<uint32_t>(idx / kMerged);
    const uint32_t col = static_cast<uint32_t>(idx % kMerged);
    const uint32_t c = col / 4;
    const uint32_t sub = col % 4;
    const uint32_t kh = sub / 2;
    const uint32_t kw = sub % 2;
    const uint32_t ty = tile / tok_w;
    const uint32_t tx = tile % tok_w;
    const uint32_t src_tok = (ty * 2 + kh) * grid_w + (tx * 2 + kw);
    out[idx] = normed[(uint64_t)src_tok * kHidden + c];
  }
}

__global__ void apply_row_overrides_kernel(float* s0, float* s1, float* s2,
                                           const float* src,
                                           const uint8_t* mask, uint32_t n,
                                           uint32_t dim) {
  const uint64_t total = (uint64_t)n * dim;
  for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total; idx += (uint64_t)gridDim.x * blockDim.x) {
    const uint32_t t = static_cast<uint32_t>(idx / dim);
    if (mask[t] == 0)
      continue;
    const float v = src[idx];
    s0[idx] = v;
    s1[idx] = v;
    s2[idx] = v;
  }
}

__global__ void select_rows_kernel(const float* x, const int32_t* indices,
                                   float* out, uint32_t n, uint32_t width) {
  const uint32_t t = blockIdx.x;
  if (t >= n)
    return;
  const uint32_t src_row = indices ? (uint32_t)indices[t] : t;
  for (uint32_t i = threadIdx.x; i < width; i += blockDim.x)
    out[(uint64_t)t * width + i] = x[(uint64_t)src_row * width + i];
}

__global__ void concat2_rows_kernel(const float* a, const float* b, float* out,
                                    uint32_t n, uint32_t width) {
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t count = (uint64_t)n * 2 * width;
  if (idx >= count)
    return;
  const uint32_t t = (uint32_t)(idx / (2 * width));
  const uint32_t c = (uint32_t)(idx % (2 * width));
  out[idx] = c < width ? a[(uint64_t)t * width + c]
                       : b[(uint64_t)t * width + (c - width)];
}

__global__ void embed_gather_streams_q8_kernel(const uint8_t* table,
                                               const int32_t* tokens, float* s0,
                                               float* s1, float* s2, uint32_t n,
                                               uint32_t dim) {
  const uint32_t t = blockIdx.x;
  if (t >= n)
    return;
  const int32_t tok = tokens[t];
  const uint64_t row_bytes = (uint64_t)dim + (dim / 32) * 4;
  const uint8_t* row = table + (uint64_t)tok * row_bytes;
  const auto* scales = reinterpret_cast<const float*>(row + dim);
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float scale = scales[d >> 5];
    const float v = scale * (float)static_cast<int8_t>(row[d]);
    const uint64_t i = (uint64_t)t * dim + d;
    s0[i] = v;
    s1[i] = v;
    s2[i] = v;
  }
}

constexpr uint32_t kQ8GemvKc = 1024;

__global__ __launch_bounds__(256) void matmul_q8_0_packed_rows_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, uint32_t rows, uint32_t k) {
  extern __shared__ float xs[];
  const uint32_t tid = threadIdx.x;
  for (uint32_t i = tid; i < k; i += blockDim.x) {
    const uint32_t bi = i / 32, ji = i % 32;
    xs[i] = 0.0f;  // overwritten below; keeps the swizzled store in-bounds
    xs[bi * 32 + ((ji + bi) & 31)] = x[i];
  }
  __syncthreads();
  const uint32_t warp = tid / warpSize;
  const uint32_t lane = tid % warpSize;
  const uint32_t row = blockIdx.x * (blockDim.x / warpSize) + warp;
  if (row >= rows)
    return;
  const uint32_t blocks = k / 32;
  const uint64_t row_bytes = (uint64_t)k + (uint64_t)blocks * 4;
  const uint8_t* rp = w + (uint64_t)row * row_bytes;
  const float* scales = reinterpret_cast<const float*>(rp + k);
  float acc = 0.0f;
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    const uint4 lo = *reinterpret_cast<const uint4*>(rp + (uint64_t)b * 32);
    const uint4 hi =
        *reinterpret_cast<const uint4*>(rp + (uint64_t)b * 32 + 16);
    const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    const float* xb = xs + (uint64_t)b * 32;
    const uint32_t sw = b & 31u;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; w++) {
      const uint32_t word = words[w];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float q =
            (float)static_cast<std::int8_t>((word >> (8 * j)) & 0xffu);
        sum += q * xb[(w * 4 + j + sw) & 31];
      }
    }
    acc += scales[b] * sum;
  }
  acc = warp_sum(acc);
  if (lane == 0)
    out[row] = acc;
}

template<uint32_t kTT>
__global__ __launch_bounds__(256) void matmul_q8_0_gemv_grouped_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, uint32_t rows, uint32_t k, uint32_t n) {
  extern __shared__ float x_sh[];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid / warpSize;
  const uint32_t lane = tid % warpSize;
  const uint32_t row_start = blockIdx.x * 32;
  const uint32_t token_offset = blockIdx.y * kTT;
  const uint32_t blocks = k / 32;
  const uint64_t row_bytes = (uint64_t)k + blocks * 4;
  const uint32_t base = lane * 32;
  constexpr uint32_t kRowsPerWarp = 4;
  const uint32_t row0 = row_start + warp * kRowsPerWarp;
  for (uint32_t kc = 0; kc < k; kc += kQ8GemvKc) {
    const uint32_t klen = min(kQ8GemvKc, k - kc);
    const uint32_t p = tid * 4;
    const uint32_t load_block = p >> 5;
    const uint32_t load_j = p & 31;
#pragma unroll
    for (uint32_t t = 0; t < kTT; ++t) {
      float values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (token_offset + t < n && p < klen) {
        const float* src = x + (uint64_t)(token_offset + t) * k + kc;
        if (p + 3 < klen) {
          const float4 v = *reinterpret_cast<const float4*>(src + p);
          values[0] = v.x;
          values[1] = v.y;
          values[2] = v.z;
          values[3] = v.w;
        } else {
          for (uint32_t e = 0; e < 4; ++e)
            if (p + e < klen)
              values[e] = src[p + e];
        }
      }
      float* dst = x_sh + (uint64_t)t * kQ8GemvKc + load_block * 32;
#pragma unroll
      for (uint32_t e = 0; e < 4; ++e)
        dst[(load_j + e + load_block) & 31] = values[e];
    }
    __syncthreads();
    uint32_t words[kRowsPerWarp][8];
    float sc[kRowsPerWarp];
    const bool lane_valid = lane * 32 < klen;
    const uint32_t block_index = (kc >> 5) + lane;
#pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
      const uint32_t row = row0 + r;
      sc[r] = 0.0f;
#pragma unroll
      for (uint32_t q = 0; q < 8; ++q)
        words[r][q] = 0;
      if (row < rows && lane_valid) {
        const uint8_t* row_ptr = w + (uint64_t)row * row_bytes;
        const uint4 lo = *reinterpret_cast<const uint4*>(
            row_ptr + (uint64_t)block_index * 32);
        const uint4 hi = *reinterpret_cast<const uint4*>(
            row_ptr + (uint64_t)block_index * 32 + 16);
        words[r][0] = lo.x;
        words[r][1] = lo.y;
        words[r][2] = lo.z;
        words[r][3] = lo.w;
        words[r][4] = hi.x;
        words[r][5] = hi.y;
        words[r][6] = hi.z;
        words[r][7] = hi.w;
        sc[r] = *reinterpret_cast<const float*>(row_ptr + k +
                                                (uint64_t)block_index * 4);
      }
    }
    float blockdot[kRowsPerWarp][kTT];
#pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
      for (uint32_t t = 0; t < kTT; ++t)
        blockdot[r][t] = 0.0f;
    if (lane_valid) {
#pragma unroll
      for (uint32_t j = 0; j < 32; ++j) {
        const uint32_t off = base + ((j + lane) & 31);
        int qv[kRowsPerWarp];
#pragma unroll
        for (uint32_t r = 0; r < kRowsPerWarp; ++r)
          qv[r] = static_cast<int>(
              static_cast<int8_t>(words[r][j >> 2] >> ((j & 3) * 8)));
#pragma unroll
        for (uint32_t t = 0; t < kTT; ++t) {
          const float xv = x_sh[(uint64_t)t * kQ8GemvKc + off];
#pragma unroll
          for (uint32_t r = 0; r < kRowsPerWarp; ++r)
            blockdot[r][t] =
                fmaf(static_cast<float>(qv[r]), xv, blockdot[r][t]);
        }
      }
    }
#pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
      const uint32_t row = row0 + r;
      if (row >= rows)
        continue;
#pragma unroll
      for (uint32_t t = 0; t < kTT; ++t) {
        const float v = warp_sum(blockdot[r][t] * sc[r]);
        if (lane == 0 && token_offset + t < n) {
          const uint64_t idx = (uint64_t)(token_offset + t) * rows + row;
          if (kc == 0)
            out[idx] = v;
          else
            out[idx] += v;
        }
      }
    }
    __syncthreads();
  }
}

template<uint32_t kRowTile>
__global__ __launch_bounds__(256) void matmul_q8_0_wmma_f16_kernel(
    const uint8_t* w, const float* x, float* out, uint32_t rows, uint32_t k,
    uint32_t n) {
  constexpr int kFr = kRowTile / 32;
  __shared__ uint16_t w_sh[kRowTile * kBf16Pitch];
  __shared__ uint16_t x_sh[2][kBf16Tile * kBf16Pitch];
  const uint32_t tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const uint32_t r0 = blockIdx.x * kRowTile, t0 = blockIdx.y * kBf16Tile;
  const uint32_t wr = (wave % (kRowTile / 16)) * 16,
                 wt = (wave / (kRowTile / 16)) * 16 * kFr;
  const uint32_t blocks = k / 32;
  const uint64_t row_bytes = (uint64_t)k + blocks * 4;
  float s[kFr][8] = {};
  for (uint32_t b = 0; b < blocks; ++b) {
    f16_acc c[kFr];
#pragma unroll
    for (int f = 0; f < kFr; f++)
      c[f] = f16_acc{};
    for (uint32_t q = tid; q < kRowTile * 2; q += 256) {
      const uint32_t r = q >> 1, half = q & 1;
      const uint8_t* row_ptr = w + (uint64_t)(r0 + r) * row_bytes;
      const uint8_t* qs = row_ptr + (uint64_t)b * 32 + half * 16;
      const float scale =
          *reinterpret_cast<const float*>(row_ptr + k + (uint64_t)b * 4);
      uint16_t* dst = &w_sh[r * kBf16Pitch + half * 16];
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int qv = static_cast<int8_t>(qs[j]);
        dst[j] = f32_to_f16_bits(scale * (float)qv);
      }
    }
    for (uint32_t i = tid; i < kBf16Tile * kBf16K / 4; i += 256) {
      const uint32_t t = i / (kBf16K / 4), c = (i % (kBf16K / 4)) * 4;
      float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (t0 + t < n)
        v = *reinterpret_cast<const float4*>(x + (uint64_t)(t0 + t) * k +
                                             b * kBf16K + c);
      const float in[4] = {v.x, v.y, v.z, v.w};
      uint16_t hi[4], mid[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        hi[e] = f32_to_f16_bits(in[e]);
        const float r1 = in[e] - f16_to_f32(hi[e]);
        mid[e] = f32_to_f16_bits(r1);
      }
      *reinterpret_cast<uint2*>(&x_sh[0][t * kBf16Pitch + c]) =
          make_uint2(hi[0] | hi[1] << 16, hi[2] | hi[3] << 16);
      *reinterpret_cast<uint2*>(&x_sh[1][t * kBf16Pitch + c]) =
          make_uint2(mid[0] | mid[1] << 16, mid[2] | mid[3] << 16);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t kk = 0; kk < kBf16K; kk += 16) {
      const f16x16 a =
          f16_fragment(w_sh + wr * kBf16Pitch + kk, kBf16Pitch, lane);
#pragma unroll
      for (int part = 1; part >= 0; part--) {
#pragma unroll
        for (int f = 0; f < kFr; f++) {
          const f16x16 b = f16_fragment(
              x_sh[part] + (wt + 16 * f) * kBf16Pitch + kk, kBf16Pitch, lane);
          c[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c[f]);
        }
      }
    }
#pragma unroll
    for (uint32_t e = 0; e < 8; e++)
#pragma unroll
      for (int f = 0; f < kFr; f++)
        s[f][e] += c[f][e];
    __syncthreads();
  }
#pragma unroll
  for (uint32_t e = 0; e < 8; e++) {
    const uint32_t row = r0 + wr + 2 * e + lane / 16;
#pragma unroll
    for (int f = 0; f < kFr; f++) {
      const uint32_t t = t0 + wt + 16 * f + lane % 16;
      if (t < n)
        out[(uint64_t)t * rows + row] = s[f][e];
    }
  }
}

template<uint32_t kRowTile>
__global__ __launch_bounds__(256) void matmul_q8_0_wmma_kernel(
    const uint8_t* w, const float* x, float* out, uint32_t rows, uint32_t k,
    uint32_t n) {
  constexpr int kFr = kRowTile / 32;
  __shared__ uint16_t w_sh[kRowTile * kBf16Pitch];
  __shared__ uint16_t x_sh[3][kBf16Tile * kBf16Pitch];
  const uint32_t tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const uint32_t r0 = blockIdx.x * kRowTile, t0 = blockIdx.y * kBf16Tile;
  const uint32_t wr = (wave % (kRowTile / 16)) * 16,
                 wt = (wave / (kRowTile / 16)) * 16 * kFr;
  const uint32_t blocks = k / 32;
  const uint64_t row_bytes = (uint64_t)k + blocks * 4;
  float s[kFr][8] = {};
  for (uint32_t b = 0; b < blocks; ++b) {
    for (uint32_t q = tid; q < kRowTile * 2; q += 256) {
      const uint32_t r = q >> 1, half = q & 1;
      const uint8_t* row_ptr = w + (uint64_t)(r0 + r) * row_bytes;
      const uint8_t* qs = row_ptr + (uint64_t)b * 32 + half * 16;
      const float scale =
          *reinterpret_cast<const float*>(row_ptr + k + (uint64_t)b * 4);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int qv = static_cast<int8_t>(qs[j]);
        w_sh[r * kBf16Pitch + half * 16 + j] = bf16_rn_bits(scale * (float)qv);
      }
    }
    for (uint32_t i = tid; i < kBf16Tile * kBf16K / 4; i += 256) {
      const uint32_t t = i / (kBf16K / 4), c = (i % (kBf16K / 4)) * 4;
      float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (t0 + t < n)
        v = *reinterpret_cast<const float4*>(x + (uint64_t)(t0 + t) * k +
                                             b * kBf16K + c);
      const float in[4] = {v.x, v.y, v.z, v.w};
      uint32_t hi[4], mid[4], lo[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        hi[e] = bf16_rn_bits(in[e]);
        const float r1 = in[e] - __uint_as_float(hi[e] << 16);
        mid[e] = bf16_rn_bits(r1);
        lo[e] = bf16_rn_bits(r1 - __uint_as_float(mid[e] << 16));
      }
      *reinterpret_cast<uint2*>(&x_sh[0][t * kBf16Pitch + c]) =
          make_uint2(hi[0] | hi[1] << 16, hi[2] | hi[3] << 16);
      *reinterpret_cast<uint2*>(&x_sh[1][t * kBf16Pitch + c]) =
          make_uint2(mid[0] | mid[1] << 16, mid[2] | mid[3] << 16);
      *reinterpret_cast<uint2*>(&x_sh[2][t * kBf16Pitch + c]) =
          make_uint2(lo[0] | lo[1] << 16, lo[2] | lo[3] << 16);
    }
    __syncthreads();
    bf16_acc c[kFr];
#pragma unroll
    for (int f = 0; f < kFr; f++)
      c[f] = bf16_acc{};
#pragma unroll
    for (uint32_t kk = 0; kk < kBf16K; kk += 16) {
      const bf16x16 a =
          bf16_fragment(w_sh + wr * kBf16Pitch + kk, kBf16Pitch, lane);
#pragma unroll
      for (int part = 2; part >= 0; part--) {
#pragma unroll
        for (int f = 0; f < kFr; f++) {
          const bf16x16 b = bf16_fragment(
              x_sh[part] + (wt + 16 * f) * kBf16Pitch + kk, kBf16Pitch, lane);
          c[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c[f]);
        }
      }
    }
#pragma unroll
    for (uint32_t e = 0; e < 8; e++)
#pragma unroll
      for (int f = 0; f < kFr; f++)
        s[f][e] += c[f][e];
    __syncthreads();
  }
#pragma unroll
  for (uint32_t e = 0; e < 8; e++) {
    const uint32_t row = r0 + wr + 2 * e + lane / 16;
#pragma unroll
    for (int f = 0; f < kFr; f++) {
      const uint32_t t = t0 + wt + 16 * f + lane % 16;
      if (t < n)
        out[(uint64_t)t * rows + row] = s[f][e];
    }
  }
}

__global__ void mxfp4_gemv_experts_native_kernel(
    const uint8_t* packed, const uint8_t* scales, uint64_t packed_expert_bytes,
    uint64_t scale_expert_bytes, const int32_t* ids, uint32_t slots,
    const float* x, uint32_t x_slot, uint32_t slots_per_x, float* y, uint32_t m,
    uint32_t k) {
  __shared__ float table[16];
  if (threadIdx.x < 16)
    table[threadIdx.x] = mxfp4_e2m1(threadIdx.x);
  __syncthreads();
  if (blockIdx.y >= slots)
    return;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  constexpr uint32_t kRowsPerWarp = 4;
  const uint32_t row_base =
      (blockIdx.x * (blockDim.x / warpSize) + warp) * kRowsPerWarp;
  if (row_base >= m)
    return;
  const uint32_t slot = blockIdx.y;
  const int32_t expert = ids[slot];
  if (expert < 0)
    return;
  const uint32_t row_count = min(kRowsPerWarp, m - row_base);
  const uint32_t per_x = slots_per_x ? slots_per_x : 1u;
  const float* x_row = x + (uint64_t)(slot / per_x) * x_slot;
  const uint32_t blocks = k / 32;
  const uint32_t row_packed_bytes = k / 2;
  const uint8_t* packed_expert =
      packed + (uint64_t)expert * packed_expert_bytes;
  const uint8_t* scales_expert = scales + (uint64_t)expert * scale_expert_bytes;
  const uint8_t* wp[kRowsPerWarp];
  const uint8_t* sp[kRowsPerWarp];
  float acc[kRowsPerWarp] = {};
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; r++) {
    if (r < row_count) {
      wp[r] = packed_expert + (uint64_t)(row_base + r) * row_packed_bytes;
      sp[r] = scales_expert + (uint64_t)(row_base + r) * blocks;
    }
  }
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    const float* xb = x_row + (uint64_t)b * 32;
    float xv[32];
#pragma unroll
    for (uint32_t j = 0; j < 32; j++)
      xv[j] = xb[j];
#pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; r++) {
      if (r >= row_count)
        continue;
      const uint8_t* qs = wp[r] + (uint64_t)b * 16;
      const float scale = mxfp4_scale(sp[r][b]);
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; j++) {
        const uint8_t q = qs[j];
        sum += table[q & 0x0fu] * xv[2 * j];
        sum += table[q >> 4] * xv[2 * j + 1];
      }
      acc[r] += scale * sum;
    }
  }
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; r++) {
    if (r >= row_count)
      continue;
    acc[r] = warp_sum(acc[r]);
    if (lane == 0)
      y[(uint64_t)slot * m + row_base + r] = acc[r];
  }
}

constexpr uint32_t kMoeGroupedKc = 1024;

__global__ __launch_bounds__(256) void moe_group_routes_kernel(
    const int32_t* ids, uint32_t slots, uint32_t n_experts, int32_t* offsets,
    int32_t* sorted_slots, int32_t* active_experts, uint32_t* active_count) {
  __shared__ int32_t counts[512];
  __shared__ int32_t cursor[512];
  const uint32_t tid = threadIdx.x;
  for (uint32_t e = tid; e < n_experts; e += blockDim.x)
    counts[e] = 0;
  __syncthreads();
  for (uint32_t s = tid; s < slots; s += blockDim.x) {
    const int32_t e = ids[s];
    if (e >= 0 && (uint32_t)e < n_experts)
      atomicAdd(&counts[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int32_t off = 0;
    uint32_t nactive = 0;
    for (uint32_t e = 0; e < n_experts; ++e) {
      offsets[e] = off;
      cursor[e] = off;
      if (counts[e] > 0)
        active_experts[nactive++] = (int32_t)e;
      off += counts[e];
    }
    offsets[n_experts] = off;
    *active_count = nactive;
  }
  __syncthreads();
  for (uint32_t s = tid; s < slots; s += blockDim.x) {
    const int32_t e = ids[s];
    if (e < 0 || (uint32_t)e >= n_experts)
      continue;
    const int32_t pos = atomicAdd(&cursor[e], 1);
    sorted_slots[pos] = (int32_t)s;
  }
}

template<uint32_t kTT>
__global__ __launch_bounds__(256) void mxfp4_experts_grouped_kernel(
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    uint64_t packed_expert_bytes, uint64_t scale_expert_bytes,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ active_count, const float* __restrict__ x,
    uint32_t x_slot, uint32_t x_div, float* __restrict__ y, uint32_t m,
    uint32_t k, uint32_t rows_per_block) {
  extern __shared__ float smem[];
  float* x_sh = smem;
  float* table = smem + kTT * kMoeGroupedKc;
  if (threadIdx.x < 16)
    table[threadIdx.x] = mxfp4_e2m1(threadIdx.x);
  __syncthreads();
  if (blockIdx.y >= *active_count)
    return;
  const int32_t expert = active_experts[blockIdx.y];
  const int32_t begin = offsets[expert];
  const int32_t end = offsets[expert + 1];
  if (begin >= end)
    return;
  const uint32_t count = (uint32_t)(end - begin);
  const uint32_t row_bytes = k / 2;
  const uint32_t scale_row_bytes = k / 32;
  const uint32_t row_start = blockIdx.x * rows_per_block;
  const uint32_t row_end = min(row_start + rows_per_block, m);
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint8_t* packed_expert =
      packed + (uint64_t)expert * packed_expert_bytes;
  const uint8_t* scales_expert = scales + (uint64_t)expert * scale_expert_bytes;
  for (uint32_t tbase = 0; tbase < count; tbase += kTT) {
    const uint32_t tcount = min(kTT, count - tbase);
    for (uint32_t kc = 0; kc < k; kc += kMoeGroupedKc) {
      const uint32_t klen = min(kMoeGroupedKc, k - kc);
      for (uint32_t t = 0; t < tcount; ++t) {
        const int32_t slot = sorted_slots[begin + tbase + t];
        const uint32_t token = (uint32_t)slot / x_div;
        const float* src = x + (uint64_t)token * x_slot + kc;
        const uint32_t p = threadIdx.x * 4;
        float values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p + 3 < klen) {
          const float4 v = *reinterpret_cast<const float4*>(src + p);
          values[0] = v.x;
          values[1] = v.y;
          values[2] = v.z;
          values[3] = v.w;
        } else {
          for (uint32_t e = 0; e < 4; ++e)
            if (p + e < klen)
              values[e] = src[p + e];
        }
        const uint32_t block = p >> 5;
        const uint32_t j = p & 31;
        float* dst = x_sh + (uint64_t)t * kMoeGroupedKc + block * 32;
#pragma unroll
        for (uint32_t e = 0; e < 4; ++e)
          dst[(j + e + block) & 31] = values[e];
      }
      __syncthreads();
      constexpr uint32_t kRowsPerWarp = 4;
      for (uint32_t row_base = row_start + warp * kRowsPerWarp;
           row_base < row_end; row_base += 8 * kRowsPerWarp) {
        float acc[kRowsPerWarp][kTT];
#pragma unroll
        for (uint32_t r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
          for (uint32_t t = 0; t < kTT; ++t)
            acc[r][t] = 0.0f;
        uint4 pk[kRowsPerWarp];
        float sf[kRowsPerWarp];
        bool valid[kRowsPerWarp];
#pragma unroll
        for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
          const uint32_t row = row_base + r;
          valid[r] = row < row_end && lane * 32 < klen;
          pk[r] = make_uint4(0, 0, 0, 0);
          sf[r] = 0.0f;
          if (valid[r]) {
            const uint32_t block_index = (kc >> 5) + lane;
            pk[r] = *reinterpret_cast<const uint4*>(packed_expert +
                                                    (uint64_t)row * row_bytes +
                                                    (uint64_t)block_index * 16);
            sf[r] = mxfp4_scale(
                scales_expert[(uint64_t)row * scale_row_bytes + block_index]);
          }
        }
        if (lane * 32 < klen) {
          const uint32_t base = lane * 32;
#pragma unroll
          for (uint32_t jb = 0; jb < 16; ++jb) {
            float w0[kRowsPerWarp], w1[kRowsPerWarp];
#pragma unroll
            for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
              const uint32_t word = jb < 8 ? (jb < 4 ? pk[r].x : pk[r].y)
                                           : (jb < 12 ? pk[r].z : pk[r].w);
              const uint32_t byte = (word >> ((jb & 3) * 8)) & 0xffu;
              w0[r] = sf[r] * table[byte & 0x0fu];
              w1[r] = sf[r] * table[byte >> 4];
            }
            const uint32_t off0 = base + ((2 * jb + lane) & 31u);
            const uint32_t off1 = base + ((2 * jb + 1 + lane) & 31u);
#pragma unroll
            for (uint32_t t = 0; t < kTT; ++t) {
              const float x0 = x_sh[(uint64_t)t * kMoeGroupedKc + off0];
              const float x1 = x_sh[(uint64_t)t * kMoeGroupedKc + off1];
#pragma unroll
              for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
                acc[r][t] = fmaf(w0[r], x0, acc[r][t]);
                acc[r][t] = fmaf(w1[r], x1, acc[r][t]);
              }
            }
          }
        }
#pragma unroll
        for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
          const uint32_t row = row_base + r;
          if (row >= row_end)
            continue;
#pragma unroll
          for (uint32_t t = 0; t < kTT; ++t) {
            const float v = warp_sum(acc[r][t]);
            if (lane == 0 && t < tcount) {
              const int32_t slot = sorted_slots[begin + tbase + t];
              const uint64_t idx = (uint64_t)slot * m + row;
              if (kc == 0)
                y[idx] = v;
              else
                y[idx] += v;
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

constexpr uint32_t kMoeWmmaRows = 128;
constexpr uint32_t kMoeWmmaTokens = 16;
constexpr uint32_t kMoeWmmaK = 64;
constexpr uint32_t kMoeWmmaPitch = kMoeWmmaK + 8;
constexpr uint32_t kMoeWmmaScaleBlocks = 16;  // 512 values per scale chunk

template<uint32_t kRowTiles>
__global__ __launch_bounds__(256) void mxfp4_experts_wmma_kernel(
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    uint64_t packed_expert_bytes, uint64_t scale_expert_bytes,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ active_count, const float* __restrict__ x,
    uint32_t x_slot, uint32_t x_div, float* __restrict__ y, uint32_t m,
    uint32_t k) {
  __shared__
      __attribute__((aligned(16))) uint16_t w_sh[kMoeWmmaRows * kMoeWmmaPitch];
  __shared__ __attribute__((
      aligned(16))) uint16_t x_sh[3][kMoeWmmaTokens * kMoeWmmaPitch];
  __shared__ __attribute__((aligned(
      16))) uint8_t scale_sh[kRowTiles * kMoeWmmaRows * kMoeWmmaScaleBlocks];
  __shared__ float table[16];
  const uint32_t tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  if (tid < 16)
    table[tid] = mxfp4_e2m1(tid);
  __syncthreads();
  if (blockIdx.y >= *active_count)
    return;
  const int32_t expert = active_experts[blockIdx.y];
  const int32_t begin = offsets[expert];
  const int32_t end = offsets[expert + 1];
  if (begin >= end)
    return;
  const uint32_t count = (uint32_t)(end - begin);
  const uint32_t row_bytes = k / 2;
  const uint32_t scale_row_bytes = k / 32;
  const uint32_t rows0 = blockIdx.x * kRowTiles * kMoeWmmaRows;
  const uint32_t wr = wave * 16;
  const uint8_t* packed_expert =
      packed + (uint64_t)expert * packed_expert_bytes;
  const uint8_t* scales_expert = scales + (uint64_t)expert * scale_expert_bytes;
  constexpr uint32_t kChunkK = kMoeWmmaScaleBlocks * 32;
  for (uint32_t tbase = 0; tbase < count; tbase += kMoeWmmaTokens) {
    const uint32_t tcount = min(kMoeWmmaTokens, count - tbase);
    const uint32_t t = tid >> 4;
    const uint32_t c = (tid & 15) * 4;
    uint32_t token_t = 0;
    if (t < tcount) {
      const int32_t slot = sorted_slots[begin + tbase + t];
      token_t = (uint32_t)slot / x_div;
    }
    bf16_acc acc[kRowTiles];
#pragma unroll
    for (uint32_t sub = 0; sub < kRowTiles; ++sub)
      acc[sub] = bf16_acc{};
    for (uint32_t kb_base = 0; kb_base < k; kb_base += kChunkK) {
      const uint32_t block_base = kb_base >> 5;
      const uint32_t chunk_blocks =
          min(kMoeWmmaScaleBlocks, (k - kb_base) >> 5);
      // Stage up to 16 scale bytes per row for all row tiles.
      constexpr uint32_t kScaleRows = kRowTiles * kMoeWmmaRows;
      for (uint32_t q = tid; q < kScaleRows * 2; q += 256) {
        const uint32_t local_row = q >> 1;
        const uint32_t half = q & 1;
        const uint32_t col = half * 8;
        uint2 value = make_uint2(0, 0);
        if (col + 8 <= chunk_blocks) {
          value = *reinterpret_cast<const uint2*>(
              scales_expert + (uint64_t)(rows0 + local_row) * scale_row_bytes +
              block_base + col);
        }
        *reinterpret_cast<uint2*>(scale_sh + local_row * kMoeWmmaScaleBlocks +
                                  col) = value;
      }
      __syncthreads();
      for (uint32_t kb = kb_base; kb < kb_base + chunk_blocks * 32;
           kb += kMoeWmmaK) {
        // Encode the 16 x 64 activation tile as hi/mid/lo bf16 shared tiles.
        {
          float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (t < tcount)
            v = *reinterpret_cast<const float4*>(
                x + (uint64_t)token_t * x_slot + kb + c);
          const float in[4] = {v.x, v.y, v.z, v.w};
          uint32_t hi[4], mid[4], lo[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            hi[e] = bf16_rn_bits(in[e]);
            const float r1 = in[e] - __uint_as_float(hi[e] << 16);
            mid[e] = bf16_rn_bits(r1);
            lo[e] = bf16_rn_bits(r1 - __uint_as_float(mid[e] << 16));
          }
          *reinterpret_cast<uint2*>(&x_sh[0][t * kMoeWmmaPitch + c]) =
              make_uint2(hi[0] | hi[1] << 16, hi[2] | hi[3] << 16);
          *reinterpret_cast<uint2*>(&x_sh[1][t * kMoeWmmaPitch + c]) =
              make_uint2(mid[0] | mid[1] << 16, mid[2] | mid[3] << 16);
          *reinterpret_cast<uint2*>(&x_sh[2][t * kMoeWmmaPitch + c]) =
              make_uint2(lo[0] | lo[1] << 16, lo[2] | lo[3] << 16);
        }
#pragma unroll
        for (uint32_t sub = 0; sub < kRowTiles; ++sub) {
          // Decode 128 rows x 64 values. Each thread owns one complete
          // 32-value MXFP4 block (16 packed bytes) of a row.
          {
            const uint32_t r = tid >> 1;
            const uint32_t half = tid & 1;
            const uint32_t row = rows0 + sub * kMoeWmmaRows + r;
            const uint32_t block = (kb >> 5) + half;
            const uint4 codes = *reinterpret_cast<const uint4*>(
                packed_expert + (uint64_t)row * row_bytes +
                (uint64_t)block * 16);
            const float sf = mxfp4_scale(
                scale_sh[(sub * kMoeWmmaRows + r) * kMoeWmmaScaleBlocks +
                         (kb - kb_base) / 32 + half]);
            const uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
            uint32_t outw[16];
#pragma unroll
            for (uint32_t wi = 0; wi < 4; ++wi) {
#pragma unroll
              for (uint32_t bi = 0; bi < 4; ++bi) {
                const uint32_t byte = (words[wi] >> (bi * 8)) & 0xffu;
                outw[wi * 4 + bi] =
                    (uint32_t)bf16_rn_bits(sf * table[byte & 0x0fu]) |
                    ((uint32_t)bf16_rn_bits(sf * table[byte >> 4]) << 16);
              }
            }
            uint16_t* dst = &w_sh[r * kMoeWmmaPitch + half * 32];
            *reinterpret_cast<uint4*>(dst) =
                make_uint4(outw[0], outw[1], outw[2], outw[3]);
            *reinterpret_cast<uint4*>(dst + 8) =
                make_uint4(outw[4], outw[5], outw[6], outw[7]);
            *reinterpret_cast<uint4*>(dst + 16) =
                make_uint4(outw[8], outw[9], outw[10], outw[11]);
            *reinterpret_cast<uint4*>(dst + 24) =
                make_uint4(outw[12], outw[13], outw[14], outw[15]);
          }
          __syncthreads();
#pragma unroll
          for (uint32_t kk = 0; kk < kMoeWmmaK; kk += 16) {
            const bf16x16 a = bf16_fragment(w_sh + wr * kMoeWmmaPitch + kk,
                                            kMoeWmmaPitch, lane);
#pragma unroll
            for (int part = 2; part >= 0; --part) {
              const bf16x16 b =
                  bf16_fragment(x_sh[part] + kk, kMoeWmmaPitch, lane);
              acc[sub] =
                  __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[sub]);
            }
          }
          __syncthreads();
        }
      }
    }
    const uint32_t token_in_tile = lane % 16;
    if (token_in_tile < tcount) {
      const int32_t slot = sorted_slots[begin + tbase + token_in_tile];
#pragma unroll
      for (uint32_t sub = 0; sub < kRowTiles; ++sub) {
#pragma unroll
        for (uint32_t e = 0; e < 8; ++e) {
          const uint32_t row =
              rows0 + sub * kMoeWmmaRows + wr + 2 * e + lane / 16;
          y[(uint64_t)slot * m + row] = acc[sub][e];
        }
      }
    }
  }
}

constexpr uint32_t kWideRows = 256;
constexpr uint32_t kWideThreads = 512;

__global__ __launch_bounds__(kWideThreads) void mxfp4_experts_wmma_wide_kernel(
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    uint64_t packed_expert_bytes, uint64_t scale_expert_bytes,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ active_count, const float* __restrict__ x,
    uint32_t x_slot, uint32_t x_div, float* __restrict__ y, uint32_t m,
    uint32_t k) {
  __shared__
      __attribute__((aligned(16))) uint16_t w_sh[kWideRows * kMoeWmmaPitch];
  __shared__ __attribute__((
      aligned(16))) uint16_t x_sh[3][kMoeWmmaTokens * kMoeWmmaPitch];
  __shared__ __attribute__((
      aligned(16))) uint8_t scale_sh[kWideRows * kMoeWmmaScaleBlocks];
  __shared__ float table[16];
  const uint32_t tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  if (tid < 16)
    table[tid] = mxfp4_e2m1(tid);
  __syncthreads();
  if (blockIdx.y >= *active_count)
    return;
  const int32_t expert = active_experts[blockIdx.y];
  const int32_t begin = offsets[expert];
  const int32_t end = offsets[expert + 1];
  if (begin >= end)
    return;
  const uint32_t count = (uint32_t)(end - begin);
  const uint32_t row_bytes = k / 2;
  const uint32_t scale_row_bytes = k / 32;
  const uint32_t rows0 = blockIdx.x * kWideRows;
  const uint32_t wr = wave * 16;
  const uint8_t* packed_expert =
      packed + (uint64_t)expert * packed_expert_bytes;
  const uint8_t* scales_expert = scales + (uint64_t)expert * scale_expert_bytes;
  constexpr uint32_t kChunkK = kMoeWmmaScaleBlocks * 32;
  for (uint32_t tbase = 0; tbase < count; tbase += kMoeWmmaTokens) {
    const uint32_t tcount = min(kMoeWmmaTokens, count - tbase);
    const uint32_t t = tid >> 4;
    const uint32_t c = (tid & 15) * 4;
    uint32_t token_t = 0;
    if (tid < 256 && t < tcount) {
      const int32_t slot = sorted_slots[begin + tbase + t];
      token_t = (uint32_t)slot / x_div;
    }
    bf16_acc acc{};
    for (uint32_t kb_base = 0; kb_base < k; kb_base += kChunkK) {
      const uint32_t block_base = kb_base >> 5;
      const uint32_t chunk_blocks =
          min(kMoeWmmaScaleBlocks, (k - kb_base) >> 5);
      {
        const uint32_t local_row = tid >> 1;
        const uint32_t half = tid & 1;
        const uint32_t col = half * 8;
        uint2 value = make_uint2(0, 0);
        if (col + 8 <= chunk_blocks) {
          value = *reinterpret_cast<const uint2*>(
              scales_expert + (uint64_t)(rows0 + local_row) * scale_row_bytes +
              block_base + col);
        }
        *reinterpret_cast<uint2*>(scale_sh + local_row * kMoeWmmaScaleBlocks +
                                  col) = value;
      }
      __syncthreads();
      for (uint32_t kb = kb_base; kb < kb_base + chunk_blocks * 32;
           kb += kMoeWmmaK) {
        if (tid < 256) {
          float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (t < tcount)
            v = *reinterpret_cast<const float4*>(
                x + (uint64_t)token_t * x_slot + kb + c);
          const float in[4] = {v.x, v.y, v.z, v.w};
          uint32_t hi[4], mid[4], lo[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            hi[e] = bf16_rn_bits(in[e]);
            const float r1 = in[e] - __uint_as_float(hi[e] << 16);
            mid[e] = bf16_rn_bits(r1);
            lo[e] = bf16_rn_bits(r1 - __uint_as_float(mid[e] << 16));
          }
          *reinterpret_cast<uint2*>(&x_sh[0][t * kMoeWmmaPitch + c]) =
              make_uint2(hi[0] | hi[1] << 16, hi[2] | hi[3] << 16);
          *reinterpret_cast<uint2*>(&x_sh[1][t * kMoeWmmaPitch + c]) =
              make_uint2(mid[0] | mid[1] << 16, mid[2] | mid[3] << 16);
          *reinterpret_cast<uint2*>(&x_sh[2][t * kMoeWmmaPitch + c]) =
              make_uint2(lo[0] | lo[1] << 16, lo[2] | lo[3] << 16);
        }
        {
          const uint32_t r = tid >> 1;
          const uint32_t half = tid & 1;
          const uint32_t row = rows0 + r;
          const uint32_t block = (kb >> 5) + half;
          const uint4 codes = *reinterpret_cast<const uint4*>(
              packed_expert + (uint64_t)row * row_bytes + (uint64_t)block * 16);
          const float sf = mxfp4_scale(
              scale_sh[r * kMoeWmmaScaleBlocks + (kb - kb_base) / 32 + half]);
          const uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
          uint32_t outw[16];
#pragma unroll
          for (uint32_t wi = 0; wi < 4; ++wi) {
#pragma unroll
            for (uint32_t bi = 0; bi < 4; ++bi) {
              const uint32_t byte = (words[wi] >> (bi * 8)) & 0xffu;
              outw[wi * 4 + bi] =
                  (uint32_t)bf16_rn_bits(sf * table[byte & 0x0fu]) |
                  ((uint32_t)bf16_rn_bits(sf * table[byte >> 4]) << 16);
            }
          }
          uint16_t* dst = &w_sh[r * kMoeWmmaPitch + half * 32];
          *reinterpret_cast<uint4*>(dst) =
              make_uint4(outw[0], outw[1], outw[2], outw[3]);
          *reinterpret_cast<uint4*>(dst + 8) =
              make_uint4(outw[4], outw[5], outw[6], outw[7]);
          *reinterpret_cast<uint4*>(dst + 16) =
              make_uint4(outw[8], outw[9], outw[10], outw[11]);
          *reinterpret_cast<uint4*>(dst + 24) =
              make_uint4(outw[12], outw[13], outw[14], outw[15]);
        }
        __syncthreads();
#pragma unroll
        for (uint32_t kk = 0; kk < kMoeWmmaK; kk += 16) {
          const bf16x16 a = bf16_fragment(w_sh + wr * kMoeWmmaPitch + kk,
                                          kMoeWmmaPitch, lane);
#pragma unroll
          for (int part = 2; part >= 0; --part) {
            const bf16x16 b =
                bf16_fragment(x_sh[part] + kk, kMoeWmmaPitch, lane);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
          }
        }
        __syncthreads();
      }
    }
    const uint32_t token_in_tile = lane % 16;
    if (token_in_tile < tcount) {
      const int32_t slot = sorted_slots[begin + tbase + token_in_tile];
#pragma unroll
      for (uint32_t e = 0; e < 8; ++e) {
        const uint32_t row = rows0 + wr + 2 * e + lane / 16;
        y[(uint64_t)slot * m + row] = acc[e];
      }
    }
  }
}

template<uint32_t kRowTiles>
void launch_mxfp4_wmma(const uint8_t* packed, const uint8_t* scales,
                       uint64_t packed_expert_bytes,
                       uint64_t scale_expert_bytes, const int32_t* offsets,
                       const int32_t* sorted_slots,
                       const int32_t* active_experts,
                       const uint32_t* active_count, uint32_t slots,
                       const float* x, uint32_t x_slot, uint32_t x_div,
                       float* y, uint32_t m, uint32_t k) {
  const dim3 grid(m / (kMoeWmmaRows * kRowTiles),
                  std::min<uint32_t>(slots, 512u));
  mxfp4_experts_wmma_kernel<kRowTiles><<<grid, 256>>>(
      packed, scales, packed_expert_bytes, scale_expert_bytes, offsets,
      sorted_slots, active_experts, active_count, x, x_slot, x_div, y, m, k);
}

}  // namespace

extern "C" int nemo_mxfp4_experts_wmma(
    const uint8_t* packed, const uint8_t* scales, uint64_t packed_expert_bytes,
    uint64_t scale_expert_bytes, const int32_t* offsets,
    const int32_t* sorted_slots, const int32_t* active_experts,
    const uint32_t* active_count, uint32_t slots, const float* x,
    uint32_t x_slot, uint32_t x_div, float* y, uint32_t m, uint32_t k) {
  if (slots == 0 || m == 0 || k == 0)
    return 0;
  if (k % 256 != 0 || m % kMoeWmmaRows != 0 || x_div == 0)
    return 1;
  if (m % kWideRows == 0 && std::getenv("NEMO_MOE_WMMA_WIDE") != nullptr) {
    const dim3 wide_grid(m / kWideRows, std::min<uint32_t>(slots, 512u));
    mxfp4_experts_wmma_wide_kernel<<<wide_grid, kWideThreads>>>(
        packed, scales, packed_expert_bytes, scale_expert_bytes, offsets,
        sorted_slots, active_experts, active_count, x, x_slot, x_div, y, m, k);
    return launch_ok("mxfp4 experts wmma wide");
  }
  const uint32_t row_tiles = m / kMoeWmmaRows;
  uint32_t r = 1;
  if (const char* env = std::getenv("NEMO_MOE_WMMA_R")) {
    const uint32_t want = (uint32_t)std::atoi(env);
    if (want >= 1 && want <= 8 && row_tiles % want == 0)
      r = want;
  }
  switch (r) {
    case 8:
      launch_mxfp4_wmma<8>(packed, scales, packed_expert_bytes,
                           scale_expert_bytes, offsets, sorted_slots,
                           active_experts, active_count, slots, x, x_slot,
                           x_div, y, m, k);
      break;
    case 6:
      launch_mxfp4_wmma<6>(packed, scales, packed_expert_bytes,
                           scale_expert_bytes, offsets, sorted_slots,
                           active_experts, active_count, slots, x, x_slot,
                           x_div, y, m, k);
      break;
    case 4:
      launch_mxfp4_wmma<4>(packed, scales, packed_expert_bytes,
                           scale_expert_bytes, offsets, sorted_slots,
                           active_experts, active_count, slots, x, x_slot,
                           x_div, y, m, k);
      break;
    case 3:
      launch_mxfp4_wmma<3>(packed, scales, packed_expert_bytes,
                           scale_expert_bytes, offsets, sorted_slots,
                           active_experts, active_count, slots, x, x_slot,
                           x_div, y, m, k);
      break;
    case 2:
      launch_mxfp4_wmma<2>(packed, scales, packed_expert_bytes,
                           scale_expert_bytes, offsets, sorted_slots,
                           active_experts, active_count, slots, x, x_slot,
                           x_div, y, m, k);
      break;
    default:
      launch_mxfp4_wmma<1>(packed, scales, packed_expert_bytes,
                           scale_expert_bytes, offsets, sorted_slots,
                           active_experts, active_count, slots, x, x_slot,
                           x_div, y, m, k);
      break;
  }
  return launch_ok("mxfp4 experts wmma");
}

__global__ void bf16_to_f32_rows_kernel(const uint16_t* in, float* out,
                                        uint64_t count) {
  const uint64_t i =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  out[i] = __uint_as_float(static_cast<uint32_t>(in[i]) << 16);
}

extern "C" int nemo_bf16_to_f32_rows(const uint16_t* in, float* out,
                                     uint64_t count) {
  if (in == nullptr || out == nullptr)
    return count == 0 ? 0 : 1;
  if (count == 0)
    return 0;
  const uint64_t blocks = (count + 255) / 256;
  bf16_to_f32_rows_kernel<<<static_cast<unsigned>(blocks), 256>>>(in, out,
                                                                  count);
  return launch_ok("bf16 to f32 rows");
}

extern "C" int nemo_moe_prep_routes(const int32_t* ids, uint32_t slots,
                                    uint32_t n_experts, int32_t* offsets,
                                    int32_t* sorted_slots,
                                    int32_t* active_experts,
                                    uint32_t* active_count) {
  if (slots == 0)
    return 0;
  if (n_experts == 0 || n_experts > 512 || ids == nullptr ||
      offsets == nullptr || sorted_slots == nullptr ||
      active_experts == nullptr || active_count == nullptr)
    return 1;
  moe_group_routes_kernel<<<1, 256>>>(ids, slots, n_experts, offsets,
                                      sorted_slots, active_experts,
                                      active_count);
  return launch_ok("moe prep routes");
}

extern "C" int nemo_mxfp4_experts_grouped(
    const uint8_t* packed, const uint8_t* scales, uint64_t packed_expert_bytes,
    uint64_t scale_expert_bytes, const int32_t* offsets,
    const int32_t* sorted_slots, const int32_t* active_experts,
    const uint32_t* active_count, uint32_t slots, const float* x,
    uint32_t x_slot, uint32_t x_div, float* y, uint32_t m, uint32_t k,
    uint32_t rows_per_block, uint32_t token_tile) {
  if (slots == 0 || m == 0 || k == 0)
    return 0;
  if (k % 32 != 0 || rows_per_block == 0 || x_div == 0)
    return 1;
  if (token_tile != 1 && token_tile != 2 && token_tile != 4 && token_tile != 8)
    return 1;
  const uint32_t grid_y = std::min<uint32_t>(slots, 512u);
  const uint32_t grid_x = (m + rows_per_block - 1) / rows_per_block;
  const dim3 grid(grid_x, grid_y);
  const std::size_t shared =
      ((std::size_t)token_tile * kMoeGroupedKc + 16) * sizeof(float);
  switch (token_tile) {
    case 1:
      mxfp4_experts_grouped_kernel<1><<<grid, 256, shared>>>(
          packed, scales, packed_expert_bytes, scale_expert_bytes, offsets,
          sorted_slots, active_experts, active_count, x, x_slot, x_div, y, m, k,
          rows_per_block);
      break;
    case 2:
      mxfp4_experts_grouped_kernel<2><<<grid, 256, shared>>>(
          packed, scales, packed_expert_bytes, scale_expert_bytes, offsets,
          sorted_slots, active_experts, active_count, x, x_slot, x_div, y, m, k,
          rows_per_block);
      break;
    case 4:
      mxfp4_experts_grouped_kernel<4><<<grid, 256, shared>>>(
          packed, scales, packed_expert_bytes, scale_expert_bytes, offsets,
          sorted_slots, active_experts, active_count, x, x_slot, x_div, y, m, k,
          rows_per_block);
      break;
    default:
      mxfp4_experts_grouped_kernel<8><<<grid, 256, shared>>>(
          packed, scales, packed_expert_bytes, scale_expert_bytes, offsets,
          sorted_slots, active_experts, active_count, x, x_slot, x_div, y, m, k,
          rows_per_block);
      break;
  }
  return launch_ok("mxfp4 experts grouped");
}

// ---- GGUF quantized formats used by mixed-precision NemoChonk files ----
__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
  uint16_t v;
  __builtin_memcpy(&v, p, sizeof(v));
  return v;
}
__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) {
  uint32_t v;
  __builtin_memcpy(&v, p, sizeof(v));
  return v;
}

template<uint32_t kTT>
__global__ __launch_bounds__(256) void matmul_q8_0_gguf_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, uint32_t rows, uint32_t k, uint32_t n) {
  const uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= rows)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t0 = blockIdx.y * kTT;
  const uint32_t tn = min(kTT, n - t0);
  const uint32_t blocks = k / 32;
  const uint64_t row_bytes = (uint64_t)blocks * 34;
  const uint8_t* rp = w + (uint64_t)row * row_bytes;
  float acc[kTT] = {};
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    const uint8_t* blk = rp + (uint64_t)b * 34;
    const float d = f16_to_f32(ld_u16(blk));
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
#pragma unroll
    for (uint32_t t = 0; t < kTT; t++) {
      if (t >= tn)
        continue;
      const float* xb = x + (uint64_t)(t0 + t) * k + (uint64_t)b * 32;
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 32; j++)
        sum += (float)qs[j] * xb[j];
      acc[t] += d * sum;
    }
  }
#pragma unroll
  for (uint32_t t = 0; t < kTT; t++) {
    if (t >= tn)
      continue;
    acc[t] = warp_sum(acc[t]);
    if (lane == 0)
      out[(uint64_t)(t0 + t) * rows + row] = acc[t];
  }
}

__global__ __launch_bounds__(256) void matmul_q8_0_gguf_rows4_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, uint32_t rows, uint32_t k) {
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t row_base = (blockIdx.x * (blockDim.x / warpSize) + warp) * 4;
  if (row_base >= rows)
    return;
  const uint32_t row_count = min(4u, rows - row_base);
  const uint32_t blocks = k / 32;
  const uint64_t row_bytes = (uint64_t)blocks * 34;
  const uint8_t* rp[4];
#pragma unroll
  for (uint32_t r = 0; r < 4; r++)
    if (r < row_count)
      rp[r] = w + (uint64_t)(row_base + r) * row_bytes;
  float acc[4] = {};
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    const float* xb = x + (uint64_t)b * 32;
    float4 xf[8];
#pragma unroll
    for (int i = 0; i < 8; i++)
      xf[i] = *reinterpret_cast<const float4*>(xb + 4 * i);
    const float xv[32] = {
        xf[0].x, xf[0].y, xf[0].z, xf[0].w, xf[1].x, xf[1].y, xf[1].z, xf[1].w,
        xf[2].x, xf[2].y, xf[2].z, xf[2].w, xf[3].x, xf[3].y, xf[3].z, xf[3].w,
        xf[4].x, xf[4].y, xf[4].z, xf[4].w, xf[5].x, xf[5].y, xf[5].z, xf[5].w,
        xf[6].x, xf[6].y, xf[6].z, xf[6].w, xf[7].x, xf[7].y, xf[7].z, xf[7].w};
#pragma unroll
    for (uint32_t r = 0; r < 4; r++) {
      if (r >= row_count)
        continue;
      const uint8_t* blk = rp[r] + (uint64_t)b * 34;
      const float d = f16_to_f32(ld_u16(blk));
      const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 32; j++)
        sum += (float)qs[j] * xv[j];
      acc[r] += d * sum;
    }
  }
#pragma unroll
  for (uint32_t r = 0; r < 4; r++) {
    if (r >= row_count)
      continue;
    acc[r] = warp_sum(acc[r]);
    if (lane == 0)
      out[row_base + r] = acc[r];
  }
}

template<uint32_t kRowTile>
__global__ __launch_bounds__(256) void matmul_q8_0_gguf_wmma_f16_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, uint32_t rows, uint32_t k, uint32_t n) {
  constexpr int kFr = kRowTile / 32;
  __shared__ uint16_t w_sh[kRowTile * kBf16Pitch];
  __shared__ uint16_t x_sh[2][kBf16Tile * kBf16Pitch];
  const uint32_t tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const uint32_t r0 = blockIdx.x * kRowTile, t0 = blockIdx.y * kBf16Tile;
  const uint32_t wr = (wave % (kRowTile / 16)) * 16,
                 wt = (wave / (kRowTile / 16)) * 16 * kFr;
  const uint32_t blocks = k / 32;
  const uint64_t row_bytes = (uint64_t)blocks * 34;
  float s[kFr][8] = {};
  for (uint32_t b = 0; b < blocks; b++) {
    f16_acc c[kFr];
#pragma unroll
    for (int f = 0; f < kFr; f++)
      c[f] = f16_acc{};
    for (uint32_t q = tid; q < kRowTile * 2; q += 256) {
      const uint32_t r = q >> 1, half = q & 1;
      const uint8_t* row_ptr = w + (uint64_t)(r0 + r) * row_bytes;
      const uint8_t* blk = row_ptr + (uint64_t)b * 34;
      const float scale = f16_to_f32(ld_u16(blk));
      const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + half * 16);
      uint16_t* dst = &w_sh[r * kBf16Pitch + half * 16];
#pragma unroll
      for (int j = 0; j < 16; ++j)
        dst[j] = f32_to_f16_bits(scale * (float)qs[j]);
    }
    for (uint32_t i = tid; i < kBf16Tile * kBf16K / 4; i += 256) {
      const uint32_t t = i / (kBf16K / 4), c = (i % (kBf16K / 4)) * 4;
      float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (t0 + t < n)
        v = *reinterpret_cast<const float4*>(x + (uint64_t)(t0 + t) * k +
                                             (uint64_t)b * 32 + c);
      const float in[4] = {v.x, v.y, v.z, v.w};
      uint16_t hi[4], mid[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        hi[e] = f32_to_f16_bits(in[e]);
        const float r1 = in[e] - f16_to_f32(hi[e]);
        mid[e] = f32_to_f16_bits(r1);
      }
      *reinterpret_cast<uint2*>(&x_sh[0][t * kBf16Pitch + c]) =
          make_uint2(hi[0] | hi[1] << 16, hi[2] | hi[3] << 16);
      *reinterpret_cast<uint2*>(&x_sh[1][t * kBf16Pitch + c]) =
          make_uint2(mid[0] | mid[1] << 16, mid[2] | mid[3] << 16);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t kk = 0; kk < kBf16K; kk += 16) {
      const f16x16 a =
          f16_fragment(w_sh + wr * kBf16Pitch + kk, kBf16Pitch, lane);
#pragma unroll
      for (int part = 1; part >= 0; part--) {
#pragma unroll
        for (int f = 0; f < kFr; f++) {
          const f16x16 b = f16_fragment(
              x_sh[part] + (wt + 16 * f) * kBf16Pitch + kk, kBf16Pitch, lane);
          c[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c[f]);
        }
      }
    }
#pragma unroll
    for (uint32_t e = 0; e < 8; e++)
#pragma unroll
      for (int f = 0; f < kFr; f++)
        s[f][e] += c[f][e];
    __syncthreads();
  }
#pragma unroll
  for (uint32_t e = 0; e < 8; e++) {
    const uint32_t row = r0 + wr + 2 * e + lane / 16;
#pragma unroll
    for (int f = 0; f < kFr; f++) {
      const uint32_t t = t0 + wt + 16 * f + lane % 16;
      if (t < n)
        out[(uint64_t)t * rows + row] = s[f][e];
    }
  }
}

template<uint32_t kTT>
__global__ __launch_bounds__(256) void matmul_q6_k_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, uint32_t rows, uint32_t k, uint32_t n) {
  const uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= rows)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t0 = blockIdx.y * kTT;
  const uint32_t tn = min(kTT, n - t0);
  const uint32_t blocks = k / 256;
  const uint64_t row_bytes = (uint64_t)blocks * 210;
  const uint8_t* rp = w + (uint64_t)row * row_bytes;
  float acc[kTT] = {};
  const uint32_t within = lane * 8;
  const uint32_t half = within / 128;
  const uint32_t w_within = within % 128;
  const uint32_t segment = w_within / 32;
  const uint32_t lane32_base = w_within % 32;
  const uint32_t ql_base = half * 64;
  const uint32_t ql_off = ql_base + ((segment & 1u) ? 32u : 0u) + lane32_base;
  const uint32_t qh_off = 128u + half * 32 + lane32_base;
  const uint32_t scale_index = (half * 8) + (lane32_base / 16) + (segment * 2);
  const bool high_nibble = (segment & 2u) != 0;
  const uint32_t qh_shift = 2 * (segment & 3u);
  for (uint32_t b = 0; b < blocks; b++) {
    const uint8_t* blk = rp + (uint64_t)b * 210;
    const float d = f16_to_f32(*reinterpret_cast<const uint16_t*>(blk + 208));
    const float sc = (float)static_cast<std::int8_t>(blk[192 + scale_index]);
    uint2 ql2, qh2;
    __builtin_memcpy(&ql2, blk + ql_off, 8);
    __builtin_memcpy(&qh2, blk + qh_off, 8);
    const uint32_t qlw[2] = {ql2.x, ql2.y};
    const uint32_t qhw[2] = {qh2.x, qh2.y};
    const float dsc = d * sc;
    float qv[8];
#pragma unroll
    for (uint32_t j = 0; j < 8; j++) {
      const uint8_t qlb = (uint8_t)(qlw[j / 4] >> (8 * (j & 3)));
      const uint8_t qhb = (uint8_t)(qhw[j / 4] >> (8 * (j & 3)));
      const uint8_t low = high_nibble ? (qlb >> 4) : (qlb & 0x0f);
      const uint32_t high = (qhb >> qh_shift) & 0x03u;
      qv[j] = dsc * ((float)(int)((high << 4) | low) - 32.0f);
    }
#pragma unroll
    for (uint32_t t = 0; t < kTT; t++) {
      if (t >= tn)
        continue;
      const float* xp = x + (uint64_t)(t0 + t) * k + (uint64_t)b * 256 + within;
      const float4 x0 = *reinterpret_cast<const float4*>(xp);
      const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
      const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
      float sum = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < 8; j++)
        sum = __fmaf_rn(qv[j], xv[j], sum);
      acc[t] += sum;
    }
  }
#pragma unroll
  for (uint32_t t = 0; t < kTT; t++) {
    if (t >= tn)
      continue;
    acc[t] = warp_sum(acc[t]);
    if (lane == 0)
      out[(uint64_t)(t0 + t) * rows + row] = acc[t];
  }
}

template<uint32_t kTT, uint32_t kRows = 8>
__global__ __launch_bounds__(256) void matmul_q6_k_shared_tokens_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, uint32_t rows, uint32_t k, uint32_t n) {
  __shared__ float xsh[kTT][8][32];
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t row_base = (blockIdx.x * 8 + warp) * kRows;
  if (row_base >= rows)
    return;
  const uint32_t row_count = min(kRows, rows - row_base);
  const uint32_t t0 = blockIdx.y * kTT;
  const uint32_t tn = min(kTT, n - t0);
  const uint32_t blocks = k / 256;
  const uint64_t row_bytes = (uint64_t)blocks * 210;
  const uint32_t within = lane * 8;
  const uint32_t half = within / 128;
  const uint32_t w_within = within % 128;
  const uint32_t segment = w_within / 32;
  const uint32_t lane32_base = w_within % 32;
  const uint32_t ql_base = half * 64;
  const uint32_t ql_off = ql_base + ((segment & 1u) ? 32u : 0u) + lane32_base;
  const uint32_t qh_off = 128u + half * 32 + lane32_base;
  const uint32_t scale_index = (half * 8) + (lane32_base / 16) + (segment * 2);
  const bool high_nibble = (segment & 2u) != 0;
  const uint32_t qh_shift = 2 * (segment & 3u);
  const uint8_t* rp[kRows];
#pragma unroll
  for (uint32_t r = 0; r < kRows; r++)
    if (r < row_count)
      rp[r] = w + (uint64_t)(row_base + r) * row_bytes;
  float acc[kRows][kTT] = {};
  for (uint32_t b = 0; b < blocks; b++) {
    // Stage this 256-element K block for all tokens once per row block.
    for (uint32_t t = 0; t < tn; t++) {
      const uint32_t d = threadIdx.x;
      const float v = x[(uint64_t)(t0 + t) * k + (uint64_t)b * 256 + d];
      xsh[t][d & 7][d >> 3] = v;
    }
    __syncthreads();
    float xv[kTT][8];
#pragma unroll
    for (uint32_t t = 0; t < kTT; t++)
#pragma unroll
      for (uint32_t j = 0; j < 8; j++)
        xv[t][j] = t < tn ? xsh[t][j][lane] : 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < kRows; r++) {
      if (r >= row_count)
        continue;
      const uint8_t* blk = rp[r] + (uint64_t)b * 210;
      const float d = f16_to_f32(*reinterpret_cast<const uint16_t*>(blk + 208));
      const float sc = (float)static_cast<std::int8_t>(blk[192 + scale_index]);
      uint2 ql2, qh2;
      __builtin_memcpy(&ql2, blk + ql_off, 8);
      __builtin_memcpy(&qh2, blk + qh_off, 8);
      const uint32_t qlw[2] = {ql2.x, ql2.y};
      const uint32_t qhw[2] = {qh2.x, qh2.y};
      const float dsc = d * sc;
      float qv[8];
#pragma unroll
      for (uint32_t j = 0; j < 8; j++) {
        const uint8_t qlb = (uint8_t)(qlw[j / 4] >> (8 * (j & 3)));
        const uint8_t qhb = (uint8_t)(qhw[j / 4] >> (8 * (j & 3)));
        const uint8_t low = high_nibble ? (qlb >> 4) : (qlb & 0x0f);
        const uint32_t high = (qhb >> qh_shift) & 0x03u;
        qv[j] = dsc * ((float)(int)((high << 4) | low) - 32.0f);
      }
#pragma unroll
      for (uint32_t t = 0; t < kTT; t++) {
        if (t >= tn)
          continue;
        float sum = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 8; j++)
          sum = __fmaf_rn(qv[j], xv[t][j], sum);
        acc[r][t] += sum;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (uint32_t r = 0; r < kRows; r++) {
    if (r >= row_count)
      continue;
#pragma unroll
    for (uint32_t t = 0; t < kTT; t++) {
      if (t >= tn)
        continue;
      const float v = warp_sum(acc[r][t]);
      if (lane == 0)
        out[(uint64_t)(t0 + t) * rows + row_base + r] = v;
    }
  }
}

__global__ __launch_bounds__(256) void matmul_q6_k_rows4_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, uint32_t rows, uint32_t k) {
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t row_base = (blockIdx.x * (blockDim.x / warpSize) + warp) * 4;
  if (row_base >= rows)
    return;
  const uint32_t row_count = min(4u, rows - row_base);
  const uint32_t blocks = k / 256;
  const uint64_t row_bytes = (uint64_t)blocks * 210;
  const uint32_t within = lane * 8;
  const uint32_t half = within / 128;
  const uint32_t w_within = within % 128;
  const uint32_t segment = w_within / 32;
  const uint32_t lane32_base = w_within % 32;
  const uint32_t ql_base = half * 64;
  const uint32_t ql_off = ql_base + ((segment & 1u) ? 32u : 0u) + lane32_base;
  const uint32_t qh_off = 128u + half * 32 + lane32_base;
  const uint32_t scale_index = (half * 8) + (lane32_base / 16) + (segment * 2);
  const bool high_nibble = (segment & 2u) != 0;
  const uint32_t qh_shift = 2 * (segment & 3u);
  const uint8_t* rp[4];
#pragma unroll
  for (uint32_t r = 0; r < 4; r++)
    if (r < row_count)
      rp[r] = w + (uint64_t)(row_base + r) * row_bytes;
  float acc[4] = {};
  for (uint32_t b = 0; b < blocks; b++) {
    const float* xp = x + (uint64_t)b * 256 + within;
    const float4 x0 = *reinterpret_cast<const float4*>(xp);
    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (uint32_t r = 0; r < 4; r++) {
      if (r >= row_count)
        continue;
      const uint8_t* blk = rp[r] + (uint64_t)b * 210;
      const float d = f16_to_f32(*reinterpret_cast<const uint16_t*>(blk + 208));
      const float sc = (float)static_cast<std::int8_t>(blk[192 + scale_index]);
      uint2 ql2, qh2;
      __builtin_memcpy(&ql2, blk + ql_off, 8);
      __builtin_memcpy(&qh2, blk + qh_off, 8);
      const uint32_t qlw[2] = {ql2.x, ql2.y};
      const uint32_t qhw[2] = {qh2.x, qh2.y};
      const float dsc = d * sc;
      float sum = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < 8; j++) {
        const uint8_t qlb = (uint8_t)(qlw[j / 4] >> (8 * (j & 3)));
        const uint8_t qhb = (uint8_t)(qhw[j / 4] >> (8 * (j & 3)));
        const uint8_t low = high_nibble ? (qlb >> 4) : (qlb & 0x0f);
        const uint32_t high = (qhb >> qh_shift) & 0x03u;
        const float q = dsc * ((float)(int)((high << 4) | low) - 32.0f);
        sum = __fmaf_rn(q, xv[j], sum);
      }
      acc[r] += sum;
    }
  }
#pragma unroll
  for (uint32_t r = 0; r < 4; r++) {
    if (r >= row_count)
      continue;
    acc[r] = warp_sum(acc[r]);
    if (lane == 0)
      out[row_base + r] = acc[r];
  }
}

__global__ void embed_gather_streams_q5_k_kernel(
    const uint8_t* __restrict__ table, const int32_t* __restrict__ tokens,
    float* __restrict__ s0, float* __restrict__ s1, float* __restrict__ s2,
    uint32_t n, uint32_t dim) {
  const uint32_t t = blockIdx.x;
  if (t >= n)
    return;
  const int32_t tok = tokens[t];
  const uint32_t blocks = dim / 256;
  const uint64_t row_bytes = (uint64_t)blocks * 176;
  const uint8_t* row = table + (uint64_t)tok * row_bytes;
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const uint32_t b = d / 256;
    const uint32_t index = d % 256;
    const block_q5_K& blk =
        *reinterpret_cast<const block_q5_K*>(row + (uint64_t)b * 176);
    const uint32_t gg = index / 64;
    const uint32_t wv = index % 64;
    const uint32_t lane = wv % 32;
    const bool lohalf = wv < 32;
    const uint8_t qb = blk.qs[gg * 32 + lane];
    const uint8_t quant4 = lohalf ? (qb & 0x0f) : (qb >> 4);
    const uint8_t qhb = blk.qh[lane];
    const int bit = (int)(2 * gg) + (lohalf ? 0 : 1);
    const float quant = (float)(quant4 + (((qhb >> bit) & 1u) ? 16u : 0u));
    const uint32_t sis = (2 * gg) + (lohalf ? 0 : 1);
    uint8_t sc = 0, mn = 0;
    if (sis < 4) {
      sc = blk.scales[sis] & 0x3f;
      mn = blk.scales[sis + 4] & 0x3f;
    } else {
      sc = (blk.scales[sis + 4] & 0x0f) | ((blk.scales[sis - 4] >> 6) << 4);
      mn = (blk.scales[sis + 4] >> 4) | ((blk.scales[sis] >> 6) << 4);
    }
    const float dval =
        f16_to_f32(*reinterpret_cast<const uint16_t*>(&blk.data.d));
    const float dmin =
        f16_to_f32(*reinterpret_cast<const uint16_t*>(&blk.data.dmin));
    const float v = dval * (float)sc * quant - dmin * (float)mn;
    const uint64_t i = (uint64_t)t * dim + d;
    s0[i] = v;
    s1[i] = v;
    s2[i] = v;
  }
}

template<int kType>
__global__ __launch_bounds__(256) void iq_gemv_experts_kernel(
    const uint8_t* __restrict__ w, uint64_t expert_bytes,
    const int32_t* __restrict__ ids, uint32_t slots,
    const float* __restrict__ x, uint32_t x_slot, uint32_t slots_per_x,
    float* __restrict__ y, uint32_t m, uint32_t k) {
  __shared__ uint64_t g2xxs[256];
  __shared__ uint64_t g2xs[512];
  __shared__ uint32_t g3xxs[256];
  __shared__ uint8_t signs[128];
  for (uint32_t i = threadIdx.x; i < 512; i += blockDim.x) {
    if (i < 256) {
      g2xxs[i] = iq2xxs_grid[i];
      g3xxs[i] = iq3xxs_grid[i];
    }
    g2xs[i] = iq2xs_grid[i];
    if (i < 128)
      signs[i] = ksigns_iq2xs[i];
  }
  __syncthreads();
  if (blockIdx.y >= slots)
    return;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  constexpr uint32_t kRowsPerWarp = 4;
  const uint32_t row_base =
      (blockIdx.x * (blockDim.x / warpSize) + warp) * kRowsPerWarp;
  if (row_base >= m)
    return;
  const uint32_t slot = blockIdx.y;
  const int32_t expert = ids[slot];
  if (expert < 0)
    return;
  const uint32_t row_count = min(kRowsPerWarp, m - row_base);
  const uint32_t per_x = slots_per_x ? slots_per_x : 1u;
  const float* x_row = x + (uint64_t)(slot / per_x) * x_slot;
  constexpr int kBlockBytes = kType == 16 ? 66 : kType == 17 ? 74 : 98;
  const uint32_t blocks = k / 256;
  const uint32_t row_bytes = blocks * kBlockBytes;
  const uint32_t groups = k / 32;
  const uint8_t* expert_base = w + (uint64_t)expert * expert_bytes;
  const uint8_t* rp[kRowsPerWarp];
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; r++)
    if (r < row_count)
      rp[r] = expert_base + (uint64_t)(row_base + r) * row_bytes;
  float acc[kRowsPerWarp] = {};
  for (uint32_t g = lane; g < groups; g += warpSize) {
    const uint32_t sb = g >> 3, ib = g & 7;
    const float* xb = x_row + (uint64_t)g * 32;
    float xv[32];
#pragma unroll
    for (uint32_t j = 0; j < 32; j++)
      xv[j] = xb[j];
#pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; r++) {
      if (r >= row_count)
        continue;
      const uint8_t* blk = rp[r] + (uint64_t)sb * kBlockBytes;
      if constexpr (kType == 18) {
        const float d = f16_to_f32(ld_u16(blk));
        const uint8_t* qs = blk + 2 + ib * 8;
        const uint32_t aux = ld_u32(blk + 66 + ib * 4);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        float sum = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; l++) {
          const uint8_t sg = signs[(aux >> (7 * l)) & 127u];
          const uint32_t g1 = g3xxs[qs[2 * l]];
          const uint32_t g2 = g3xxs[qs[2 * l + 1]];
#pragma unroll
          for (int j = 0; j < 4; j++) {
            float v1 = (float)((g1 >> (8 * j)) & 0xffu);
            if ((sg >> j) & 1)
              v1 = -v1;
            sum += v1 * xv[l * 8 + j];
            float v2 = (float)((g2 >> (8 * j)) & 0xffu);
            if ((sg >> (j + 4)) & 1)
              v2 = -v2;
            sum += v2 * xv[l * 8 + j + 4];
          }
        }
        acc[r] += db * sum;
      } else if constexpr (kType == 16) {
        const float d = f16_to_f32(ld_u16(blk));
        const uint8_t* q = blk + 2 + ib * 8;
        const uint32_t aux = ld_u32(q + 4);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.25f;
        float sum = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; l++) {
          const uint8_t sg = signs[(aux >> (7 * l)) & 127u];
          const uint64_t gv = g2xxs[q[l]];
#pragma unroll
          for (int j = 0; j < 8; j++) {
            float v = (float)((gv >> (8 * j)) & 0xffu);
            if ((sg >> j) & 1)
              v = -v;
            sum += v * xv[l * 8 + j];
          }
        }
        acc[r] += db * sum;
      } else {
        const float d = f16_to_f32(ld_u16(blk));
        const uint8_t sc = blk[66 + ib];
        const float d0 = d * (0.5f + (float)(sc & 0x0f)) * 0.25f;
        const float d1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
        for (int l = 0; l < 4; l++) {
          const uint16_t qs = ld_u16(blk + 2 + 2 * (4 * ib + l));
          const uint64_t gv = g2xs[qs & 511u];
          const uint8_t sg = signs[qs >> 9];
          float s = 0.0f;
#pragma unroll
          for (int j = 0; j < 8; j++) {
            float v = (float)((gv >> (8 * j)) & 0xffu);
            if ((sg >> j) & 1)
              v = -v;
            s += v * xv[l * 8 + j];
          }
          if (l < 2)
            sum0 += s;
          else
            sum1 += s;
        }
        acc[r] += d0 * sum0 + d1 * sum1;
      }
    }
  }
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; r++) {
    if (r >= row_count)
      continue;
    acc[r] = warp_sum(acc[r]);
    if (lane == 0)
      y[(uint64_t)slot * m + row_base + r] = acc[r];
  }
}

extern "C" int nemo_matmul_bf16(const uint16_t* w, const float* x, float* out,
                                uint32_t rows, uint32_t k, uint32_t n) {
  if (rows == 0 || k == 0 || n == 0)
    return 0;
  const uint32_t rows_per_block = kThreads / 32;
  const dim3 grid((rows + rows_per_block - 1) / rows_per_block,
                  (n + kTokenTile - 1) / kTokenTile);
  if (n >= kBf16Tile / 4 && rows % kBf16Tile == 0 && k % kBf16K == 0 &&
      (uintptr_t)w % 16 == 0 && (uintptr_t)x % 16 == 0) {
    const dim3 tiles(1, (n + kBf16Tile - 1) / kBf16Tile);
    if (n <= kBf16Tile && k % (kBf16K * kBf16NarrowSteps) == 0)
      matmul_bf16_wmma_narrow_kernel<kBf16NarrowTokens, kBf16NarrowWaves,
                                     kBf16NarrowSteps>
          <<<dim3(rows / (16 * kBf16NarrowWaves),
                  (n + kBf16NarrowTokens - 1) / kBf16NarrowTokens),
             32 * kBf16NarrowWaves>>>(w, x, out, rows, k, n);
    else if (rows <= 512 && n < 512 && k % 64 == 0)
      matmul_bf16_wmma_narrow_kernel<32, 4, 2>
          <<<dim3(rows / 64, (n + 31) / 32), 128>>>(w, x, out, rows, k, n);
    else if (rows % 128 == 0)
      matmul_bf16_wmma_kernel<128>
          <<<dim3(rows / 128, tiles.y), 256>>>(w, x, out, rows, k, n);
    else
      matmul_bf16_wmma_kernel<64>
          <<<dim3(rows / 64, tiles.y), 256>>>(w, x, out, rows, k, n);
    return launch_ok("bf16 matmul");
  }
  if (k % 256 == 0 && (uintptr_t)w % 16 == 0 && (uintptr_t)x % 16 == 0) {
    const uint32_t token_tile = n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
    const dim3 vec_grid(grid.x, (n + token_tile - 1) / token_tile);
    switch (token_tile) {
      case 1:
        matmul_bf16_vec8_tokens_kernel<1>
            <<<vec_grid, kThreads>>>(w, x, out, rows, k, n);
        break;
      case 2:
        matmul_bf16_vec8_tokens_kernel<2>
            <<<vec_grid, kThreads>>>(w, x, out, rows, k, n);
        break;
      case 4:
        matmul_bf16_vec8_tokens_kernel<4>
            <<<vec_grid, kThreads>>>(w, x, out, rows, k, n);
        break;
      default:
        matmul_bf16_vec8_tokens_kernel<8>
            <<<vec_grid, kThreads>>>(w, x, out, rows, k, n);
        break;
    }
  } else {
    matmul_kernel<uint16_t><<<grid, kThreads>>>(w, x, out, rows, k, n);
  }
  return launch_ok("bf16 matmul");
}

extern "C" int nemo_matmul_f32_wmma(const float* w, const float* x, float* out,
                                    uint32_t rows, uint32_t k, uint32_t n);

extern "C" int nemo_matmul_f32(const float* w, const float* x, float* out,
                               uint32_t rows, uint32_t k, uint32_t n) {
  if (rows == 0 || k == 0 || n == 0)
    return 0;
  if (n >= 32 && k % 64 == 0 && (uintptr_t)w % 16 == 0 &&
      nemo_matmul_f32_wmma(w, x, out, rows, k, n) == 0)
    return 0;
  const uint32_t rows_per_block = kThreads / 32;
  const dim3 grid((rows + rows_per_block - 1) / rows_per_block,
                  (n + kTokenTile - 1) / kTokenTile);
  if (n <= 16) {
    const uint32_t token_tile = n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
    const dim3 f32_grid(grid.x, (n + token_tile - 1) / token_tile);
    switch (token_tile) {
      case 1:
        matmul_f32_row_token_kernel<1>
            <<<f32_grid, kThreads>>>(w, x, out, rows, k, n);
        break;
      case 2:
        matmul_f32_row_token_kernel<2>
            <<<f32_grid, kThreads>>>(w, x, out, rows, k, n);
        break;
      case 4:
        matmul_f32_row_token_kernel<4>
            <<<f32_grid, kThreads>>>(w, x, out, rows, k, n);
        break;
      default:
        matmul_f32_row_token_kernel<8>
            <<<f32_grid, kThreads>>>(w, x, out, rows, k, n);
        break;
    }
  } else {
    matmul_kernel<float><<<grid, kThreads>>>(w, x, out, rows, k, n);
  }
  return launch_ok("f32 matmul");
}

extern "C" int nemo_matmul_q8_0(const uint8_t* w, const float* x, float* out,
                                uint32_t rows, uint32_t k, uint32_t n) {
  if (rows == 0 || k == 0 || n == 0)
    return 0;
  if (k % 32 != 0)
    return 1;
  if (n >= 8 && (rows % 128 == 0 || rows % 64 == 0)) {
    const uint32_t tiles_y = (n + kBf16Tile - 1) / kBf16Tile;
    if (rows % 128 == 0)
      matmul_q8_0_wmma_f16_kernel<128>
          <<<dim3(rows / 128, tiles_y), 256>>>(w, x, out, rows, k, n);
    else
      matmul_q8_0_wmma_f16_kernel<64>
          <<<dim3(rows / 64, tiles_y), 256>>>(w, x, out, rows, k, n);
    return launch_ok("q8 matmul wmma");
  }
  if (n == 1 && k % 128 == 0 && k <= 12288 && (uintptr_t)w % 16 == 0) {
    const uint32_t grid = (rows + kThreads / 32 - 1) / (kThreads / 32);
    matmul_q8_0_packed_rows_kernel<<<grid, kThreads, k * sizeof(float)>>>(
        w, x, out, rows, k);
    return launch_ok("q8 matmul packed rows");
  }
  const uint32_t token_tile = n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
  const dim3 grid((rows + 31) / 32, (n + token_tile - 1) / token_tile);
  const std::size_t shared =
      (std::size_t)token_tile * kQ8GemvKc * sizeof(float);
  switch (token_tile) {
    case 1:
      matmul_q8_0_gemv_grouped_kernel<1>
          <<<grid, 256, shared>>>(w, x, out, rows, k, n);
      break;
    case 2:
      matmul_q8_0_gemv_grouped_kernel<2>
          <<<grid, 256, shared>>>(w, x, out, rows, k, n);
      break;
    case 4:
      matmul_q8_0_gemv_grouped_kernel<4>
          <<<grid, 256, shared>>>(w, x, out, rows, k, n);
      break;
    default:
      matmul_q8_0_gemv_grouped_kernel<8>
          <<<grid, 256, shared>>>(w, x, out, rows, k, n);
      break;
  }
  return launch_ok("q8 matmul grouped");
}

template<int kType>
__global__ __launch_bounds__(256) void gguf_experts_grouped_kernel(
    const uint8_t* __restrict__ w, uint64_t expert_bytes,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ active_count, uint32_t slots,
    const float* __restrict__ x, uint32_t x_slot, uint32_t x_div,
    float* __restrict__ y, uint32_t m, uint32_t k) {
  __shared__ float table[16];
  __shared__ uint64_t g2xxs[256];
  __shared__ uint64_t g2xs[512];
  __shared__ uint32_t g3xxs[256];
  __shared__ uint8_t signs[128];
  if (kType == 39) {
    if (threadIdx.x < 16)
      table[threadIdx.x] = mxfp4_e2m1(threadIdx.x);
  } else {
    for (uint32_t i = threadIdx.x; i < 512; i += blockDim.x) {
      if (i < 256) {
        g2xxs[i] = iq2xxs_grid[i];
        g3xxs[i] = iq3xxs_grid[i];
      }
      g2xs[i] = iq2xs_grid[i];
      if (i < 128)
        signs[i] = ksigns_iq2xs[i];
    }
  }
  __syncthreads();
  if (blockIdx.y >= *active_count)
    return;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  constexpr uint32_t kRows = 4;
  const uint32_t row_base =
      (blockIdx.x * (blockDim.x / warpSize) + warp) * kRows;
  if (row_base >= m)
    return;
  const uint32_t row_count = min(kRows, m - row_base);
  const int32_t expert = active_experts[blockIdx.y];
  const int32_t begin = offsets[expert];
  const int32_t end = offsets[expert + 1];
  if (begin >= end)
    return;
  const uint32_t count = static_cast<uint32_t>(end - begin);
  const uint32_t group_count =
      kType == 39 ? (k / 32) : (k / 32);  // both 32-value groups
  const uint32_t groups = group_count;
  uint64_t row_bytes = 0;
  if constexpr (kType == 39) {
    row_bytes = (uint64_t)(k / 32) * 17;
  } else if constexpr (kType == 16) {
    row_bytes = (uint64_t)(k / 256) * 66;
  } else if constexpr (kType == 17) {
    row_bytes = (uint64_t)(k / 256) * 74;
  } else {
    row_bytes = (uint64_t)(k / 256) * 98;
  }
  const uint8_t* rp[kRows];
  const uint64_t expert_off = (uint64_t)expert * expert_bytes;
#pragma unroll
  for (uint32_t r = 0; r < kRows; r++)
    if (r < row_count)
      rp[r] = w + expert_off + (uint64_t)(row_base + r) * row_bytes;
  for (uint32_t tbase = 0; tbase < count; tbase += 4) {
    const uint32_t tcount = min(4u, count - tbase);
    const float* xrow[4];
    int32_t dst_slot[4];
#pragma unroll
    for (uint32_t t = 0; t < 4; t++) {
      if (t < tcount) {
        const int32_t slot = sorted_slots[begin + tbase + t];
        dst_slot[t] = slot;
        xrow[t] = x + ((uint64_t)slot / x_div) * x_slot;
      }
    }
    float acc[kRows][4] = {};
    for (uint32_t g = lane; g < groups; g += warpSize) {
      if constexpr (kType == 39) {
        uint4 code[kRows];
        float sc[kRows];
#pragma unroll
        for (uint32_t r = 0; r < kRows; r++) {
          if (r < row_count) {
            const uint8_t* blk = rp[r] + (uint64_t)g * 17;
            sc[r] = mxfp4_scale(blk[0]);
            __builtin_memcpy(&code[r], blk + 1, sizeof(uint4));
          }
        }
#pragma unroll
        for (uint32_t t = 0; t < 4; t++) {
          if (t >= tcount)
            continue;
          const float* xb = xrow[t] + (uint64_t)g * 32;
          float xv[32];
#pragma unroll
          for (uint32_t j = 0; j < 32; j++)
            xv[j] = xb[j];
#pragma unroll
          for (uint32_t r = 0; r < kRows; r++) {
            if (r >= row_count)
              continue;
            const uint32_t words[4] = {code[r].x, code[r].y, code[r].z,
                                       code[r].w};
            float sum = 0.0f;
#pragma unroll
            for (int wi = 0; wi < 4; wi++) {
              const uint32_t word = words[wi];
#pragma unroll
              for (int bi = 0; bi < 4; bi++) {
                const uint32_t j = wi * 4 + bi;
                const uint8_t q = (uint8_t)(word >> (8 * bi));
                sum += table[q & 0x0fu] * xv[j];
                sum += table[q >> 4] * xv[j + 16];
              }
            }
            acc[r][t] += sc[r] * sum;
          }
        }
      } else {
        const uint32_t sb = g >> 3, ib = g & 7;
        uint32_t qword[kRows][2], aux[kRows], qs16[kRows][2];
        float db[kRows][2];
#pragma unroll
        for (uint32_t r = 0; r < kRows; r++) {
          if (r >= row_count)
            continue;
          if constexpr (kType == 18) {
            const uint8_t* blk = rp[r] + (uint64_t)sb * 98;
            const float d = f16_to_f32(ld_u16(blk));
            const uint8_t* qp = blk + 2 + ib * 8;
            __builtin_memcpy(&qword[r][0], qp, 8);
            const uint32_t a = ld_u32(blk + 66 + ib * 4);
            aux[r] = a;
            db[r][0] = d * (0.5f + (float)(a >> 28)) * 0.5f;
          } else if constexpr (kType == 16) {
            const uint8_t* blk = rp[r] + (uint64_t)sb * 66;
            const float d = f16_to_f32(ld_u16(blk));
            const uint8_t* qp = blk + 2 + ib * 8;
            qword[r][0] = ld_u32(qp);
            const uint32_t a = ld_u32(qp + 4);
            aux[r] = a;
            db[r][0] = d * (0.5f + (float)(a >> 28)) * 0.25f;
          } else {
            const uint8_t* blk = rp[r] + (uint64_t)sb * 74;
            const float d = f16_to_f32(ld_u16(blk));
            const uint8_t sc = blk[66 + ib];
            db[r][0] = d * (0.5f + (float)(sc & 0x0f)) * 0.25f;
            db[r][1] = d * (0.5f + (float)(sc >> 4)) * 0.25f;
            qs16[r][0] = ld_u32(blk + 2 + 2 * (4 * ib));
            qs16[r][1] = ld_u32(blk + 2 + 2 * (4 * ib + 2));
          }
        }
#pragma unroll
        for (uint32_t t = 0; t < 4; t++) {
          if (t >= tcount)
            continue;
          const float* xb = xrow[t] + (uint64_t)g * 32;
          float xv[32];
#pragma unroll
          for (uint32_t j = 0; j < 32; j++)
            xv[j] = xb[j];
#pragma unroll
          for (uint32_t r = 0; r < kRows; r++) {
            if (r >= row_count)
              continue;
            if constexpr (kType == 18) {
              float sum = 0.0f;
#pragma unroll
              for (int l = 0; l < 4; l++) {
                const uint8_t sg = signs[(aux[r] >> (7 * l)) & 127u];
                const uint32_t b0 = 2 * l, b1 = b0 + 1;
                const uint8_t q0 =
                    (uint8_t)(qword[r][b0 / 4] >> (8 * (b0 % 4)));
                const uint8_t q1 =
                    (uint8_t)(qword[r][b1 / 4] >> (8 * (b1 % 4)));
                const uint32_t g1 = g3xxs[q0];
                const uint32_t g2 = g3xxs[q1];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                  float v1 = (float)((g1 >> (8 * j)) & 0xffu);
                  if ((sg >> j) & 1)
                    v1 = -v1;
                  sum += v1 * xv[l * 8 + j];
                  float v2 = (float)((g2 >> (8 * j)) & 0xffu);
                  if ((sg >> (j + 4)) & 1)
                    v2 = -v2;
                  sum += v2 * xv[l * 8 + j + 4];
                }
              }
              acc[r][t] += db[r][0] * sum;
            } else if constexpr (kType == 16) {
              float sum = 0.0f;
#pragma unroll
              for (int l = 0; l < 4; l++) {
                const uint8_t sg = signs[(aux[r] >> (7 * l)) & 127u];
                const uint8_t q = (uint8_t)(qword[r][0] >> (8 * l));
                const uint64_t gv = g2xxs[q];
#pragma unroll
                for (int j = 0; j < 8; j++) {
                  float v = (float)((gv >> (8 * j)) & 0xffu);
                  if ((sg >> j) & 1)
                    v = -v;
                  sum += v * xv[l * 8 + j];
                }
              }
              acc[r][t] += db[r][0] * sum;
            } else {
              float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
              for (int l = 0; l < 4; l++) {
                const uint32_t ww = qs16[r][l / 2];
                const uint16_t qs = (uint16_t)(ww >> (16 * (l % 2)));
                const uint64_t gv = g2xs[qs & 511u];
                const uint8_t sg = signs[qs >> 9];
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                  float v = (float)((gv >> (8 * j)) & 0xffu);
                  if ((sg >> j) & 1)
                    v = -v;
                  s += v * xv[l * 8 + j];
                }
                if (l < 2)
                  sum0 += s;
                else
                  sum1 += s;
              }
              acc[r][t] += db[r][0] * sum0 + db[r][1] * sum1;
            }
          }
        }
      }
    }
#pragma unroll
    for (uint32_t r = 0; r < kRows; r++) {
      if (r >= row_count)
        continue;
#pragma unroll
      for (uint32_t t = 0; t < 4; t++) {
        if (t >= tcount)
          continue;
        const float v = warp_sum(acc[r][t]);
        if (lane == 0)
          y[(uint64_t)dst_slot[t] * m + row_base + r] = v;
      }
    }
  }
}

constexpr uint32_t kGgufMoeRows = 128;
constexpr uint32_t kGgufMoeK = 64;
constexpr uint32_t kGgufMoePitch = kGgufMoeK + 8;

using nemo_iq_h2 = _Float16 __attribute__((ext_vector_type(2)));
using nemo_iq_h16 = _Float16 __attribute__((ext_vector_type(16)));
using nemo_iq_u8 = unsigned __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t nemo_iq_pack_half2(float lo, float hi) {
  return __builtin_bit_cast(uint32_t, nemo_iq_h2{static_cast<_Float16>(lo),
                                                 static_cast<_Float16>(hi)});
}
__device__ __forceinline__ float nemo_iq_half_bits(uint32_t bits) {
  return static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<uint16_t>(bits & 0xffffU)));
}
__device__ __forceinline__ void nemo_iq_scale(const uint32_t* pairs,
                                              uint32_t scale_bits,
                                              uint32_t* out) {
  const nemo_iq_h2 sc = __builtin_bit_cast(nemo_iq_h2, scale_bits);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    out[i] = __builtin_bit_cast(uint32_t,
                                __builtin_bit_cast(nemo_iq_h2, pairs[i]) * sc);
}
__device__ __forceinline__ uint2 nemo_iq_sign_bytes(uint32_t bits) {
  uint32_t w[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 8; ++j)
    w[j / 4] |= ((bits >> j) & 1U) << (8 * (j % 4) + 7);
  return make_uint2(w[0], w[1]);
}
__device__ __forceinline__ uint2 nemo_iq2_selector(uint64_t g) {
  uint32_t w[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t b = static_cast<uint32_t>((g >> (8 * j)) & 0xffU);
    const uint32_t idx = b == 0x08U ? 0U : (b == 0x19U ? 1U : 2U);
    w[j / 4] |= idx << (8 * (j % 4));
  }
  return make_uint2(w[0], w[1]);
}
__device__ __forceinline__ uint2 nemo_iq3_entry(uint32_t g) {
  return make_uint2(
      nemo_iq_pack_half2(static_cast<float>(g & 0xffU) / 64.0f,
                         static_cast<float>((g >> 8) & 0xffU) / 64.0f),
      nemo_iq_pack_half2(static_cast<float>((g >> 16) & 0xffU) / 64.0f,
                         static_cast<float>(g >> 24) / 64.0f));
}
__device__ __forceinline__ void nemo_iq_apply(uint2 g, uint2 sg,
                                              uint32_t scale_bits,
                                              uint32_t* out) {
  constexpr uint32_t kHi = 0x00393630U;
  constexpr uint32_t kLo = 0x00604000U;
  const uint32_t hi0 = __builtin_amdgcn_perm(0U, kHi, g.x) ^ sg.x;
  const uint32_t hi1 = __builtin_amdgcn_perm(0U, kHi, g.y) ^ sg.y;
  const uint32_t lo0 = __builtin_amdgcn_perm(0U, kLo, g.x);
  const uint32_t lo1 = __builtin_amdgcn_perm(0U, kLo, g.y);
  const uint32_t pairs[4] = {__builtin_amdgcn_perm(hi0, lo0, 0x05010400U),
                             __builtin_amdgcn_perm(hi0, lo0, 0x07030602U),
                             __builtin_amdgcn_perm(hi1, lo1, 0x05010400U),
                             __builtin_amdgcn_perm(hi1, lo1, 0x07030602U)};
  nemo_iq_scale(pairs, scale_bits, out);
}
__device__ __forceinline__ void nemo_iq3_apply(uint2 g0, uint2 g1, uint2 sg,
                                               uint32_t scale_bits,
                                               uint32_t* out) {
  const uint32_t pairs[4] = {
      g0.x ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x010c000cU),
      g0.y ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x030c020cU),
      g1.x ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x050c040cU),
      g1.y ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x070c060cU)};
  nemo_iq_scale(pairs, scale_bits, out);
}
__device__ __forceinline__ nemo_iq_h16 nemo_fp4_to_half(uint4 q, int shift) {
  const unsigned w[4] = {q.x, q.y, q.z, q.w};
  nemo_iq_u8 r;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned n = (w[i] >> shift) & 0x0F0F0F0Fu;
    const unsigned mag =
        __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, n & 0x07070707u);
    const unsigned sgn = (n << 4) & (mag + 0x7F7F7F7Fu) & 0x80808080u;
    const unsigned m = mag | sgn;
    r[2 * i] = __builtin_amdgcn_perm(0u, m, 0x010C000Cu);
    r[2 * i + 1] = __builtin_amdgcn_perm(0u, m, 0x030C020Cu);
  }
  return __builtin_bit_cast(nemo_iq_h16, r);
}

struct GgufRawW {
  uint32_t w[5];
  uint32_t extra;
};

template<int kType>
__device__ __forceinline__ void gguf_load_raw(const uint8_t* rp, uint32_t kb,
                                              uint32_t half, GgufRawW& raw) {
  if constexpr (kType == 39) {
    const uint8_t* blk = rp + (uint64_t)((kb >> 5) + half) * 17;
    const uint4 codes = *reinterpret_cast<const uint4*>(blk + 1);
    raw.w[0] = codes.x;
    raw.w[1] = codes.y;
    raw.w[2] = codes.z;
    raw.w[3] = codes.w;
    raw.extra = blk[0];
  } else {
    const uint32_t g = (kb >> 5) + half;
    const uint32_t sb = g >> 3, ib = g & 7;
    if constexpr (kType == 16) {
      const uint8_t* blk = rp + (uint64_t)sb * 66;
      uint32_t qw[2];
      __builtin_memcpy(qw, blk + 2 + ib * 8, 8);
      raw.w[0] = qw[0];
      raw.w[1] = qw[1];
      raw.extra = ld_u16(blk);
    } else if constexpr (kType == 17) {
      const uint8_t* blk = rp + (uint64_t)sb * 74;
      uint32_t qh[2];
      __builtin_memcpy(qh, blk + 2 + ib * 8, 8);
      raw.w[0] = qh[0];
      raw.w[1] = qh[1];
      raw.extra = ld_u16(blk) | (static_cast<uint32_t>(blk[66 + ib]) << 16);
    } else {
      const uint8_t* blk = rp + (uint64_t)sb * 98;
      uint32_t qw[2];
      __builtin_memcpy(qw, blk + 2 + ib * 8, 8);
      raw.w[0] = qw[0];
      raw.w[1] = qw[1];
      raw.w[2] = ld_u32(blk + 66 + ib * 4);
      raw.extra = ld_u16(blk);
    }
  }
}

template<int kType>
__device__ __forceinline__ void gguf_decode_raw(const GgufRawW& raw,
                                                uint32_t* outw,
                                                const uint2* grid_tbl,
                                                const uint2* sign_tbl) {
  if constexpr (kType == 39) {
    const uint4 codes = make_uint4(raw.w[0], raw.w[1], raw.w[2], raw.w[3]);
    const float sf = mxfp4_scale(raw.extra);
    nemo_iq_h16 lo = nemo_fp4_to_half(codes, 0);
    nemo_iq_h16 hi = nemo_fp4_to_half(codes, 4);
#pragma unroll
    for (int i = 0; i < 16; i++) {
      lo[i] = static_cast<_Float16>(static_cast<float>(lo[i]) * sf);
      hi[i] = static_cast<_Float16>(static_cast<float>(hi[i]) * sf);
    }
    const nemo_iq_u8 lo_u = __builtin_bit_cast(nemo_iq_u8, lo);
    const nemo_iq_u8 hi_u = __builtin_bit_cast(nemo_iq_u8, hi);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      outw[i] = lo_u[i];
      outw[8 + i] = hi_u[i];
    }
  } else if constexpr (kType == 18) {
    const float d = f16_to_f32(raw.extra);
    const uint32_t aux = raw.w[2];
    const float scale = d * (0.5f + (float)(aux >> 28)) * 0.5f * 64.0f;
    const uint32_t scbits = nemo_iq_pack_half2(scale, scale);
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint32_t b0 = 2 * l, b1 = b0 + 1;
      const uint8_t q0 = (uint8_t)(raw.w[b0 / 4] >> (8 * (b0 % 4)));
      const uint8_t q1 = (uint8_t)(raw.w[b1 / 4] >> (8 * (b1 % 4)));
      const uint2 sg = sign_tbl[(aux >> (7 * l)) & 127u];
      nemo_iq3_apply(grid_tbl[q0], grid_tbl[q1], sg, scbits, &outw[4 * l]);
    }
  } else if constexpr (kType == 16) {
    const float d = f16_to_f32(raw.extra);
    const uint32_t aux = raw.w[1];
    const float scale = d * (0.5f + (float)(aux >> 28)) * 0.25f * 64.0f;
    const uint32_t scbits = nemo_iq_pack_half2(scale, scale);
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint8_t qi = (uint8_t)(raw.w[0] >> (8 * l));
      const uint2 sg = sign_tbl[(aux >> (7 * l)) & 127u];
      nemo_iq_apply(grid_tbl[qi], sg, scbits, &outw[4 * l]);
    }
  } else {
    const float d = f16_to_f32(raw.extra & 0xffffu);
    const uint8_t sc = (uint8_t)(raw.extra >> 16);
    const float d0 = d * (0.5f + (float)(sc & 0x0f)) * 0.25f * 64.0f;
    const float d1 = d * (0.5f + (float)(sc >> 4)) * 0.25f * 64.0f;
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint32_t ww = raw.w[l / 2];
      const uint16_t qs = (uint16_t)(ww >> (16 * (l % 2)));
      const float ds = l < 2 ? d0 : d1;
      const uint32_t scbits = nemo_iq_pack_half2(ds, ds);
      nemo_iq_apply(grid_tbl[qs & 511u], sign_tbl[qs >> 9], scbits,
                    &outw[4 * l]);
    }
  }
}

template<int kType, int kTokFrags>
__global__ __launch_bounds__(256) void gguf_experts_wmma_kernel(
    const uint8_t* __restrict__ w, uint64_t expert_bytes,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ active_count, const float* __restrict__ x,
    uint32_t x_slot, uint32_t x_div, float* __restrict__ y, uint32_t m,
    uint32_t k) {
  constexpr uint32_t kGgufMoeTokens = 16 * kTokFrags;
  __shared__
      __attribute__((aligned(16))) uint16_t w_sh[kGgufMoeRows * kGgufMoePitch];
  __shared__ __attribute__((
      aligned(16))) uint16_t x_sh[2][kGgufMoeTokens * kGgufMoePitch];
  __shared__ uint2 grid_tbl[kType == 17 ? 512 : (kType == 39 ? 1 : 256)];
  __shared__ uint2 sign_tbl[kType == 39 ? 1 : 128];
  const uint32_t tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  if constexpr (kType == 16) {
    for (uint32_t i = tid; i < 256; i += 256)
      grid_tbl[i] = nemo_iq2_selector(iq2xxs_grid[i]);
    if (tid < 128)
      sign_tbl[tid] = nemo_iq_sign_bytes(ksigns_iq2xs[tid]);
  } else if constexpr (kType == 17) {
    for (uint32_t i = tid; i < 512; i += 256)
      grid_tbl[i] = nemo_iq2_selector(iq2xs_grid[i]);
    if (tid < 128)
      sign_tbl[tid] = nemo_iq_sign_bytes(ksigns_iq2xs[tid]);
  } else if constexpr (kType == 18) {
    for (uint32_t i = tid; i < 256; i += 256)
      grid_tbl[i] = nemo_iq3_entry(iq3xxs_grid[i]);
    if (tid < 128)
      sign_tbl[tid] = nemo_iq_sign_bytes(ksigns_iq2xs[tid]);
  }
  __syncthreads();
  if (blockIdx.y >= *active_count)
    return;
  const int32_t expert = active_experts[blockIdx.y];
  const int32_t begin = offsets[expert];
  const int32_t end = offsets[expert + 1];
  if (begin >= end)
    return;
  const uint32_t count = static_cast<uint32_t>(end - begin);
  const uint32_t rows0 = blockIdx.x * kGgufMoeRows;
  uint64_t row_bytes = 0;
  if constexpr (kType == 39)
    row_bytes = (uint64_t)(k / 32) * 17;
  else if constexpr (kType == 16)
    row_bytes = (uint64_t)(k / 256) * 66;
  else if constexpr (kType == 17)
    row_bytes = (uint64_t)(k / 256) * 74;
  else
    row_bytes = (uint64_t)(k / 256) * 98;
  const uint8_t* expert_base = w + (uint64_t)expert * expert_bytes;
  const uint32_t r = tid >> 1;
  const uint32_t half = tid & 1;
  const uint8_t* rp = expert_base + (uint64_t)(rows0 + r) * row_bytes;
  const uint32_t wr = wave * 16;
  for (uint32_t tbase = 0; tbase < count; tbase += kGgufMoeTokens) {
    const uint32_t tcount = min(kGgufMoeTokens, count - tbase);
    const uint32_t frags = (tcount + 15) / 16;
    f16_acc acc[kTokFrags];
#pragma unroll
    for (uint32_t f = 0; f < kTokFrags; f++)
      acc[f] = f16_acc{};
    // Activation staging addresses for this thread: one float4 per
    // fragment-token row (the block has exactly kTokFrags per thread).
    uint32_t x_ptrs[kTokFrags];
    uint32_t x_offs[kTokFrags];
    bool x_valid[kTokFrags];
#pragma unroll
    for (uint32_t p = 0; p < kTokFrags; p++) {
      const uint32_t tt = tid / 16 + p * 16;
      const uint32_t cc = (tid % 16) * 4;
      x_valid[p] = tt < tcount;
      x_offs[p] = tt * kGgufMoePitch + cc;
      uint32_t src = 0;
      if (x_valid[p]) {
        const int32_t slot = sorted_slots[begin + tbase + tt];
        src = (uint32_t)slot / x_div;
      }
      x_ptrs[p] = src;
    }
    const auto load_x = [&](uint32_t kb, float4* reg) {
#pragma unroll
      for (uint32_t p = 0; p < kTokFrags; p++) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (x_valid[p])
          v = *reinterpret_cast<const float4*>(
              x + (uint64_t)x_ptrs[p] * x_slot + kb + (tid % 16) * 4);
        reg[p] = v;
      }
    };
    const auto store_x = [&](const float4* reg) {
#pragma unroll
      for (uint32_t p = 0; p < kTokFrags; p++) {
        const float in[4] = {reg[p].x, reg[p].y, reg[p].z, reg[p].w};
        uint16_t hi[4], mid[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          hi[e] = f32_to_f16_bits(in[e]);
          const float r1 = in[e] - f16_to_f32(hi[e]);
          mid[e] = f32_to_f16_bits(r1);
        }
        *reinterpret_cast<uint2*>(&x_sh[0][x_offs[p]]) =
            make_uint2(hi[0] | hi[1] << 16, hi[2] | hi[3] << 16);
        *reinterpret_cast<uint2*>(&x_sh[1][x_offs[p]]) =
            make_uint2(mid[0] | mid[1] << 16, mid[2] | mid[3] << 16);
      }
    };
    GgufRawW raw0, raw1;
    float4 x0[kTokFrags], x1[kTokFrags];
    gguf_load_raw<kType>(rp, 0, half, raw0);
    load_x(0, x0);
    if (kGgufMoeK < k) {
      gguf_load_raw<kType>(rp, kGgufMoeK, half, raw1);
      load_x(kGgufMoeK, x1);
    }
    for (uint32_t kb = 0; kb < k; kb += kGgufMoeK) {
      uint32_t outw[16];
      gguf_decode_raw<kType>(raw0, outw, grid_tbl, sign_tbl);
      uint16_t* wdst = &w_sh[r * kGgufMoePitch + half * 32];
      uint4* dst = reinterpret_cast<uint4*>(wdst);
      dst[0] = make_uint4(outw[0], outw[1], outw[2], outw[3]);
      dst[1] = make_uint4(outw[4], outw[5], outw[6], outw[7]);
      dst[2] = make_uint4(outw[8], outw[9], outw[10], outw[11]);
      dst[3] = make_uint4(outw[12], outw[13], outw[14], outw[15]);
      store_x(x0);
      __syncthreads();
      GgufRawW raw2;
      float4 x2[kTokFrags];
      const bool more = kb + 2 * kGgufMoeK < k;
      if (more) {
        gguf_load_raw<kType>(rp, kb + 2 * kGgufMoeK, half, raw2);
        load_x(kb + 2 * kGgufMoeK, x2);
      }
      f16_acc c[kTokFrags];
#pragma unroll
      for (uint32_t f = 0; f < kTokFrags; f++)
        c[f] = f16_acc{};
#pragma unroll
      for (uint32_t kk = 0; kk < kGgufMoeK; kk += 16) {
        const f16x16 a =
            f16_fragment(w_sh + wr * kGgufMoePitch + kk, kGgufMoePitch, lane);
#pragma unroll
        for (int part = 1; part >= 0; part--) {
          for (uint32_t f = 0; f < frags; f++) {
            const f16x16 b =
                f16_fragment(x_sh[part] + (f * 16) * kGgufMoePitch + kk,
                             kGgufMoePitch, lane);
            c[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c[f]);
          }
        }
      }
#pragma unroll
      for (uint32_t f = 0; f < kTokFrags; f++)
#pragma unroll
        for (int e = 0; e < 8; e++)
          acc[f][e] += c[f][e];
      __syncthreads();
      raw0 = raw1;
      raw1 = raw2;
#pragma unroll
      for (uint32_t p = 0; p < kTokFrags; p++) {
        x0[p] = x1[p];
        x1[p] = x2[p];
      }
    }
    const uint32_t lane_tok = lane % 16;
    const uint32_t col_row = wr + lane / 16;
    for (uint32_t f = 0; f < frags; f++) {
      const uint32_t tt = f * 16 + lane_tok;
      if (tt >= tcount)
        continue;
      const int32_t slot = sorted_slots[begin + tbase + tt];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t row = rows0 + col_row + 2 * e;
        y[(uint64_t)slot * m + row] = acc[f][e];
      }
    }
  }
}

__device__ __forceinline__ uint32_t mxfp4_f16_code_bits(uint32_t c) {
  const uint32_t m = c & 7u;
  const uint32_t mag = m ? (((14u + ((m + 2u) >> 1)) << 10) |
                            ((m >= 3u && (m & 1u)) ? 0x200u : 0u))
                         : 0u;
  return ((c & 8u) << 12) | mag;
}

__global__ void mxfp4_gemv_experts_native_f16_kernel(
    const uint8_t* packed, const uint8_t* scales, uint64_t packed_expert_bytes,
    uint64_t scale_expert_bytes, const int32_t* ids, uint32_t slots,
    const float* x, uint32_t x_slot, uint32_t slots_per_x, float* y, uint32_t m,
    uint32_t k) {
  __shared__ float2 pair_tbl[256];
  for (uint32_t i = threadIdx.x; i < 256; i += blockDim.x) {
    const uint32_t byte = i;
    const uint32_t a = mxfp4_f16_code_bits(byte & 15u);
    const uint32_t b = mxfp4_f16_code_bits(byte >> 4);
    const uint16_t ah = static_cast<uint16_t>(a);
    const uint16_t bh = static_cast<uint16_t>(b);
    pair_tbl[i] = make_float2(f16_to_f32(ah), f16_to_f32(bh));
  }
  __syncthreads();
  if (blockIdx.y >= slots)
    return;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  constexpr uint32_t kRowsPerWarp = 4;
  const uint32_t row_base =
      (blockIdx.x * (blockDim.x / warpSize) + warp) * kRowsPerWarp;
  if (row_base >= m)
    return;
  const uint32_t slot = blockIdx.y;
  const int32_t expert = ids[slot];
  if (expert < 0)
    return;
  const uint32_t row_count = min(kRowsPerWarp, m - row_base);
  const uint32_t per_x = slots_per_x ? slots_per_x : 1u;
  const float* x_row = x + (uint64_t)(slot / per_x) * x_slot;
  const uint32_t blocks = k / 32;
  const uint32_t row_packed_bytes = k / 2;
  const uint8_t* packed_expert =
      packed + (uint64_t)expert * packed_expert_bytes;
  const uint8_t* scales_expert = scales + (uint64_t)expert * scale_expert_bytes;
  const uint8_t* wp[kRowsPerWarp];
  const uint8_t* sp[kRowsPerWarp];
  float acc[kRowsPerWarp] = {};
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; r++) {
    if (r < row_count) {
      wp[r] = packed_expert + (uint64_t)(row_base + r) * row_packed_bytes;
      sp[r] = scales_expert + (uint64_t)(row_base + r) * blocks;
    }
  }
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    const float* xb = x_row + (uint64_t)b * 32;
    float xv[32];
#pragma unroll
    for (int j = 0; j < 32; j++)
      xv[j] = xb[j];
#pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; r++) {
      if (r >= row_count)
        continue;
      const uint8_t* qs = wp[r] + (uint64_t)b * 16;
      const float scale = mxfp4_scale(sp[r][b]);
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; j++) {
        const float2 wv = pair_tbl[qs[j]];
        sum = __fmaf_rn(wv.x, xv[2 * j], sum);
        sum = __fmaf_rn(wv.y, xv[2 * j + 1], sum);
      }
      acc[r] = __fmaf_rn(scale, sum, acc[r]);
    }
  }
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; r++) {
    if (r >= row_count)
      continue;
    acc[r] = warp_sum(acc[r]);
    if (lane == 0)
      y[(uint64_t)slot * m + row_base + r] = acc[r];
  }
}

template<int kTokFrags>
__global__ __launch_bounds__(256) void mxfp4_experts_wmma_f16_kernel(
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    uint64_t packed_expert_bytes, uint64_t scale_expert_bytes,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ active_count, const float* __restrict__ x,
    uint32_t x_slot, uint32_t x_div, float* __restrict__ y, uint32_t m,
    uint32_t k) {
  constexpr uint32_t kTokens = 16 * kTokFrags;
  constexpr uint32_t kPitch = 72;
  constexpr uint32_t kRows = 128;
  __shared__ __attribute__((aligned(16))) uint16_t w_sh[kRows * kPitch];
  __shared__ __attribute__((aligned(16))) uint16_t x_sh[2][kTokens * kPitch];
  __shared__ uint32_t pair_tbl[256];
  __shared__ uint8_t scale_sh[kRows * 16];
  const uint32_t tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  if (tid < 256) {
    const uint32_t byte = tid;
    const uint32_t bh0 = mxfp4_f16_code_bits(byte & 15u);
    const uint32_t bh1 = mxfp4_f16_code_bits(byte >> 4);
    pair_tbl[tid] = bh0 | (bh1 << 16);
  }
  __syncthreads();
  if (blockIdx.y >= *active_count)
    return;
  const int32_t expert = active_experts[blockIdx.y];
  const int32_t begin = offsets[expert];
  const int32_t end = offsets[expert + 1];
  if (begin >= end)
    return;
  const uint32_t count = (uint32_t)(end - begin);
  const uint32_t rows0 = blockIdx.x * kRows;
  const uint32_t blocks = k / 32;
  const uint64_t row_scale_bytes = blocks;
  const uint8_t* packed_expert =
      packed + (uint64_t)expert * packed_expert_bytes;
  const uint8_t* scales_expert = scales + (uint64_t)expert * scale_expert_bytes;
  const uint32_t r = tid >> 1, half = tid & 1;
  const uint8_t* rp_c = packed_expert + (uint64_t)(rows0 + r) * (k / 2);
  const uint32_t wr = wave * 16;
  for (uint32_t tbase = 0; tbase < count; tbase += kTokens) {
    const uint32_t tcount = min(kTokens, count - tbase);
    const uint32_t frags = (tcount + 15) / 16;
    f16_acc acc[kTokFrags];
#pragma unroll
    for (uint32_t f = 0; f < kTokFrags; f++)
      acc[f] = f16_acc{};
    uint32_t x_ptrs[kTokFrags], x_offs[kTokFrags];
    bool x_valid[kTokFrags];
#pragma unroll
    for (uint32_t p = 0; p < kTokFrags; p++) {
      const uint32_t tt = tid / 16 + p * 16;
      const uint32_t cc = (tid % 16) * 4;
      x_valid[p] = tt < tcount;
      x_offs[p] = tt * kPitch + cc;
      uint32_t src = 0;
      if (x_valid[p])
        src = (uint32_t)sorted_slots[begin + tbase + tt] / x_div;
      x_ptrs[p] = src;
    }
    for (uint32_t kb_base = 0; kb_base < k; kb_base += 512) {
      const uint32_t base_block = kb_base >> 5;
      const uint32_t chunk_blocks = min(16u, blocks - base_block);
      for (uint32_t q = tid; q < kRows * 2; q += 256) {
        const uint32_t lr = q >> 1;
        const uint32_t hc = (q & 1) * 8;
        if (hc + 8 <= chunk_blocks) {
          const uint2 val = *reinterpret_cast<const uint2*>(
              scales_expert + (uint64_t)(rows0 + lr) * row_scale_bytes +
              base_block + hc);
          *reinterpret_cast<uint2*>(&scale_sh[lr * 16 + hc]) = val;
        } else {
          uint8_t* dst = &scale_sh[lr * 16 + hc];
          for (uint32_t j = 0; j < 8; j++)
            dst[j] =
                hc + j < chunk_blocks
                    ? scales_expert[(uint64_t)(rows0 + lr) * row_scale_bytes +
                                    base_block + hc + j]
                    : 0;
        }
      }
      __syncthreads();
      for (uint32_t kb = kb_base; kb < kb_base + chunk_blocks * 32; kb += 64) {
        const uint32_t block = (kb >> 5) + half;
        const float sf = mxfp4_scale(scale_sh[r * 16 + (block - base_block)]);
        const uint16_t sh = f32_to_f16_bits(sf);
        const f16_t scale_h = __builtin_bit_cast(f16_t, sh);
        const uint32_t scale_h2 = (uint32_t)sh | ((uint32_t)sh << 16);
        const uint8_t* cp = rp_c + (uint64_t)(kb >> 1) + half * 16;
        uint32_t outw[16];
#pragma unroll
        for (int i = 0; i < 16; i++) {
          const uint32_t vbits = pair_tbl[cp[i]];
          f16_t __attribute__((ext_vector_type(2))) v = __builtin_bit_cast(
              f16_t __attribute__((ext_vector_type(2))), vbits);
          const f16_t __attribute__((ext_vector_type(2))) s =
              __builtin_bit_cast(f16_t __attribute__((ext_vector_type(2))),
                                 scale_h2);
          v = v * s;
          outw[i] = __builtin_bit_cast(uint32_t, v);
        }
        (void)scale_h;
        uint16_t* wdst = &w_sh[r * kPitch + half * 32];
        uint4* dst = reinterpret_cast<uint4*>(wdst);
        dst[0] = make_uint4(outw[0], outw[1], outw[2], outw[3]);
        dst[1] = make_uint4(outw[4], outw[5], outw[6], outw[7]);
        dst[2] = make_uint4(outw[8], outw[9], outw[10], outw[11]);
        dst[3] = make_uint4(outw[12], outw[13], outw[14], outw[15]);
#pragma unroll
        for (uint32_t p = 0; p < kTokFrags; p++) {
          float4 v = make_float4(0, 0, 0, 0);
          if (x_valid[p])
            v = *reinterpret_cast<const float4*>(
                x + (uint64_t)x_ptrs[p] * x_slot + kb + (tid % 16) * 4);
          const float in[4] = {v.x, v.y, v.z, v.w};
          uint16_t hi[4], mid[4];
#pragma unroll
          for (int e = 0; e < 4; e++) {
            hi[e] = f32_to_f16_bits(in[e]);
            mid[e] = f32_to_f16_bits(in[e] - f16_to_f32(hi[e]));
          }
          *reinterpret_cast<uint2*>(&x_sh[0][x_offs[p]]) =
              make_uint2(hi[0] | hi[1] << 16, hi[2] | hi[3] << 16);
          *reinterpret_cast<uint2*>(&x_sh[1][x_offs[p]]) =
              make_uint2(mid[0] | mid[1] << 16, mid[2] | mid[3] << 16);
        }
        __syncthreads();
        f16_acc c[kTokFrags];
#pragma unroll
        for (uint32_t f = 0; f < kTokFrags; f++)
          c[f] = f16_acc{};
#pragma unroll
        for (uint32_t kk = 0; kk < 64; kk += 16) {
          const f16x16 a = f16_fragment(w_sh + wr * kPitch + kk, kPitch, lane);
#pragma unroll
          for (int part = 1; part >= 0; part--) {
            for (uint32_t f = 0; f < frags; f++) {
              const f16x16 b = f16_fragment(x_sh[part] + (f * 16) * kPitch + kk,
                                            kPitch, lane);
              c[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c[f]);
            }
          }
        }
#pragma unroll
        for (uint32_t f = 0; f < kTokFrags; f++)
#pragma unroll
          for (int e = 0; e < 8; e++)
            acc[f][e] += c[f][e];
        __syncthreads();
      }
    }
    const uint32_t lane_tok = lane % 16;
    const uint32_t col_row = wr + lane / 16;
    for (uint32_t f = 0; f < frags; f++) {
      const uint32_t tt = f * 16 + lane_tok;
      if (tt >= tcount)
        continue;
      const int32_t slot = sorted_slots[begin + tbase + tt];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t row = rows0 + col_row + 2 * e;
        y[(uint64_t)slot * m + row] = acc[f][e];
      }
    }
  }
}

extern "C" int nemo_mxfp4_gemv_experts_native_f16(
    const uint8_t* packed, const uint8_t* scales, uint64_t packed_expert_bytes,
    uint64_t scale_expert_bytes, const int32_t* ids, uint32_t slots,
    const float* x, uint32_t x_slot, uint32_t slots_per_x, float* y, uint32_t m,
    uint32_t k) {
  if (slots == 0 || m == 0 || k == 0)
    return 0;
  if (packed == nullptr || scales == nullptr || k % 32 != 0)
    return 1;
  const uint32_t rows_per_block = (kThreads / 32) * 4;
  const dim3 grid((m + rows_per_block - 1) / rows_per_block, slots);
  mxfp4_gemv_experts_native_f16_kernel<<<grid, kThreads>>>(
      packed, scales, packed_expert_bytes, scale_expert_bytes, ids, slots, x,
      x_slot, slots_per_x, y, m, k);
  return launch_ok("mxfp4 experts native f16 gemv");
}

extern "C" int nemo_mxfp4_experts_wmma_f16(
    const uint8_t* packed, const uint8_t* scales, uint64_t packed_expert_bytes,
    uint64_t scale_expert_bytes, const int32_t* offsets,
    const int32_t* sorted_slots, const int32_t* active_experts,
    const uint32_t* active_count, uint32_t slots, const float* x,
    uint32_t x_slot, uint32_t x_div, float* y, uint32_t m, uint32_t k) {
  if (slots == 0 || m == 0 || k == 0 || x_div == 0)
    return 0;
  if (packed == nullptr || scales == nullptr || k % 64 != 0 || m % 128 != 0)
    return 1;
  const dim3 grid(m / 128, std::min<uint32_t>(slots, 512u));
  if (slots <= 8192)
    mxfp4_experts_wmma_f16_kernel<1><<<grid, 256>>>(
        packed, scales, packed_expert_bytes, scale_expert_bytes, offsets,
        sorted_slots, active_experts, active_count, x, x_slot, x_div, y, m, k);
  else
    mxfp4_experts_wmma_f16_kernel<2><<<grid, 256>>>(
        packed, scales, packed_expert_bytes, scale_expert_bytes, offsets,
        sorted_slots, active_experts, active_count, x, x_slot, x_div, y, m, k);
  return launch_ok("mxfp4 experts native f16 wmma");
}

extern "C" int nemo_gguf_experts_wmma(
    int type, const uint8_t* w, uint64_t expert_bytes, const int32_t* offsets,
    const int32_t* sorted_slots, const int32_t* active_experts,
    const uint32_t* active_count, uint32_t slots, const float* x,
    uint32_t x_slot, uint32_t x_div, float* y, uint32_t m, uint32_t k) {
  if (slots == 0 || m == 0 || k == 0 || x_div == 0)
    return 0;
  if (k % 64 != 0 || m % kGgufMoeRows != 0)
    return 1;
  if (type != 39 && k % 256 != 0)
    return 1;
  const dim3 grid(m / kGgufMoeRows, std::min<uint32_t>(slots, 512u));
  const uint32_t frags = slots <= 8192 ? 1 : slots <= 16384 ? 2 : 4;
  auto launch = [&](auto tag) {
    constexpr int F = decltype(tag)::value;
    if (type == 39)
      gguf_experts_wmma_kernel<39, F><<<grid, 256>>>(
          w, expert_bytes, offsets, sorted_slots, active_experts, active_count,
          x, x_slot, x_div, y, m, k);
    else if (type == 16)
      gguf_experts_wmma_kernel<16, F><<<grid, 256>>>(
          w, expert_bytes, offsets, sorted_slots, active_experts, active_count,
          x, x_slot, x_div, y, m, k);
    else if (type == 17)
      gguf_experts_wmma_kernel<17, F><<<grid, 256>>>(
          w, expert_bytes, offsets, sorted_slots, active_experts, active_count,
          x, x_slot, x_div, y, m, k);
    else if (type == 18)
      gguf_experts_wmma_kernel<18, F><<<grid, 256>>>(
          w, expert_bytes, offsets, sorted_slots, active_experts, active_count,
          x, x_slot, x_div, y, m, k);
  };
  using F1 = std::integral_constant<int, 1>;
  using F2 = std::integral_constant<int, 2>;
  using F4 = std::integral_constant<int, 4>;
  if (frags == 1)
    launch(F1{});
  else if (frags == 2)
    launch(F2{});
  else
    launch(F4{});
  if (type != 39 && type != 16 && type != 17 && type != 18)
    return 1;
  return launch_ok("gguf experts wmma");
}

extern "C" int nemo_gguf_experts_grouped(
    int type, const uint8_t* w, uint64_t expert_bytes, const int32_t* offsets,
    const int32_t* sorted_slots, const int32_t* active_experts,
    const uint32_t* active_count, uint32_t slots, const float* x,
    uint32_t x_slot, uint32_t x_div, float* y, uint32_t m, uint32_t k) {
  if (slots == 0 || m == 0 || k == 0 || x_div == 0)
    return 0;
  if (k % 256 != 0 && type != 39)
    return 1;
  if (k % 32 != 0)
    return 1;
  const uint32_t rows_per_block = (kThreads / 32) * 4;
  const dim3 grid((m + rows_per_block - 1) / rows_per_block, 512);
  if (type == 39)
    gguf_experts_grouped_kernel<39><<<grid, kThreads>>>(
        w, expert_bytes, offsets, sorted_slots, active_experts, active_count,
        slots, x, x_slot, x_div, y, m, k);
  else if (type == 16)
    gguf_experts_grouped_kernel<16><<<grid, kThreads>>>(
        w, expert_bytes, offsets, sorted_slots, active_experts, active_count,
        slots, x, x_slot, x_div, y, m, k);
  else if (type == 17)
    gguf_experts_grouped_kernel<17><<<grid, kThreads>>>(
        w, expert_bytes, offsets, sorted_slots, active_experts, active_count,
        slots, x, x_slot, x_div, y, m, k);
  else if (type == 18)
    gguf_experts_grouped_kernel<18><<<grid, kThreads>>>(
        w, expert_bytes, offsets, sorted_slots, active_experts, active_count,
        slots, x, x_slot, x_div, y, m, k);
  else
    return 1;
  return launch_ok("gguf experts grouped");
}

// ---- Packed Q8_0 GGUF dense projections -----------------------------------
// The loader repacks Gguf Q8_0 into int8 rows [rows][ldq] and F16 block
// scales [rows][k/32]. Values are exact; the matrix-core kernels use the
// same arithmetic contract as nemochonk_nano's register-weight prefill.
using q8h16 = _Float16 __attribute__((ext_vector_type(16)));
using q8h16_a16 = _Float16 __attribute__((ext_vector_type(16), aligned(16)));
using q8h4 = _Float16 __attribute__((ext_vector_type(4)));
using q8f8 = float __attribute__((ext_vector_type(8)));
using q8u8 = unsigned __attribute__((ext_vector_type(8)));

__device__ __forceinline__ q8f8 q8_wmma(q8h16 a, q8h16 b, q8f8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ void q8_lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ q8h16 q8_to_half(uint4 q) {
  const unsigned w[4] = {q.x ^ 0x80808080u, q.y ^ 0x80808080u,
                         q.z ^ 0x80808080u, q.w ^ 0x80808080u};
  q8u8 r;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r[2 * i] = __builtin_amdgcn_perm(0x64646464u, w[i], 0x04010400u);
    r[2 * i + 1] = __builtin_amdgcn_perm(0x64646464u, w[i], 0x04030402u);
  }
  return __builtin_bit_cast(q8h16, r) - static_cast<_Float16>(1152.0f);
}

template<int TMW, int TN, int NW, int NA, bool kExact>
__global__ __launch_bounds__(NW * 32) void matmul_f32_regw_kernel(
    const float* __restrict__ w, const float* __restrict__ x, int ldx,
    float* __restrict__ y, int ldy, int rows, int n, int k) {
  constexpr int kKc = 64, kStride = kKc + 8;
  constexpr int kThreads = NW * 32;
  constexpr int kBm = 16 * TMW, kBn = NW * 16 * TN;
  constexpr int kPf = kBm * kKc / 4 / kThreads;
  static_assert(kBm * kKc / 4 % kThreads == 0, "activation stage split");
  __shared__ __attribute__((aligned(16))) _Float16 lds[2][kBm * kStride];
  const int t0 = blockIdx.x * kBm;
  const int r0 = blockIdx.y * kBn;
  const int count = min(kBm, rows - t0);
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const int ln = lane & 15, hi = lane >> 4;
  const int nc = k / kKc;
  unsigned xs[kPf];
  int aofs[kPf];
#pragma unroll
  for (int p = 0; p < kPf; ++p) {
    const int f = tid + p * kThreads;
    const int lr = f / (kKc / 4), c4 = f % (kKc / 4);
    xs[p] = static_cast<unsigned>(t0 + min(lr, count - 1)) * ldx + c4 * 4;
    aofs[p] = lr * kStride + c4 * 4;
  }
  const float* wrow[TN];
#pragma unroll
  for (int j = 0; j < TN; ++j) {
    const int row = min(r0 + (wave * TN + j) * 16 + ln, n - 1);
    wrow[j] = w + static_cast<std::size_t>(row) * k;
  }
  struct WB {
    float4 q[TN][8];
  };
  const auto load_w = [&](int b, WB& wb) {
    b = min(b, k / 32 - 1);
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const float4* q = reinterpret_cast<const float4*>(wrow[j] + b * 32);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        wb.q[j][i] = q[i];
    }
  };
  float4 av[kPf];
  const auto load_a = [&](int c) {
    c = min(c, nc - 1);
#pragma unroll
    for (int p = 0; p < kPf; ++p)
      av[p] = *reinterpret_cast<const float4*>(x + xs[p] + c * kKc);
  };
  const auto store_a = [&](int buf) {
#pragma unroll
    for (int p = 0; p < kPf; ++p) {
      q8h4 h{static_cast<_Float16>(av[p].x), static_cast<_Float16>(av[p].y),
             static_cast<_Float16>(av[p].z), static_cast<_Float16>(av[p].w)};
      *reinterpret_cast<q8h4*>(&lds[buf][aofs[p]]) = h;
    }
  };
  q8f8 acc[NA][TN];
#pragma unroll
  for (int m = 0; m < NA; ++m)
#pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[m][j] = q8f8{0, 0, 0, 0, 0, 0, 0, 0};
  q8f8 zero = q8f8{0, 0, 0, 0, 0, 0, 0, 0};
  asm volatile("" : "+v"(zero));
  const auto block = [&](int buf, int kk, const WB& wb) {
    struct QFrag {
      q8h16 v;
    };
    QFrag hi0[TN], lo0[TN], hi1[TN], lo1[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const float* f = reinterpret_cast<const float*>(wb.q[j]);
      q8h16 h, l;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        h[i] = static_cast<_Float16>(f[i]);
        if constexpr (!kExact)
          l[i] = static_cast<_Float16>(f[i] - static_cast<float>(h[i]));
      }
      hi0[j].v = h;
      if constexpr (!kExact)
        lo0[j].v = l;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        h[i] = static_cast<_Float16>(f[16 + i]);
        if constexpr (!kExact)
          l[i] = static_cast<_Float16>(f[16 + i] - static_cast<float>(h[i]));
      }
      hi1[j].v = h;
      if constexpr (!kExact)
        lo1[j].v = l;
    }
    constexpr int kG = NA % 2 == 0 ? 2 : 1;
#pragma unroll
    for (int m0 = 0; m0 < NA; m0 += kG) {
      QFrag a0[kG], a1[kG];
#pragma unroll
      for (int u = 0; u < kG; ++u) {
        const _Float16* ap = &lds[buf][((m0 + u) * 16 + ln) * kStride + kk];
        a0[u].v = *reinterpret_cast<const q8h16_a16*>(ap);
        a1[u].v = *reinterpret_cast<const q8h16_a16*>(ap + 16);
      }
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        q8f8 t[kG];
#pragma unroll
        for (int u = 0; u < kG; ++u)
          t[u] = q8_wmma(a0[u].v, hi0[j].v, zero);
        if constexpr (!kExact) {
#pragma unroll
          for (int u = 0; u < kG; ++u)
            t[u] = q8_wmma(a0[u].v, lo0[j].v, t[u]);
        }
#pragma unroll
        for (int u = 0; u < kG; ++u)
          t[u] = q8_wmma(a1[u].v, hi1[j].v, t[u]);
        if constexpr (!kExact) {
#pragma unroll
          for (int u = 0; u < kG; ++u)
            t[u] = q8_wmma(a1[u].v, lo1[j].v, t[u]);
        }
#pragma unroll
        for (int u = 0; u < kG; ++u)
#pragma unroll
          for (int e = 0; e < 8; ++e)
            acc[m0 + u][j][e] += t[u][e];
      }
    }
  };
  WB w0, w1;
  load_w(0, w0);
  load_w(1, w1);
  load_a(0);
  store_a(0);
  q8_lds_barrier();
  for (int c = 0; c < nc; ++c) {
    load_a(c + 1);
    block(c & 1, 0, w0);
    load_w(2 * c + 2, w0);
    block(c & 1, 32, w1);
    load_w(2 * c + 3, w1);
    store_a((c + 1) & 1);
    q8_lds_barrier();
  }
#pragma unroll
  for (int m = 0; m < NA; ++m) {
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = r0 + (wave * TN + j) * 16 + ln;
      if (col >= n)
        continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int tl = m * 16 + 2 * e + hi;
        if (tl >= count)
          continue;
        y[static_cast<std::size_t>(t0 + tl) * ldy + col] = acc[m][j][e];
      }
    }
  }
}

template<bool kExact>
int matmul_f32_wmma_impl(const float* w, const float* x, float* out,
                         uint32_t rows, uint32_t k, uint32_t n) {
  auto launch = [&](auto tmw_tag, auto nw_tag) {
    constexpr int TMW = decltype(tmw_tag)::value;
    constexpr int NW = decltype(nw_tag)::value;
    constexpr int TN = 1;
    const uint32_t tok_tiles = (n + 16 * TMW - 1) / (16 * TMW);
    const uint32_t row_tiles = (rows + NW * 16 - 1) / (NW * 16);
    const dim3 grid(tok_tiles, row_tiles);
    matmul_f32_regw_kernel<TMW, TN, NW, TMW, kExact><<<grid, NW * 32>>>(
        w, x, static_cast<int>(k), out, static_cast<int>(rows),
        static_cast<int>(n), static_cast<int>(rows), static_cast<int>(k));
  };
  using I1 = std::integral_constant<int, 1>;
  using I2 = std::integral_constant<int, 2>;
  using I4 = std::integral_constant<int, 4>;
  using I8 = std::integral_constant<int, 8>;
  using N2 = std::integral_constant<int, 2>;
  using N4 = std::integral_constant<int, 4>;
  using N8 = std::integral_constant<int, 8>;
  using N16 = std::integral_constant<int, 16>;
  struct Shape {
    int tmw;
    int nw;
    uint32_t blocks;
  };
  const auto blocks_for = [&](uint32_t bm, uint32_t bn) {
    return ((n + bm - 1) / bm) * ((rows + bn - 1) / bn);
  };
  const Shape shapes[] = {
      {8, 16, blocks_for(128, 256)}, {4, 16, blocks_for(64, 256)},
      {2, 16, blocks_for(32, 256)},  {4, 8, blocks_for(64, 128)},
      {2, 8, blocks_for(32, 128)},   {1, 8, blocks_for(16, 128)},
      {1, 4, blocks_for(16, 64)},    {1, 2, blocks_for(16, 32)},
  };
  int want_tmw = 0, want_nw = 0;
  if (const char* env = std::getenv("NEMO_F32_TILE")) {
    if (std::sscanf(env, "%d,%d", &want_tmw, &want_nw) == 2) {
      auto run = [&]() {
        if (want_tmw == 8 && want_nw == 16)
          launch(I8{}, N16{});
        else if (want_tmw == 4 && want_nw == 16)
          launch(I4{}, N16{});
        else if (want_tmw == 4 && want_nw == 8)
          launch(I4{}, N8{});
        else if (want_tmw == 2 && want_nw == 16)
          launch(I2{}, N16{});
        else if (want_tmw == 2 && want_nw == 8)
          launch(I2{}, N8{});
        else if (want_tmw == 1 && want_nw == 8)
          launch(I1{}, N8{});
        else if (want_tmw == 1 && want_nw == 4)
          launch(I1{}, N4{});
        else if (want_tmw == 1 && want_nw == 2)
          launch(I1{}, N2{});
        else
          return false;
        return true;
      };
      if (run())
        return launch_ok("f32 regw");
    }
  }
  const Shape* pick = &shapes[7];
  for (const auto& cfg : shapes) {
    if (cfg.blocks >= 80) {
      pick = &cfg;
      break;
    }
  }
  if (rows < 256) {
    const Shape* best = nullptr;
    for (const auto& cfg : shapes) {
      const uint32_t bn = (uint32_t)cfg.nw * 16;
      const uint32_t row_tiles = (rows + bn - 1) / bn;
      if (cfg.blocks < 32 || row_tiles * bn > 2 * rows)
        continue;
      if (best == nullptr || cfg.tmw > best->tmw ||
          (cfg.tmw == best->tmw && cfg.nw < best->nw))
        best = &cfg;
    }
    if (best != nullptr)
      pick = best;
  }
  if (pick->tmw == 8)
    launch(I8{}, N16{});
  else if (pick->tmw == 4) {
    if (pick->nw == 16)
      launch(I4{}, N16{});
    else
      launch(I4{}, N8{});
  } else if (pick->tmw == 2) {
    if (pick->nw == 16)
      launch(I2{}, N16{});
    else
      launch(I2{}, N8{});
  } else {
    if (pick->nw == 8)
      launch(I1{}, N8{});
    else if (pick->nw == 4)
      launch(I1{}, N4{});
    else
      launch(I1{}, N2{});
  }
  return launch_ok("f32 regw");
}

extern "C" int nemo_matmul_f32_wmma(const float* w, const float* x, float* out,
                                    uint32_t rows, uint32_t k, uint32_t n) {
  return matmul_f32_wmma_impl<false>(w, x, out, rows, k, n);
}
extern "C" int nemo_matmul_f32_exact(const float* w, const float* x, float* out,
                                     uint32_t rows, uint32_t k, uint32_t n) {
  return matmul_f32_wmma_impl<true>(w, x, out, rows, k, n);
}

__global__ __launch_bounds__(256) void matmul_q8_packed_rows4_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ d,
    uint32_t ldq, const float* __restrict__ x, float* __restrict__ out,
    uint32_t rows, uint32_t k) {
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t row_base = (blockIdx.x * (blockDim.x / warpSize) + warp) * 4;
  if (row_base >= rows)
    return;
  const uint32_t row_count = min(4u, rows - row_base);
  const uint32_t blocks = k / 32;
  const uint8_t* rp[4];
  const uint16_t* dp[4];
#pragma unroll
  for (uint32_t r = 0; r < 4; r++)
    if (r < row_count) {
      rp[r] = qs + (uint64_t)(row_base + r) * ldq;
      dp[r] = d + (uint64_t)(row_base + r) * blocks;
    }
  float acc[4] = {};
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    const float* xb = x + (uint64_t)b * 32;
    float xv[32];
#pragma unroll
    for (uint32_t j = 0; j < 32; j++)
      xv[j] = xb[j];
#pragma unroll
    for (uint32_t r = 0; r < 4; r++) {
      if (r >= row_count)
        continue;
      const uint4 lo =
          *reinterpret_cast<const uint4*>(rp[r] + (uint64_t)b * 32);
      const uint4 hi =
          *reinterpret_cast<const uint4*>(rp[r] + (uint64_t)b * 32 + 16);
      const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w,
                                 hi.x, hi.y, hi.z, hi.w};
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; w++) {
        const uint32_t word = words[w];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float qv =
              (float)static_cast<std::int8_t>((word >> (8 * j)) & 0xffu);
          sum += qv * xv[w * 4 + j];
        }
      }
      acc[r] += f16_to_f32(dp[r][b]) * sum;
    }
  }
#pragma unroll
  for (uint32_t r = 0; r < 4; r++) {
    if (r >= row_count)
      continue;
    acc[r] = warp_sum(acc[r]);
    if (lane == 0)
      out[row_base + r] = acc[r];
  }
}

template<uint32_t kTT>
__global__ __launch_bounds__(256) void matmul_q8_packed_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ d,
    uint32_t ldq, const float* __restrict__ x, float* __restrict__ out,
    uint32_t rows, uint32_t k, uint32_t n) {
  const uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= rows)
    return;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t t0 = blockIdx.y * kTT;
  const uint32_t tn = min(kTT, n - t0);
  const uint32_t blocks = k / 32;
  const uint8_t* rp = qs + (uint64_t)row * ldq;
  const uint16_t* dp = d + (uint64_t)row * blocks;
  float acc[kTT] = {};
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    const uint4 lo = *reinterpret_cast<const uint4*>(rp + (uint64_t)b * 32);
    const uint4 hi =
        *reinterpret_cast<const uint4*>(rp + (uint64_t)b * 32 + 16);
    const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    float sc = f16_to_f32(dp[b]);
#pragma unroll
    for (uint32_t t = 0; t < kTT; t++) {
      if (t >= tn)
        continue;
      const float* xb = x + (uint64_t)(t0 + t) * k + (uint64_t)b * 32;
      float4 xf[8];
#pragma unroll
      for (int i = 0; i < 8; i++)
        xf[i] = *reinterpret_cast<const float4*>(xb + 4 * i);
      const float xv[32] = {
          xf[0].x, xf[0].y, xf[0].z, xf[0].w, xf[1].x, xf[1].y, xf[1].z,
          xf[1].w, xf[2].x, xf[2].y, xf[2].z, xf[2].w, xf[3].x, xf[3].y,
          xf[3].z, xf[3].w, xf[4].x, xf[4].y, xf[4].z, xf[4].w, xf[5].x,
          xf[5].y, xf[5].z, xf[5].w, xf[6].x, xf[6].y, xf[6].z, xf[6].w,
          xf[7].x, xf[7].y, xf[7].z, xf[7].w};
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; w++) {
        const uint32_t word = words[w];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float qv =
              (float)static_cast<std::int8_t>((word >> (8 * j)) & 0xffu);
          sum = __fmaf_rn(qv, xv[w * 4 + j], sum);
        }
      }
      acc[t] += sc * sum;
    }
  }
#pragma unroll
  for (uint32_t t = 0; t < kTT; t++) {
    if (t >= tn)
      continue;
    acc[t] = warp_sum(acc[t]);
    if (lane == 0)
      out[(uint64_t)(t0 + t) * rows + row] = acc[t];
  }
}

template<uint32_t kTT, uint32_t kRows>
__global__ __launch_bounds__(256) void matmul_q8_packed_rowsN_tokens_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ d,
    uint32_t ldq, const float* __restrict__ x, float* __restrict__ out,
    uint32_t rows, uint32_t k, uint32_t n) {
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t row_base = (blockIdx.x * 8 + warp) * kRows;
  const uint32_t t0 = blockIdx.y * kTT;
  const uint32_t tn = min(kTT, n - t0);
  const uint32_t blocks = k / 32;
  const uint8_t* rp[kRows];
  const uint16_t* dp[kRows];
  uint32_t row_ok[kRows];
#pragma unroll
  for (uint32_t r = 0; r < kRows; r++) {
    const uint32_t row = min(row_base + r, rows - 1);
    row_ok[r] = row_base + r < rows;
    rp[r] = qs + (uint64_t)row * ldq;
    dp[r] = d + (uint64_t)row * blocks;
  }
  float acc[kRows][kTT] = {};
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    uint4 lo[kRows], hi[kRows];
    float sc[kRows];
#pragma unroll
    for (uint32_t r = 0; r < kRows; r++) {
      lo[r] = *reinterpret_cast<const uint4*>(rp[r] + (uint64_t)b * 32);
      hi[r] = *reinterpret_cast<const uint4*>(rp[r] + (uint64_t)b * 32 + 16);
      sc[r] = f16_to_f32(dp[r][b]);
    }
#pragma unroll
    for (uint32_t t = 0; t < kTT; t++) {
      if (t >= tn)
        continue;
      const float* xb = x + (uint64_t)(t0 + t) * k + (uint64_t)b * 32;
      float4 xf[8];
#pragma unroll
      for (int i = 0; i < 8; i++)
        xf[i] = *reinterpret_cast<const float4*>(xb + 4 * i);
      const float xv[32] = {
          xf[0].x, xf[0].y, xf[0].z, xf[0].w, xf[1].x, xf[1].y, xf[1].z,
          xf[1].w, xf[2].x, xf[2].y, xf[2].z, xf[2].w, xf[3].x, xf[3].y,
          xf[3].z, xf[3].w, xf[4].x, xf[4].y, xf[4].z, xf[4].w, xf[5].x,
          xf[5].y, xf[5].z, xf[5].w, xf[6].x, xf[6].y, xf[6].z, xf[6].w,
          xf[7].x, xf[7].y, xf[7].z, xf[7].w};
#pragma unroll
      for (uint32_t r = 0; r < kRows; r++) {
        const uint32_t words[8] = {lo[r].x, lo[r].y, lo[r].z, lo[r].w,
                                   hi[r].x, hi[r].y, hi[r].z, hi[r].w};
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; w++) {
          const uint32_t word = words[w];
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const float qv =
                (float)static_cast<std::int8_t>((word >> (8 * j)) & 0xffu);
            sum = __fmaf_rn(qv, xv[w * 4 + j], sum);
          }
        }
        acc[r][t] += sc[r] * sum;
      }
    }
  }
#pragma unroll
  for (uint32_t r = 0; r < kRows; r++) {
    if (!row_ok[r])
      continue;
#pragma unroll
    for (uint32_t t = 0; t < kTT; t++) {
      if (t >= tn)
        continue;
      const float v = warp_sum(acc[r][t]);
      if (lane == 0)
        out[(uint64_t)(t0 + t) * rows + row_base + r] = v;
    }
  }
}

// Fused decode GEMV for the pre-fused GDP projection matrix
// [q(3072), k(9216), v(4608), gate(1536), alpha(24), beta(72)].
// Every output row uses the same per-row arithmetic order as the separate
// packed Q8 GEMV kernels, so outputs are bit-identical.
template<uint32_t kTT, uint32_t kRows>
__global__ __launch_bounds__(256) void matmul_q8_packed_gdp_tokens_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ d,
    uint32_t ldq, const float* __restrict__ x, uint32_t n,
    float* __restrict__ out_q, float* __restrict__ out_k,
    float* __restrict__ out_v, float* __restrict__ out_gate,
    float* __restrict__ out_alpha, float* __restrict__ out_beta) {
  constexpr uint32_t kRowsTotal = 18528;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t row_base = (blockIdx.x * 8 + warp) * kRows;
  const uint32_t t0 = blockIdx.y * kTT;
  const uint32_t tn = min(kTT, n - t0);
  const uint32_t blocks = 96;  // 3072 / 32
  const uint8_t* rp[kRows];
  const uint16_t* dp[kRows];
  float* op[kRows];
  uint32_t old[kRows];
  uint32_t oloc[kRows];
  bool row_ok[kRows];
#pragma unroll
  for (uint32_t r = 0; r < kRows; r++) {
    const uint32_t row = min(row_base + r, kRowsTotal - 1);
    row_ok[r] = row_base + r < kRowsTotal;
    rp[r] = qs + (uint64_t)row * ldq;
    dp[r] = d + (uint64_t)row * blocks;
    if (row < 3072) {
      op[r] = out_q;
      old[r] = 3072;
      oloc[r] = row;
    } else if (row < 12288) {
      op[r] = out_k;
      old[r] = 9216;
      oloc[r] = row - 3072;
    } else if (row < 16896) {
      op[r] = out_v;
      old[r] = 4608;
      oloc[r] = row - 12288;
    } else if (row < 18432) {
      op[r] = out_gate;
      old[r] = 1536;
      oloc[r] = row - 16896;
    } else if (row < 18456) {
      op[r] = out_alpha;
      old[r] = 24;
      oloc[r] = row - 18432;
    } else {
      op[r] = out_beta;
      old[r] = 72;
      oloc[r] = row - 18456;
    }
  }
  float acc[kRows][kTT] = {};
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    uint4 lo[kRows], hi[kRows];
    float sc[kRows];
#pragma unroll
    for (uint32_t r = 0; r < kRows; r++) {
      lo[r] = *reinterpret_cast<const uint4*>(rp[r] + (uint64_t)b * 32);
      hi[r] = *reinterpret_cast<const uint4*>(rp[r] + (uint64_t)b * 32 + 16);
      sc[r] = f16_to_f32(dp[r][b]);
    }
#pragma unroll
    for (uint32_t t = 0; t < kTT; t++) {
      if (t >= tn)
        continue;
      const float* xb = x + (uint64_t)(t0 + t) * 3072 + (uint64_t)b * 32;
      float4 xf[8];
#pragma unroll
      for (int i = 0; i < 8; i++)
        xf[i] = *reinterpret_cast<const float4*>(xb + 4 * i);
      const float xv[32] = {
          xf[0].x, xf[0].y, xf[0].z, xf[0].w, xf[1].x, xf[1].y, xf[1].z,
          xf[1].w, xf[2].x, xf[2].y, xf[2].z, xf[2].w, xf[3].x, xf[3].y,
          xf[3].z, xf[3].w, xf[4].x, xf[4].y, xf[4].z, xf[4].w, xf[5].x,
          xf[5].y, xf[5].z, xf[5].w, xf[6].x, xf[6].y, xf[6].z, xf[6].w,
          xf[7].x, xf[7].y, xf[7].z, xf[7].w};
#pragma unroll
      for (uint32_t r = 0; r < kRows; r++) {
        const uint32_t words[8] = {lo[r].x, lo[r].y, lo[r].z, lo[r].w,
                                   hi[r].x, hi[r].y, hi[r].z, hi[r].w};
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; w++) {
          const uint32_t word = words[w];
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const float qv =
                (float)static_cast<std::int8_t>((word >> (8 * j)) & 0xffu);
            sum = __fmaf_rn(qv, xv[w * 4 + j], sum);
          }
        }
        acc[r][t] += sc[r] * sum;
      }
    }
  }
#pragma unroll
  for (uint32_t r = 0; r < kRows; r++) {
    if (!row_ok[r])
      continue;
#pragma unroll
    for (uint32_t t = 0; t < kTT; t++) {
      if (t >= tn)
        continue;
      const float v = warp_sum(acc[r][t]);
      if (lane == 0)
        op[r][(uint64_t)(t0 + t) * old[r] + oloc[r]] = v;
    }
  }
}

template<uint32_t kTT, uint32_t kRows>
__global__ __launch_bounds__(256) void matmul_q8_packed_attn_tokens_kernel(
    const uint8_t* __restrict__ qs0, const uint16_t* __restrict__ d0,
    float* __restrict__ out0, uint32_t rows0, const uint8_t* __restrict__ qs1,
    const uint16_t* __restrict__ d1, float* __restrict__ out1, uint32_t rows1,
    const uint8_t* __restrict__ qs2, const uint16_t* __restrict__ d2,
    float* __restrict__ out2, uint32_t rows2, const uint8_t* __restrict__ qs3,
    const uint16_t* __restrict__ d3, float* __restrict__ out3, uint32_t rows3,
    const uint8_t* __restrict__ qs4, const uint16_t* __restrict__ d4,
    float* __restrict__ out4, uint32_t rows4, uint32_t ldq,
    const float* __restrict__ x, uint32_t n) {
  const uint32_t total = rows0 + rows1 + rows2 + rows3 + rows4;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t row_base = (blockIdx.x * 8 + warp) * kRows;
  const uint32_t t0 = blockIdx.y * kTT;
  const uint32_t tn = min(kTT, n - t0);
  const uint32_t blocks = 96;
  const uint8_t* rp[kRows];
  const uint16_t* dp[kRows];
  float* op[kRows];
  uint32_t old[kRows];
  uint32_t oloc[kRows];
  bool row_ok[kRows];
#pragma unroll
  for (uint32_t r = 0; r < kRows; r++) {
    const uint32_t row = min(row_base + r, total - 1);
    row_ok[r] = row_base + r < total;
    const uint8_t* qs = nullptr;
    const uint16_t* d = nullptr;
    float* out = nullptr;
    uint32_t ld = 0;
    uint32_t local = 0;
    if (row < rows0) {
      qs = qs0;
      d = d0;
      out = out0;
      ld = rows0;
      local = row;
    } else if (row < rows0 + rows1) {
      qs = qs1;
      d = d1;
      out = out1;
      ld = rows1;
      local = row - rows0;
    } else if (row < rows0 + rows1 + rows2) {
      qs = qs2;
      d = d2;
      out = out2;
      ld = rows2;
      local = row - rows0 - rows1;
    } else if (row < rows0 + rows1 + rows2 + rows3) {
      qs = qs3;
      d = d3;
      out = out3;
      ld = rows3;
      local = row - rows0 - rows1 - rows2;
    } else {
      qs = qs4;
      d = d4;
      out = out4;
      ld = rows4;
      local = row - rows0 - rows1 - rows2 - rows3;
    }
    rp[r] = qs + (uint64_t)local * ldq;
    dp[r] = d + (uint64_t)local * blocks;
    op[r] = out;
    old[r] = ld;
    oloc[r] = local;
  }
  float acc[kRows][kTT] = {};
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    uint4 lo[kRows], hi[kRows];
    float sc[kRows];
#pragma unroll
    for (uint32_t r = 0; r < kRows; r++) {
      const uint32_t row = min(row_base + r, total - 1);
      (void)row;
      lo[r] = *reinterpret_cast<const uint4*>(rp[r] + (uint64_t)b * 32);
      hi[r] = *reinterpret_cast<const uint4*>(rp[r] + (uint64_t)b * 32 + 16);
      sc[r] = f16_to_f32(dp[r][b]);
    }
#pragma unroll
    for (uint32_t t = 0; t < kTT; t++) {
      if (t >= tn)
        continue;
      const float* xb = x + (uint64_t)(t0 + t) * 3072 + (uint64_t)b * 32;
      float4 xf[8];
#pragma unroll
      for (int i = 0; i < 8; i++)
        xf[i] = *reinterpret_cast<const float4*>(xb + 4 * i);
      const float xv[32] = {
          xf[0].x, xf[0].y, xf[0].z, xf[0].w, xf[1].x, xf[1].y, xf[1].z,
          xf[1].w, xf[2].x, xf[2].y, xf[2].z, xf[2].w, xf[3].x, xf[3].y,
          xf[3].z, xf[3].w, xf[4].x, xf[4].y, xf[4].z, xf[4].w, xf[5].x,
          xf[5].y, xf[5].z, xf[5].w, xf[6].x, xf[6].y, xf[6].z, xf[6].w,
          xf[7].x, xf[7].y, xf[7].z, xf[7].w};
#pragma unroll
      for (uint32_t r = 0; r < kRows; r++) {
        const uint32_t words[8] = {lo[r].x, lo[r].y, lo[r].z, lo[r].w,
                                   hi[r].x, hi[r].y, hi[r].z, hi[r].w};
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; w++) {
          const uint32_t word = words[w];
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const float qv =
                (float)static_cast<std::int8_t>((word >> (8 * j)) & 0xffu);
            sum = __fmaf_rn(qv, xv[w * 4 + j], sum);
          }
        }
        acc[r][t] += sc[r] * sum;
      }
    }
  }
#pragma unroll
  for (uint32_t r = 0; r < kRows; r++) {
    if (!row_ok[r])
      continue;
#pragma unroll
    for (uint32_t t = 0; t < kTT; t++) {
      if (t >= tn)
        continue;
      const float v = warp_sum(acc[r][t]);
      if (lane == 0)
        op[r][(uint64_t)(t0 + t) * old[r] + oloc[r]] = v;
    }
  }
}

extern "C" int nemo_matmul_q8_attn_fused_tokens(
    const uint8_t* qs0, const uint16_t* d0, float* out0, uint32_t rows0,
    const uint8_t* qs1, const uint16_t* d1, float* out1, uint32_t rows1,
    const uint8_t* qs2, const uint16_t* d2, float* out2, uint32_t rows2,
    const uint8_t* qs3, const uint16_t* d3, float* out3, uint32_t rows3,
    const uint8_t* qs4, const uint16_t* d4, float* out4, uint32_t rows4,
    uint32_t ldq, const float* x, uint32_t n) {
  if (n == 0 || n >= 32)
    return 1;
  constexpr uint32_t rpb = 256 / 32;
  const uint32_t total = rows0 + rows1 + rows2 + rows3 + rows4;
  if (n == 1) {
    const dim3 g((total + rpb * 4 - 1) / (rpb * 4));
    matmul_q8_packed_attn_tokens_kernel<1, 4><<<g, 256>>>(
        qs0, d0, out0, rows0, qs1, d1, out1, rows1, qs2, d2, out2, rows2, qs3,
        d3, out3, rows3, qs4, d4, out4, rows4, ldq, x, n);
  } else if (n <= 2) {
    const dim3 g((total + rpb * 2 - 1) / (rpb * 2), 1);
    matmul_q8_packed_attn_tokens_kernel<2, 2><<<g, 256>>>(
        qs0, d0, out0, rows0, qs1, d1, out1, rows1, qs2, d2, out2, rows2, qs3,
        d3, out3, rows3, qs4, d4, out4, rows4, ldq, x, n);
  } else if (n <= 4) {
    const dim3 g((total + rpb * 2 - 1) / (rpb * 2), 1);
    matmul_q8_packed_attn_tokens_kernel<4, 2><<<g, 256>>>(
        qs0, d0, out0, rows0, qs1, d1, out1, rows1, qs2, d2, out2, rows2, qs3,
        d3, out3, rows3, qs4, d4, out4, rows4, ldq, x, n);
  } else {
    const dim3 g((total + rpb * 2 - 1) / (rpb * 2), (n + 7) / 8);
    matmul_q8_packed_attn_tokens_kernel<8, 2><<<g, 256>>>(
        qs0, d0, out0, rows0, qs1, d1, out1, rows1, qs2, d2, out2, rows2, qs3,
        d3, out3, rows3, qs4, d4, out4, rows4, ldq, x, n);
  }
  return launch_ok("q8 packed attn fused gemv");
}

extern "C" int nemo_matmul_q8_gdp_fused_tokens(
    const uint8_t* qs, const uint16_t* d, uint32_t ldq, const float* x,
    uint32_t n, float* out_q, float* out_k, float* out_v, float* out_gate,
    float* out_alpha, float* out_beta) {
  if (n == 0 || n >= 32)
    return 1;
  constexpr uint32_t rpb = 256 / 32;
  if (n == 1) {
    const dim3 g((18528 + rpb * 4 - 1) / (rpb * 4));
    matmul_q8_packed_gdp_tokens_kernel<1, 4><<<g, 256>>>(
        qs, d, ldq, x, n, out_q, out_k, out_v, out_gate, out_alpha, out_beta);
  } else if (n <= 2) {
    const dim3 g((18528 + rpb * 2 - 1) / (rpb * 2), 1);
    matmul_q8_packed_gdp_tokens_kernel<2, 2><<<g, 256>>>(
        qs, d, ldq, x, n, out_q, out_k, out_v, out_gate, out_alpha, out_beta);
  } else if (n <= 4) {
    const dim3 g((18528 + rpb * 2 - 1) / (rpb * 2), 1);
    matmul_q8_packed_gdp_tokens_kernel<4, 2><<<g, 256>>>(
        qs, d, ldq, x, n, out_q, out_k, out_v, out_gate, out_alpha, out_beta);
  } else {
    const dim3 g((18528 + rpb * 2 - 1) / (rpb * 2), (n + 7) / 8);
    matmul_q8_packed_gdp_tokens_kernel<8, 2><<<g, 256>>>(
        qs, d, ldq, x, n, out_q, out_k, out_v, out_gate, out_alpha, out_beta);
  }
  return launch_ok("q8 packed gdp fused gemv");
}

template<int TMW, int TN, int NW, int NA, bool kHalfX = false>
__global__ __launch_bounds__(NW * 32) void matmul_q8_packed_regw_kernel(
    const uint8_t* __restrict__ wq, const uint16_t* __restrict__ ws, int ldq,
    const void* __restrict__ xp, int ldx, float* __restrict__ y, int ldy,
    int rows, int n, int k, int swap_xy) {
  constexpr int kKc = 64, kStride = kKc + 8;
  constexpr int kThreads = NW * 32;
  constexpr int kBm = 16 * TMW, kBn = NW * 16 * TN;
  constexpr int kPf = kBm * kKc / 4 / kThreads;
  static_assert(kBm * kKc / 4 % kThreads == 0, "activation stage split");
  __shared__ __attribute__((aligned(16))) _Float16 lds[2][kBm * kStride];
  const int t0 = (swap_xy ? blockIdx.y : blockIdx.x) * kBm;
  const int r0 = (swap_xy ? blockIdx.x : blockIdx.y) * kBn;
  const int count = min(kBm, rows - t0);
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const int ln = lane & 15, hi = lane >> 4;
  const int kb = k / 32, nc = k / kKc;
  unsigned xs[kPf];
  int aofs[kPf];
#pragma unroll
  for (int p = 0; p < kPf; ++p) {
    const int f = tid + p * kThreads;
    const int lr = f / (kKc / 4), c4 = f % (kKc / 4);
    xs[p] = static_cast<unsigned>(t0 + min(lr, count - 1)) * ldx + c4 * 4;
    aofs[p] = lr * kStride + c4 * 4;
  }
  unsigned wr[TN], sr[TN];
#pragma unroll
  for (int j = 0; j < TN; ++j) {
    const unsigned row = min(r0 + (wave * TN + j) * 16 + ln, n - 1);
    wr[j] = row * static_cast<unsigned>(ldq);
    sr[j] = row * static_cast<unsigned>(kb);
  }
  struct WB {
    uint4 q[TN][2];
    unsigned short s[TN];
  };
  const auto load_w = [&](int b, WB& w) {
    b = min(b, kb - 1);
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const uint4* q = reinterpret_cast<const uint4*>(wq + wr[j] + b * 32);
      w.q[j][0] = q[0];
      w.q[j][1] = q[1];
      w.s[j] = ws[sr[j] + b];
    }
  };
  float4 av[kPf];
  q8h4 hv[kPf];
  const float* x = static_cast<const float*>(xp);
  const _Float16* xh = static_cast<const _Float16*>(xp);
  const auto load_a = [&](int c) {
    c = min(c, nc - 1);
#pragma unroll
    for (int p = 0; p < kPf; ++p) {
      if constexpr (kHalfX) {
        hv[p] = *reinterpret_cast<const q8h4*>(xh + xs[p] + c * kKc);
      } else {
        av[p] = *reinterpret_cast<const float4*>(x + xs[p] + c * kKc);
      }
    }
  };
  const auto store_a = [&](int buf) {
#pragma unroll
    for (int p = 0; p < kPf; ++p) {
      if constexpr (kHalfX) {
        *reinterpret_cast<q8h4*>(&lds[buf][aofs[p]]) = hv[p];
      } else {
        q8h4 h;
        h = q8h4{static_cast<_Float16>(av[p].x), static_cast<_Float16>(av[p].y),
                 static_cast<_Float16>(av[p].z),
                 static_cast<_Float16>(av[p].w)};
        *reinterpret_cast<q8h4*>(&lds[buf][aofs[p]]) = h;
      }
    }
  };
  q8f8 acc[NA][TN];
#pragma unroll
  for (int m = 0; m < NA; ++m)
#pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[m][j] = q8f8{0, 0, 0, 0, 0, 0, 0, 0};
  q8f8 zero = q8f8{0, 0, 0, 0, 0, 0, 0, 0};
  asm volatile("" : "+v"(zero));
  const auto block = [&](int buf, int kk, const WB& w) {
    constexpr int kScaleCopies = 4;
    struct QFrag {
      q8h16 v;
    };
    QFrag b0[TN], b1[TN];
    float sc[TN][kScaleCopies];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      b0[j].v = q8_to_half(w.q[j][0]);
      b1[j].v = q8_to_half(w.q[j][1]);
      const float dd = __half2float(__ushort_as_half(w.s[j]));
#pragma unroll
      for (int c = 0; c < kScaleCopies; ++c) {
        sc[j][c] = dd;
        asm volatile("" : "+v"(sc[j][c]));
      }
    }
    constexpr int kG = NA % 2 == 0 ? 2 : 1;
#pragma unroll
    for (int m0 = 0; m0 < NA; m0 += kG) {
      QFrag a0[kG], a1[kG];
#pragma unroll
      for (int u = 0; u < kG; ++u) {
        const _Float16* ap = &lds[buf][((m0 + u) * 16 + ln) * kStride + kk];
        a0[u].v = *reinterpret_cast<const q8h16_a16*>(ap);
        a1[u].v = *reinterpret_cast<const q8h16_a16*>(ap + 16);
      }
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        q8f8 t[kG];
#pragma unroll
        for (int u = 0; u < kG; ++u)
          t[u] = q8_wmma(a0[u].v, b0[j].v, zero);
#pragma unroll
        for (int u = 0; u < kG; ++u)
          t[u] = q8_wmma(a1[u].v, b1[j].v, t[u]);
#pragma unroll
        for (int u = 0; u < kG; ++u)
#pragma unroll
          for (int e = 0; e < 8; ++e)
            acc[m0 + u][j][e] = __builtin_fmaf(sc[j][e % kScaleCopies], t[u][e],
                                               acc[m0 + u][j][e]);
      }
    }
  };
  WB w0, w1;
  load_w(0, w0);
  load_w(1, w1);
  load_a(0);
  store_a(0);
  q8_lds_barrier();
  for (int c = 0; c < nc; ++c) {
    load_a(c + 1);
    block(c & 1, 0, w0);
    load_w(2 * c + 2, w0);
    block(c & 1, 32, w1);
    load_w(2 * c + 3, w1);
    store_a((c + 1) & 1);
    q8_lds_barrier();
  }
#pragma unroll
  for (int m = 0; m < NA; ++m) {
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = r0 + (wave * TN + j) * 16 + ln;
      if (col >= n)
        continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int tl = m * 16 + 2 * e + hi;
        if (tl >= count)
          continue;
        y[static_cast<std::size_t>(t0 + tl) * ldy + col] = acc[m][j][e];
      }
    }
  }
}

__global__ void f32_to_f16_rows_kernel(const float* in, uint16_t* out,
                                       uint64_t count) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    out[i] = f32_to_f16_bits(in[i]);
}
__global__ void f16_to_f32_rows_kernel(const uint16_t* in, float* out,
                                       uint64_t count) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    out[i] = f16_to_f32(in[i]);
}
__global__ void relu_sqr_clamp_f16_kernel(uint16_t* x, uint64_t count,
                                          float limit) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  float v = fmaxf(f16_to_f32(x[i]), 0.0f);
  if (limit > 0.0f)
    v = limit * tanhf(v / limit);
  x[i] = f32_to_f16_bits(v * v);
}
__global__ void iq_build_tiles_kernel(const int32_t* offsets,
                                      const int32_t* active,
                                      const uint32_t* active_count,
                                      uint32_t* n_tiles, int32_t* tiles,
                                      uint32_t tile_slots) {
  const uint32_t idx = blockIdx.x;
  if (idx >= *active_count)
    return;
  const int32_t expert = active[idx];
  const int32_t begin = offsets[expert];
  const int32_t end = offsets[expert + 1];
  for (int32_t t = 0; t < end - begin; t += (int32_t)tile_slots) {
    const uint32_t pos = atomicAdd(n_tiles, 1u);
    if (pos < 2048)
      tiles[pos] = expert | ((t / (int32_t)tile_slots) << 16);
  }
}

extern "C" int nemo_f32_to_f16_rows_stream(const float* in, uint16_t* out,
                                           uint64_t count, void* stream) {
  if (count == 0)
    return 0;
  f32_to_f16_rows_kernel<<<(uint32_t)((count + 255) / 256), 256, 0,
                           reinterpret_cast<hipStream_t>(stream)>>>(in, out,
                                                                    count);
  return launch_ok("f32 to f16 rows");
}
extern "C" int nemo_f32_to_f16_rows(const float* in, uint16_t* out,
                                    uint64_t count) {
  return nemo_f32_to_f16_rows_stream(in, out, count, nullptr);
}
__global__ void f32_to_f16_rows_strided_kernel(const float* __restrict__ in,
                                               uint16_t* __restrict__ out,
                                               uint32_t cols, uint32_t ld,
                                               uint64_t count) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const uint64_t row = i / cols;
  const uint32_t col = (uint32_t)(i % cols);
  out[row * ld + col] = f32_to_f16_bits(in[i]);
}
extern "C" int nemo_f32_to_f16_rows_strided(const float* in, uint16_t* out,
                                            uint64_t rows, uint32_t cols,
                                            uint32_t ld) {
  if (rows == 0 || cols == 0)
    return 0;
  if (in == nullptr || out == nullptr || ld < cols)
    return 1;
  const uint64_t count = rows * cols;
  f32_to_f16_rows_strided_kernel<<<(uint32_t)((count + 255) / 256), 256>>>(
      in, out, cols, ld, count);
  return launch_ok("f32 to f16 strided");
}
extern "C" int nemo_f16_to_f32_rows(const uint16_t* in, float* out,
                                    uint64_t count) {
  if (count == 0)
    return 0;
  f16_to_f32_rows_kernel<<<(uint32_t)((count + 255) / 256), 256>>>(in, out,
                                                                   count);
  return launch_ok("f16 to f32 rows");
}
extern "C" int nemo_relu_sqr_clamp_f16(uint16_t* x, uint64_t count,
                                       float limit) {
  if (count == 0)
    return 0;
  relu_sqr_clamp_f16_kernel<<<(uint32_t)((count + 255) / 256), 256>>>(x, count,
                                                                      limit);
  return launch_ok("relu sqr clamp f16");
}
extern "C" int nemo_iq_build_tiles(const int32_t* offsets,
                                   const int32_t* active,
                                   const uint32_t* active_count,
                                   uint32_t* n_tiles, int32_t* tiles,
                                   uint32_t tile_slots) {
  if (hipMemsetAsync(n_tiles, 0, sizeof(uint32_t), nullptr) != hipSuccess)
    return 1;
  iq_build_tiles_kernel<<<512, 1>>>(offsets, active, active_count, n_tiles,
                                    tiles, tile_slots);
  return launch_ok("iq build tiles");
}
extern "C" int nemo_iq_experts_gemm(
    int type, const uint8_t* w, uint64_t expert_bytes, const int32_t* offsets,
    const int32_t* sorted_slots, const int32_t* tiles, const uint32_t* n_tiles,
    uint32_t slots, const uint16_t* x, uint32_t x_div, uint16_t* y, uint32_t m,
    uint32_t k, int relu, uint32_t tile_slots) {
  if (m == 0 || k == 0 || x_div == 0)
    return 0;
  (void)expert_bytes;
  if (tile_slots != 64 && tile_slots != 96 && tile_slots != 128)
    return 1;
  uint32_t max_tiles = std::min<uint32_t>(
      2048u, std::min<uint32_t>(slots, 512u + slots / tile_slots));
  if (max_tiles == 0)
    max_tiles = 1;
  const bool ok = gufo::models::qwen4exp::rocm::NemoRoutedIqGemm(
      w, type, x, tiles, n_tiles, offsets, sorted_slots, x_div, y, m, k,
      nullptr, max_tiles, relu != 0, tile_slots);
  if (!ok)
    return 1;
  return launch_ok("nemo routed iq");
}

// ---- Attention prefill on the F16 matrix cores (ported native kernel) -----
constexpr int kAttnHeads = 16, kAttnHeadDim = 256, kAttnKeyBlock = 64;
constexpr int kAttnQStride = kAttnHeadDim + 8, kAttnVStride = kAttnKeyBlock + 8;
constexpr int kAttnPStride = kAttnKeyBlock + 8;
struct AttnPrefillLds {
  _Float16 qh[kAttnHeads][kAttnQStride], ql[kAttnHeads][kAttnQStride];
  _Float16 vt[kAttnHeadDim][kAttnVStride];
  union {
    float s[2][kAttnHeads][kAttnKeyBlock];
    struct {
      _Float16 ph[kAttnHeads][kAttnPStride], pl[kAttnHeads][kAttnPStride];
    } p;
  } u;
  float corr[kAttnHeads];
  float l[kAttnHeads];
};
using attn_v16h = _Float16 __attribute__((ext_vector_type(16)));
using attn_v16h_a16 =
    _Float16 __attribute__((ext_vector_type(16), aligned(16)));
using attn_v8f = float __attribute__((ext_vector_type(8)));
using attn_v8u = unsigned __attribute__((ext_vector_type(8)));
__device__ __forceinline__ attn_v8f attn_wmma(attn_v16h a, attn_v16h b,
                                              attn_v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ void attn_lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
__global__ __launch_bounds__(256) void attention_prefill_kernel(
    const float* __restrict__ q, int ldq, const __half* __restrict__ kc,
    const __half* __restrict__ vc, int pos0,
    const std::int32_t* __restrict__ sel, const uint32_t* __restrict__ count,
    int sel_ld, float* __restrict__ out, int ldo) {
  __shared__ __attribute__((aligned(16))) AttnPrefillLds L;
  const int t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const int ln = lane & 15, hi = lane >> 4;
  const int n = sel != nullptr ? static_cast<int>(count[t]) : pos0 + t + 1;
  const std::int32_t* ids =
      sel != nullptr ? sel + static_cast<std::size_t>(t) * sel_ld : nullptr;
  const auto key_of = [&](int j) {
    j = min(j, n - 1);
    return ids != nullptr ? ids[j] : j;
  };
  const auto kh = reinterpret_cast<const _Float16*>(kc);
  const auto vh = reinterpret_cast<const _Float16*>(vc);
  {
    const float* qr = q + static_cast<std::size_t>(t) * ldq;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int f = tid + i * 256;
      const int h = f / (kAttnHeadDim / 4), d = (f % (kAttnHeadDim / 4)) * 4;
      const float4 v =
          *reinterpret_cast<const float4*>(qr + h * kAttnHeadDim + d);
      const float a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const _Float16 x = static_cast<_Float16>(a[c]);
        L.qh[h][d + c] = x;
        L.ql[h][d + c] =
            static_cast<_Float16>((a[c] - static_cast<float>(x)) * 2048.0f);
      }
    }
  }
  const int sh = tid / 16, sk = tid % 16;
  float m_run = -INFINITY, l_run = 0.0f;
  const int kt = wave & 3, dh = wave >> 2;
  attn_v8f o[2] = {attn_v8f{0, 0, 0, 0, 0, 0, 0, 0},
                   attn_v8f{0, 0, 0, 0, 0, 0, 0, 0}};
  attn_v8f ol[2] = {o[0], o[1]};
  const attn_v8f zero = attn_v8f{0, 0, 0, 0, 0, 0, 0, 0};
  const int nb = (n + kAttnKeyBlock - 1) / kAttnKeyBlock;
  attn_lds_barrier();
  for (int b = 0; b < nb; ++b) {
    const int j0 = b * kAttnKeyBlock;
    uint4 va[2][2][2];
    int vkp[2], vdc[2];
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int item = tid + it * 256;
      vkp[it] = item % (kAttnKeyBlock / 2);
      vdc[it] = item / (kAttnKeyBlock / 2);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const uint4* src = reinterpret_cast<const uint4*>(
            vh +
            static_cast<std::size_t>(key_of(j0 + 2 * vkp[it] + r)) *
                kAttnHeadDim +
            vdc[it] * 16);
        va[it][r][0] = src[0];
        va[it][r][1] = src[1];
      }
    }
    {
      const _Float16* kr =
          kh +
          static_cast<std::size_t>(key_of(j0 + kt * 16 + ln)) * kAttnHeadDim +
          dh * 128;
      attn_v16h kb[8];
#pragma unroll
      for (int st = 0; st < 8; ++st)
        kb[st] = *reinterpret_cast<const attn_v16h_a16*>(kr + st * 16);
      attn_v8f acc = zero, accl = zero;
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int d = dh * 128 + st * 16;
        const attn_v16h a =
            *reinterpret_cast<const attn_v16h_a16*>(&L.qh[ln][d]);
        acc = attn_wmma(a, kb[st], acc);
        const attn_v16h al =
            *reinterpret_cast<const attn_v16h_a16*>(&L.ql[ln][d]);
        accl = attn_wmma(al, kb[st], accl);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e)
        L.u.s[dh][2 * e + hi][kt * 16 + ln] =
            acc[e] + accl[e] * (1.0f / 2048.0f);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const attn_v16h v0 = __builtin_bit_cast(
          attn_v16h, (attn_v8u{va[it][0][0].x, va[it][0][0].y, va[it][0][0].z,
                               va[it][0][0].w, va[it][0][1].x, va[it][0][1].y,
                               va[it][0][1].z, va[it][0][1].w}));
      const attn_v16h v1 = __builtin_bit_cast(
          attn_v16h, (attn_v8u{va[it][1][0].x, va[it][1][0].y, va[it][1][0].z,
                               va[it][1][0].w, va[it][1][1].x, va[it][1][1].y,
                               va[it][1][1].z, va[it][1][1].w}));
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        using h2 = _Float16 __attribute__((ext_vector_type(2)));
        *reinterpret_cast<h2*>(&L.vt[vdc[it] * 16 + i][2 * vkp[it]]) =
            h2{v0[i], v1[i]};
      }
    }
    attn_lds_barrier();
    float sv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int kk = sk * 4 + c;
      const float v = (L.u.s[0][sh][kk] + L.u.s[1][sh][kk]) * (1.0f / 16.0f);
      sv[c] = j0 + kk < n ? v : -INFINITY;
    }
    float bm = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
#pragma unroll
    for (int x = 8; x > 0; x >>= 1)
      bm = fmaxf(bm, __shfl_xor(bm, x, 32));
    const float m_new = fmaxf(m_run, bm);
    const float corr = expf(m_run - m_new);
    float pv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
      pv[c] = expf(sv[c] - m_new);
    float bs = ((pv[0] + pv[1]) + pv[2]) + pv[3];
#pragma unroll
    for (int x = 8; x > 0; x >>= 1)
      bs = bs + __shfl_xor(bs, x, 32);
    l_run = l_run * corr + bs;
    m_run = m_new;
    attn_lds_barrier();
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const _Float16 x = static_cast<_Float16>(pv[c]);
      L.u.p.ph[sh][sk * 4 + c] = x;
      L.u.p.pl[sh][sk * 4 + c] =
          static_cast<_Float16>((pv[c] - static_cast<float>(x)) * 2048.0f);
    }
    if (sk == 0)
      L.corr[sh] = corr;
    attn_lds_barrier();
#pragma unroll
    for (int jt = 0; jt < 2; ++jt) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float c = L.corr[2 * e + hi];
        o[jt][e] = o[jt][e] * c;
        ol[jt][e] = ol[jt][e] * c;
      }
    }
#pragma unroll
    for (int ks = 0; ks < kAttnKeyBlock / 16; ++ks) {
      const attn_v16h a =
          *reinterpret_cast<const attn_v16h_a16*>(&L.u.p.ph[ln][ks * 16]);
      const attn_v16h al =
          *reinterpret_cast<const attn_v16h_a16*>(&L.u.p.pl[ln][ks * 16]);
#pragma unroll
      for (int jt = 0; jt < 2; ++jt) {
        const int d = (2 * wave + jt) * 16 + ln;
        const attn_v16h bv =
            *reinterpret_cast<const attn_v16h_a16*>(&L.vt[d][ks * 16]);
        o[jt] = attn_wmma(a, bv, o[jt]);
        ol[jt] = attn_wmma(al, bv, ol[jt]);
      }
    }
    attn_lds_barrier();
  }
  if (sk == 0)
    L.l[sh] = l_run;
  attn_lds_barrier();
#pragma unroll
  for (int jt = 0; jt < 2; ++jt) {
    const int d = (2 * wave + jt) * 16 + ln;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int h = 2 * e + hi;
      const float v = o[jt][e] + ol[jt][e] * (1.0f / 2048.0f);
      out[static_cast<std::size_t>(t) * ldo + h * kAttnHeadDim + d] =
          v / L.l[h];
    }
  }
}
struct AttnFastLds {
  _Float16 qh[kAttnHeads][kAttnQStride];
  _Float16 vt[kAttnHeadDim][kAttnVStride];
  union {
    float s[2][kAttnHeads][kAttnKeyBlock];
    struct {
      _Float16 ph[kAttnHeads][kAttnPStride];
    } p;
  } u;
  float corr[kAttnHeads];
  float l[kAttnHeads];
};
__global__ __launch_bounds__(256) void attention_prefill_fast_kernel(
    const float* __restrict__ q, int ldq, const __half* __restrict__ kc,
    const __half* __restrict__ vc, int pos0,
    const std::int32_t* __restrict__ sel, const uint32_t* __restrict__ count,
    int sel_ld, float* __restrict__ out, int ldo) {
  __shared__ __attribute__((aligned(16))) AttnFastLds L;
  const int t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const int ln = lane & 15, hi = lane >> 4;
  const int n = sel != nullptr ? static_cast<int>(count[t]) : pos0 + t + 1;
  const std::int32_t* ids =
      sel != nullptr ? sel + static_cast<std::size_t>(t) * sel_ld : nullptr;
  const auto key_of = [&](int j) {
    j = min(j, n - 1);
    return ids != nullptr ? ids[j] : j;
  };
  const auto kh = reinterpret_cast<const _Float16*>(kc);
  const auto vh = reinterpret_cast<const _Float16*>(vc);
  {
    const float* qr = q + static_cast<std::size_t>(t) * ldq;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int f = tid + i * 256;
      const int h = f / (kAttnHeadDim / 4), d = (f % (kAttnHeadDim / 4)) * 4;
      const float4 v =
          *reinterpret_cast<const float4*>(qr + h * kAttnHeadDim + d);
      const float a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int c = 0; c < 4; ++c)
        L.qh[h][d + c] = static_cast<_Float16>(a[c]);
    }
  }
  const int sh = tid / 16, sk = tid % 16;
  float m_run = -INFINITY, l_run = 0.0f;
  const int kt = wave & 3, dh = wave >> 2;
  attn_v8f o[2] = {attn_v8f{0, 0, 0, 0, 0, 0, 0, 0},
                   attn_v8f{0, 0, 0, 0, 0, 0, 0, 0}};
  const int nb = (n + kAttnKeyBlock - 1) / kAttnKeyBlock;
  attn_lds_barrier();
  for (int b = 0; b < nb; ++b) {
    const int j0 = b * kAttnKeyBlock;
    uint4 va[2][2][2];
    int vkp[2], vdc[2];
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int item = tid + it * 256;
      vkp[it] = item % (kAttnKeyBlock / 2);
      vdc[it] = item / (kAttnKeyBlock / 2);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const uint4* src = reinterpret_cast<const uint4*>(
            vh +
            static_cast<std::size_t>(key_of(j0 + 2 * vkp[it] + r)) *
                kAttnHeadDim +
            vdc[it] * 16);
        va[it][r][0] = src[0];
        va[it][r][1] = src[1];
      }
    }
    {
      const _Float16* kr =
          kh +
          static_cast<std::size_t>(key_of(j0 + kt * 16 + ln)) * kAttnHeadDim +
          dh * 128;
      attn_v16h kb[8];
#pragma unroll
      for (int st = 0; st < 8; ++st)
        kb[st] = *reinterpret_cast<const attn_v16h_a16*>(kr + st * 16);
      attn_v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int d = dh * 128 + st * 16;
        const attn_v16h a =
            *reinterpret_cast<const attn_v16h_a16*>(&L.qh[ln][d]);
        acc = attn_wmma(a, kb[st], acc);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e)
        L.u.s[dh][2 * e + hi][kt * 16 + ln] = acc[e];
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const attn_v16h v0 = __builtin_bit_cast(
          attn_v16h, (attn_v8u{va[it][0][0].x, va[it][0][0].y, va[it][0][0].z,
                               va[it][0][0].w, va[it][0][1].x, va[it][0][1].y,
                               va[it][0][1].z, va[it][0][1].w}));
      const attn_v16h v1 = __builtin_bit_cast(
          attn_v16h, (attn_v8u{va[it][1][0].x, va[it][1][0].y, va[it][1][0].z,
                               va[it][1][0].w, va[it][1][1].x, va[it][1][1].y,
                               va[it][1][1].z, va[it][1][1].w}));
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        using h2 = _Float16 __attribute__((ext_vector_type(2)));
        *reinterpret_cast<h2*>(&L.vt[vdc[it] * 16 + i][2 * vkp[it]]) =
            h2{v0[i], v1[i]};
      }
    }
    attn_lds_barrier();
    float sv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int kk = sk * 4 + c;
      const float v = (L.u.s[0][sh][kk] + L.u.s[1][sh][kk]) * (1.0f / 16.0f);
      sv[c] = j0 + kk < n ? v : -INFINITY;
    }
    float bm = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
#pragma unroll
    for (int x = 8; x > 0; x >>= 1)
      bm = fmaxf(bm, __shfl_xor(bm, x, 32));
    const float m_new = fmaxf(m_run, bm);
    const float corr = expf(m_run - m_new);
    float pv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
      pv[c] = expf(sv[c] - m_new);
    float bs = ((pv[0] + pv[1]) + pv[2]) + pv[3];
#pragma unroll
    for (int x = 8; x > 0; x >>= 1)
      bs = bs + __shfl_xor(bs, x, 32);
    l_run = l_run * corr + bs;
    m_run = m_new;
    attn_lds_barrier();
#pragma unroll
    for (int c = 0; c < 4; ++c)
      L.u.p.ph[sh][sk * 4 + c] = static_cast<_Float16>(pv[c]);
    if (sk == 0)
      L.corr[sh] = corr;
    attn_lds_barrier();
#pragma unroll
    for (int jt = 0; jt < 2; ++jt) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float c = L.corr[2 * e + hi];
        o[jt][e] *= c;
      }
    }
#pragma unroll
    for (int ks = 0; ks < kAttnKeyBlock / 16; ++ks) {
      const attn_v16h a =
          *reinterpret_cast<const attn_v16h_a16*>(&L.u.p.ph[ln][ks * 16]);
#pragma unroll
      for (int jt = 0; jt < 2; ++jt) {
        const int d = (2 * wave + jt) * 16 + ln;
        const attn_v16h bv =
            *reinterpret_cast<const attn_v16h_a16*>(&L.vt[d][ks * 16]);
        o[jt] = attn_wmma(a, bv, o[jt]);
      }
    }
    attn_lds_barrier();
  }
  if (sk == 0)
    L.l[sh] = l_run;
  attn_lds_barrier();
#pragma unroll
  for (int jt = 0; jt < 2; ++jt) {
    const int d = (2 * wave + jt) * 16 + ln;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int h = 2 * e + hi;
      out[static_cast<std::size_t>(t) * ldo + h * kAttnHeadDim + d] =
          o[jt][e] / L.l[h];
    }
  }
}

extern "C" int nemo_attention_prefill(const float* q, const uint16_t* k_cache,
                                      const uint16_t* v_cache, float* out,
                                      uint32_t pos0, uint32_t n,
                                      const int32_t* sel, const uint32_t* count,
                                      uint32_t sel_ld) {
  if (n == 0)
    return 0;
  if (std::getenv("NEMO_ATTN_FAST") != nullptr)
    attention_prefill_fast_kernel<<<n, 256>>>(
        q, kAttnHeads * kAttnHeadDim, reinterpret_cast<const __half*>(k_cache),
        reinterpret_cast<const __half*>(v_cache), static_cast<int>(pos0), sel,
        count, static_cast<int>(sel_ld), out, kAttnHeads * kAttnHeadDim);
  else
    attention_prefill_kernel<<<n, 256>>>(
        q, kAttnHeads * kAttnHeadDim, reinterpret_cast<const __half*>(k_cache),
        reinterpret_cast<const __half*>(v_cache), static_cast<int>(pos0), sel,
        count, static_cast<int>(sel_ld), out, kAttnHeads * kAttnHeadDim);
  return launch_ok("attention prefill");
}

static int matmul_q8_packed_impl(const uint8_t* qs, const uint16_t* d,
                                 uint32_t ldq, const float* x,
                                 const uint16_t* x_half, float* out,
                                 uint32_t rows, uint32_t k, uint32_t n,
                                 hipStream_t stream) {
  if (rows == 0 || k == 0 || n == 0)
    return 0;
  if (k % 32 != 0 || ldq % 16 != 0)
    return 1;
  if (k % 64 != 0) {
    const uint32_t rpb = kThreads / 32;
    if (n == 1) {
      const dim3 g((rows + rpb * 4 - 1) / (rpb * 4));
      matmul_q8_packed_rows4_kernel<<<g, kThreads, 0, stream>>>(qs, d, ldq, x,
                                                                out, rows, k);
    } else {
      const uint32_t tt = n <= 2 ? 2 : n <= 4 ? 4 : 8;
      const dim3 grid((rows + rpb - 1) / rpb, (n + tt - 1) / tt);
      if (tt == 2)
        matmul_q8_packed_kernel<2>
            <<<grid, kThreads, 0, stream>>>(qs, d, ldq, x, out, rows, k, n);
      else if (tt == 4)
        matmul_q8_packed_kernel<4>
            <<<grid, kThreads, 0, stream>>>(qs, d, ldq, x, out, rows, k, n);
      else
        matmul_q8_packed_kernel<8>
            <<<grid, kThreads, 0, stream>>>(qs, d, ldq, x, out, rows, k, n);
    }
    return launch_ok("q8 packed token gemv");
  }
  if (n == 1) {
    const uint32_t rpb = kThreads / 32;
    const dim3 g((rows + rpb * 4 - 1) / (rpb * 4));
    matmul_q8_packed_rows4_kernel<<<g, kThreads, 0, stream>>>(qs, d, ldq, x,
                                                              out, rows, k);
    return launch_ok("q8 packed rows4");
  }
  if (n < 32) {
    const uint32_t rpb = kThreads / 32;
    const uint32_t tt = n <= 2 ? 2 : n <= 4 ? 4 : 8;
    const dim3 grid((rows + rpb * 2 - 1) / (rpb * 2), (n + tt - 1) / tt);
    if (tt == 2)
      matmul_q8_packed_rowsN_tokens_kernel<2, 2>
          <<<grid, kThreads, 0, stream>>>(qs, d, ldq, x, out, rows, k, n);
    else if (tt == 4)
      matmul_q8_packed_rowsN_tokens_kernel<4, 2>
          <<<grid, kThreads, 0, stream>>>(qs, d, ldq, x, out, rows, k, n);
    else
      matmul_q8_packed_rowsN_tokens_kernel<8, 2>
          <<<grid, kThreads, 0, stream>>>(qs, d, ldq, x, out, rows, k, n);
    return launch_ok("q8 packed token gemv");
  }
  // Matrix-core prefill. Tile shapes: TMW token fragments (16 values each)
  // and NW row waves (16 output rows each). More/smaller tiles expose
  // parallelism for short-K, small-row projections; large ones cut weight
  // re-reads. Every shape has the same per-output arithmetic.
  auto launch = [&](auto tmw_tag, auto nw_tag) {
    constexpr int TMW = decltype(tmw_tag)::value;
    constexpr int NW = decltype(nw_tag)::value;
    constexpr int TN = 1;
    const uint32_t tok_tiles = (n + 16 * TMW - 1) / (16 * TMW);
    const uint32_t row_tiles = (rows + NW * 16 - 1) / (NW * 16);
    // Choose the L2 raster order from the operand working sets: the larger
    // activation panel (F32) or weight panel is streamed once per sweep.
    constexpr std::uint64_t kL2Bytes = std::uint64_t{32} << 20;
    const std::uint64_t act_bytes =
        std::uint64_t{n} * k *
        (x_half != nullptr ? sizeof(uint16_t) : sizeof(float));
    const std::uint64_t weight_bytes =
        std::uint64_t{rows} * ldq + std::uint64_t{rows} * (k / 32) * 2;
    const std::uint64_t normal_cost =
        weight_bytes +
        (act_bytes <= kL2Bytes ? act_bytes : row_tiles * act_bytes);
    const std::uint64_t swap_cost =
        act_bytes +
        (weight_bytes <= kL2Bytes ? weight_bytes : tok_tiles * weight_bytes);
    const int swap_xy = swap_cost < normal_cost ? 1 : 0;
    const dim3 grid =
        swap_xy ? dim3(row_tiles, tok_tiles) : dim3(tok_tiles, row_tiles);
    if (x_half != nullptr)
      matmul_q8_packed_regw_kernel<TMW, TN, NW, TMW, true>
          <<<grid, NW * 32, 0, stream>>>(
              qs, d, static_cast<int>(ldq), x_half, static_cast<int>(k), out,
              static_cast<int>(rows), static_cast<int>(n),
              static_cast<int>(rows), static_cast<int>(k), swap_xy);
    else
      matmul_q8_packed_regw_kernel<TMW, TN, NW, TMW, false>
          <<<grid, NW * 32, 0, stream>>>(
              qs, d, static_cast<int>(ldq), x, static_cast<int>(k), out,
              static_cast<int>(rows), static_cast<int>(n),
              static_cast<int>(rows), static_cast<int>(k), swap_xy);
  };
  using I1 = std::integral_constant<int, 1>;
  using I2 = std::integral_constant<int, 2>;
  using I4 = std::integral_constant<int, 4>;
  using I8 = std::integral_constant<int, 8>;
  using N1 = std::integral_constant<int, 1>;
  using N2 = std::integral_constant<int, 2>;
  using N4 = std::integral_constant<int, 4>;
  using N8 = std::integral_constant<int, 8>;
  using N16 = std::integral_constant<int, 16>;
  const auto blocks_for = [&](uint32_t bm, uint32_t bn) {
    return ((n + bm - 1) / bm) * ((rows + bn - 1) / bn);
  };
  struct Shape {
    int tmw;
    int nw;
    uint32_t blocks;
  };
  const Shape shapes[] = {
      {8, 16, blocks_for(128, 256)}, {4, 16, blocks_for(64, 256)},
      {2, 16, blocks_for(32, 256)},  {4, 8, blocks_for(64, 128)},
      {2, 8, blocks_for(32, 128)},   {1, 8, blocks_for(16, 128)},
      {1, 4, blocks_for(16, 64)},    {1, 2, blocks_for(16, 32)},
  };
  int want_tmw = 0, want_nw = 0;
  if (const char* env = std::getenv("NEMO_Q8_TILE")) {
    if (std::sscanf(env, "%d,%d", &want_tmw, &want_nw) == 2) {
      auto run = [&]() {
        if (want_tmw == 8 && want_nw == 16)
          launch(I8{}, N16{});
        else if (want_tmw == 4 && want_nw == 16)
          launch(I4{}, N16{});
        else if (want_tmw == 4 && want_nw == 8)
          launch(I4{}, N8{});
        else if (want_tmw == 2 && want_nw == 16)
          launch(I2{}, N16{});
        else if (want_tmw == 2 && want_nw == 8)
          launch(I2{}, N8{});
        else if (want_tmw == 1 && want_nw == 8)
          launch(I1{}, N8{});
        else if (want_tmw == 1 && want_nw == 4)
          launch(I1{}, N4{});
        else if (want_tmw == 1 && want_nw == 2)
          launch(I1{}, N2{});
        else
          return false;
        return true;
      };
      if (run())
        return launch_ok("q8 packed regw");
    }
  }
  // Measured cold-streaming tile shapes for full 512-token prefills. The
  // weight panels are L2-shared across token tiles, so the best shape trades
  // block count against register occupancy rather than just maximizing blocks.
  const Shape* pick = nullptr;
  auto find_shape = [&](int tmw, int nw) -> const Shape* {
    for (const auto& cfg : shapes)
      if (cfg.tmw == tmw && cfg.nw == nw)
        return &cfg;
    return nullptr;
  };
  if (n >= 256) {
    if (rows >= 4096)
      pick = find_shape(8, 16);
    else if (rows == 3072) {
      if (k >= 8192 || k <= 2048)
        pick = find_shape(2, 16);
      else
        pick = find_shape(4, 8);
    } else if (rows == 1536) {
      pick = find_shape(2, 8);
    } else if (rows >= 768) {
      pick = find_shape(4, 8);
    }
  }
  if (pick == nullptr) {
    constexpr uint32_t kTargetBlocks = 80;
    pick = &shapes[7];
    for (const auto& cfg : shapes) {
      if (cfg.blocks >= kTargetBlocks) {
        pick = &cfg;
        break;
      }
    }
  }
  // For small row counts prefer the narrowest wave count that still covers
  // the rows without more than 2x padding.
  if (rows < 256) {
    const Shape* best = nullptr;
    for (const auto& cfg : shapes) {
      const uint32_t bn = (uint32_t)cfg.nw * 16;
      const uint32_t row_tiles = (rows + bn - 1) / bn;
      const uint32_t pad_rows = row_tiles * bn;
      if (cfg.blocks < 32 || pad_rows > 2 * rows)
        continue;
      if (rows <= 32 && cfg.tmw == 1 && cfg.nw == 4)
        best = &cfg;
      else if (rows > 32 && cfg.tmw == 1 && cfg.nw == 8)
        best = &cfg;
    }
    if (best != nullptr)
      pick = best;
  }
  if (pick->tmw == 8)
    launch(I8{}, N16{});
  else if (pick->tmw == 4) {
    if (pick->nw == 16)
      launch(I4{}, N16{});
    else
      launch(I4{}, N8{});
  } else if (pick->tmw == 2) {
    if (pick->nw == 16)
      launch(I2{}, N16{});
    else
      launch(I2{}, N8{});
  } else {
    if (pick->nw == 8)
      launch(I1{}, N8{});
    else if (pick->nw == 4)
      launch(I1{}, N4{});
    else
      launch(I1{}, N2{});
  }
  return launch_ok("q8 packed regw");
}

extern "C" int nemo_q8_quantize_activation_stream(const float* x, void* y,
                                                  uint64_t tokens,
                                                  uint32_t cols, void* stream) {
  if (!gufo::models::nemochonk::w8a8_detail::QuantizeF32ToQ8Tiled(
          x, y, tokens, cols, reinterpret_cast<hipStream_t>(stream)))
    return 1;
  return launch_ok("q8 quantize activation");
}

extern "C" int nemo_relu_quantize_q8_stream(const float* x, void* y,
                                            uint64_t tokens, uint32_t cols,
                                            float limit, void* stream) {
  if (!gufo::models::nemochonk::w8a8_detail::QuantizeReluF32ToQ8Tiled(
          x, y, tokens, cols, limit, reinterpret_cast<hipStream_t>(stream)))
    return 1;
  return launch_ok("relu quantize q8");
}

extern "C" int nemo_q8_quantize_activation(const float* x, void* y,
                                           uint64_t tokens, uint32_t cols) {
  return nemo_q8_quantize_activation_stream(x, y, tokens, cols, nullptr);
}

extern "C" int nemo_w8a8_gemm_stream(const void* w, const void* x_tiled,
                                     float* out, uint64_t tokens, uint32_t rows,
                                     uint32_t cols, void* stream) {
  if (!gufo::models::nemochonk::w8a8_detail::W8A8Gemm(
          w, x_tiled, out, tokens, rows, cols,
          reinterpret_cast<hipStream_t>(stream)))
    return 1;
  return launch_ok("w8a8 gemm");
}

extern "C" int nemo_w8a8_gemm(const void* w, const void* x_tiled, float* out,
                              uint64_t tokens, uint32_t rows, uint32_t cols) {
  return nemo_w8a8_gemm_stream(w, x_tiled, out, tokens, rows, cols, nullptr);
}

extern "C" int nemo_dense_f16(int type, const void* w, const void* w_d,
                              uint32_t w_ldq, const void* x, int x_half,
                              void* out, uint32_t rows, uint32_t tokens,
                              uint32_t cols, void* stream) {
  if (!gufo::models::nemochonk::dense_f16_detail::NemoDenseF16(
          type, w, static_cast<const uint16_t*>(w_d), w_ldq, x, x_half != 0,
          out, rows, tokens, cols, reinterpret_cast<hipStream_t>(stream)))
    return 1;
  return launch_ok("dense f16");
}

extern "C" int nemo_matmul_q8_0_gguf_packed(const uint8_t* qs,
                                            const uint16_t* d, uint32_t ldq,
                                            const float* x, float* out,
                                            uint32_t rows, uint32_t k,
                                            uint32_t n) {
  return matmul_q8_packed_impl(qs, d, ldq, x, nullptr, out, rows, k, n,
                               nullptr);
}
extern "C" int nemo_matmul_q8_0_gguf_packed_stream(
    const uint8_t* qs, const uint16_t* d, uint32_t ldq, const float* x,
    float* out, uint32_t rows, uint32_t k, uint32_t n, void* stream) {
  return matmul_q8_packed_impl(qs, d, ldq, x, nullptr, out, rows, k, n,
                               reinterpret_cast<hipStream_t>(stream));
}
extern "C" int nemo_matmul_q8_0_gguf_packed_f16_stream(
    const uint8_t* qs, const uint16_t* d, uint32_t ldq, const uint16_t* x_half,
    float* out, uint32_t rows, uint32_t k, uint32_t n, void* stream) {
  return matmul_q8_packed_impl(qs, d, ldq, nullptr, x_half, out, rows, k, n,
                               reinterpret_cast<hipStream_t>(stream));
}

extern "C" int nemo_matmul_q8_0_gguf(const uint8_t* w, const float* x,
                                     float* out, uint32_t rows, uint32_t k,
                                     uint32_t n) {
  if (rows == 0 || k == 0 || n == 0)
    return 0;
  if (k % 32 != 0)
    return 1;
  if (n >= 8 && (rows % 128 == 0 || rows % 64 == 0)) {
    const uint32_t tiles_y = (n + kBf16Tile - 1) / kBf16Tile;
    if (rows % 128 == 0)
      matmul_q8_0_gguf_wmma_f16_kernel<128>
          <<<dim3(rows / 128, tiles_y), 256>>>(w, x, out, rows, k, n);
    else
      matmul_q8_0_gguf_wmma_f16_kernel<64>
          <<<dim3(rows / 64, tiles_y), 256>>>(w, x, out, rows, k, n);
    return launch_ok("q8 gguf matmul wmma");
  }
  const uint32_t rows_per_block = kThreads / 32;
  if (n == 1) {
    const dim3 g((rows + rows_per_block * 4 - 1) / (rows_per_block * 4));
    matmul_q8_0_gguf_rows4_kernel<<<g, kThreads>>>(w, x, out, rows, k);
    return launch_ok("q8 gguf matmul rows4");
  }
  const uint32_t token_tile = n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
  const dim3 grid((rows + rows_per_block - 1) / rows_per_block,
                  (n + token_tile - 1) / token_tile);
  switch (token_tile) {
    case 1:
      matmul_q8_0_gguf_kernel<1><<<grid, kThreads>>>(w, x, out, rows, k, n);
      break;
    case 2:
      matmul_q8_0_gguf_kernel<2><<<grid, kThreads>>>(w, x, out, rows, k, n);
      break;
    case 4:
      matmul_q8_0_gguf_kernel<4><<<grid, kThreads>>>(w, x, out, rows, k, n);
      break;
    default:
      matmul_q8_0_gguf_kernel<8><<<grid, kThreads>>>(w, x, out, rows, k, n);
      break;
  }
  return launch_ok("q8 gguf matmul");
}

template<int kBits, int kTT>
__global__ __launch_bounds__(256) void lowbit_gemv_tokens_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ d,
    const float* __restrict__ x, float* __restrict__ y, uint32_t rows,
    uint32_t k, uint32_t n) {
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t row0 = (blockIdx.x * (blockDim.x / warpSize) + warp) * 2;
  if (row0 >= rows)
    return;
  const uint32_t t0 = blockIdx.y * kTT;
  const uint32_t tn = min(static_cast<uint32_t>(kTT), n - t0);
  const uint32_t kb = k / 32;
  constexpr int kBlockBytes = kBits * 4;
  constexpr int kWords = kBlockBytes / 4;
  constexpr uint32_t kMask = (1u << kBits) - 1u;
  constexpr int kBias = 1 << (kBits - 1);
  float acc[2][kTT] = {};
  for (uint32_t b = lane; b < kb; b += warpSize) {
    uint32_t w[2][kWords + 2] = {};
    float sc[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t row = min(row0 + r, rows - 1);
      const uint8_t* src =
          qs + (static_cast<uint64_t>(row) * kb + b) * kBlockBytes;
#pragma unroll
      for (int i = 0; i < kWords; ++i)
        __builtin_memcpy(&w[r][i], src + i * 4, 4);
      sc[r] = f16_to_f32(d[static_cast<uint64_t>(row) * kb + b]);
    }
#pragma unroll
    for (uint32_t t = 0; t < kTT; ++t) {
      if (t >= tn)
        continue;
      const float* xp = x + (static_cast<uint64_t>(t0 + t) * k + b * 32);
      float xv[32];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float4 v = *reinterpret_cast<const float4*>(xp + 4 * i);
        xv[4 * i] = v.x;
        xv[4 * i + 1] = v.y;
        xv[4 * i + 2] = v.z;
        xv[4 * i + 3] = v.w;
      }
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
          constexpr int bit_const = 0;
          (void)bit_const;
          const uint32_t bit = static_cast<uint32_t>(j * kBits);
          const uint32_t idx = bit >> 5;
          const uint32_t off = bit & 31u;
          const uint64_t v = static_cast<uint64_t>(w[r][idx]) |
                             (static_cast<uint64_t>(w[r][idx + 1]) << 32);
          const int code = static_cast<int>((v >> off) & kMask);
          s = __fmaf_rn(static_cast<float>(code - kBias), xv[j], s);
        }
        acc[r][t] = __fmaf_rn(sc[r], s, acc[r][t]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (row0 + r >= rows)
      continue;
#pragma unroll
    for (uint32_t t = 0; t < kTT; ++t) {
      if (t >= tn)
        continue;
      const float v = warp_sum(acc[r][t]);
      if (lane == 0)
        y[static_cast<uint64_t>(t0 + t) * rows + row0 + r] = v;
    }
  }
}

template<int kTT>
__global__ __launch_bounds__(256) void q5soa_gemv_tokens_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ d,
    const float* __restrict__ x, float* __restrict__ y, uint32_t rows,
    uint32_t k, uint32_t n) {
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t row0 = (blockIdx.x * (blockDim.x / warpSize) + warp) * 2;
  if (row0 >= rows)
    return;
  const uint32_t t0 = blockIdx.y * kTT;
  const uint32_t tn = min(static_cast<uint32_t>(kTT), n - t0);
  const uint32_t kb = k / 32;
  const uint32_t row_bytes = kb * 20;
  const uint32_t high_base = kb * 16;
  float acc[2][kTT] = {};
  for (uint32_t b = lane; b < kb; b += warpSize) {
    uint4 q[2];
    uint32_t hi[2];
    float sc[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t row = min(row0 + r, rows - 1);
      const uint8_t* rp = qs + (uint64_t)row * row_bytes;
      q[r] = *reinterpret_cast<const uint4*>(rp + (uint64_t)b * 16);
      hi[r] =
          *reinterpret_cast<const uint32_t*>(rp + high_base + (uint64_t)b * 4);
      sc[r] = f16_to_f32(d[(uint64_t)row * kb + b]);
    }
#pragma unroll
    for (uint32_t t = 0; t < kTT; ++t) {
      if (t >= tn)
        continue;
      const float* xp = x + (static_cast<uint64_t>(t0 + t) * k + b * 32);
      float xv[32];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float4 v = *reinterpret_cast<const float4*>(xp + 4 * i);
        xv[4 * i] = v.x;
        xv[4 * i + 1] = v.y;
        xv[4 * i + 2] = v.z;
        xv[4 * i + 3] = v.w;
      }
      const uint32_t w[2][4] = {{q[0].x, q[0].y, q[0].z, q[0].w},
                                {q[1].x, q[1].y, q[1].z, q[1].w}};
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
          const uint32_t low = (w[r][j / 8] >> (4 * (j % 8))) & 15u;
          const uint32_t code = low | (((hi[r] >> j) & 1u) << 4);
          sum = __fmaf_rn(static_cast<float>(static_cast<int>(code) - 16),
                          xv[j], sum);
        }
        acc[r][t] = __fmaf_rn(sc[r], sum, acc[r][t]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (row0 + r >= rows)
      continue;
#pragma unroll
    for (uint32_t t = 0; t < kTT; ++t) {
      if (t >= tn)
        continue;
      const float v = warp_sum(acc[r][t]);
      if (lane == 0)
        y[static_cast<uint64_t>(t0 + t) * rows + row0 + r] = v;
    }
  }
}

template<int kTT>
int launch_q5soa(const uint8_t* qs, const uint16_t* d, const float* x, float* y,
                 uint32_t rows, uint32_t k, uint32_t n, void* stream) {
  auto* s = reinterpret_cast<hipStream_t>(stream);
  const uint32_t grid = (rows + 15) / 16;
  q5soa_gemv_tokens_kernel<kTT>
      <<<dim3(grid, 1), 256, 0, s>>>(qs, d, x, y, rows, k, n);
  return launch_ok("q5 soa gemv");
}

template<int kBits>
int launch_lowbit_gemv(const uint8_t* qs, const uint16_t* d, const float* x,
                       float* y, uint32_t rows, uint32_t k, uint32_t n,
                       void* stream) {
  if (rows == 0 || k == 0 || n == 0)
    return 0;
  if (k % 32 != 0)
    return 1;
  auto* s = reinterpret_cast<hipStream_t>(stream);
  const uint32_t grid = (rows + 15) / 16;
  if (n == 1)
    lowbit_gemv_tokens_kernel<kBits, 1>
        <<<dim3(grid, 1), 256, 0, s>>>(qs, d, x, y, rows, k, n);
  else if (n <= 4)
    lowbit_gemv_tokens_kernel<kBits, 4>
        <<<dim3(grid, 1), 256, 0, s>>>(qs, d, x, y, rows, k, n);
  else if (n <= 8)
    lowbit_gemv_tokens_kernel<kBits, 8>
        <<<dim3(grid, 1), 256, 0, s>>>(qs, d, x, y, rows, k, n);
  else
    return 1;
  return launch_ok("lowbit gemv tokens");
}

extern "C" int nemo_q5s_gemv_tokens_stream(const uint8_t* qs, const uint16_t* d,
                                           const float* x, float* y,
                                           uint32_t rows, uint32_t k,
                                           uint32_t n, void* stream) {
  if (rows == 0 || k == 0 || n == 0)
    return 0;
  if (k % 32 != 0)
    return 1;
  if (n == 1)
    return launch_q5soa<1>(qs, d, x, y, rows, k, n, stream);
  if (n <= 4)
    return launch_q5soa<4>(qs, d, x, y, rows, k, n, stream);
  if (n <= 8)
    return launch_q5soa<8>(qs, d, x, y, rows, k, n, stream);
  return 1;
}
extern "C" int nemo_q6s_gemv_tokens_stream(const uint8_t* qs, const uint16_t* d,
                                           const float* x, float* y,
                                           uint32_t rows, uint32_t k,
                                           uint32_t n, void* stream) {
  return launch_lowbit_gemv<6>(qs, d, x, y, rows, k, n, stream);
}

__global__ void q6_k_to_q4_kernel(const uint8_t* __restrict__ w,
                                  uint8_t* __restrict__ qs,
                                  uint16_t* __restrict__ d, uint32_t rows,
                                  uint32_t k) {
  const uint32_t kb = k / 32;
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (uint64_t)rows * kb)
    return;
  const uint32_t row = (uint32_t)(idx / kb);
  const uint32_t b = (uint32_t)(idx % kb);
  const uint32_t sb = b >> 3, ib = b & 7;
  const uint64_t row_bytes = (uint64_t)(k / 256) * 210;
  const uint8_t* blk = w + (uint64_t)row * row_bytes + (uint64_t)sb * 210;
  float vals[32];
#pragma unroll
  for (uint32_t li = 0; li < 4; li++) {
    const uint32_t l = ib * 4 + li;
    const uint32_t within = l * 8;
    const uint32_t half = within / 128;
    const uint32_t w_within = within % 128;
    const uint32_t segment = w_within / 32;
    const uint32_t lane32_base = w_within % 32;
    const uint32_t ql_base = half * 64;
    const uint32_t ql_off = ql_base + ((segment & 1u) ? 32u : 0u) + lane32_base;
    const uint32_t qh_off = 128u + half * 32 + lane32_base;
    const uint32_t scale_index =
        (half * 8) + (lane32_base / 16) + (segment * 2);
    const bool high_nibble = (segment & 2u) != 0;
    const uint32_t qh_shift = 2 * (segment & 3u);
    const float df = f16_to_f32(*reinterpret_cast<const uint16_t*>(blk + 208));
    const float sc = (float)static_cast<std::int8_t>(blk[192 + scale_index]);
    const float dsc = df * sc;
#pragma unroll
    for (uint32_t j = 0; j < 8; j++) {
      const uint8_t qlb = blk[ql_off + j];
      const uint8_t qhb = blk[qh_off + j];
      const uint8_t low = high_nibble ? (qlb >> 4) : (qlb & 0x0f);
      const uint32_t high = (qhb >> qh_shift) & 0x03u;
      vals[li * 8 + j] = dsc * ((float)(int)((high << 4) | low) - 32.0f);
    }
  }
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; i++)
    amax = fmaxf(amax, fabsf(vals[i]));
  const float scale = amax > 0.0f ? amax / 7.0f : 0.0f;
  const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
  uint32_t w4[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 32; i++) {
    int q = (int)rintf(vals[i] * inv);
    q = max(-7, min(7, q));
    w4[i / 8] |= (uint32_t)(q + 8) << (4 * (i % 8));
  }
  uint4* dst = reinterpret_cast<uint4*>(qs + idx * 16);
  *dst = make_uint4(w4[0], w4[1], w4[2], w4[3]);
  d[idx] = f32_to_f16_bits(scale);
}

__global__ __launch_bounds__(256) void q4_gemv_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ d,
    const float* __restrict__ x, float* __restrict__ y, uint32_t rows,
    uint32_t k) {
  constexpr int kWaves = 8;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t wave = threadIdx.x / 32;
  const uint32_t row0 = (blockIdx.x * kWaves + wave) * 2;
  const uint32_t kb = k / 32;
  float acc[2] = {};
  for (uint32_t b = lane; b < kb; b += 32) {
    uint4 q[2];
    float sc[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const uint32_t row = min(row0 + r, rows - 1);
      q[r] =
          *reinterpret_cast<const uint4*>(qs + ((uint64_t)row * kb + b) * 16);
      sc[r] = f16_to_f32(d[(uint64_t)row * kb + b]);
    }
    const float* xp = x + (uint64_t)b * 32;
    float xv[32];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 v = *reinterpret_cast<const float4*>(xp + 4 * i);
      xv[4 * i] = v.x;
      xv[4 * i + 1] = v.y;
      xv[4 * i + 2] = v.z;
      xv[4 * i + 3] = v.w;
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const uint32_t w4[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
      float s = 0.0f;
#pragma unroll
      for (int i = 0; i < 32; i++) {
        const int nib = (int)((w4[i / 8] >> (4 * (i % 8))) & 15u) - 8;
        s = __fmaf_rn((float)nib, xv[i], s);
      }
      acc[r] = __fmaf_rn(sc[r], s, acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const float v = warp_sum(acc[r]);
    if (lane == 0 && row0 + r < rows)
      y[row0 + r] = v;
  }
}

template<int kTT>
__global__ __launch_bounds__(256) void q4_gemv_tokens_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ d,
    const float* __restrict__ x, float* __restrict__ y, uint32_t rows,
    uint32_t k, uint32_t n) {
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t row0 = (blockIdx.x * (blockDim.x / warpSize) + warp) * 2;
  if (row0 >= rows)
    return;
  const uint32_t t0 = blockIdx.y * kTT;
  const uint32_t tn = min(static_cast<uint32_t>(kTT), n - t0);
  const uint32_t kb = k / 32;
  float acc[2][kTT] = {};
  for (uint32_t b = lane; b < kb; b += warpSize) {
    uint4 q[2];
    float sc[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t row = min(row0 + r, rows - 1);
      q[r] = *reinterpret_cast<const uint4*>(
          qs + (static_cast<uint64_t>(row) * kb + b) * 16);
      sc[r] = f16_to_f32(d[static_cast<uint64_t>(row) * kb + b]);
    }
#pragma unroll
    for (uint32_t t = 0; t < kTT; ++t) {
      if (t >= tn)
        continue;
      const float* xp = x + (static_cast<uint64_t>(t0 + t) * k + b * 32);
      float xv[32];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float4 v = *reinterpret_cast<const float4*>(xp + 4 * i);
        xv[4 * i] = v.x;
        xv[4 * i + 1] = v.y;
        xv[4 * i + 2] = v.z;
        xv[4 * i + 3] = v.w;
      }
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const uint32_t w4[4] = {q[r].x, q[r].y, q[r].z, q[r].w};
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          const int nib =
              static_cast<int>((w4[i / 8] >> (4 * (i % 8))) & 15u) - 8;
          s = __fmaf_rn(static_cast<float>(nib), xv[i], s);
        }
        acc[r][t] = __fmaf_rn(sc[r], s, acc[r][t]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (row0 + r >= rows)
      continue;
#pragma unroll
    for (uint32_t t = 0; t < kTT; ++t) {
      if (t >= tn)
        continue;
      const float v = warp_sum(acc[r][t]);
      if (lane == 0)
        y[static_cast<uint64_t>(t0 + t) * rows + row0 + r] = v;
    }
  }
}

extern "C" int nemo_q4_gemv_tokens_stream(const uint8_t* qs, const uint16_t* d,
                                          const float* x, float* y,
                                          uint32_t rows, uint32_t k, uint32_t n,
                                          void* stream) {
  if (rows == 0 || k == 0 || n == 0)
    return 0;
  if (k % 32 != 0)
    return 1;
  auto* s = reinterpret_cast<hipStream_t>(stream);
  if (n == 1) {
    constexpr int kWaves = 8;
    const uint32_t grid = (rows + kWaves * 2 - 1) / (kWaves * 2);
    q4_gemv_kernel<<<grid, 256, 0, s>>>(qs, d, x, y, rows, k);
    return launch_ok("q4 gemv");
  }
  if (n <= 4) {
    const dim3 grid((rows + 15) / 16, 1);
    q4_gemv_tokens_kernel<4><<<grid, 256, 0, s>>>(qs, d, x, y, rows, k, n);
    return launch_ok("q4 gemv tokens");
  }
  if (n <= 8) {
    const dim3 grid((rows + 15) / 16, 1);
    q4_gemv_tokens_kernel<8><<<grid, 256, 0, s>>>(qs, d, x, y, rows, k, n);
    return launch_ok("q4 gemv tokens");
  }
  return 1;
}
extern "C" int nemo_q4_gemv_tokens(const uint8_t* qs, const uint16_t* d,
                                   const float* x, float* y, uint32_t rows,
                                   uint32_t k, uint32_t n) {
  return nemo_q4_gemv_tokens_stream(qs, d, x, y, rows, k, n, nullptr);
}

__global__ __launch_bounds__(256) void q8_packed_to_q4_kernel(
    const int8_t* __restrict__ q8, const uint16_t* __restrict__ d8,
    uint32_t ldq, uint8_t* __restrict__ qs, uint16_t* __restrict__ d,
    uint32_t kb, uint64_t blocks) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= blocks)
    return;
  const uint32_t row = (uint32_t)(i / kb);
  const uint32_t b = (uint32_t)(i % kb);
  const int8_t* src = q8 + (uint64_t)row * ldq + (uint64_t)b * 32;
  int amax = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j)
    amax = max(amax, abs((int)src[j]));
  const float inv = amax > 0 ? 7.0f / (float)amax : 0.0f;
  uint32_t w[4] = {0, 0, 0, 0};
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    int q = (int)rintf((float)src[j] * inv);
    q = max(-7, min(7, q));
    w[j / 8] |= (uint32_t)(q + 8) << (4 * (j % 8));
  }
  *reinterpret_cast<uint4*>(qs + i * 16) = make_uint4(w[0], w[1], w[2], w[3]);
  d[i] = f32_to_f16_bits(f16_to_f32(d8[(uint64_t)row * kb + b]) *
                         ((float)amax / 7.0f));
}

// ---- greedy output-head bit-plane screen --------------------------------
// The Q8 output head stores int8 q = 16*h + l with h in [-8, 7] and l in
// [0, 15].  hi4/lo4 hold the two nibbles packed two per byte in row-major
// order.  For each activation row we precompute per 32-value block
// (sum(x), sum(|x|)), then screen every vocabulary row with the high half:
//     dot(q, x) ~= d * (16 * dot(h, x) + 7.5 * sum(x))
// with a guaranteed error of at most |d| * 7.5 * sum(|x|).  Rows whose upper
// bound reaches the best lower bound are evaluated exactly from the original
// Q8 weights; the winner is exact.  Used only for unmodified greedy decoding.

__device__ __forceinline__ bool head_atomic_max_float(float* addr, float val) {
  int* asi = reinterpret_cast<int*>(addr);
  int old = *asi;
  for (;;) {
    const int assumed = old;
    if (__int_as_float(assumed) >= val)
      return false;
    old = atomicCAS(asi, assumed, __float_as_int(val));
    if (old == assumed)
      return true;
  }
}

__device__ __forceinline__ void head_atomic_max_u64(uint64_t* addr,
                                                    uint64_t val) {
  auto* a = reinterpret_cast<unsigned long long*>(addr);
  unsigned long long old = *a;
  for (;;) {
    if (old >= val)
      return;
    const unsigned long long prev = atomicCAS(a, old, (unsigned long long)val);
    if (prev == old)
      return;
    old = prev;
  }
}

__global__ void q8_split_head_kernel(const int8_t* __restrict__ qs,
                                     uint32_t ldq, uint32_t rows, uint32_t cols,
                                     uint8_t* __restrict__ hi4,
                                     uint8_t* __restrict__ lo4) {
  const uint64_t pairs = (uint64_t)rows * (cols / 2);
  const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= pairs)
    return;
  const uint32_t half = cols / 2;
  const uint32_t row = (uint32_t)(idx / half);
  const uint32_t j = (uint32_t)(idx % half);
  const int8_t a = qs[(uint64_t)row * ldq + (uint64_t)j * 2];
  const int8_t b = qs[(uint64_t)row * ldq + (uint64_t)j * 2 + 1];
  const uint32_t ua = (uint32_t)(uint8_t)a;
  const uint32_t ub = (uint32_t)(uint8_t)b;
  const uint32_t ha = ((uint32_t)((int32_t)a >> 4)) & 0x0fu;
  const uint32_t hb = ((uint32_t)((int32_t)b >> 4)) & 0x0fu;
  hi4[(uint64_t)row * half + j] = (uint8_t)(ha | (hb << 4));
  lo4[(uint64_t)row * half + j] = (uint8_t)((ua & 0x0fu) | ((ub & 0x0fu) << 4));
}

extern "C" int nemo_q8_split_head(const uint8_t* qs, uint32_t ldq,
                                  uint32_t rows, uint32_t cols, uint8_t* hi4,
                                  uint8_t* lo4) {
  if (rows == 0 || cols == 0 || (cols & 1) != 0 || ldq < cols)
    return 1;
  const uint64_t pairs = (uint64_t)rows * (cols / 2);
  const uint32_t blocks = (uint32_t)((pairs + 255) / 256);
  q8_split_head_kernel<<<blocks, 256>>>(reinterpret_cast<const int8_t*>(qs),
                                        ldq, rows, cols, hi4, lo4);
  return launch_ok("q8 split head");
}

__global__ void head_stats_kernel(const float* __restrict__ x, uint32_t cols,
                                  uint32_t blocks, float* __restrict__ stats) {
  const uint32_t b = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
  const float v = x[(uint64_t)t * cols + (uint64_t)b * 32 + lane];
  const float s = warp_sum(v);
  const float l = warp_sum(fabsf(v));
  if (lane == 0) {
    stats[((size_t)t * 2) * blocks + b] = s;
    stats[((size_t)t * 2 + 1) * blocks + b] = l;
  }
}

__global__ void head_init_lbmax_kernel(float* __restrict__ lbmax, uint32_t n) {
  if (threadIdx.x < n)
    lbmax[threadIdx.x] = -FLT_MAX;
}

template<uint32_t kTT, uint32_t kRows>
__global__ __launch_bounds__(256) void head_screen_kernel(
    const uint8_t* __restrict__ hi4, const uint16_t* __restrict__ d,
    uint32_t rows, uint32_t cols, const float* __restrict__ x, uint32_t n,
    const float* __restrict__ stats, float* __restrict__ screen,
    float* __restrict__ lbmax) {
  const uint32_t blocks = cols / 32;
  const uint32_t half = cols / 2;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid / warpSize;
  const uint32_t lane = tid % warpSize;
  const uint32_t row_base = (blockIdx.x * 8 + warp) * kRows;
  const uint32_t t0 = blockIdx.y * kTT;
  const uint32_t tn = min(kTT, n - t0);
  __shared__ float s_lb[8][kTT];
  const uint8_t* rp[kRows];
  const uint16_t* dp[kRows];
  bool row_ok[kRows];
#pragma unroll
  for (uint32_t r = 0; r < kRows; r++) {
    const uint32_t row = min(row_base + r, rows - 1);
    row_ok[r] = row_base + r < rows;
    rp[r] = hi4 + (uint64_t)row * half;
    dp[r] = d + (uint64_t)row * blocks;
  }
  float acc[kRows][kTT] = {};
  float ub[kRows][kTT] = {};
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    uint4 hv[kRows];
    float sc[kRows];
#pragma unroll
    for (uint32_t r = 0; r < kRows; r++) {
      hv[r] = *reinterpret_cast<const uint4*>(rp[r] + (uint64_t)b * 16);
      sc[r] = f16_to_f32(dp[r][b]);
    }
#pragma unroll
    for (uint32_t tt = 0; tt < kTT; tt++) {
      if (tt >= tn)
        continue;
      const float* xb = x + (uint64_t)(t0 + tt) * cols + (uint64_t)b * 32;
      float4 xf[8];
#pragma unroll
      for (int i = 0; i < 8; i++)
        xf[i] = *reinterpret_cast<const float4*>(xb + 4 * i);
      const float xv[32] = {
          xf[0].x, xf[0].y, xf[0].z, xf[0].w, xf[1].x, xf[1].y, xf[1].z,
          xf[1].w, xf[2].x, xf[2].y, xf[2].z, xf[2].w, xf[3].x, xf[3].y,
          xf[3].z, xf[3].w, xf[4].x, xf[4].y, xf[4].z, xf[4].w, xf[5].x,
          xf[5].y, xf[5].z, xf[5].w, xf[6].x, xf[6].y, xf[6].z, xf[6].w,
          xf[7].x, xf[7].y, xf[7].z, xf[7].w};
      const float hsum = stats[((size_t)(t0 + tt) * 2) * blocks + b];
      const float hl1 = stats[((size_t)(t0 + tt) * 2 + 1) * blocks + b];
#pragma unroll
      for (uint32_t r = 0; r < kRows; r++) {
        if (!row_ok[r])
          continue;
        const uint32_t words[4] = {hv[r].x, hv[r].y, hv[r].z, hv[r].w};
        float dot = 0.0f;
#pragma unroll
        for (int wi = 0; wi < 4; wi++) {
          const uint32_t word = words[wi];
#pragma unroll
          for (int bj = 0; bj < 4; bj++) {
            const uint32_t byte = (word >> (8 * bj)) & 0xffu;
            const int hlo = ((int)(byte << 28)) >> 28;
            const int hhi = ((int)(byte << 24)) >> 28;
            const int idx = wi * 8 + bj * 2;
            dot = __fmaf_rn((float)hlo, xv[idx], dot);
            dot = __fmaf_rn((float)hhi, xv[idx + 1], dot);
          }
        }
        const float scale = sc[r];
        const float approx = scale * (16.0f * dot + 7.5f * hsum);
        const float bound = fabsf(scale) * (7.5f * hl1);
        acc[r][tt] += approx;
        ub[r][tt] += bound;
      }
    }
  }
  float mymax[kTT];
#pragma unroll
  for (uint32_t tt = 0; tt < kTT; tt++)
    mymax[tt] = -FLT_MAX;
#pragma unroll
  for (uint32_t r = 0; r < kRows; r++) {
    if (!row_ok[r])
      continue;
#pragma unroll
    for (uint32_t tt = 0; tt < kTT; tt++) {
      if (tt >= tn)
        continue;
      const float a = warp_sum(acc[r][tt]);
      const float b = warp_sum(ub[r][tt]);
      if (lane == 0) {
        const size_t base = ((size_t)(t0 + tt) * 2) * rows;
        screen[base + row_base + r] = a;
        screen[base + rows + row_base + r] = b;
        const float safe_b = b * 1.002f + 1e-3f;
        mymax[tt] = fmaxf(mymax[tt], a - safe_b);
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (uint32_t tt = 0; tt < kTT; tt++)
      s_lb[warp][tt] = mymax[tt];
  }
  __syncthreads();
  if (tid < tn) {
    float m = s_lb[0][tid];
#pragma unroll
    for (int w = 1; w < 8; w++)
      m = fmaxf(m, s_lb[w][tid]);
    head_atomic_max_float(lbmax + tid, m);
  }
}

__global__ __launch_bounds__(256) void head_exact_screen_kernel(
    const uint8_t* __restrict__ q8, const uint16_t* __restrict__ d,
    uint32_t ldq, uint32_t rows, uint32_t cols, const float* __restrict__ x,
    uint32_t n, const float* __restrict__ screen,
    const float* __restrict__ lbmax, uint64_t* __restrict__ best) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid / warpSize;
  const uint32_t lane = tid % warpSize;
  const uint32_t row = blockIdx.x * 8 + warp;
  if (row >= rows)
    return;
  const uint32_t blocks = cols / 32;
  uint32_t mask = 0;
  for (uint32_t t = 0; t < n; t++) {
    const size_t base = ((size_t)t * 2) * rows;
    const float a = screen[base + row];
    const float b = screen[base + rows + row];
    if (a + (b * 1.002f + 1e-3f) >= lbmax[t] - 1e-4f)
      mask |= 1u << t;
  }
  if (mask == 0)
    return;
  const uint8_t* rp = q8 + (uint64_t)row * ldq;
  const uint16_t* dp = d + (uint64_t)row * blocks;
  float acc[8] = {};
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    const uint4 lo = *reinterpret_cast<const uint4*>(rp + (uint64_t)b * 32);
    const uint4 hi =
        *reinterpret_cast<const uint4*>(rp + (uint64_t)b * 32 + 16);
    const float sc = f16_to_f32(dp[b]);
    const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    for (uint32_t t = 0; t < n; t++) {
      if ((mask & (1u << t)) == 0)
        continue;
      const float* xb = x + (uint64_t)t * cols + (uint64_t)b * 32;
      float4 xf[8];
#pragma unroll
      for (int i = 0; i < 8; i++)
        xf[i] = *reinterpret_cast<const float4*>(xb + 4 * i);
      const float xv[32] = {
          xf[0].x, xf[0].y, xf[0].z, xf[0].w, xf[1].x, xf[1].y, xf[1].z,
          xf[1].w, xf[2].x, xf[2].y, xf[2].z, xf[2].w, xf[3].x, xf[3].y,
          xf[3].z, xf[3].w, xf[4].x, xf[4].y, xf[4].z, xf[4].w, xf[5].x,
          xf[5].y, xf[5].z, xf[5].w, xf[6].x, xf[6].y, xf[6].z, xf[6].w,
          xf[7].x, xf[7].y, xf[7].z, xf[7].w};
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; w++) {
        const uint32_t word = words[w];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float qv =
              (float)static_cast<std::int8_t>((word >> (8 * j)) & 0xffu);
          sum = __fmaf_rn(qv, xv[w * 4 + j], sum);
        }
      }
      acc[t] += sc * sum;
    }
  }
  for (uint32_t t = 0; t < n; t++) {
    if ((mask & (1u << t)) == 0)
      continue;
    const float v = warp_sum(acc[t]);
    if (lane == 0) {
      const uint32_t bits = __float_as_uint(v);
      const uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
      const uint64_t key =
          ((uint64_t)ord << 32) | (uint64_t)(0xffffffffu - row);
      head_atomic_max_u64(best + t, key);
    }
  }
}

extern "C" int nemo_head_greedy_argmax(
    const uint8_t* hi4, const uint8_t* lo4, const uint8_t* q8_qs,
    const uint16_t* q8_d, uint32_t ldq, uint32_t rows, uint32_t cols,
    const float* x, uint32_t n, float* screen, float* stats, uint64_t* best) {
  if (rows == 0 || cols == 0 || n == 0 || n > 8 || (cols % 32) != 0)
    return 1;
  if (hi4 == nullptr || lo4 == nullptr || q8_qs == nullptr || q8_d == nullptr ||
      x == nullptr || screen == nullptr || stats == nullptr || best == nullptr)
    return 1;
  const uint32_t blocks = cols / 32;
  if (hipMemset(best, 0, (size_t)n * sizeof(uint64_t)) != hipSuccess)
    return 1;
  head_stats_kernel<<<dim3(blocks, n), 32>>>(x, cols, blocks, stats);
  float* lbmax = screen + (size_t)2 * 8 * rows;
  head_init_lbmax_kernel<<<1, 32>>>(lbmax, n);
  const auto launch_screen = [&](auto tt_tag, auto rows_tag) {
    constexpr uint32_t kTT = decltype(tt_tag)::value;
    constexpr uint32_t kRows = decltype(rows_tag)::value;
    const uint32_t gx = (rows + 8 * kRows - 1) / (8 * kRows);
    const uint32_t gy = (n + kTT - 1) / kTT;
    head_screen_kernel<kTT, kRows><<<dim3(gx, gy), 256>>>(
        hi4, q8_d, rows, cols, x, n, stats, screen, lbmax);
  };
  if (n <= 2)
    launch_screen(std::integral_constant<uint32_t, 2>{},
                  std::integral_constant<uint32_t, 2>{});
  else if (n <= 4)
    launch_screen(std::integral_constant<uint32_t, 4>{},
                  std::integral_constant<uint32_t, 2>{});
  else
    launch_screen(std::integral_constant<uint32_t, 8>{},
                  std::integral_constant<uint32_t, 2>{});
  head_exact_screen_kernel<<<(rows + 7) / 8, 256>>>(
      q8_qs, q8_d, ldq, rows, cols, x, n, screen, lbmax, best);
  return launch_ok("head greedy argmax");
}

extern "C" int nemo_q8_packed_to_q4(const uint8_t* qs, const uint16_t* d,
                                    uint32_t ldq, uint8_t* qs4, uint16_t* d4,
                                    uint32_t rows, uint32_t k) {
  if (rows == 0 || k == 0) {
    if (k % 32 != 0)
      return 1;
    return 0;
  }
  if (k % 32 != 0 || qs == nullptr || d == nullptr || qs4 == nullptr ||
      d4 == nullptr)
    return 1;
  const uint32_t kb = k / 32;
  const uint64_t blocks = (uint64_t)rows * kb;
  q8_packed_to_q4_kernel<<<(uint32_t)((blocks + 255) / 256), 256>>>(
      reinterpret_cast<const int8_t*>(qs), d, ldq, qs4, d4, kb, blocks);
  return launch_ok("q8 packed to q4");
}

extern "C" int nemo_q6_k_to_q4(const uint8_t* w, uint8_t* qs, uint16_t* d,
                               uint32_t rows, uint32_t k) {
  if (rows == 0 || k == 0 || k % 256 != 0)
    return 1;
  const uint64_t total = (uint64_t)rows * (k / 32);
  const uint64_t blocks = (total + 255) / 256;
  q6_k_to_q4_kernel<<<(uint32_t)blocks, 256>>>(w, qs, d, rows, k);
  return launch_ok("q6_k to q4");
}
extern "C" int nemo_q4_gemv(const uint8_t* qs, const uint16_t* d,
                            const float* x, float* y, uint32_t rows,
                            uint32_t k) {
  if (rows == 0 || k == 0 || k % 32 != 0)
    return 1;
  constexpr int kWaves = 8;
  const uint32_t grid = (rows + kWaves * 2 - 1) / (kWaves * 2);
  q4_gemv_kernel<<<grid, 256>>>(qs, d, x, y, rows, k);
  return launch_ok("q4 gemv");
}

extern "C" int nemo_matmul_q6_k(const uint8_t* w, const float* x, float* out,
                                uint32_t rows, uint32_t k, uint32_t n) {
  if (rows == 0 || k == 0 || n == 0)
    return 0;
  if (k % 256 != 0)
    return 1;
  const uint32_t rows_per_block = kThreads / 32;
  if (n == 1) {
    const dim3 g((rows + rows_per_block * 4 - 1) / (rows_per_block * 4));
    matmul_q6_k_rows4_kernel<<<g, kThreads>>>(w, x, out, rows, k);
    return launch_ok("q6_k matmul rows4");
  }
  const uint32_t token_tile = n <= 2 ? 2 : n <= 4 ? 4 : 8;
  const dim3 grid((rows + rows_per_block * 8 - 1) / (rows_per_block * 8),
                  (n + token_tile - 1) / token_tile);
  if (token_tile == 2)
    matmul_q6_k_shared_tokens_kernel<2>
        <<<grid, kThreads>>>(w, x, out, rows, k, n);
  else if (token_tile == 4)
    matmul_q6_k_shared_tokens_kernel<4>
        <<<grid, kThreads>>>(w, x, out, rows, k, n);
  else
    matmul_q6_k_shared_tokens_kernel<8>
        <<<grid, kThreads>>>(w, x, out, rows, k, n);
  return launch_ok("q6_k matmul");
}

extern "C" int nemo_embed_gather_streams_q5_k(const uint8_t* table,
                                              const int32_t* tokens, float* s0,
                                              float* s1, float* s2, uint32_t n,
                                              uint32_t dim) {
  if (n == 0)
    return 0;
  if (dim % 256 != 0)
    return 1;
  embed_gather_streams_q5_k_kernel<<<n, kThreads>>>(table, tokens, s0, s1, s2,
                                                    n, dim);
  return launch_ok("embed gather q5_k");
}

__device__ __forceinline__ float nemo_dot_f16words(const uint32_t* w,
                                                   const float* x) {
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const nemo_iq_h2 h = __builtin_bit_cast(nemo_iq_h2, w[i]);
    sum = __fmaf_rn((float)h[0], x[2 * i], sum);
    sum = __fmaf_rn((float)h[1], x[2 * i + 1], sum);
  }
  return sum;
}

template<int kType>
__global__ __launch_bounds__(256) void gguf_experts_gemv_vec_kernel(
    const uint8_t* __restrict__ w, uint64_t expert_bytes,
    const int32_t* __restrict__ ids, uint32_t slots,
    const float* __restrict__ x, uint32_t x_slot, uint32_t slots_per_x,
    float* __restrict__ y, uint32_t m, uint32_t k) {
  __shared__ uint2 grid_tbl[kType == 17 ? 512 : (kType == 39 ? 1 : 256)];
  __shared__ uint2 sign_tbl[kType == 39 ? 1 : 128];
  const uint32_t tid = threadIdx.x;
  if constexpr (kType == 16) {
    for (uint32_t i = tid; i < 256; i += 256)
      grid_tbl[i] = nemo_iq2_selector(iq2xxs_grid[i]);
    if (tid < 128)
      sign_tbl[tid] = nemo_iq_sign_bytes(ksigns_iq2xs[tid]);
  } else if constexpr (kType == 17) {
    for (uint32_t i = tid; i < 512; i += 256)
      grid_tbl[i] = nemo_iq2_selector(iq2xs_grid[i]);
    if (tid < 128)
      sign_tbl[tid] = nemo_iq_sign_bytes(ksigns_iq2xs[tid]);
  } else if constexpr (kType == 18) {
    for (uint32_t i = tid; i < 256; i += 256)
      grid_tbl[i] = nemo_iq3_entry(iq3xxs_grid[i]);
    if (tid < 128)
      sign_tbl[tid] = nemo_iq_sign_bytes(ksigns_iq2xs[tid]);
  }
  __syncthreads();
  if (blockIdx.y >= slots)
    return;
  const uint32_t warp = tid / warpSize;
  const uint32_t lane = tid % warpSize;
  constexpr uint32_t kRowsPerWarp = 4;
  const uint32_t row_base =
      (blockIdx.x * (blockDim.x / warpSize) + warp) * kRowsPerWarp;
  if (row_base >= m)
    return;
  const uint32_t slot = blockIdx.y;
  const int32_t expert = ids[slot];
  if (expert < 0)
    return;
  const uint32_t row_count = min(kRowsPerWarp, m - row_base);
  const uint32_t per_x = slots_per_x ? slots_per_x : 1u;
  const float* x_row = x + (uint64_t)(slot / per_x) * x_slot;
  constexpr int kBlockBytes = kType == 39   ? 17
                              : kType == 16 ? 66
                              : kType == 17 ? 74
                                            : 98;
  const uint32_t blocks = kType == 39 ? k / 32 : k / 256;
  const uint32_t row_bytes = blocks * kBlockBytes;
  const uint32_t groups = k / 32;
  const uint8_t* expert_base = w + (uint64_t)expert * expert_bytes;
  const uint8_t* rp[kRowsPerWarp];
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; r++)
    if (r < row_count)
      rp[r] = expert_base + (uint64_t)(row_base + r) * row_bytes;
  float acc[kRowsPerWarp] = {};
  for (uint32_t g = lane; g < groups; g += warpSize) {
    const float* xb = x_row + (uint64_t)g * 32;
    float4 xf[8];
#pragma unroll
    for (int i = 0; i < 8; i++)
      xf[i] = *reinterpret_cast<const float4*>(xb + 4 * i);
    const float xv[32] = {
        xf[0].x, xf[0].y, xf[0].z, xf[0].w, xf[1].x, xf[1].y, xf[1].z, xf[1].w,
        xf[2].x, xf[2].y, xf[2].z, xf[2].w, xf[3].x, xf[3].y, xf[3].z, xf[3].w,
        xf[4].x, xf[4].y, xf[4].z, xf[4].w, xf[5].x, xf[5].y, xf[5].z, xf[5].w,
        xf[6].x, xf[6].y, xf[6].z, xf[6].w, xf[7].x, xf[7].y, xf[7].z, xf[7].w};
#pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; r++) {
      if (r >= row_count)
        continue;
      uint32_t outw[16];
      if constexpr (kType == 39) {
        const uint8_t* blk = rp[r] + (uint64_t)g * 17;
        const uint4 codes = *reinterpret_cast<const uint4*>(blk + 1);
        const float sf = mxfp4_scale(blk[0]);
        nemo_iq_h16 lo = nemo_fp4_to_half(codes, 0);
        nemo_iq_h16 hi = nemo_fp4_to_half(codes, 4);
#pragma unroll
        for (int i = 0; i < 16; i++) {
          lo[i] = static_cast<_Float16>(static_cast<float>(lo[i]) * sf);
          hi[i] = static_cast<_Float16>(static_cast<float>(hi[i]) * sf);
        }
        const nemo_iq_u8 lo_u = __builtin_bit_cast(nemo_iq_u8, lo);
        const nemo_iq_u8 hi_u = __builtin_bit_cast(nemo_iq_u8, hi);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          outw[i] = lo_u[i];
          outw[8 + i] = hi_u[i];
        }
      } else {
        const uint32_t sb = g >> 3, ib = g & 7;
        if constexpr (kType == 18) {
          const uint8_t* blk = rp[r] + (uint64_t)sb * 98;
          const float d = f16_to_f32(ld_u16(blk));
          uint32_t qw[2];
          __builtin_memcpy(qw, blk + 2 + ib * 8, 8);
          const uint32_t aux = ld_u32(blk + 66 + ib * 4);
          const float scale = d * (0.5f + (float)(aux >> 28)) * 0.5f * 64.0f;
          const uint32_t scbits = nemo_iq_pack_half2(scale, scale);
#pragma unroll
          for (int l = 0; l < 4; l++) {
            const uint32_t b0 = 2 * l, b1 = b0 + 1;
            const uint8_t q0 = (uint8_t)(qw[b0 / 4] >> (8 * (b0 % 4)));
            const uint8_t q1 = (uint8_t)(qw[b1 / 4] >> (8 * (b1 % 4)));
            const uint2 sg = sign_tbl[(aux >> (7 * l)) & 127u];
            nemo_iq3_apply(grid_tbl[q0], grid_tbl[q1], sg, scbits,
                           &outw[4 * l]);
          }
        } else if constexpr (kType == 16) {
          const uint8_t* blk = rp[r] + (uint64_t)sb * 66;
          const float d = f16_to_f32(ld_u16(blk));
          uint32_t qw[2];
          __builtin_memcpy(qw, blk + 2 + ib * 8, 8);
          const uint32_t aux = qw[1];
          const float scale = d * (0.5f + (float)(aux >> 28)) * 0.25f * 64.0f;
          const uint32_t scbits = nemo_iq_pack_half2(scale, scale);
#pragma unroll
          for (int l = 0; l < 4; l++) {
            const uint8_t qi = (uint8_t)(qw[0] >> (8 * l));
            const uint2 sg = sign_tbl[(aux >> (7 * l)) & 127u];
            nemo_iq_apply(grid_tbl[qi], sg, scbits, &outw[4 * l]);
          }
        } else {
          const uint8_t* blk = rp[r] + (uint64_t)sb * 74;
          const float d = f16_to_f32(ld_u16(blk));
          const uint8_t sc = blk[66 + ib];
          const float d0 = d * (0.5f + (float)(sc & 0x0f)) * 0.25f * 64.0f;
          const float d1 = d * (0.5f + (float)(sc >> 4)) * 0.25f * 64.0f;
          uint32_t qh[2];
          __builtin_memcpy(qh, blk + 2 + ib * 8, 8);
#pragma unroll
          for (int l = 0; l < 4; l++) {
            const uint32_t ww = qh[l / 2];
            const uint16_t qs = (uint16_t)(ww >> (16 * (l % 2)));
            const float ds = l < 2 ? d0 : d1;
            const uint32_t scbits = nemo_iq_pack_half2(ds, ds);
            nemo_iq_apply(grid_tbl[qs & 511u], sign_tbl[qs >> 9], scbits,
                          &outw[4 * l]);
          }
        }
      }
      acc[r] += nemo_dot_f16words(outw, xv);
    }
  }
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; r++) {
    if (r >= row_count)
      continue;
    acc[r] = warp_sum(acc[r]);
    if (lane == 0)
      y[(uint64_t)slot * m + row_base + r] = acc[r];
  }
}

extern "C" int nemo_iq_gemv_experts(int type, const uint8_t* w,
                                    uint64_t expert_bytes, const int32_t* ids,
                                    uint32_t slots, const float* x,
                                    uint32_t x_slot, uint32_t slots_per_x,
                                    float* y, uint32_t m, uint32_t k) {
  if (slots == 0 || m == 0 || k == 0)
    return 0;
  if (k % 256 != 0)
    return 1;
  const uint32_t rows_per_block = (kThreads / 32) * 4;
  const dim3 grid((m + rows_per_block - 1) / rows_per_block, slots);
  if (type == 16)
    gguf_experts_gemv_vec_kernel<16><<<grid, kThreads>>>(
        w, expert_bytes, ids, slots, x, x_slot, slots_per_x, y, m, k);
  else if (type == 17)
    gguf_experts_gemv_vec_kernel<17><<<grid, kThreads>>>(
        w, expert_bytes, ids, slots, x, x_slot, slots_per_x, y, m, k);
  else if (type == 18)
    gguf_experts_gemv_vec_kernel<18><<<grid, kThreads>>>(
        w, expert_bytes, ids, slots, x, x_slot, slots_per_x, y, m, k);
  else
    return 1;
  return launch_ok("iq experts");
}

extern "C" int nemo_rms_norm(const float* x, const float* weight, float* out,
                             uint32_t rows, uint32_t n, float eps) {
  if (rows == 0)
    return 0;
  rms_norm_kernel<<<rows, kThreads>>>(x, weight, out, n, eps);
  return launch_ok("rms norm");
}

extern "C" int nemo_layer_norm(const float* x, const float* weight,
                               const float* bias, float* out, uint32_t rows,
                               uint32_t n, float eps) {
  if (rows == 0)
    return 0;
  layer_norm_kernel<<<rows, kThreads>>>(x, weight, bias, out, n, eps);
  return launch_ok("layer norm");
}

extern "C" int nemo_hc_read_norm(const float* s0, const float* s1,
                                 const float* s2, const float* read_w,
                                 const float* norm_w, float* out, uint32_t n,
                                 uint32_t dim, float eps) {
  if (n == 0)
    return 0;
  hc_read_norm_kernel<<<n, kThreads>>>(s0, s1, s2, read_w, norm_w, out, dim,
                                       eps);
  return launch_ok("hc read norm");
}
extern "C" int nemo_hc_read_norm2(const float* s0, const float* s1,
                                  const float* s2, const float* read_w1,
                                  const float* norm_w1, float* out1,
                                  const float* read_w2, const float* norm_w2,
                                  float* out2, uint32_t n, uint32_t dim,
                                  float eps) {
  if (n == 0)
    return 0;
  hc_read_norm2_kernel<<<n, kThreads>>>(s0, s1, s2, read_w1, norm_w1, out1,
                                        read_w2, norm_w2, out2, dim, eps);
  return launch_ok("hc read norm 2");
}

extern "C" int nemo_hc_write(float* s0, float* s1, float* s2,
                             const float* mix_diag, const float* write_w,
                             const float* update, uint32_t n, uint32_t dim) {
  if (n == 0)
    return 0;
  const uint64_t count = (uint64_t)n * dim;
  const uint32_t blocks = (uint32_t)((count + kThreads - 1) / kThreads);
  hc_write_kernel<<<blocks, kThreads>>>(s0, s1, s2, mix_diag, write_w, update,
                                        n, dim);
  return launch_ok("hc write");
}
extern "C" int nemo_hc_write_add(float* s0, float* s1, float* s2,
                                 const float* mix_diag, const float* write_w,
                                 const float* u, const float* v, uint32_t n,
                                 uint32_t dim) {
  if (n == 0)
    return 0;
  const uint64_t count = (uint64_t)n * dim;
  const uint32_t blocks = (uint32_t)((count + kThreads - 1) / kThreads);
  hc_write_add_kernel<<<blocks, kThreads>>>(s0, s1, s2, mix_diag, write_w, u, v,
                                            n, dim);
  return launch_ok("hc write add");
}

extern "C" int nemo_hc_write_read_norm(
    float* s0, float* s1, float* s2, const float* mix_diag,
    const float* write_w, const float* update, const float* update2,
    const float* read_w1, const float* norm_w1, float* out1,
    const float* read_w2, const float* norm_w2, float* out2, uint32_t n,
    uint32_t dim, float eps) {
  if (n == 0)
    return 0;
  if (dim != 3072)
    return 1;
  if (read_w2 != nullptr)
    hc_write_read_norm_kernel<true>
        <<<n, 256>>>(s0, s1, s2, mix_diag, write_w, update, update2, read_w1,
                     norm_w1, out1, read_w2, norm_w2, out2, dim, eps);
  else
    hc_write_read_norm_kernel<false>
        <<<n, 256>>>(s0, s1, s2, mix_diag, write_w, update, update2, read_w1,
                     norm_w1, out1, nullptr, nullptr, nullptr, dim, eps);
  return launch_ok("hc write read norm");
}

extern "C" int nemo_streams_init(const float* x, float* s0, float* s1,
                                 float* s2, uint32_t n, uint32_t dim) {
  const uint64_t count = (uint64_t)n * dim;
  if (count == 0)
    return 0;
  const uint32_t blocks = (uint32_t)((count + kThreads - 1) / kThreads);
  streams_init_kernel<<<blocks, kThreads>>>(x, s0, s1, s2, count);
  return launch_ok("streams init");
}

extern "C" int nemo_embed_gather(const uint16_t* table, const int32_t* tokens,
                                 float* out, uint32_t n, uint32_t dim) {
  if (n == 0)
    return 0;
  embed_gather_kernel<<<n, std::min<uint32_t>(dim, 1024)>>>(table, tokens, out,
                                                            n, dim);
  return launch_ok("embed gather");
}

extern "C" int nemo_embed_gather_streams(const uint16_t* table,
                                         const int32_t* tokens, float* s0,
                                         float* s1, float* s2, uint32_t n,
                                         uint32_t dim) {
  if (n == 0)
    return 0;
  embed_gather_streams_kernel<<<n, std::min<uint32_t>(dim, 1024)>>>(
      table, tokens, s0, s1, s2, n, dim);
  return launch_ok("embed gather streams");
}

extern "C" int nemo_embed_gather_streams_q8(const uint8_t* table,
                                            const int32_t* tokens, float* s0,
                                            float* s1, float* s2, uint32_t n,
                                            uint32_t dim) {
  if (n == 0)
    return 0;
  if (dim % 32 != 0)
    return 1;
  embed_gather_streams_q8_kernel<<<n, std::min<uint32_t>(dim, 1024)>>>(
      table, tokens, s0, s1, s2, n, dim);
  return launch_ok("embed gather streams q8");
}

extern "C" int nemo_relu_sqr_clamp_stream(float* x, uint64_t count, float limit,
                                          void* stream) {
  if (count == 0)
    return 0;
  const uint64_t blocks = (count + kThreads - 1) / kThreads;
  relu_sqr_clamp_kernel<<<(uint32_t)blocks, kThreads, 0,
                          reinterpret_cast<hipStream_t>(stream)>>>(x, count,
                                                                   limit);
  return launch_ok("relu sqr clamp");
}
extern "C" int nemo_relu_sqr_clamp(float* x, uint64_t count, float limit) {
  return nemo_relu_sqr_clamp_stream(x, count, limit, nullptr);
}

extern "C" int nemo_add_inplace(float* dst, const float* src, uint64_t count) {
  if (count == 0)
    return 0;
  const uint64_t blocks = (count + kThreads - 1) / kThreads;
  add_inplace_kernel<<<(uint32_t)blocks, kThreads>>>(dst, src, count);
  return launch_ok("add inplace");
}

extern "C" int nemo_scale_inplace(float* x, uint64_t count, float scale) {
  if (count == 0)
    return 0;
  const uint64_t blocks = (count + kThreads - 1) / kThreads;
  scale_inplace_kernel<<<(uint32_t)blocks, kThreads>>>(x, count, scale);
  return launch_ok("scale");
}

extern "C" int nemo_qkv_pack(const float* q, const float* k, const float* v,
                             float* qkv, uint32_t n) {
  const uint64_t count = (uint64_t)n * kGdpChannels;
  if (count == 0)
    return 0;
  const uint64_t blocks = (count + kThreads - 1) / kThreads;
  qkv_pack_kernel<<<(uint32_t)blocks, kThreads>>>(q, k, v, qkv, n);
  return launch_ok("qkv pack");
}

extern "C" int nemo_gdp_conv_direct(const float* q, const float* k,
                                    const float* v, const float* weight,
                                    float* state, float* out, uint32_t n,
                                    float* snapshots, uint64_t snapshot_stride,
                                    uint32_t capture_tokens) {
  if (n == 0)
    return 0;
  gdp_conv_direct_kernel<<<n, 256>>>(q, k, v, weight, state, out, n,
                                     kGdpChannels, snapshots, snapshot_stride,
                                     capture_tokens);
  if (launch_ok("gdp conv direct") != 0)
    return 1;
  gdp_conv_state_kernel<<<((kGdpChannels + 255) / 256), 256>>>(
      q, k, v, state, state, n, kGdpChannels);
  return launch_ok("gdp conv state");
}

extern "C" int nemo_conv1d_silu_state(const float* qkv, const float* weight,
                                      float* state, float* out, uint32_t n,
                                      uint32_t channels, uint32_t kernel,
                                      float* snapshots,
                                      uint64_t snapshot_stride,
                                      uint32_t capture_tokens) {
  if (n == 0 || channels == 0 || kernel != 4)
    return kernel == 4 ? 0 : 1;
  const uint32_t blocks = (channels + kThreads - 1) / kThreads;
  conv1d_silu_state_kernel<<<blocks, kThreads>>>(
      qkv, weight, state, out, n, channels, snapshots, snapshot_stride,
      capture_tokens);
  return launch_ok("conv1d");
}

extern "C" int nemo_gdp_prep(const float* mixed, const float* alpha,
                             const float* beta_logits, const float* dt_bias,
                             const float* ssm_a, float* q_buf, float* k_buf,
                             float* v_buf, float* g_buf, float* beta_buf,
                             uint32_t n, float decay_min, int has_decay_min) {
  if (n == 0)
    return 0;
  const uint32_t warps = kThreads / 32;
  const uint32_t blocks = (n * kGdpHeads + warps - 1) / warps;
  gdp_prep_kernel<<<blocks, kThreads>>>(mixed, alpha, beta_logits, dt_bias,
                                        ssm_a, q_buf, k_buf, v_buf, g_buf,
                                        beta_buf, n, decay_min, has_decay_min);
  return launch_ok("gdp prep");
}

extern "C" int nemo_gdp_prep_fused(
    const float* q_raw, const float* k_raw, const float* v_raw,
    const float* conv_weight, float* conv_state, const float* alpha,
    const float* beta_logits, const float* dt_bias, const float* ssm_a,
    float* q_buf, float* k_buf, float* v_buf, float* g_buf, float* beta_buf,
    uint32_t n, float decay_min, int has_decay_min, float* snapshots,
    uint64_t snapshot_stride, uint32_t capture_tokens) {
  if (n == 0)
    return 0;
  const uint32_t warps_per_block = kThreads / 32;
  const uint32_t blocks =
      (n * kGdpHeads + warps_per_block - 1) / warps_per_block;
  gdp_prep_fused_kernel<<<blocks, kThreads>>>(
      q_raw, k_raw, v_raw, conv_weight, conv_state, alpha, beta_logits, dt_bias,
      ssm_a, q_buf, k_buf, v_buf, g_buf, beta_buf, n, decay_min, has_decay_min,
      snapshots, snapshot_stride, capture_tokens);
  if (launch_ok("gdp prep fused") != 0)
    return 1;
  gdp_conv_state_kernel<<<((kGdpChannels + 255) / 256), 256>>>(
      q_raw, k_raw, v_raw, conv_state, conv_state, n, kGdpChannels);
  return launch_ok("gdp conv state");
}

extern "C" int nemo_gdp_recurrence(const float* q_buf, const float* k_buf,
                                   const float* v_buf, const float* g_buf,
                                   const float* beta_buf, float* state,
                                   float* out_raw, uint32_t n, float* snapshots,
                                   uint64_t snapshot_stride,
                                   uint32_t capture_tokens) {
  if (n == 0)
    return 0;
  const dim3 grid(kGdpHeads, kGdpV / kNanoRecurRowsPerBlock);
  if (snapshots != nullptr && capture_tokens > 0)
    gdp_recurrence_nano_kernel<true><<<grid, 32>>>(
        q_buf, k_buf, v_buf, g_buf, beta_buf, state, out_raw,
        static_cast<int>(n), snapshots, snapshot_stride, capture_tokens);
  else
    gdp_recurrence_nano_kernel<false><<<grid, 32>>>(
        q_buf, k_buf, v_buf, g_buf, beta_buf, state, out_raw,
        static_cast<int>(n), snapshots, snapshot_stride, capture_tokens);
  return launch_ok("gdp recurrence");
}

extern "C" int nemo_gdp_gate_epilogue(const float* raw, const float* gate,
                                      const float* norm_w, float* out,
                                      uint32_t n, float eps) {
  if (n == 0)
    return 0;
  const uint32_t warps = kThreads / 32;
  const uint32_t blocks = (n * kGdpHeads + warps - 1) / warps;
  gdp_gate_epilogue_kernel<<<blocks, kThreads>>>(raw, gate, norm_w, out, n,
                                                 kGdpHeads * kGdpV, eps);
  return launch_ok("gdp gate epilogue");
}

extern "C" int nemo_route(const float* logits, const float* bias, int32_t* ids,
                          float* weights, uint32_t n, uint32_t n_experts,
                          uint32_t k, float route_scale, int norm_w) {
  if (n == 0)
    return 0;
  if (n_experts > 512 || k > 64 || k > n_experts)
    return 1;
  const uint32_t threads = 256;
  const uint32_t per_block = threads / 32;
  route_kernel<<<(n + per_block - 1) / per_block, threads>>>(
      logits, bias, ids, weights, n, n_experts, k, route_scale, norm_w);
  return launch_ok("route");
}

__global__ void mxfp4_gemv_experts_f16_kernel(
    const uint8_t* w, uint64_t expert_bytes, const int32_t* ids, uint32_t slots,
    const float* x, uint32_t x_slot, uint32_t slots_per_x, float* y, uint32_t m,
    uint32_t k) {
  __shared__ float2 table[256];
  for (uint32_t i = threadIdx.x; i < 256; i += blockDim.x) {
    const uint32_t byte = i;
    const uint32_t lo = byte & 15u;
    const uint32_t hi = byte >> 4;
    table[i] = make_float2(mxfp4_e2m1(lo), mxfp4_e2m1(hi));
  }
  __syncthreads();
  if (blockIdx.y >= slots)
    return;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint32_t lane = threadIdx.x % warpSize;
  constexpr uint32_t kRowsPerWarp = 4;
  const uint32_t row_base =
      (blockIdx.x * (blockDim.x / warpSize) + warp) * kRowsPerWarp;
  if (row_base >= m)
    return;
  const uint32_t slot = blockIdx.y;
  const int32_t expert = ids[slot];
  if (expert < 0)
    return;
  const uint32_t row_count = min(kRowsPerWarp, m - row_base);
  const uint32_t per_x = slots_per_x ? slots_per_x : 1u;
  const float* x_row = x + (uint64_t)(slot / per_x) * x_slot;
  const uint32_t blocks = k / 32;
  const uint32_t row_bytes = blocks * 17;
  const uint8_t* expert_base = w + (uint64_t)expert * expert_bytes;
  const uint8_t* wp[kRowsPerWarp];
  float acc[kRowsPerWarp] = {};
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; r++)
    if (r < row_count)
      wp[r] = expert_base + (uint64_t)(row_base + r) * row_bytes;
  for (uint32_t b = lane; b < blocks; b += warpSize) {
    const float* xb = x_row + (uint64_t)b * 32;
    float xv[32];
#pragma unroll
    for (int j = 0; j < 32; j++)
      xv[j] = xb[j];
#pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; r++) {
      if (r >= row_count)
        continue;
      const uint8_t* blk = wp[r] + (uint64_t)b * 17;
      const float scale = mxfp4_scale(blk[0]);
      const uint8_t* qs = blk + 1;
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; j++) {
        const float2 wv = table[qs[j]];
        sum = __fmaf_rn(wv.x, xv[j], sum);
        sum = __fmaf_rn(wv.y, xv[j + 16], sum);
      }
      acc[r] = __fmaf_rn(scale, sum, acc[r]);
    }
  }
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; r++) {
    if (r >= row_count)
      continue;
    acc[r] = warp_sum(acc[r]);
    if (lane == 0)
      y[(uint64_t)slot * m + row_base + r] = acc[r];
  }
}

extern "C" int nemo_mxfp4_gemv_experts_f16(const uint8_t* w,
                                           uint64_t expert_bytes,
                                           const int32_t* ids, uint32_t slots,
                                           const float* x, uint32_t x_slot,
                                           uint32_t slots_per_x, float* y,
                                           uint32_t m, uint32_t k) {
  if (slots == 0 || m == 0 || k == 0)
    return 0;
  if (w == nullptr || k % 32 != 0)
    return 1;
  const uint32_t rows_per_block = (kThreads / 32) * 4;
  const dim3 grid((m + rows_per_block - 1) / rows_per_block, slots);
  mxfp4_gemv_experts_f16_kernel<<<grid, kThreads>>>(
      w, expert_bytes, ids, slots, x, x_slot, slots_per_x, y, m, k);
  return launch_ok("mxfp4 experts f16 gemv");
}

extern "C" int nemo_mxfp4_gemv_experts(const uint8_t* w, uint64_t expert_bytes,
                                       const int32_t* ids, uint32_t slots,
                                       const float* x, uint32_t x_slot,
                                       uint32_t slots_per_x, float* y,
                                       uint32_t m, uint32_t k) {
  if (slots == 0 || m == 0 || k == 0)
    return 0;
  if (k % 32 != 0)
    return 1;
  const uint32_t rows_per_block = (kThreads / 32) * 4;
  const dim3 grid((m + rows_per_block - 1) / rows_per_block, slots);
  gguf_experts_gemv_vec_kernel<39><<<grid, kThreads>>>(
      w, expert_bytes, ids, slots, x, x_slot, slots_per_x, y, m, k);
  return launch_ok("mxfp4 experts");
}

extern "C" int nemo_mxfp4_gemv_experts_native(
    const uint8_t* packed, const uint8_t* scales, uint64_t packed_expert_bytes,
    uint64_t scale_expert_bytes, const int32_t* ids, uint32_t slots,
    const float* x, uint32_t x_slot, uint32_t slots_per_x, float* y, uint32_t m,
    uint32_t k) {
  if (slots == 0 || m == 0 || k == 0)
    return 0;
  if (k % 32 != 0)
    return 1;
  const uint32_t rows_per_block = (kThreads / 32) * 4;
  const dim3 grid((m + rows_per_block - 1) / rows_per_block, slots);
  mxfp4_gemv_experts_native_kernel<<<grid, kThreads>>>(
      packed, scales, packed_expert_bytes, scale_expert_bytes, ids, slots, x,
      x_slot, slots_per_x, y, m, k);
  return launch_ok("mxfp4 experts native");
}

extern "C" int nemo_moe_reduce(const float* down_slots, const float* weights,
                               float* out, uint32_t n_tokens, uint32_t k,
                               uint32_t width) {
  if (n_tokens == 0)
    return 0;
  moe_reduce_kernel<<<n_tokens, kThreads>>>(down_slots, weights, out, n_tokens,
                                            k, width);
  return launch_ok("moe reduce");
}
extern "C" int nemo_moe_reduce_f16(const uint16_t* down_slots,
                                   const float* weights, float* out,
                                   uint32_t n_tokens, uint32_t k,
                                   uint32_t width) {
  if (n_tokens == 0)
    return 0;
  moe_reduce_f16_kernel<<<n_tokens, kThreads>>>(down_slots, weights, out,
                                                n_tokens, k, width);
  return launch_ok("moe reduce f16");
}

extern "C" int nemo_kv_store_f16(const float* k, const float* v,
                                 uint16_t* k_cache, uint16_t* v_cache,
                                 uint32_t pos0, uint32_t n, uint32_t dim) {
  if (n == 0)
    return 0;
  const uint64_t count = (uint64_t)n * dim;
  const uint64_t blocks = (count + kThreads - 1) / kThreads;
  kv_store_f16_kernel<<<(uint32_t)blocks, kThreads>>>(k, v, k_cache, v_cache,
                                                      pos0, n, dim);
  return launch_ok("kv store");
}

extern "C" int nemo_indexer_k_store_f16(const float* ik, uint16_t* cache,
                                        uint32_t pos0, uint32_t n,
                                        uint32_t dim) {
  if (n == 0)
    return 0;
  const uint64_t count = (uint64_t)n * dim;
  const uint64_t blocks = (count + kThreads - 1) / kThreads;
  indexer_k_store_f16_kernel<<<(uint32_t)blocks, kThreads>>>(ik, cache, pos0, n,
                                                             dim);
  return launch_ok("indexer k store");
}

extern "C" int nemo_attention_dense(const float* q, const uint16_t* k_cache,
                                    const uint16_t* v_cache, float* out,
                                    uint32_t pos0, uint32_t n, uint32_t heads,
                                    uint32_t head_dim, float scale) {
  if (n == 0)
    return 0;
  if (head_dim != 256)
    return 1;
  const uint32_t warps_per_block = kThreads / 32;
  const uint32_t blocks = (n * heads + warps_per_block - 1) / warps_per_block;
  attention_dense_kernel<<<blocks, kThreads>>>(q, k_cache, v_cache, out, pos0,
                                               n, heads, head_dim, scale);
  return launch_ok("attention dense");
}

__global__ __launch_bounds__(256) void indexer_scores_wmma_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ ik_cache,
    const float* __restrict__ weights, float* __restrict__ scores,
    uint32_t pos0, uint32_t n, uint32_t stride) {
  using v16h = _Float16 __attribute__((ext_vector_type(16)));
  using v8f = float __attribute__((ext_vector_type(8)));
  constexpr int kKeyTile = 128;
  const uint32_t t0 = blockIdx.x * 4;
  const uint32_t kb = blockIdx.y;
  const uint32_t max_visible = pos0 + min(t0 + 3, n - 1) + 1;
  const uint32_t key0 = kb * kKeyTile;
  if (key0 >= max_visible)
    return;
  __shared__ __attribute__((aligned(16))) _Float16 qh[16][136];
  __shared__ __attribute__((aligned(16))) _Float16 ql[16][136];
  __shared__ float sh[16][kKeyTile];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const int ln = lane % 16, hi = lane / 16;
  for (int idx = tid; idx < 16 * 128; idx += 256) {
    const int row = idx / 128, d = idx % 128;
    const int ti = row / 4, h = row % 4;
    float v = 0.0f;
    if (t0 + ti < n)
      v = q[((std::size_t)(t0 + ti) * 4 + h) * 128 + d];
    const _Float16 a = static_cast<_Float16>(v);
    qh[row][d] = a;
    ql[row][d] = static_cast<_Float16>((v - static_cast<float>(a)) * 2048.0f);
  }
  __syncthreads();
  v8f acc = {0, 0, 0, 0, 0, 0, 0, 0};
  v8f accl = {0, 0, 0, 0, 0, 0, 0, 0};
  const uint32_t key = key0 + wave * 16 + ln;
  const uint16_t* kp = ik_cache + (std::size_t)min(key, stride - 1) * 128;
  const int row = ln;
  const auto wmma = [](v16h a, v16h b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
  };
#pragma unroll
  for (int st = 0; st < 8; ++st) {
    const int d = st * 16;
    const v16h a = *reinterpret_cast<const v16h*>(&qh[row][d]);
    const v16h al = *reinterpret_cast<const v16h*>(&ql[row][d]);
    const v16h b = *reinterpret_cast<const v16h*>(kp + d);
    acc = wmma(a, b, acc);
    accl = wmma(al, b, accl);
  }
  const int key_in_tile = wave * 16 + ln;
#pragma unroll
  for (int e = 0; e < 8; ++e)
    sh[2 * e + hi][key_in_tile] = acc[e] + accl[e] * (1.0f / 2048.0f);
  __syncthreads();
  for (int idx = tid; idx < 4 * kKeyTile; idx += 256) {
    const int ti = idx / kKeyTile, kk = idx % kKeyTile;
    const uint32_t t = t0 + ti;
    const uint32_t key_abs = key0 + kk;
    if (t >= n || key_abs > pos0 + t)
      continue;
    float sc = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const float d = sh[ti * 4 + h][kk];
      sc += fmaxf(d, 0.0f) * weights[(std::size_t)t * 4 + h];
    }
    scores[(std::size_t)t * stride + key_abs] = sc;
  }
}

extern "C" int nemo_indexer_scores(const float* q, const uint16_t* ik_cache,
                                   const float* weights, float* scores,
                                   uint32_t pos0, uint32_t n, uint32_t stride) {
  if (n == 0 || stride == 0)
    return 0;
  if (n >= 8) {
    const dim3 grid((n + 3) / 4, (stride + 127) / 128);
    indexer_scores_wmma_kernel<<<grid, kThreads>>>(q, ik_cache, weights, scores,
                                                   pos0, n, stride);
    return launch_ok("indexer scores wmma");
  }
  const uint32_t tiles = (stride + kIndexerKeyTile - 1) / kIndexerKeyTile;
  indexer_scores_kernel<<<dim3(n, tiles), kThreads>>>(q, ik_cache, weights,
                                                      scores, pos0, n, stride);
  return launch_ok("indexer scores");
}

extern "C" int nemo_indexer_topk(const float* scores, uint32_t pos0, uint32_t n,
                                 uint32_t stride, int32_t* indices,
                                 uint32_t* counts, uint32_t k) {
  if (n == 0 || k == 0)
    return 0;
  indexer_topk_kernel<<<n, kThreads>>>(scores, pos0, n, stride, indices, counts,
                                       k);
  return launch_ok("indexer topk");
}

extern "C" int nemo_attention_indexed(const float* q, const uint16_t* k_cache,
                                      const uint16_t* v_cache,
                                      const int32_t* indices,
                                      const uint32_t* counts, float* out,
                                      uint32_t pos0, uint32_t n, uint32_t heads,
                                      uint32_t head_dim, uint32_t k_stride,
                                      float scale) {
  if (n == 0)
    return 0;
  if (head_dim != 256)
    return 1;
  const uint32_t warps_per_block = kThreads / 32;
  const uint32_t blocks = (n * heads + warps_per_block - 1) / warps_per_block;
  attention_indexed_kernel<<<blocks, kThreads>>>(q, k_cache, v_cache, indices,
                                                 counts, out, pos0, n, heads,
                                                 head_dim, k_stride, scale);
  return launch_ok("attention indexed");
}

extern "C" int nemo_vision_im2col(const float* pixels, float* patches,
                                  uint32_t height, uint32_t width,
                                  uint32_t grid_w, uint32_t grid_h) {
  const uint64_t count = (uint64_t)grid_w * grid_h * kVisionPatchStride;
  const uint32_t blocks = static_cast<uint32_t>(
      std::min<uint64_t>((count + kThreads - 1) / kThreads, 65535));
  vision_im2col_kernel<<<blocks, kThreads>>>(pixels, patches, height, width,
                                             grid_w, grid_h);
  return launch_ok("vision im2col");
}

extern "C" int nemo_vision_rope2d(float* q, float* k, uint32_t grid_w,
                                  uint32_t tokens, uint32_t heads,
                                  uint32_t head_dim) {
  if (tokens == 0 || heads == 0 || head_dim % 2 != 0)
    return 0;
  const uint64_t count = (uint64_t)tokens * (head_dim / 2);
  const uint32_t blocks = static_cast<uint32_t>(
      std::min<uint64_t>((count + kThreads - 1) / kThreads, 65535));
  vision_rope2d_kernel<<<blocks, kThreads>>>(q, k, grid_w, tokens, heads,
                                             head_dim);
  return launch_ok("vision rope2d");
}

extern "C" int nemo_vision_attention(const float* q, const float* k,
                                     const float* v, float* out, uint32_t n,
                                     uint32_t heads, uint32_t head_dim) {
  if (n == 0 || heads == 0)
    return 0;
  if (head_dim > 256 || head_dim % 32 != 0)
    return 1;
  const uint32_t warps_per_block = kThreads / 32;
  const uint32_t blocks = (n * heads + warps_per_block - 1) / warps_per_block;
  vision_attention_kernel<<<blocks, kThreads>>>(q, k, v, out, n, heads,
                                                head_dim);
  return launch_ok("vision attention");
}

extern "C" int nemo_vision_gelu_tanh(float* x, uint64_t count) {
  if (count == 0)
    return 0;
  const uint64_t blocks =
      std::min<uint64_t>((count + kThreads - 1) / kThreads, 65535);
  vision_gelu_tanh_kernel<<<(uint32_t)blocks, kThreads>>>(x, count);
  return launch_ok("vision gelu");
}

extern "C" int nemo_vision_swiglu(float* gate, const float* up,
                                  uint64_t count) {
  if (count == 0)
    return 0;
  const uint64_t blocks =
      std::min<uint64_t>((count + kThreads - 1) / kThreads, 65535);
  vision_swiglu_kernel<<<(uint32_t)blocks, kThreads>>>(gate, up, count);
  return launch_ok("vision swiglu");
}

extern "C" int nemo_vision_patch_merge(const float* normed, float* merge_in,
                                       uint32_t grid_w, uint32_t tok_w,
                                       uint32_t tok_h) {
  const uint64_t count = (uint64_t)tok_w * tok_h * 2048 * 4;
  const uint64_t blocks =
      std::min<uint64_t>((count + kThreads - 1) / kThreads, 65535);
  vision_patch_merge_kernel<<<(uint32_t)blocks, kThreads>>>(
      normed, merge_in, grid_w, tok_w, tok_h);
  return launch_ok("vision patch merge");
}

extern "C" int nemo_apply_row_overrides(float* s0, float* s1, float* s2,
                                        const float* src, const uint8_t* mask,
                                        uint32_t n, uint32_t dim) {
  const uint64_t total = (uint64_t)n * dim;
  if (total == 0)
    return 0;
  const uint64_t blocks =
      std::min<uint64_t>((total + kThreads - 1) / kThreads, 65535);
  apply_row_overrides_kernel<<<(uint32_t)blocks, kThreads>>>(s0, s1, s2, src,
                                                             mask, n, dim);
  return launch_ok("row overrides");
}

extern "C" int nemo_select_rows(const float* x, const int32_t* indices,
                                float* out, uint32_t n, uint32_t width) {
  if (n == 0)
    return 0;
  select_rows_kernel<<<n, std::min<uint32_t>(width, 1024)>>>(x, indices, out, n,
                                                             width);
  return launch_ok("select rows");
}

extern "C" int nemo_concat2_rows(const float* a, const float* b, float* out,
                                 uint32_t n, uint32_t width) {
  const uint64_t count = (uint64_t)n * 2 * width;
  if (count == 0)
    return 0;
  const uint64_t blocks = (count + kThreads - 1) / kThreads;
  concat2_rows_kernel<<<(uint32_t)blocks, kThreads>>>(a, b, out, n, width);
  return launch_ok("concat2 rows");
}

extern "C" const char* nemo_hip_last_error(void) {
  const hipError_t err = hipGetLastError();
  return err == hipSuccess ? "" : hipGetErrorString(err);
}
