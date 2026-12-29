#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_attention_merge.hip.hpp"

// qwen4exp kernels: q/gate unpacking, RoPE, KV stores, indexer key pooling,
// selection compaction, and full attention (WMMA); block selection is in
// kernels_select.hip.cpp. They follow the layouts and
// operator formulas in reference.cpp.

namespace gufo::models::qwen4exp::rocm {

namespace {

__global__ void UnpackQGateKernel(const float* qg, std::uint32_t qg_stride,
                                  float* q, float* gate, float* k, float* v,
                                  std::uint32_t heads, std::uint32_t d,
                                  std::uint32_t kv_width) {
  const std::uint32_t t = blockIdx.x;
  const std::size_t width = static_cast<std::size_t>(heads) * d;
  const float* row = qg + static_cast<std::size_t>(t) * qg_stride;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const std::uint32_t h = i / d;
    const std::uint32_t j = i % d;
    q[t * width + i] = row[h * 2 * d + j];
    gate[t * width + i] = row[h * 2 * d + d + j];
  }
  // A stacked [q|gate ; k ; v] projection carries k and v after the heads.
  if (k != nullptr) {
    for (std::size_t i = threadIdx.x; i < kv_width; i += blockDim.x) {
      k[t * kv_width + i] = row[2 * width + i];
      v[t * kv_width + i] = row[2 * width + kv_width + i];
    }
  }
}

template <std::uint32_t kHeadsPerBlock, KvFormat kKv>
__device__ __forceinline__ void StorePreparedKv(
    const float* norm, const float* vnorm, const float* vraw,
    float* wave_min, float* wave_max, __half* k_cache, __half* v_cache,
    std::uint32_t pos,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t first, std::uint32_t live, std::uint32_t tid,
    KvSideCache side, std::uint32_t ring_mask, bool native_side) {
  const std::uint32_t cache_pos = ring_mask ? (pos & ring_mask) : pos;
  const std::uint32_t lane = tid & 31u, wave = tid >> 5u;
  std::uint32_t side_slot = 0;
  const bool side_ok =
      kKv == KvFormat::kInt2 && KvSideWriteSlot(side, pos, &side_slot);
  const std::size_t kv_width = static_cast<std::size_t>(kv_heads) * d;
  const auto stat = [&](std::uint32_t kind, std::uint32_t j, std::uint32_t w) {
    return (kind * kHeadsPerBlock + j) * 8u + w;
  };
  __syncthreads();
  if constexpr (kKv == KvFormat::kInt8) {
#pragma unroll
    for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
      const std::uint32_t h = first + j;
      const bool active = j < live && h >= heads && tid < d;
      const float kv = active ? norm[j * 256u + tid] : 0.0f;
      const float vv = active ? vraw[j] : 0.0f;
      float km = fabsf(kv), vm = fabsf(vv);
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        km = fmaxf(km, XorLane(km, offset));
        vm = fmaxf(vm, XorLane(vm, offset));
      }
      if (lane == 0) {
        wave_max[stat(0, j, wave)] = km;
        wave_max[stat(1, j, wave)] = vm;
      }
    }
    __syncthreads();
    const std::size_t stride = KvI8RowBytes(kv_heads, d);
    const std::uint32_t blocks = KvI8Blocks(d);
    auto* k_rows =
        reinterpret_cast<std::uint8_t*>(k_cache) + std::size_t{cache_pos} * stride;
    auto* v_rows =
        reinterpret_cast<std::uint8_t*>(v_cache) + std::size_t{cache_pos} * stride;
#pragma unroll
    for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
      const std::uint32_t h = first + j;
      if (j >= live || h < heads)
        continue;
      const std::uint32_t head = h - heads;
      if (tid < blocks) {
        const std::uint32_t w = tid * 2;
        const float km =
            fmaxf(wave_max[stat(0, j, w)], wave_max[stat(0, j, w + 1)]);
        const float vm =
            fmaxf(wave_max[stat(1, j, w)], wave_max[stat(1, j, w + 1)]);
        *reinterpret_cast<__half*>(k_rows + kv_width +
                                   (head * blocks + tid) * 2) =
            KvI8ScaleHalf(km);
        *reinterpret_cast<__half*>(v_rows + kv_width +
                                   (head * blocks + tid) * 2) =
            KvI8ScaleHalf(vm);
      }
      if (tid < d) {
        const std::uint32_t w = (tid >> 6) * 2;
        const __half ks = KvI8ScaleHalf(
            fmaxf(wave_max[stat(0, j, w)], wave_max[stat(0, j, w + 1)]));
        const __half vs = KvI8ScaleHalf(
            fmaxf(wave_max[stat(1, j, w)], wave_max[stat(1, j, w + 1)]));
        k_rows[head * d + tid] = static_cast<std::uint8_t>(
            KvI8Quant(norm[j * 256u + tid], __half2float(ks)));
        v_rows[head * d + tid] = static_cast<std::uint8_t>(
            KvI8Quant(vraw[j], __half2float(vs)));
      }
    }
  } else {
    static_assert(kKv == KvFormat::kInt2);
#pragma unroll
    for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
      const std::uint32_t h = first + j;
      const bool active = j < live && h >= heads && tid < d;
      const float kv = active ? norm[j * 256u + tid] : 0.0f;
      const float vv = active ? vnorm[j * 256u + tid] : 0.0f;
      float ksum = kv, kss = kv * kv, vsum = vv, vss = vv * vv;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        ksum += XorLane(ksum, offset);
        kss += XorLane(kss, offset);
        vsum += XorLane(vsum, offset);
        vss += XorLane(vss, offset);
      }
      if (lane == 0) {
        wave_min[stat(0, j, wave)] = ksum;
        wave_max[stat(0, j, wave)] = kss;
        wave_min[stat(1, j, wave)] = vsum;
        wave_max[stat(1, j, wave)] = vss;
      }
    }
    __syncthreads();
    const std::size_t stride = KvI2RowBytes(kv_heads, d);
    const std::uint32_t blocks = KvI2Blocks(d);
    const std::uint32_t data_bytes = KvI2DataBytes(kv_heads, d);
    const std::uint32_t head_bytes = d / 4u;
    auto* k_rows =
        reinterpret_cast<std::uint8_t*>(k_cache) + std::size_t{cache_pos} * stride;
    auto* v_rows =
        reinterpret_cast<std::uint8_t*>(v_cache) + std::size_t{cache_pos} * stride;
#pragma unroll
    for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
      const std::uint32_t h = first + j;
      if (j >= live || h < heads)
        continue;
      const std::uint32_t head = h - heads;
      if constexpr (kKv == KvFormat::kInt2) {
        if (side_ok && !native_side && tid < d) {
          const std::size_t at =
              (std::size_t{side_slot} * kv_heads + head) * d + tid;
          reinterpret_cast<__half*>(side.k)[at] =
              __float2half_rn(norm[j * 256u + tid]);
          reinterpret_cast<__half*>(side.v)[at] =
              __float2half_rn(vnorm[j * 256u + tid]);
        }
      }
      std::uint16_t k_headers[2], v_headers[2];
#pragma unroll
      for (std::uint32_t b = 0; b < blocks; ++b) {
        float ksum = 0.0f, kss = 0.0f, vsum = 0.0f, vss = 0.0f;
#pragma unroll
        for (std::uint32_t w = 0; w < 4; ++w) {
          ksum += wave_min[stat(0, j, b * 4 + w)];
          kss += wave_max[stat(0, j, b * 4 + w)];
          vsum += wave_min[stat(1, j, b * 4 + w)];
          vss += wave_max[stat(1, j, b * 4 + w)];
        }
        const float km = ksum * (1.0f / 128.0f);
        const float vm = vsum * (1.0f / 128.0f);
        k_headers[b] = KvI2EncodeHeader(
            km, sqrtf(fmaxf(kss * (1.0f / 128.0f) - km * km, 0.0f)));
        v_headers[b] = KvI2EncodeHeader(
            vm, sqrtf(fmaxf(vss * (1.0f / 128.0f) - vm * vm, 0.0f)));
      }
      if (tid < blocks) {
        const std::uint32_t off = data_bytes + (head * blocks + tid) * 2u;
        *reinterpret_cast<std::uint16_t*>(k_rows + off) = k_headers[tid];
        *reinterpret_cast<std::uint16_t*>(v_rows + off) = v_headers[tid];
      }
      if (tid < head_bytes) {
        std::uint8_t kb = 0, vb = 0;
#pragma unroll
        for (std::uint32_t r = 0; r < 4; ++r) {
          const std::uint32_t col = tid * 4u + r;
          const std::uint32_t b = col / KvInt2BlockSize;
          kb |= static_cast<std::uint8_t>(
              KvI2QuantKey(norm[j * 256u + col], k_headers[b]) << (2 * r));
          vb |= static_cast<std::uint8_t>(
              KvI2QuantKey(vnorm[j * 256u + col], v_headers[b]) << (2 * r));
        }
        k_rows[head * head_bytes + tid] = kb;
        v_rows[head * head_bytes + tid] = vb;
      }
    }
    if constexpr (kKv == KvFormat::kInt2) {
      if (side_ok && !native_side && tid == 0 && first <= heads &&
          first + kHeadsPerBlock > heads)
        side.tags[side_slot] = pos;
    }
  }
}

// Keep each head's original eight-wave reduction. Heads in a block share
// rotary angles; normalization statistics remain independent.
template<std::uint32_t kHeadsPerBlock, bool kYarn, bool kRows = false,
         bool kKeys = false, KvFormat kKv = KvFormat::kF16>
__global__ void PrepareAttentionKernel(
    const float* __restrict__ packed, std::uint32_t stride,
    const float* __restrict__ q_gamma, const float* __restrict__ k_gamma,
    float* __restrict__ q, float* __restrict__ gate,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t rotary, const std::uint32_t* start_pos, float theta,
    float eps, const qwen::vision::DeviceRope* rope,
    [[maybe_unused]] YarnRope yarn,
    [[maybe_unused]] std::conditional_t<kKeys, RawIndexerKeys,
                                        AttentionBatchTable>
        table,
    KvSideCache side, std::uint32_t ring_mask, bool native_side) {
  constexpr bool kInt2 = kKv == KvFormat::kInt2;
  __shared__ float partial[kHeadsPerBlock][8];
  __shared__ float norm[kHeadsPerBlock][256];
  __shared__ float vnorm[kInt2 ? kHeadsPerBlock : 1][kInt2 ? 256 : 1];
  __shared__ float i8max[2][kHeadsPerBlock][8];
  __shared__ float i8min[kInt2 ? 2 : 1][kHeadsPerBlock][8];
  const std::uint32_t t = blockIdx.x, tid = threadIdx.x;
  std::uint32_t first = blockIdx.y * kHeadsPerBlock;
  std::uint32_t pos;
  if constexpr (kRows) {
    pos = BatchPosition<true>(table, start_pos, t);
    const AttentionBatchSession& session =
        table.sessions[table.rows[t].session];
    k_cache = session.k_cache;
    v_cache = session.v_cache;
    side = session.side;
    native_side = session.native_side;
  } else {
    pos = *start_pos + t;
  }
  const std::uint32_t cache_pos = ring_mask ? (pos & ring_mask) : pos;
  if constexpr (kKeys) {
    // Independent of the Q/K norm. One wave owns one key component and
    // uses SmallGemm's whole-pass FMA chain, including its wave reduction.
    static_assert(!kRows && kHeadsPerBlock == 1);
    constexpr unsigned kWaves = kThreads / 32;
    if (first < 128 / kWaves) {
      const auto slot = pos & (table.capacity - 1);
      SmallGemmRow<WeightType::kBF16, 1, true>(
          table.weights, table.input + std::size_t{t} * table.cols,
          table.ring + std::size_t{slot} * 128, 128, table.cols,
          first * kWaves + tid / 32, tid % 32);
      return;
    }
    first -= 128 / kWaves;
  }
  const std::uint32_t lane = tid % 32, wave = tid / 32;
  const std::uint32_t live = min(kHeadsPerBlock, heads + kv_heads - first);
  const std::size_t width = std::size_t(heads) * d,
                    kv_width = std::size_t(kv_heads) * d;
  const float* row = packed + std::size_t(t) * stride;
  float values[kHeadsPerBlock];
  float vraw[kHeadsPerBlock] = {};
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    values[j] = j < live && tid < d
                    ? row[(query ? head * 2 * d : 2 * width + head * d) + tid]
                    : 0.0f;
    float ss = values[j] * values[j];
    // Match the separate RMS kernel's rounded square before its reduction.
    // Otherwise fast-math can contract it with the first shuffle addition.
    asm volatile("" : "+v"(ss));
    ss = WaveSum(ss);
    if (lane == 0)
      partial[j][wave] = ss;
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    float total = 0.0f;
    for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w)
      total = Materialize(total + partial[j][w]);
    const float scale = rsqrtf(total / static_cast<float>(d) + eps);
    const float* gamma = query ? q_gamma : k_gamma;
    if (tid < d) {
      norm[j][tid] = values[j] * scale * (gamma != nullptr ? gamma[tid] : 1.0f);
      if (query)
        gate[std::size_t(t) * width + head * d + tid] =
            row[head * 2 * d + d + tid];
      else if constexpr (kKv != KvFormat::kF16) {
        const float vv = row[2 * width + kv_width + head * d + tid];
        vraw[j] = vv;
        if constexpr (kInt2)
          vnorm[j][tid] = vv;
      } else
        v_cache[std::size_t(cache_pos) * kv_width + head * d + tid] =
            __float2half(row[2 * width + kv_width + head * d + tid]);
    }
  }
  __syncthreads();
  const std::uint32_t half = rotary / 2;
  float sine = 0.0f, cosine = 0.0f;
  if (tid < half) {
    float freq = powf(
        theta, -2.0f * static_cast<float>(tid) / static_cast<float>(rotary));
    if constexpr (kYarn)
      freq = YarnFrequency(freq, tid, yarn);
    qwen::vision::RopeSinCos(qwen::vision::RopePosition(rope, pos, tid) * freq,
                             &sine, &cosine);
    if constexpr (kYarn)
      YarnScale(sine, cosine, yarn);
  }
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    if (tid < half) {
      const float a = norm[j][tid], b = norm[j][tid + half];
      const float lo = __fmaf_rn(a, cosine, -__fmul_rn(b, sine)),
                  hi = __fmaf_rn(a, sine, __fmul_rn(b, cosine));
      if constexpr (kInt2) {
        norm[j][tid] = lo;
        norm[j][tid + half] = hi;
      } else if (query) {
        q[std::size_t(t) * width + head * d + tid] = lo;
        q[std::size_t(t) * width + head * d + tid + half] = hi;
      } else if constexpr (kKv != KvFormat::kF16) {
        norm[j][tid] = lo;
        norm[j][tid + half] = hi;
      } else {
        k_cache[std::size_t(cache_pos) * kv_width + head * d + tid] =
            __float2half(lo);
        k_cache[std::size_t(cache_pos) * kv_width + head * d + tid + half] =
            __float2half(hi);
      }
    }
    if (tid >= rotary && tid < d) {
      if constexpr (kInt2) {
        // norm already holds the post-RoPE value; rotate and write below.
      } else if (query)
        q[std::size_t(t) * width + head * d + tid] = norm[j][tid];
      else if constexpr (kKv == KvFormat::kF16)
        k_cache[std::size_t(cache_pos) * kv_width + head * d + tid] =
            __float2half(norm[j][tid]);
    }
  }
  if constexpr (kInt2) {
    __syncthreads();
    // Start the rotated basis from the exact F16 KV values. Before the first
    // mixed pass the side cache holds those exact unrotated F16 rows; it is
    // rotated in place when the context leaves the exact-prefix window.
    std::uint32_t native_slot = 0;
    const bool native_ok =
        native_side && KvSideWriteSlot(side, pos, &native_slot);
#pragma unroll
    for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
      const std::uint32_t h = first + j;
      if (j < live && h >= heads && tid < d) {
        const float kf = __half2float(__float2half_rn(norm[j][tid]));
        const float vf = __half2float(__float2half_rn(vnorm[j][tid]));
        norm[j][tid] = kf;
        vnorm[j][tid] = vf;
        if (native_ok) {
          const std::uint32_t head = h - heads;
          const std::size_t at =
              (std::size_t{native_slot} * kv_heads + head) * d + tid;
          reinterpret_cast<__half*>(side.k)[at] = __float2half_rn(kf);
          reinterpret_cast<__half*>(side.v)[at] = __float2half_rn(vf);
        }
      }
    }
    if (native_ok && tid == 0 && first <= heads &&
        first + kHeadsPerBlock > heads)
      side.tags[native_slot] = pos;
    if (native_side) {
#pragma unroll
      for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
        if (j >= live)
          continue;
        const std::uint32_t h = first + j;
        if (h < heads && tid < d)
          q[std::size_t(t) * width + h * d + tid] = norm[j][tid];
      }
    }
    __syncthreads();
    RotateSharedHeads<kHeadsPerBlock>(norm, live, d, lane, wave);
    RotateSharedHeads<kHeadsPerBlock>(vnorm, live, d, lane, wave);
    __syncthreads();
    if (!native_side) {
#pragma unroll
      for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
        if (j >= live)
          continue;
        const std::uint32_t h = first + j;
        if (h < heads && tid < d)
          q[std::size_t(t) * width + h * d + tid] = norm[j][tid];
      }
    }
  }
  if constexpr (kKv != KvFormat::kF16)
    StorePreparedKv<kHeadsPerBlock, kKv>(
        &norm[0][0], &vnorm[0][0], vraw, &i8min[0][0][0], &i8max[0][0][0],
        k_cache, v_cache, pos, heads, kv_heads, d, first, live, tid, side,
        ring_mask, native_side);
}

template<bool kYarn, bool kRows = false>
__global__ void RopeKernel(float* x, std::uint32_t heads, std::uint32_t d,
                           std::uint32_t rotary_dim,
                           const std::uint32_t* start_pos, float theta,
                           const qwen::vision::DeviceRope* rope,
                           [[maybe_unused]] YarnRope yarn,
                           [[maybe_unused]] AttentionBatchTable table = {}) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t pos = BatchPosition<kRows>(table, start_pos, t);
  const std::uint32_t half = rotary_dim / 2;
  for (std::uint32_t idx = threadIdx.x; idx < heads * half; idx += blockDim.x) {
    const std::uint32_t h = idx / half;
    const std::uint32_t i = idx % half;
    float* v = x + (static_cast<std::size_t>(t) * heads + h) * d;
    float freq = powf(
        theta, -2.0f * static_cast<float>(i) / static_cast<float>(rotary_dim));
    if constexpr (kYarn)
      freq = YarnFrequency(freq, i, yarn);
    float s = 0.0f;
    float c = 0.0f;
    qwen::vision::RopeSinCos(qwen::vision::RopePosition(rope, pos, i) * freq,
                             &s, &c);
    if constexpr (kYarn)
      YarnScale(s, c, yarn);
    const float a = v[i];
    const float b = v[i + half];
    // Explicit rounding, as in PrepareAttention and the GEMM epilogue:
    // fast-math may otherwise contract a * s + b * c either way round.
    v[i] = __fmaf_rn(a, c, -__fmul_rn(b, s));
    v[i + half] = __fmaf_rn(a, s, __fmul_rn(b, c));
  }
}

// KV store/rerotate/index kernels (kernels_attention_cache.hip.hpp) and
// attention compute kernels (kernels_attention_compute.hip.hpp) live in
// headers so this translation unit stays within the source-size limit.
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_attention_cache.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_attention_compute.hip.hpp"

template<bool kYarn, KvFormat kKv = KvFormat::kF16>
__global__ void PrepareAttentionStreamsKernel(
    const std::uint8_t* const* __restrict__ streams,
    std::uint32_t stream_stride, std::uint32_t stream_tokens,
    const float* __restrict__ q_gamma, const float* __restrict__ k_gamma,
    float* __restrict__ q, float* __restrict__ gate,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t rotary, const std::uint32_t* start_pos, float theta,
    float eps, const qwen::vision::DeviceRope* rope,
    [[maybe_unused]] YarnRope yarn, KvSideCache side, bool native_side) {
  constexpr std::uint32_t kHeadsPerBlock = 4;
  constexpr bool kInt2 = kKv == KvFormat::kInt2;
  __shared__ float partial[kHeadsPerBlock][8];
  __shared__ float norm[kHeadsPerBlock][256];
  __shared__ float vnorm[kInt2 ? kHeadsPerBlock : 1][kInt2 ? 256 : 1];
  __shared__ float i8max[2][kHeadsPerBlock][8];
  __shared__ float i8min[kInt2 ? 2 : 1][kHeadsPerBlock][8];
  const std::uint32_t t = blockIdx.x, first = blockIdx.y * kHeadsPerBlock,
                      tid = threadIdx.x;
  const std::uint32_t pos = *start_pos + t;
  const std::uint32_t cache_pos = pos;
  const std::uint32_t lane = tid % 32, wave = tid / 32;
  const std::uint32_t live = min(kHeadsPerBlock, heads + kv_heads - first);
  const std::size_t width = std::size_t(heads) * d,
                    kv_width = std::size_t(kv_heads) * d;
  const std::uint8_t* const* row_streams =
      streams + std::size_t(t / stream_tokens) * stream_stride;
  const std::uint32_t tl = t % stream_tokens;
  const auto packed_at = [&](std::uint32_t col) {
    return NpuAttnStreamValue(row_streams[col >> 10], tl, col & 1023u);
  };
  float values[kHeadsPerBlock];
  float vraw[kHeadsPerBlock] = {};
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    const std::uint32_t col =
        query ? head * 2 * d + tid : 2 * std::uint32_t(width) + head * d + tid;
    values[j] = j < live && tid < d ? packed_at(col) : 0.0f;
    float ss = values[j] * values[j];
    // Match the separate RMS kernel's rounded square before its reduction.
    asm volatile("" : "+v"(ss));
    ss = WaveSum(ss);
    if (lane == 0)
      partial[j][wave] = ss;
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    float total = 0.0f;
    for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w)
      total += partial[j][w];
    const float scale = rsqrtf(total / static_cast<float>(d) + eps);
    const float* gamma = query ? q_gamma : k_gamma;
    if (tid < d) {
      norm[j][tid] = values[j] * scale * (gamma != nullptr ? gamma[tid] : 1.0f);
      if (query)
        gate[std::size_t(t) * width + head * d + tid] =
            packed_at(head * 2 * d + d + tid);
      else if constexpr (kKv != KvFormat::kF16) {
        const float vv = packed_at(2 * std::uint32_t(width) +
                                   std::uint32_t(kv_width) + head * d + tid);
        vraw[j] = vv;
        if constexpr (kInt2)
          vnorm[j][tid] = vv;
      } else
        v_cache[std::size_t(cache_pos) * kv_width + head * d + tid] =
            __float2half(packed_at(2 * std::uint32_t(width) +
                                   std::uint32_t(kv_width) + head * d + tid));
    }
  }
  __syncthreads();
  const std::uint32_t half = rotary / 2;
  float sine = 0.0f, cosine = 0.0f;
  if (tid < half) {
    float freq = powf(
        theta, -2.0f * static_cast<float>(tid) / static_cast<float>(rotary));
    if constexpr (kYarn)
      freq = YarnFrequency(freq, tid, yarn);
    qwen::vision::RopeSinCos(qwen::vision::RopePosition(rope, pos, tid) * freq,
                             &sine, &cosine);
    if constexpr (kYarn)
      YarnScale(sine, cosine, yarn);
  }
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    if (tid < half) {
      const float a = norm[j][tid], b = norm[j][tid + half];
      const float lo = __fmaf_rn(a, cosine, -__fmul_rn(b, sine)),
                  hi = __fmaf_rn(a, sine, __fmul_rn(b, cosine));
      if constexpr (kInt2) {
        norm[j][tid] = lo;
        norm[j][tid + half] = hi;
      } else if (query) {
        q[std::size_t(t) * width + head * d + tid] = lo;
        q[std::size_t(t) * width + head * d + tid + half] = hi;
      } else if constexpr (kKv != KvFormat::kF16) {
        norm[j][tid] = lo;
        norm[j][tid + half] = hi;
      } else {
        k_cache[std::size_t(cache_pos) * kv_width + head * d + tid] =
            __float2half(lo);
        k_cache[std::size_t(cache_pos) * kv_width + head * d + tid + half] =
            __float2half(hi);
      }
    }
    if (tid >= rotary && tid < d) {
      if constexpr (kInt2) {
      } else if (query)
        q[std::size_t(t) * width + head * d + tid] = norm[j][tid];
      else if constexpr (kKv == KvFormat::kF16)
        k_cache[std::size_t(cache_pos) * kv_width + head * d + tid] =
            __float2half(norm[j][tid]);
    }
  }
  if constexpr (kInt2) {
    __syncthreads();
    std::uint32_t native_slot = 0;
    const bool native_ok =
        native_side && KvSideWriteSlot(side, pos, &native_slot);
#pragma unroll
    for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
      const std::uint32_t h = first + j;
      if (j < live && h >= heads && tid < d) {
        const float kf = __half2float(__float2half_rn(norm[j][tid]));
        const float vf = __half2float(__float2half_rn(vnorm[j][tid]));
        norm[j][tid] = kf;
        vnorm[j][tid] = vf;
        if (native_ok) {
          const std::uint32_t head = h - heads;
          const std::size_t at =
              (std::size_t{native_slot} * kv_heads + head) * d + tid;
          reinterpret_cast<__half*>(side.k)[at] = __float2half_rn(kf);
          reinterpret_cast<__half*>(side.v)[at] = __float2half_rn(vf);
        }
      }
    }
    if (native_ok && tid == 0 && first <= heads &&
        first + kHeadsPerBlock > heads)
      side.tags[native_slot] = pos;
    if (native_side) {
#pragma unroll
      for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
        if (j >= live)
          continue;
        const std::uint32_t h = first + j;
        if (h < heads && tid < d)
          q[std::size_t(t) * width + h * d + tid] = norm[j][tid];
      }
    }
    __syncthreads();
    RotateSharedHeads<kHeadsPerBlock>(norm, live, d, lane, wave);
    RotateSharedHeads<kHeadsPerBlock>(vnorm, live, d, lane, wave);
    __syncthreads();
    if (!native_side) {
#pragma unroll
      for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
        if (j >= live)
          continue;
        const std::uint32_t h = first + j;
        if (h < heads && tid < d)
          q[std::size_t(t) * width + h * d + tid] = norm[j][tid];
      }
    }
  }
  if constexpr (kKv != KvFormat::kF16)
    StorePreparedKv<kHeadsPerBlock, kKv>(
        &norm[0][0], &vnorm[0][0], vraw, &i8min[0][0][0], &i8max[0][0][0],
        k_cache, v_cache, pos, heads, kv_heads, d, first, live, tid, side,
        0u, native_side);
}

}  // namespace

void UnpackQGate(const float* qg, std::uint32_t qg_stride, float* q,
                 float* gate, float* k, float* v, std::uint32_t n_tokens,
                 std::uint32_t heads, std::uint32_t d, std::uint32_t kv_width,
                 hipStream_t stream) {
  hipLaunchKernelGGL(UnpackQGateKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, qg, qg_stride, q, gate, k, v, heads, d, kv_width);
}

bool PrepareAttention(const float* packed, std::uint32_t stride,
                      const float* q_gamma, const float* k_gamma, float* q,
                      float* gate, __half* k_cache, __half* v_cache,
                      std::uint32_t n_tokens, std::uint32_t heads,
                      std::uint32_t kv_heads, std::uint32_t d,
                      std::uint32_t rotary_dim, const std::uint32_t* start_pos,
                      float theta, float eps, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope, bool prefill,
                      const YarnRope& yarn, RawIndexerKeys keys,
                      KvFormat kv, KvSideCache side, std::uint32_t ring_mask,
                      bool native_side) {
  if (d == 0 || d > 256 || rotary_dim == 0 || rotary_dim > d ||
      rotary_dim % 2 != 0 || kv_heads == 0 ||
      (kv == KvFormat::kInt2 && d % 64 != 0) ||
      stride < static_cast<std::size_t>(2) * (heads + kv_heads) * d) {
    return false;
  }
  if (n_tokens == 0)
    return true;
  if (keys.ring) {
    if (prefill || n_tokens > 8 || keys.capacity < n_tokens ||
        (keys.capacity & (keys.capacity - 1)) != 0 || keys.cols == 0 ||
        keys.cols % 512 != 0)
      return false;
    const auto launch = [&]<bool kYarn, KvFormat kFmt>() {
      hipLaunchKernelGGL(
          (PrepareAttentionKernel<1, kYarn, false, true, kFmt>),
          dim3(n_tokens, 128 / (kThreads / 32) + heads + kv_heads),
          dim3(kThreads), 0, stream, packed, stride, q_gamma, k_gamma, q, gate,
          k_cache, v_cache, heads, kv_heads, d, rotary_dim, start_pos, theta,
          eps, rope, yarn, keys, side, ring_mask, native_side);
    };
    const auto dispatch = [&]<bool kYarn>() {
      if (kv == KvFormat::kInt2)
        launch.template operator()<kYarn, KvFormat::kInt2>();
      else if (kv == KvFormat::kInt8)
        launch.template operator()<kYarn, KvFormat::kInt8>();
      else
        launch.template operator()<kYarn, KvFormat::kF16>();
    };
    if (yarn.enabled)
      dispatch.template operator()<true>();
    else
      dispatch.template operator()<false>();
    return true;
  }
  const auto general = [&]<bool kYarn, KvFormat kFmt>() {
    if (!prefill && n_tokens < 32) {
      hipLaunchKernelGGL(
          (PrepareAttentionKernel<1, kYarn, false, false, kFmt>),
          dim3(n_tokens, heads + kv_heads), dim3(kThreads), 0, stream, packed,
          stride, q_gamma, k_gamma, q, gate, k_cache, v_cache, heads, kv_heads,
          d, rotary_dim, start_pos, theta, eps, rope, yarn,
          AttentionBatchTable{}, side, ring_mask, native_side);
    } else {
      hipLaunchKernelGGL(
          (PrepareAttentionKernel<4, kYarn, false, false, kFmt>),
          dim3(n_tokens, (heads + kv_heads + 3) / 4), dim3(kThreads), 0, stream,
          packed, stride, q_gamma, k_gamma, q, gate, k_cache, v_cache, heads,
          kv_heads, d, rotary_dim, start_pos, theta, eps, rope, yarn,
          AttentionBatchTable{}, side, ring_mask, native_side);
    }
  };
  const auto dispatch = [&]<bool kYarn>() {
    if (kv == KvFormat::kInt2)
      general.template operator()<kYarn, KvFormat::kInt2>();
    else if (kv == KvFormat::kInt8)
      general.template operator()<kYarn, KvFormat::kInt8>();
    else
      general.template operator()<kYarn, KvFormat::kF16>();
  };
  if (yarn.enabled != 0)
    dispatch.template operator()<true>();
  else
    dispatch.template operator()<false>();
  return true;
}

bool PrepareAttentionStreams(
    const std::uint8_t* const* streams, std::uint32_t stream_stride,
    std::uint32_t stream_tokens, std::uint32_t stride, const float* q_gamma,
    const float* k_gamma, float* q, float* gate, __half* k_cache,
    __half* v_cache, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t d, std::uint32_t rotary_dim,
    const std::uint32_t* start_pos, float theta, float eps, hipStream_t stream,
    const qwen::vision::DeviceRope* rope, const YarnRope& yarn,
    KvFormat kv, KvSideCache side, bool native_side) {
  if (streams == nullptr || stream_stride == 0 || stream_tokens == 0 ||
      d == 0 || d > 256 || rotary_dim == 0 || rotary_dim > d ||
      rotary_dim % 2 != 0 || kv_heads == 0 ||
      (kv == KvFormat::kInt2 && d % 64 != 0) ||
      stride < static_cast<std::size_t>(2) * (heads + kv_heads) * d ||
      (stride + 1023) / 1024 > stream_stride) {
    return false;
  }
  if (n_tokens == 0)
    return true;
  const dim3 grid(n_tokens, (heads + kv_heads + 3) / 4);
  const auto launch = [&]<bool kYarn, KvFormat kFmt>() {
    hipLaunchKernelGGL((PrepareAttentionStreamsKernel<kYarn, kFmt>), grid,
                       dim3(kThreads), 0, stream, streams, stream_stride,
                       stream_tokens, q_gamma, k_gamma, q, gate, k_cache,
                       v_cache, heads, kv_heads, d, rotary_dim, start_pos,
                       theta, eps, rope, yarn, side, native_side);
  };
  const auto dispatch = [&]<bool kYarn>() {
    if (kv == KvFormat::kInt2)
      launch.template operator()<kYarn, KvFormat::kInt2>();
    else if (kv == KvFormat::kInt8)
      launch.template operator()<kYarn, KvFormat::kInt8>();
    else
      launch.template operator()<kYarn, KvFormat::kF16>();
  };
  if (yarn.enabled != 0)
    dispatch.template operator()<true>();
  else
    dispatch.template operator()<false>();
  return true;
}

void Rope(float* x, std::uint32_t n_tokens, std::uint32_t heads,
          std::uint32_t d, std::uint32_t rotary_dim,
          const std::uint32_t* start_pos, float theta, hipStream_t stream,
          const qwen::vision::DeviceRope* rope, const YarnRope& yarn) {
  if (yarn.enabled != 0)
    hipLaunchKernelGGL(RopeKernel<true>, dim3(n_tokens), dim3(kThreads), 0,
                       stream, x, heads, d, rotary_dim, start_pos, theta, rope,
                       yarn, AttentionBatchTable{});
  else
    hipLaunchKernelGGL(RopeKernel<false>, dim3(n_tokens), dim3(kThreads), 0,
                       stream, x, heads, d, rotary_dim, start_pos, theta, rope,
                       yarn, AttentionBatchTable{});
}

void StoreKv(const float* src, __half* cache, std::uint32_t n_tokens,
             std::uint32_t row_dim, const std::uint32_t* start_pos,
             hipStream_t stream) {
  hipLaunchKernelGGL(StoreKvKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     src, cache, row_dim, start_pos);
}

void StoreKvInt8(const float* src, __half* cache, std::uint32_t n_tokens,
                 std::uint32_t kv_heads, std::uint32_t d,
                 const std::uint32_t* start_pos, hipStream_t stream) {
  if (n_tokens == 0 || kv_heads == 0 || d == 0 || d > kThreads)
    return;
  hipLaunchKernelGGL(StoreKvInt8Kernel, dim3(n_tokens, kv_heads),
                     dim3(kThreads), 0, stream, src, cache, kv_heads, d,
                     start_pos);
}

void StoreKvInt2(const float* src, __half* cache, std::uint32_t n_tokens,
                 std::uint32_t kv_heads, std::uint32_t d,
                 const std::uint32_t* start_pos, hipStream_t stream,
                 bool rotate_keys, KvSideCache side, bool key_rows,
                 bool native_side) {
  if (n_tokens == 0 || kv_heads == 0 || d == 0 || d > kThreads)
    return;
  if (rotate_keys)
    hipLaunchKernelGGL((StoreKvInt2Kernel<true>), dim3(n_tokens, kv_heads),
                       dim3(kThreads), 0, stream, src, cache, kv_heads, d,
                       start_pos, side, key_rows, native_side);
  else
    hipLaunchKernelGGL((StoreKvInt2Kernel<false>), dim3(n_tokens, kv_heads),
                       dim3(kThreads), 0, stream, src, cache, kv_heads, d,
                       start_pos, side, key_rows, native_side);
}

__global__ void RotateQueryInt2Kernel(float* x, std::uint32_t d) {
  const std::size_t row = blockIdx.x;
  const std::uint32_t block = blockIdx.y;
  if (d % 128u != 0)
    return;
  Hadamard128Shared(x + row * d + block * 128u, threadIdx.x);
}

void RotateQueryInt2(float* q, std::uint32_t rows, std::uint32_t d,
                     hipStream_t stream) {
  if (rows == 0 || d == 0 || d % 128u != 0)
    return;
  hipLaunchKernelGGL(RotateQueryInt2Kernel, dim3(rows, d / 128u), dim3(32), 0,
                     stream, q, d);
}

void RotateSideCacheInPlace(__half* k_cache, __half* v_cache,
                            std::uint32_t rows, std::uint32_t kv_heads,
                            std::uint32_t d, hipStream_t stream) {
  if (rows == 0 || kv_heads == 0 || d == 0 || d > 256 || d % 128u != 0)
    return;
  const dim3 grid(rows, kv_heads);
  hipLaunchKernelGGL(RotateSideCacheInPlaceKernel, grid, dim3(256), 0, stream,
                     k_cache, rows, kv_heads, d);
  hipLaunchKernelGGL(RotateSideCacheInPlaceKernel, grid, dim3(256), 0, stream,
                     v_cache, rows, kv_heads, d);
}

void StoreRows(const float* src, float* dst, std::uint32_t n_tokens,
               std::uint32_t row_dim, const std::uint32_t* start_pos,
               std::uint32_t capacity, hipStream_t stream, bool int8) {
  if (int8)
    hipLaunchKernelGGL((StoreRowsKernel<false, true>), dim3(n_tokens),
                       dim3(kThreads), 0, stream, src, dst, row_dim, start_pos,
                       capacity, AttentionBatchTable{});
  else
    hipLaunchKernelGGL((StoreRowsKernel<false, false>), dim3(n_tokens),
                       dim3(kThreads), 0, stream, src, dst, row_dim, start_pos,
                       capacity, AttentionBatchTable{});
}

void PoolIndexerBlocks(const float* raw_keys, const float* gamma,
                       __half* blocks, const std::uint32_t* first_block,
                       const std::uint32_t* start_pos, std::uint32_t n_tokens,
                       std::uint32_t grid_blocks, std::uint32_t ratio,
                       std::uint32_t dim, std::uint32_t rotary_dim, float theta,
                       float eps, std::uint32_t capacity, hipStream_t stream,
                       const qwen::vision::DeviceRope* rope,
                       const YarnRope& yarn, bool raw_int8, bool block_int8) {
  if (grid_blocks == 0) {
    return;
  }
  const auto launch = [&]<bool kYarn, bool kRaw, bool kBlock>() {
    hipLaunchKernelGGL((PoolBlocksKernel<kYarn, false, kRaw, kBlock>),
                       dim3(grid_blocks), dim3(kThreads), 0, stream, raw_keys,
                       gamma, blocks, first_block, start_pos, n_tokens, ratio,
                       dim, rotary_dim, theta, eps, capacity, rope, yarn,
                       AttentionBatchTable{});
  };
  const auto dispatch = [&]<bool kYarn>() {
    if (raw_int8) {
      if (block_int8)
        launch.template operator()<kYarn, true, true>();
      else
        launch.template operator()<kYarn, true, false>();
    } else {
      if (block_int8)
        launch.template operator()<kYarn, false, true>();
      else
        launch.template operator()<kYarn, false, false>();
    }
  };
  if (yarn.enabled != 0)
    dispatch.template operator()<true>();
  else
    dispatch.template operator()<false>();
}

void RerotateKeys(const __half* source, __half* destination,
                  std::uint32_t first_row, std::uint32_t n_rows,
                  std::uint32_t heads, std::uint32_t head_dim,
                  std::uint32_t rotary, std::uint32_t pos_stride, float theta,
                  const qwen::vision::DeviceRope* rope, const YarnRope& from,
                  const YarnRope& to, hipStream_t stream,
                  std::uint32_t ring_mask) {
  if (n_rows == 0 || heads == 0 || rotary == 0) {
    return;
  }
  const dim3 grid(n_rows, heads), block(rotary / 2);
  const std::uint32_t width = heads * head_dim;
  if (from.enabled != 0 && to.enabled != 0)
    hipLaunchKernelGGL((RerotateKeysKernel<true, true>), grid, block, 0, stream,
                       source, destination, first_row, width, head_dim, rotary,
                       pos_stride, theta, rope, from, to, ring_mask);
  else if (from.enabled != 0)
    hipLaunchKernelGGL((RerotateKeysKernel<true, false>), grid, block, 0,
                       stream, source, destination, first_row, width, head_dim,
                       rotary, pos_stride, theta, rope, from, to, ring_mask);
  else if (to.enabled != 0)
    hipLaunchKernelGGL((RerotateKeysKernel<false, true>), grid, block, 0,
                       stream, source, destination, first_row, width, head_dim,
                       rotary, pos_stride, theta, rope, from, to, ring_mask);
}

template<bool kFrom, bool kTo>
__global__ void RerotateIndexBlocksInt8Kernel(
    const __half* source, __half* destination, std::uint32_t first_row,
    std::uint32_t dim, std::uint32_t rotary, std::uint32_t pos_stride,
    float theta, const qwen::vision::DeviceRope* rope,
    [[maybe_unused]] YarnRope from, [[maybe_unused]] YarnRope to) {
  const std::uint32_t r = blockIdx.x, tid = threadIdx.x;
  const auto* src_row = reinterpret_cast<const std::uint8_t*>(source) +
                        static_cast<std::size_t>(r) * (dim + 4u);
  auto* dst_row = reinterpret_cast<std::uint8_t*>(destination) +
                  static_cast<std::size_t>(r) * (dim + 4u);
  __shared__ float buf[256];
  __shared__ float wave_max[8];
  __shared__ float row_scale;
  if (tid < dim) {
    const float scale = *reinterpret_cast<const float*>(src_row + dim);
    buf[tid] = IndexBlockInt8Key(static_cast<std::int8_t>(src_row[tid]), scale);
  } else {
    buf[tid] = 0.0f;
  }
  __syncthreads();
  const std::uint32_t half = rotary / 2;
  if (tid < half) {
    const float base =
        powf(theta, -2.0f * static_cast<float>(tid) /
                        static_cast<float>(rotary));
    const float position =
        qwen::vision::RopePosition(rope, (first_row + r) * pos_stride, tid);
    float fa = base, fb = base;
    if constexpr (kFrom)
      fa = YarnFrequency(base, tid, from);
    if constexpr (kTo)
      fb = YarnFrequency(base, tid, to);
    float sa = 0.0f, ca = 0.0f, sb = 0.0f, cb = 0.0f;
    qwen::vision::RopeSinCos(position * fa, &sa, &ca);
    qwen::vision::RopeSinCos(position * fb, &sb, &cb);
    if constexpr (kFrom)
      YarnScale(sa, ca, from);
    if constexpr (kTo)
      YarnScale(sb, cb, to);
    const float lo = buf[tid], hi = buf[tid + half];
    const float norm = ca * ca + sa * sa;
    const float a = (lo * ca + hi * sa) / norm;
    const float b = (hi * ca - lo * sa) / norm;
    buf[tid] = __fmaf_rn(a, cb, -__fmul_rn(b, sb));
    buf[tid + half] = __fmaf_rn(a, sb, __fmul_rn(b, cb));
  }
  __syncthreads();
  const float val = tid < dim ? __half2float(__float2half_rn(buf[tid])) : 0.0f;
  float amax = fabsf(val);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    amax = fmaxf(amax, XorLane(amax, offset));
  const std::uint32_t lane = tid & 31u, wave = tid >> 5u;
  if (lane == 0)
    wave_max[wave] = amax;
  __syncthreads();
  if (tid == 0) {
    float m = 0.0f;
    for (std::uint32_t w = 0; w < blockDim.x / 32u; ++w)
      m = fmaxf(m, wave_max[w]);
    row_scale = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
    *reinterpret_cast<float*>(dst_row + dim) = row_scale;
  }
  __syncthreads();
  if (tid < dim)
    dst_row[tid] = static_cast<std::uint8_t>(IndexBlockInt8Quant(val, row_scale));
}

void RerotateIndexBlocksInt8(const __half* source, __half* destination,
                             std::uint32_t first_row, std::uint32_t n_rows,
                             std::uint32_t dim, std::uint32_t rotary,
                             std::uint32_t pos_stride, float theta,
                             const qwen::vision::DeviceRope* rope,
                             const YarnRope& from, const YarnRope& to,
                             hipStream_t stream) {
  if (n_rows == 0 || dim == 0 || dim > 256 || rotary == 0 ||
      rotary > dim || (from.enabled == 0 && to.enabled == 0))
    return;
  const dim3 grid(n_rows), block(256);
  if (from.enabled != 0 && to.enabled != 0)
    hipLaunchKernelGGL((RerotateIndexBlocksInt8Kernel<true, true>), grid, block,
                       0, stream, source, destination, first_row, dim, rotary,
                       pos_stride, theta, rope, from, to);
  else if (from.enabled != 0)
    hipLaunchKernelGGL((RerotateIndexBlocksInt8Kernel<true, false>), grid,
                       block, 0, stream, source, destination, first_row, dim,
                       rotary, pos_stride, theta, rope, from, to);
  else
    hipLaunchKernelGGL((RerotateIndexBlocksInt8Kernel<false, true>), grid,
                       block, 0, stream, source, destination, first_row, dim,
                       rotary, pos_stride, theta, rope, from, to);
}

void RerotateKeysInt8(const __half* source, __half* destination,
                      std::uint32_t first_row, std::uint32_t n_rows,
                      std::uint32_t heads, std::uint32_t head_dim,
                      std::uint32_t rotary, std::uint32_t pos_stride,
                      float theta, const qwen::vision::DeviceRope* rope,
                      const YarnRope& from, const YarnRope& to,
                      hipStream_t stream, std::uint32_t ring_mask) {
  if (n_rows == 0 || heads == 0 || rotary == 0 || rotary > head_dim ||
      head_dim == 0 || head_dim > 256)
    return;
  const dim3 grid(n_rows, heads), block(256);
  if (from.enabled != 0 && to.enabled != 0)
    hipLaunchKernelGGL((RerotateKeysInt8Kernel<true, true>), grid, block, 0,
                       stream, source, destination, first_row, heads, head_dim,
                       rotary, pos_stride, theta, rope, from, to, ring_mask);
  else if (from.enabled != 0)
    hipLaunchKernelGGL((RerotateKeysInt8Kernel<true, false>), grid, block, 0,
                       stream, source, destination, first_row, heads, head_dim,
                       rotary, pos_stride, theta, rope, from, to, ring_mask);
  else if (to.enabled != 0)
    hipLaunchKernelGGL((RerotateKeysInt8Kernel<false, true>), grid, block, 0,
                       stream, source, destination, first_row, heads, head_dim,
                       rotary, pos_stride, theta, rope, from, to, ring_mask);
}
void RerotateKeysInt2(const __half* source, __half* destination,
                      std::uint32_t first_row, std::uint32_t n_rows,
                      std::uint32_t heads, std::uint32_t head_dim,
                      std::uint32_t rotary, std::uint32_t pos_stride,
                      float theta, const qwen::vision::DeviceRope* rope,
                      const YarnRope& from, const YarnRope& to,
                      hipStream_t stream, std::uint32_t ring_mask) {
  if (n_rows == 0 || heads == 0 || rotary == 0 || rotary > head_dim ||
      head_dim == 0 || head_dim > 256 || head_dim % 4 != 0)
    return;
  const dim3 grid(n_rows, heads), block(256);
  if (from.enabled != 0 && to.enabled != 0)
    hipLaunchKernelGGL((RerotateKeysInt2Kernel<true, true>), grid, block, 0,
                       stream, source, destination, first_row, heads, head_dim,
                       rotary, pos_stride, theta, rope, from, to, ring_mask);
  else if (from.enabled != 0)
    hipLaunchKernelGGL((RerotateKeysInt2Kernel<true, false>), grid, block, 0,
                       stream, source, destination, first_row, heads, head_dim,
                       rotary, pos_stride, theta, rope, from, to, ring_mask);
  else if (to.enabled != 0)
    hipLaunchKernelGGL((RerotateKeysInt2Kernel<false, true>), grid, block, 0,
                       stream, source, destination, first_row, heads, head_dim,
                       rotary, pos_stride, theta, rope, from, to, ring_mask);
}

void Attention(const float* q, const __half* k_cache, const __half* v_cache,
               const std::uint32_t* mask, std::uint32_t mask_words, float* out,
               float* partials, std::uint32_t splits, std::uint32_t n_tokens,
               const std::uint32_t* start_pos, std::uint32_t heads,
               std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
               hipStream_t stream, std::uint32_t* lists, std::uint32_t* counts,
               std::uint32_t list_capacity, std::uint32_t dense_extent,
               bool lists_ready, const float* gate, void* gated_q8,
               KvFormat kv, KvSideCache side, std::uint32_t window,
               std::uint32_t ring_mask) {
  if (d != 256) {
    return;  // the kernel is written for the model's 256-wide heads
  }
  const std::uint32_t z = partials != nullptr ? std::max(splits, 1u) : 1u;
  if (ratio != 4 || mask == nullptr || lists == nullptr || counts == nullptr ||
      list_capacity == 0) {
    lists = nullptr;
    counts = nullptr;
    list_capacity = 0;
  }
  if (lists != nullptr && !lists_ready) {
    // Compact each row's selection once; the attention blocks of every head
    // and split then read the list. Both launches read *start_pos on device.
    hipLaunchKernelGGL(CompactSelectionKernel<>, dim3(n_tokens), dim3(kThreads),
                       0, stream, mask, mask_words, start_pos, ratio, lists,
                       counts, list_capacity, AttentionBatchTable{});
  }
  // Query heads sharing a KV head share each block's K/V loads. Two per
  // block keep enough blocks in flight for one or two rows; four suit wider
  // verification batches (measured at d32K/d128K).
  if ((heads / kv_heads) % 4 != 0) {
    return;
  }
  const bool direct =
      !mask && z > 1 && heads == 16 && n_tokens <= 8 && gate && gated_q8;
  const auto launch = [&](auto kernel, std::uint32_t group) {
    hipLaunchKernelGGL(kernel, dim3(heads / group, n_tokens, z), dim3(kThreads),
                       0, stream, q, k_cache, v_cache, mask, mask_words, out,
                       partials, start_pos, heads, kv_heads, d, ratio, lists,
                       counts, list_capacity, dense_extent,
                       AttentionBatchTable{}, gate, gated_q8, side, window,
                       ring_mask);
  };
  const auto run = [&]<KvFormat kFmt>() {
    if (direct) {
      if (n_tokens <= 2)
        launch(AttentionKernel<2, false, true, kFmt>, 2);
      else
        launch(AttentionKernel<4, false, true, kFmt>, 4);
    } else if (n_tokens <= 2) {
      launch(AttentionKernel<2, false, false, kFmt>, 2);
    } else {
      launch(AttentionKernel<4, false, false, kFmt>, 4);
    }
  };
  if (kv == KvFormat::kInt2)
    run.template operator()<KvFormat::kInt2>();
  else if (kv == KvFormat::kInt8)
    run.template operator()<KvFormat::kInt8>();
  else
    run.template operator()<KvFormat::kF16>();
  if (z > 1) {
    const auto launch_merge = [&](auto kernel) {
      hipLaunchKernelGGL(kernel, dim3(heads, n_tokens), dim3(kThreads), 0,
                         stream, partials, out, heads, d, z, gate, gated_q8,
                         direct ? start_pos : nullptr);
    };
    if (kv == KvFormat::kInt2) {
      if (gate && gated_q8)
        launch_merge(AttentionMergeKernel<true, true>);
      else
        launch_merge(AttentionMergeKernel<false, true>);
    } else if (gate && gated_q8) {
      launch_merge(AttentionMergeKernel<true, false>);
    } else {
      launch_merge(AttentionMergeKernel<false, false>);
    }
  }
}

std::uint32_t WmmaCausalAttentionContextLimit(std::uint32_t heads,
                                              std::uint32_t kv_heads,
                                              std::uint32_t d,
                                              std::uint32_t ratio) {
  // Flash-Next packs 24 query heads, Qwen4-35B-A3B 16, over two KV heads. A
  // Flash-Next TP2 rank holds one KV head with its 12 query heads.
  const bool whole =
      kv_heads == kWmmaKvHeads &&
      AnyKnownGeometry([&](const Geometry& g) { return heads == g.heads; });
  const bool tp_rank = kv_heads == 1 && heads == 12;
  if (!(whole || tp_rank) || d != kWmmaHeadDim || ratio != kWmmaRatio)
    return 0;
  return (std::uint32_t{1} << kWmmaBlockBits) * kWmmaRatio;
}

template<std::uint32_t kQueryHeads, std::uint32_t kKvHeads = kWmmaKvHeads,
         KvFormat kFmt = KvFormat::kF16>
static void LaunchWmmaCausalAttention(
    const float* q, const float* gate, const __half* k_cache,
    const __half* v_cache, const std::uint32_t* mask, std::uint32_t mask_words,
    float* out, std::uint32_t n_tokens, std::uint32_t start_pos,
    hipStream_t stream, bool last_only, bool packed_dense, KvSideCache side,
    std::uint32_t window, std::uint32_t ring_mask) {
  constexpr std::uint32_t kGqa = kQueryHeads / kWmmaKvHeads;
  const auto finalize = [&](std::uint32_t first_row) {
    if constexpr (kFmt == KvFormat::kInt2) {
      if (first_row < n_tokens)
        hipLaunchKernelGGL(FinalizeInt2AttentionKernel,
                           dim3(n_tokens - first_row, kQueryHeads), dim3(32),
                           0, stream, out, gate, kQueryHeads, kWmmaHeadDim,
                           first_row);
    }
  };
  if (mask != nullptr) {
    constexpr std::uint32_t kPackedQueries = 4;
    const std::uint32_t first_group =
        last_only ? (n_tokens - 1) / kPackedQueries : 0;
    const dim3 grid(
        (n_tokens + kPackedQueries - 1) / kPackedQueries - first_group,
        kKvHeads);
    hipLaunchKernelGGL(
        (WmmaCausalAttentionKernel<kPackedQueries, kWmmaKeys, true, kQueryHeads,
                                   kKvHeads, false, kFmt>),
        grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask,
        mask_words, out, start_pos, n_tokens, first_group, side, window,
        ring_mask);
    finalize(first_group * kPackedQueries);
    return;
  }
  if constexpr (kQueryHeads == 16 && kKvHeads == 2 && kGqa == 8) {
    // Qwen4 packs eight queries x eight heads = 64 WMMA rows in four row
    // tiles; all eight waves run the same dense key sweep and share each
    // K/V row across the eight query heads. Row arithmetic (16-key tiles,
    // final partial-tile serial accumulation, softmax reduction order) is
    // identical to the 16-query x two-head dense kernel, so the bytes are
    // unchanged. last_only keeps the legacy 16-query tile boundary.
    if (packed_dense && !last_only) {
      constexpr std::uint32_t kPackedDenseQueries = 8;
      const dim3 packed_grid(
          (n_tokens + kPackedDenseQueries - 1) / kPackedDenseQueries, kKvHeads);
      hipLaunchKernelGGL(
          (WmmaCausalAttentionKernel<kPackedDenseQueries, kWmmaKeys, true, 16,
                                     2, true, kFmt>),
          packed_grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache,
          mask, mask_words, out, start_pos, n_tokens, 0U, side, window,
          ring_mask);
      finalize(0);
      return;
    }
  }
  const std::uint32_t first_group =
      last_only ? (n_tokens - 1) / kWmmaQueryRows : 0;
  const dim3 grid(
      (n_tokens + kWmmaQueryRows - 1) / kWmmaQueryRows - first_group,
      kKvHeads * (kGqa / kWmmaHeads));
  hipLaunchKernelGGL(
      (WmmaCausalAttentionKernel<kWmmaQueryRows, kWmmaKeys, false, kQueryHeads,
                                 kKvHeads, false, kFmt>),
      grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask,
      mask_words, out, start_pos, n_tokens, first_group, side, window,
      ring_mask);
  finalize(first_group * kWmmaQueryRows);
}

bool WmmaCausalAttention(const float* q, const float* gate,
                         const __half* k_cache, const __half* v_cache,
                         const std::uint32_t* mask, std::uint32_t mask_words,
                         float* out, std::uint32_t n_tokens,
                         std::uint32_t start_pos, std::uint32_t heads,
                         std::uint32_t kv_heads, std::uint32_t d,
                         std::uint32_t ratio, hipStream_t stream,
                         bool last_only, KvFormat kv, KvSideCache side,
                         std::uint32_t window, std::uint32_t ring_mask) {
  if (WmmaCausalAttentionContextLimit(heads, kv_heads, d, ratio) == 0 ||
      n_tokens == 0) {
    return false;
  }
  if (mask != nullptr) {
    // The kernel reads the union mask over the LIVE visible extent;
    // mask_words is only the row stride and may be wider (the session
    // capacity), never narrower.
    const std::uint64_t live_blocks =
        (std::uint64_t{start_pos} + n_tokens + kWmmaRatio - 1) / kWmmaRatio;
    const std::uint64_t live_words = (live_blocks + 31) / 32;
    if (live_blocks > (std::uint64_t{1} << kWmmaBlockBits) ||
        live_words > mask_words)
      return false;
  }
  const auto dispatch = [&]<std::uint32_t kHeads, std::uint32_t kKvHeads>() {
    if (kv == KvFormat::kInt2)
      LaunchWmmaCausalAttention<kHeads, kKvHeads, KvFormat::kInt2>(
          q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens,
          start_pos, stream, last_only, true, side, window, ring_mask);
    else if (kv == KvFormat::kInt8)
      LaunchWmmaCausalAttention<kHeads, kKvHeads, KvFormat::kInt8>(
          q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens,
          start_pos, stream, last_only, true, side, window, ring_mask);
    else
      LaunchWmmaCausalAttention<kHeads, kKvHeads, KvFormat::kF16>(
          q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens,
          start_pos, stream, last_only, true, side, window, ring_mask);
  };
  if (kv_heads == 1) {
    dispatch.template operator()<24, 1>();
  } else if (heads == 24) {
    dispatch.template operator()<24, 2>();
  } else {
    dispatch.template operator()<16, 2>();
  }
  return true;
}

// Qualification/operator wrappers for the packed eight-query kernels on
// Qwen4's 16-head / 2-KV-head geometry (GQA 8). The sparse wrapper forces the
// eight-row union tile; the dense wrappers force the packed eight-row dense
// layout or the legacy sixteen-query dense layout.
template<bool kDense, KvFormat kFmt = KvFormat::kF16>
static bool LaunchWmmaPacked8(const float* q, const float* gate,
                              const __half* k_cache, const __half* v_cache,
                              const std::uint32_t* mask,
                              std::uint32_t mask_words, float* out,
                              std::uint32_t n_tokens, std::uint32_t start_pos,
                              std::uint32_t heads, std::uint32_t kv_heads,
                              std::uint32_t d, std::uint32_t ratio,
                              hipStream_t stream, bool last_only,
                              KvSideCache side) {
  if (WmmaCausalAttentionContextLimit(heads, kv_heads, d, ratio) == 0 ||
      n_tokens == 0 || heads != 16 || kv_heads != 2)
    return false;
  constexpr std::uint32_t kPackedQueries = 8;
  if constexpr (!kDense) {
    if (mask == nullptr)
      return false;
    const std::uint64_t live_blocks =
        (std::uint64_t{start_pos} + n_tokens + kWmmaRatio - 1) / kWmmaRatio;
    const std::uint64_t live_words = (live_blocks + 31) / 32;
    if (live_blocks > (std::uint64_t{1} << (32 - kPackedQueries)) ||
        live_words > mask_words)
      return false;
  } else if (mask != nullptr) {
    return false;
  }
  const std::uint32_t first_group =
      last_only ? (n_tokens - 1) / kPackedQueries : 0;
  const dim3 grid(
      (n_tokens + kPackedQueries - 1) / kPackedQueries - first_group, kv_heads);
  hipLaunchKernelGGL((WmmaCausalAttentionKernel<kPackedQueries, kWmmaKeys, true,
                                                16, 2, kDense, kFmt>),
                     grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache,
                     mask, mask_words, out, start_pos, n_tokens, first_group,
                     side, 0u, 0u);
  if constexpr (kFmt == KvFormat::kInt2) {
    const std::uint32_t first_row = first_group * kPackedQueries;
    if (first_row < n_tokens)
      hipLaunchKernelGGL(FinalizeInt2AttentionKernel,
                         dim3(n_tokens - first_row, 16), dim3(32), 0, stream,
                         out, gate, 16, 256, first_row);
  }
  return true;
}

bool WmmaCausalAttentionPacked8(const float* q, const float* gate,
                                const __half* k_cache, const __half* v_cache,
                                const std::uint32_t* mask,
                                std::uint32_t mask_words, float* out,
                                std::uint32_t n_tokens, std::uint32_t start_pos,
                                std::uint32_t heads, std::uint32_t kv_heads,
                                std::uint32_t d, std::uint32_t ratio,
                                hipStream_t stream, bool last_only,
                                KvFormat kv, KvSideCache side) {
  if (mask == nullptr)
    return false;
  if (kv == KvFormat::kInt2)
    return LaunchWmmaPacked8<false, KvFormat::kInt2>(
        q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens, start_pos,
        heads, kv_heads, d, ratio, stream, last_only, side);
  if (kv == KvFormat::kInt8)
    return LaunchWmmaPacked8<false, KvFormat::kInt8>(
        q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens, start_pos,
        heads, kv_heads, d, ratio, stream, last_only, side);
  return LaunchWmmaPacked8<false, KvFormat::kF16>(
      q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens, start_pos,
      heads, kv_heads, d, ratio, stream, last_only, side);
}

bool WmmaCausalAttentionDense8(const float* q, const float* gate,
                               const __half* k_cache, const __half* v_cache,
                               const std::uint32_t* mask,
                               std::uint32_t mask_words, float* out,
                               std::uint32_t n_tokens, std::uint32_t start_pos,
                               std::uint32_t heads, std::uint32_t kv_heads,
                               std::uint32_t d, std::uint32_t ratio,
                               hipStream_t stream, bool last_only,
                               KvFormat kv, KvSideCache side) {
  if (mask != nullptr)
    return false;
  if (kv == KvFormat::kInt2)
    return LaunchWmmaPacked8<true, KvFormat::kInt2>(
        q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens, start_pos,
        heads, kv_heads, d, ratio, stream, last_only, side);
  if (kv == KvFormat::kInt8)
    return LaunchWmmaPacked8<true, KvFormat::kInt8>(
        q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens, start_pos,
        heads, kv_heads, d, ratio, stream, last_only, side);
  return LaunchWmmaPacked8<true, KvFormat::kF16>(
      q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens, start_pos,
      heads, kv_heads, d, ratio, stream, last_only, side);
}

bool WmmaCausalAttentionDense16(const float* q, const float* gate,
                                const __half* k_cache, const __half* v_cache,
                                const std::uint32_t* mask,
                                std::uint32_t mask_words, float* out,
                                std::uint32_t n_tokens, std::uint32_t start_pos,
                                std::uint32_t heads, std::uint32_t kv_heads,
                                std::uint32_t d, std::uint32_t ratio,
                                hipStream_t stream, bool last_only,
                                KvFormat kv, KvSideCache side) {
  if (mask != nullptr ||
      WmmaCausalAttentionContextLimit(heads, kv_heads, d, ratio) == 0 ||
      n_tokens == 0)
    return false;
  const auto dispatch = [&]<std::uint32_t kHeads, std::uint32_t kKvHeads>() {
    if (kv == KvFormat::kInt2)
      LaunchWmmaCausalAttention<kHeads, kKvHeads, KvFormat::kInt2>(
          q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens,
          start_pos, stream, last_only, false, side, 0u, 0u);
    else if (kv == KvFormat::kInt8)
      LaunchWmmaCausalAttention<kHeads, kKvHeads, KvFormat::kInt8>(
          q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens,
          start_pos, stream, last_only, false, side, 0u, 0u);
    else
      LaunchWmmaCausalAttention<kHeads, kKvHeads, KvFormat::kF16>(
          q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens,
          start_pos, stream, last_only, false, side, 0u, 0u);
  };
  if (heads == 24 && kv_heads == 1) {
    dispatch.template operator()<24, 1>();
  } else if (heads == 24) {
    dispatch.template operator()<24, 2>();
  } else {
    dispatch.template operator()<16, 2>();
  }
  return true;
}

bool PrepareAttentionBatch(const float* packed, std::uint32_t stride,
                           const float* q_gamma, const float* k_gamma, float* q,
                           float* gate, std::uint32_t n_rows,
                           std::uint32_t heads, std::uint32_t kv_heads,
                           std::uint32_t d, std::uint32_t rotary_dim,
                           float theta, float eps, AttentionBatchTable table,
                           hipStream_t stream, KvFormat kv) {
  // The geometry PrepareAttention accepts, at the decode width (n < 32).
  if (d == 0 || d > 256 || rotary_dim == 0 || rotary_dim > d ||
      rotary_dim % 2 != 0 || kv_heads == 0 ||
      (kv == KvFormat::kInt2 && d % 64 != 0) ||
      stride < static_cast<std::size_t>(2) * (heads + kv_heads) * d) {
    return false;
  }
  if (n_rows == 0)
    return true;
  const auto launch = [&]<KvFormat kFmt>() {
    hipLaunchKernelGGL(
        (PrepareAttentionKernel<1, false, true, false, kFmt>),
        dim3(n_rows, heads + kv_heads), dim3(kThreads), 0, stream, packed,
        stride, q_gamma, k_gamma, q, gate, nullptr, nullptr, heads, kv_heads,
        d, rotary_dim, nullptr, theta, eps, nullptr, YarnRope{}, table,
        KvSideCache{}, 0u, false);
  };
  if (kv == KvFormat::kInt2)
    launch.template operator()<KvFormat::kInt2>();
  else if (kv == KvFormat::kInt8)
    launch.template operator()<KvFormat::kInt8>();
  else
    launch.template operator()<KvFormat::kF16>();
  return true;
}

void StoreRowsBatch(const float* src, std::uint32_t n_rows,
                    std::uint32_t row_dim, std::uint32_t capacity,
                    AttentionBatchTable table, hipStream_t stream, bool int8) {
  if (int8)
    hipLaunchKernelGGL((StoreRowsKernel<true, true>), dim3(n_rows),
                       dim3(kThreads), 0, stream, src, nullptr, row_dim,
                       nullptr, capacity, table);
  else
    hipLaunchKernelGGL((StoreRowsKernel<true, false>), dim3(n_rows),
                       dim3(kThreads), 0, stream, src, nullptr, row_dim,
                       nullptr, capacity, table);
}

void RopeBatch(float* x, std::uint32_t n_rows, std::uint32_t heads,
               std::uint32_t d, std::uint32_t rotary_dim, float theta,
               AttentionBatchTable table, hipStream_t stream) {
  hipLaunchKernelGGL((RopeKernel<false, true>), dim3(n_rows), dim3(kThreads), 0,
                     stream, x, heads, d, rotary_dim, nullptr, theta, nullptr,
                     YarnRope{}, table);
}

void PoolIndexerBlocksBatch(const float* gamma, std::uint32_t n_sessions,
                            std::uint32_t grid_blocks, std::uint32_t ratio,
                            std::uint32_t dim, std::uint32_t rotary_dim,
                            float theta, float eps, std::uint32_t capacity,
                            AttentionBatchTable table, hipStream_t stream,
                            bool raw_int8, bool block_int8) {
  if (grid_blocks == 0 || n_sessions == 0)
    return;
  if (raw_int8 && block_int8)
    hipLaunchKernelGGL(
        (PoolBlocksKernel<false, true, true, true>),
        dim3(grid_blocks, n_sessions), dim3(kThreads), 0, stream, nullptr,
        gamma, nullptr, nullptr, nullptr, 0U, ratio, dim, rotary_dim, theta,
        eps, capacity, nullptr, YarnRope{}, table);
  else if (raw_int8)
    hipLaunchKernelGGL(
        (PoolBlocksKernel<false, true, true, false>),
        dim3(grid_blocks, n_sessions), dim3(kThreads), 0, stream, nullptr,
        gamma, nullptr, nullptr, nullptr, 0U, ratio, dim, rotary_dim, theta,
        eps, capacity, nullptr, YarnRope{}, table);
  else if (block_int8)
    hipLaunchKernelGGL(
        (PoolBlocksKernel<false, true, false, true>),
        dim3(grid_blocks, n_sessions), dim3(kThreads), 0, stream, nullptr,
        gamma, nullptr, nullptr, nullptr, 0U, ratio, dim, rotary_dim, theta,
        eps, capacity, nullptr, YarnRope{}, table);
  else
    hipLaunchKernelGGL(
        (PoolBlocksKernel<false, true, false, false>),
        dim3(grid_blocks, n_sessions), dim3(kThreads), 0, stream, nullptr,
        gamma, nullptr, nullptr, nullptr, 0U, ratio, dim, rotary_dim, theta,
        eps, capacity, nullptr, YarnRope{}, table);
}

void AttentionBatch(const float* q, const std::uint32_t* mask,
                    std::uint32_t mask_words, float* out, float* partials,
                    std::uint32_t splits, std::uint32_t n_rows,
                    std::uint32_t heads, std::uint32_t kv_heads,
                    std::uint32_t d, std::uint32_t ratio, std::uint32_t* lists,
                    std::uint32_t* counts, std::uint32_t list_capacity,
                    std::uint32_t dense_extent, AttentionBatchTable table,
                    hipStream_t stream, KvFormat kv) {
  // The decode route of Attention: lists at ratio 4, split partials. Without
  // a mask every row takes the dense sweep, which reads no list.
  if (d != 256 || ratio != 4 ||
      (mask != nullptr &&
       (lists == nullptr || counts == nullptr || list_capacity == 0)) ||
      partials == nullptr || (heads / kv_heads) % 4 != 0 || n_rows == 0) {
    return;
  }
  const std::uint32_t z = std::max(splits, 1U);
  if (mask == nullptr) {
    lists = nullptr;
    counts = nullptr;
    list_capacity = 0;
  } else {
    hipLaunchKernelGGL(CompactSelectionKernel<true>, dim3(n_rows),
                       dim3(kThreads), 0, stream, mask, mask_words, nullptr,
                       ratio, lists, counts, list_capacity, table);
  }
  // Every head's arithmetic is the same in a block of two or four heads.
  const auto launch = [&]<KvFormat kFmt>() {
    hipLaunchKernelGGL((AttentionKernel<4, true, false, kFmt>),
                       dim3(heads / 4, n_rows, z), dim3(kThreads), 0, stream,
                       q, nullptr, nullptr, mask, mask_words, out, partials,
                       nullptr, heads, kv_heads, d, ratio, lists, counts,
                       list_capacity, dense_extent, table, nullptr, nullptr,
                       KvSideCache{}, 0u, 0u);
  };
  if (kv == KvFormat::kInt2)
    launch.template operator()<KvFormat::kInt2>();
  else if (kv == KvFormat::kInt8)
    launch.template operator()<KvFormat::kInt8>();
  else
    launch.template operator()<KvFormat::kF16>();
  if (z > 1) {
    const auto launch_merge = [&](auto kernel) {
      hipLaunchKernelGGL(kernel, dim3(heads, n_rows), dim3(kThreads), 0,
                         stream, partials, out, heads, d, z, nullptr, nullptr,
                         nullptr);
    };
    if (kv == KvFormat::kInt2)
      launch_merge(AttentionMergeKernel<false, true>);
    else
      launch_merge(AttentionMergeKernel<false, false>);
  }
}

}  // namespace gufo::models::qwen4exp::rocm
