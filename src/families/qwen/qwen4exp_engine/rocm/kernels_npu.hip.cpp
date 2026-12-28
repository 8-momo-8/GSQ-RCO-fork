#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

// qwen4exp NPU prefill support kernels: block-float activation and weight
// encoding, tile layout conversion, SwiGLU, output decode and SSM convolution
// over encoded streams (ported from gufo-npu-ref; see npu_gemm.cpp).

namespace gufo::models::qwen4exp::rocm {

// --- NPU encode/swiglu kernels (ported from gufo-npu-ref) ---
constexpr int kNpuTileM = 128;
constexpr int kNpuTileK = 64;
constexpr int kNpuTileN = 128;
constexpr int kNpuTileRowsC = 4 * kNpuTileM;
__host__ __device__ constexpr std::uint32_t NpuPaddedRows(
    std::uint32_t tokens) {
  return (tokens + kNpuTileRowsC - 1) / kNpuTileRowsC * kNpuTileRowsC;
}

template<bool kResidual = false>
__device__ inline void NpuEncodeGroup(const float* v, std::uint8_t* out) {
  unsigned max_exp = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    max_exp = max(max_exp, (__float_as_uint(v[i]) >> 23) & 0xFFu);
  }
  // 2^(133 - max_exp), the exact reciprocal of the group's mantissa unit.
  const float inv = __uint_as_float(max_exp >= 7 ? (260u - max_exp) << 23 : 0u);
  if constexpr (kResidual) {
    // The part of the group the high encoding cannot hold, encoded alone.
    const float unit =
        __uint_as_float(max_exp >= 7 ? (max_exp - 6u) << 23 : 0u);
    float r[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float q = fminf(127.0F, fmaxf(-128.0F, rintf(v[i] * inv)));
      r[i] = v[i] - q * unit;
    }
    NpuEncodeGroup<false>(r, out);
    return;
  }
  out[0] = static_cast<std::uint8_t>(max_exp);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float q = fminf(127.0F, fmaxf(-128.0F, rintf(v[i] * inv)));
    out[1 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
  }
}

template<bool kResidual>
__global__ void __launch_bounds__(256)
    NpuEncodeActivationsKernel(const __half* __restrict__ x,
                               std::uint8_t* __restrict__ out,
                               std::uint32_t k_slice, std::uint32_t k_offset,
                               std::uint32_t k_valid, std::size_t ldx,
                               std::uint32_t valid_rows) {
  __shared__ __align__(16) __half tile[kNpuTileM * kNpuTileK];
  __shared__ __align__(16) std::uint8_t staged[kNpuTileM * kNpuTileK / 8 * 9];
  const std::uint32_t tiles_k = k_slice / kNpuTileK;
  const std::uint32_t tile_row = blockIdx.x / tiles_k;
  const std::uint32_t tile_col = blockIdx.x % tiles_k;
  const std::uint32_t t = threadIdx.x;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint32_t row = (t >> 3) + 32 * j;
    const std::uint32_t vec = t & 7;
    const std::uint32_t col = tile_col * kNpuTileK + vec * 8;
    uint4 raw = make_uint4(0, 0, 0, 0);
    const std::size_t abs_row = std::size_t{tile_row} * kNpuTileM + row;
    if (abs_row < valid_rows && k_offset + col + 8 <= k_valid) {
      raw = *reinterpret_cast<const uint4*>(&x[abs_row * ldx + k_offset + col]);
    }
    *reinterpret_cast<uint4*>(&tile[row * kNpuTileK + vec * 8]) = raw;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint32_t gi = t + 256 * j;
    const std::uint32_t rib = gi & 7;
    const std::uint32_t block = (gi >> 3) & 1;
    const std::uint32_t sc = (gi >> 4) & 7;
    const std::uint32_t sr = gi >> 7;
    const std::uint32_t row = sr * 16 + block * 8 + rib;
    const uint4 raw =
        *reinterpret_cast<const uint4*>(&tile[row * kNpuTileK + sc * 8]);
    const __half* h = reinterpret_cast<const __half*>(&raw);
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = __half2float(h[i]);
    }
    NpuEncodeGroup<kResidual>(v, staged + gi * 9);
  }
  __syncthreads();
  const uint4* src = reinterpret_cast<const uint4*>(staged);
  uint4* dst =
      reinterpret_cast<uint4*>(out + static_cast<std::size_t>(blockIdx.x) *
                                         (kNpuTileM * kNpuTileK / 8 * 9));
  for (std::uint32_t i = t; i < kNpuTileM * kNpuTileK / 8 * 9 / 16; i += 256) {
    dst[i] = src[i];
  }
}

__global__ void NpuEncodeWeightsQ8Kernel(
    const Q8_0Block* __restrict__ w, std::uint8_t* __restrict__ out,
    std::uint32_t row0, std::uint32_t cols, std::uint32_t k_slice,
    std::uint32_t k_offset, std::uint32_t k_valid, std::uint32_t k_total) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t{k_slice} * cols / 8;
  if (g >= total) {
    return;
  }
  constexpr std::uint32_t kGroupsPerTile = kNpuTileK * kNpuTileN / 8;
  const std::size_t tile = g / kGroupsPerTile;
  const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
  const std::uint32_t tiles_k = k_slice / kNpuTileK;
  const std::uint32_t tile_col = static_cast<std::uint32_t>(tile / tiles_k);
  const std::uint32_t tile_row = static_cast<std::uint32_t>(tile % tiles_k);
  const std::uint32_t cib = gi & 7;
  const std::uint32_t block = (gi >> 3) & 1;
  const std::uint32_t sr = (gi >> 4) & 7;
  const std::uint32_t sc2 = gi >> 7;
  const std::uint32_t kk = k_offset + tile_row * kNpuTileK + sr * 8;
  const std::uint32_t nn = tile_col * kNpuTileN + (sc2 * 2 + block) * 8 + cib;
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (kk + 8 <= k_valid) {
    const Q8_0Block& b =
        w[static_cast<std::size_t>(row0 + nn) * (k_total / 32) + kk / 32];
    const float scale = __half2float(b.d);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = scale * static_cast<float>(b.qs[(kk % 32) + i]);
    }
  }
  NpuEncodeGroup(v, out + g * 9);
}

// F16 counterpart of NpuEncodeWeightsQ8Kernel for BF16-sourced weights
// uploaded widened to F16 (GSQ-RCO IQ3 packs): identical tile layout,
// values read straight from the F16 rows.
__global__ void NpuEncodeWeightsF16Kernel(
    const __half* __restrict__ w, std::uint8_t* __restrict__ out,
    std::uint32_t row0, std::uint32_t cols, std::uint32_t k_slice,
    std::uint32_t k_offset, std::uint32_t k_valid, std::uint32_t k_total) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t{k_slice} * cols / 8;
  if (g >= total) {
    return;
  }
  constexpr std::uint32_t kGroupsPerTile = kNpuTileK * kNpuTileN / 8;
  const std::size_t tile = g / kGroupsPerTile;
  const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
  const std::uint32_t tiles_k = k_slice / kNpuTileK;
  const std::uint32_t tile_col = static_cast<std::uint32_t>(tile / tiles_k);
  const std::uint32_t tile_row = static_cast<std::uint32_t>(tile % tiles_k);
  const std::uint32_t cib = gi & 7;
  const std::uint32_t block = (gi >> 3) & 1;
  const std::uint32_t sr = (gi >> 4) & 7;
  const std::uint32_t sc2 = gi >> 7;
  const std::uint32_t kk = k_offset + tile_row * kNpuTileK + sr * 8;
  const std::uint32_t nn = tile_col * kNpuTileN + (sc2 * 2 + block) * 8 + cib;
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (kk + 8 <= k_valid) {
    const __half* row = w + static_cast<std::size_t>(row0 + nn) * k_total + kk;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = __half2float(row[i]);
    }
  }
  NpuEncodeGroup(v, out + g * 9);
}

// Load-time row conversion for mixed-type stacked uploads (GSQ-RCO attn
// parts: Q8_0 q with BF16 k/v stack to exact F16, not lossy Q8_0):
// mode selects the source row format (0 Q8_0, 1 BF16, 2 F16, 3 F32).
template<typename T>
__global__ void ConvertRowsKernel(const void* __restrict__ w,
                                  T* __restrict__ out, std::uint32_t cols,
                                  std::uint32_t rows, int mode) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (g >= std::size_t{rows} * cols) {
    return;
  }
  float v = 0.0F;
  if (mode == 0) {
    const Q8_0Block& b = reinterpret_cast<const Q8_0Block*>(w)[g / 32];
    v = __half2float(b.d) * static_cast<float>(b.qs[g % 32]);
  } else if (mode == 1) {
    v = __uint_as_float(static_cast<std::uint32_t>(
                            reinterpret_cast<const unsigned short*>(w)[g])
                        << 16);
  } else if (mode == 2) {
    v = __half2float(reinterpret_cast<const __half*>(w)[g]);
  } else {
    v = reinterpret_cast<const float*>(w)[g];
  }
  out[g] = static_cast<T>(v);
}

// F32 counterpart for tensors uploaded widened to F32 (GSQ-RCO IQ3
// packs): identical tile layout, values read straight from the F32 rows.
__global__ void NpuEncodeWeightsF32Kernel(
    const float* __restrict__ w, std::uint8_t* __restrict__ out,
    std::uint32_t row0, std::uint32_t cols, std::uint32_t k_slice,
    std::uint32_t k_offset, std::uint32_t k_valid, std::uint32_t k_total) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t{k_slice} * cols / 8;
  if (g >= total) {
    return;
  }
  constexpr std::uint32_t kGroupsPerTile = kNpuTileK * kNpuTileN / 8;
  const std::size_t tile = g / kGroupsPerTile;
  const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
  const std::uint32_t tiles_k = k_slice / kNpuTileK;
  const std::uint32_t tile_col = static_cast<std::uint32_t>(tile / tiles_k);
  const std::uint32_t tile_row = static_cast<std::uint32_t>(tile % tiles_k);
  const std::uint32_t cib = gi & 7;
  const std::uint32_t block = (gi >> 3) & 1;
  const std::uint32_t sr = (gi >> 4) & 7;
  const std::uint32_t sc2 = gi >> 7;
  const std::uint32_t kk = k_offset + tile_row * kNpuTileK + sr * 8;
  const std::uint32_t nn = tile_col * kNpuTileN + (sc2 * 2 + block) * 8 + cib;
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (kk + 8 <= k_valid) {
    const float* row = w + static_cast<std::size_t>(row0 + nn) * k_total + kk;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = row[i];
    }
  }
  NpuEncodeGroup(v, out + g * 9);
}

// BF16 counterpart for tensors uploaded as BF16 rows (GSQ-RCO attn
// parts): identical tile layout, values widened from BF16 bits.
__global__ void NpuEncodeWeightsBf16Kernel(
    const unsigned short* __restrict__ w, std::uint8_t* __restrict__ out,
    std::uint32_t row0, std::uint32_t cols, std::uint32_t k_slice,
    std::uint32_t k_offset, std::uint32_t k_valid, std::uint32_t k_total) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t{k_slice} * cols / 8;
  if (g >= total) {
    return;
  }
  constexpr std::uint32_t kGroupsPerTile = kNpuTileK * kNpuTileN / 8;
  const std::size_t tile = g / kGroupsPerTile;
  const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
  const std::uint32_t tiles_k = k_slice / kNpuTileK;
  const std::uint32_t tile_col = static_cast<std::uint32_t>(tile / tiles_k);
  const std::uint32_t tile_row = static_cast<std::uint32_t>(tile % tiles_k);
  const std::uint32_t cib = gi & 7;
  const std::uint32_t block = (gi >> 3) & 1;
  const std::uint32_t sr = (gi >> 4) & 7;
  const std::uint32_t sc2 = gi >> 7;
  const std::uint32_t kk = k_offset + tile_row * kNpuTileK + sr * 8;
  const std::uint32_t nn = tile_col * kNpuTileN + (sc2 * 2 + block) * 8 + cib;
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (kk + 8 <= k_valid) {
    const unsigned short* row =
        w + static_cast<std::size_t>(row0 + nn) * k_total + kk;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = __uint_as_float(static_cast<std::uint32_t>(row[i]) << 16);
    }
  }
  NpuEncodeGroup(v, out + g * 9);
}

__device__ inline float NpuStreamValue(const std::uint8_t* stream,
                                       std::uint32_t tl, std::uint32_t cc) {
  constexpr std::uint32_t kGroupsPerTile = kNpuTileRowsC * kNpuTileN / 8;
  constexpr std::uint32_t kTilesN = 1024 / kNpuTileN;
  const std::uint32_t tile_row = tl / kNpuTileRowsC;
  const std::uint32_t r = tl % kNpuTileRowsC;
  const std::uint32_t tile_col = cc / kNpuTileN;
  const std::uint32_t c = cc % kNpuTileN;
  const std::uint32_t rib = r & 7;
  const std::uint32_t br = (r >> 3) & 1;
  const std::uint32_t sr = r >> 4;
  const std::uint32_t bc = (c >> 3) & 1;
  const std::uint32_t sc = c >> 4;
  const std::uint32_t gi = rib | (bc << 3) | (br << 4) | (sc << 5) | (sr << 8);
  const std::uint8_t* p =
      stream +
      (std::size_t{tile_row * kTilesN + tile_col} * kGroupsPerTile + gi) * 9;
  return static_cast<float>(static_cast<std::int8_t>(p[1 + (c & 7)])) *
         (ldexpf(1.0F, static_cast<int>(p[0]) - 127) / 64.0F);
}

__global__ void NpuSwigluKernel(const std::uint8_t* __restrict__ gate_in,
                                const std::uint8_t* __restrict__ up_in,
                                const std::uint8_t* __restrict__ gate_lo,
                                const std::uint8_t* __restrict__ up_lo,
                                __half* __restrict__ out, std::uint32_t tokens,
                                std::uint32_t cols, std::uint32_t valid_cols,
                                std::size_t out_pitch, std::uint32_t out_col0) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (g >= std::size_t{NpuPaddedRows(tokens)} * cols / 8) {
    return;
  }
  constexpr std::uint32_t kGroupsPerTile = kNpuTileRowsC * kNpuTileN / 8;
  const std::size_t tile = g / kGroupsPerTile;
  const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
  const std::uint32_t tiles_n = cols / kNpuTileN;
  const std::uint32_t tile_row = static_cast<std::uint32_t>(tile / tiles_n);
  const std::uint32_t tile_col = static_cast<std::uint32_t>(tile % tiles_n);
  const std::uint32_t rib = gi & 7;
  const std::uint32_t bc = (gi >> 3) & 1;
  const std::uint32_t br = (gi >> 4) & 1;
  const std::uint32_t sc = (gi >> 5) & 7;
  const std::uint32_t sr = gi >> 8;
  const std::size_t row =
      std::size_t{tile_row} * kNpuTileRowsC + (sr * 2 + br) * 8 + rib;
  const std::uint32_t col = tile_col * kNpuTileN + (sc * 2 + bc) * 8;
  if (row >= tokens || col >= valid_cols) {
    return;
  }
  const std::uint8_t* pg = gate_in + g * 9;
  const std::uint8_t* pu = up_in + g * 9;
  const float mg = ldexpf(1.0F, static_cast<int>(pg[0]) - 127) / 64.0F;
  const float mu = ldexpf(1.0F, static_cast<int>(pu[0]) - 127) / 64.0F;
  const std::uint8_t* pgl = gate_lo != nullptr ? gate_lo + g * 9 : pg;
  const std::uint8_t* pul = up_lo != nullptr ? up_lo + g * 9 : pu;
  const float mgl = ldexpf(1.0F, static_cast<int>(pgl[0]) - 127) / 64.0F;
  const float mul = ldexpf(1.0F, static_cast<int>(pul[0]) - 127) / 64.0F;
  __half2 packed[4];
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    float g0 = static_cast<float>(static_cast<std::int8_t>(pg[1 + i])) * mg;
    float g1 = static_cast<float>(static_cast<std::int8_t>(pg[2 + i])) * mg;
    float u0 = static_cast<float>(static_cast<std::int8_t>(pu[1 + i])) * mu;
    float u1 = static_cast<float>(static_cast<std::int8_t>(pu[2 + i])) * mu;
    if (gate_lo != nullptr) {
      g0 += static_cast<float>(static_cast<std::int8_t>(pgl[1 + i])) * mgl;
      g1 += static_cast<float>(static_cast<std::int8_t>(pgl[2 + i])) * mgl;
      u0 += static_cast<float>(static_cast<std::int8_t>(pul[1 + i])) * mul;
      u1 += static_cast<float>(static_cast<std::int8_t>(pul[2 + i])) * mul;
    }
    packed[i / 2] = __floats2half2_rn(SiluF(g0) * u0, SiluF(g1) * u1);
  }
  *reinterpret_cast<uint4*>(
      out + row * (out_pitch != 0 ? out_pitch : valid_cols) + out_col0 + col) =
      *reinterpret_cast<const uint4*>(packed);
}

void NpuSwiglu(const void* gate, const void* up, const void* gate_lo,
               const void* up_lo, __half* out, std::uint32_t tokens,
               std::uint32_t cols, std::uint32_t valid_cols, hipStream_t stream,
               std::size_t out_pitch, std::uint32_t out_col0) {
  const std::size_t groups = std::size_t{NpuPaddedRows(tokens)} * cols / 8;
  hipLaunchKernelGGL(NpuSwigluKernel, dim3(Blocks(groups)), dim3(kThreads), 0,
                     stream, static_cast<const std::uint8_t*>(gate),
                     static_cast<const std::uint8_t*>(up),
                     static_cast<const std::uint8_t*>(gate_lo),
                     static_cast<const std::uint8_t*>(up_lo), out, tokens, cols,
                     valid_cols, out_pitch, out_col0);
}

void NpuEncodeActivations(const __half* x, std::size_t ldx,
                          std::uint32_t tokens, std::uint32_t k_slice,
                          std::uint32_t k_offset, std::uint32_t k_valid,
                          void* dst, hipStream_t stream, bool residual) {
  const dim3 grid(((tokens + kNpuTileM - 1) / kNpuTileM) *
                  (k_slice / kNpuTileK));
  if (residual) {
    hipLaunchKernelGGL(NpuEncodeActivationsKernel<true>, grid, dim3(256), 0,
                       stream, x, static_cast<std::uint8_t*>(dst), k_slice,
                       k_offset, k_valid, ldx, tokens);
    return;
  }
  hipLaunchKernelGGL(NpuEncodeActivationsKernel<false>, grid, dim3(256), 0,
                     stream, x, static_cast<std::uint8_t*>(dst), k_slice,
                     k_offset, k_valid, ldx, tokens);
}

void NpuEncodeWeights(const void* q8, std::uint32_t k_total, std::uint32_t row0,
                      std::uint32_t cols, std::uint32_t k_slice,
                      std::uint32_t k_offset, std::uint32_t k_valid, void* dst,
                      hipStream_t stream) {
  const std::size_t groups = std::size_t{k_slice} * cols / 8;
  hipLaunchKernelGGL(
      NpuEncodeWeightsQ8Kernel, dim3(Blocks(groups)), dim3(kThreads), 0, stream,
      static_cast<const Q8_0Block*>(q8), static_cast<std::uint8_t*>(dst), row0,
      cols, k_slice, k_offset, k_valid, k_total);
}

void NpuEncodeWeightsF16(const void* w, std::uint32_t k_total,
                         std::uint32_t row0, std::uint32_t cols,
                         std::uint32_t k_slice, std::uint32_t k_offset,
                         std::uint32_t k_valid, void* dst, hipStream_t stream) {
  const std::size_t groups = std::size_t{k_slice} * cols / 8;
  hipLaunchKernelGGL(NpuEncodeWeightsF16Kernel, dim3(Blocks(groups)),
                     dim3(kThreads), 0, stream, static_cast<const __half*>(w),
                     static_cast<std::uint8_t*>(dst), row0, cols, k_slice,
                     k_offset, k_valid, k_total);
}

void NpuEncodeWeightsF32(const void* w, std::uint32_t k_total,
                         std::uint32_t row0, std::uint32_t cols,
                         std::uint32_t k_slice, std::uint32_t k_offset,
                         std::uint32_t k_valid, void* dst, hipStream_t stream) {
  const std::size_t groups = std::size_t{k_slice} * cols / 8;
  hipLaunchKernelGGL(NpuEncodeWeightsF32Kernel, dim3(Blocks(groups)),
                     dim3(kThreads), 0, stream, static_cast<const float*>(w),
                     static_cast<std::uint8_t*>(dst), row0, cols, k_slice,
                     k_offset, k_valid, k_total);
}

void ConvertRowsTo(const void* w, void* out, std::uint32_t cols,
                   std::uint32_t rows, int mode, bool f32_out,
                   hipStream_t stream) {
  const std::size_t total = std::size_t{rows} * cols;
  if (f32_out) {
    hipLaunchKernelGGL(ConvertRowsKernel<float>, dim3(Blocks(total)),
                       dim3(kThreads), 0, stream, w, static_cast<float*>(out),
                       cols, rows, mode);
  } else {
    hipLaunchKernelGGL(ConvertRowsKernel<__half>, dim3(Blocks(total)),
                       dim3(kThreads), 0, stream, w, static_cast<__half*>(out),
                       cols, rows, mode);
  }
}

void NpuEncodeWeightsBf16(const void* w, std::uint32_t k_total,
                          std::uint32_t row0, std::uint32_t cols,
                          std::uint32_t k_slice, std::uint32_t k_offset,
                          std::uint32_t k_valid, void* dst,
                          hipStream_t stream) {
  const std::size_t groups = std::size_t{k_slice} * cols / 8;
  hipLaunchKernelGGL(NpuEncodeWeightsBf16Kernel, dim3(Blocks(groups)),
                     dim3(kThreads), 0, stream,
                     static_cast<const unsigned short*>(w),
                     static_cast<std::uint8_t*>(dst), row0, cols, k_slice,
                     k_offset, k_valid, k_total);
}  /// Decodes one NPU C stream (block-float tiles) into F32 rows of `out` at
/// column `col0`, row pitch `out_pitch`. Ported from gufo-npu-ref.
__global__ void NpuDecodeOutputKernel(const std::uint8_t* __restrict__ in,
                                      float* __restrict__ out,
                                      std::uint32_t tokens, std::uint32_t cols,
                                      std::size_t out_pitch, std::uint32_t col0,
                                      bool accumulate,
                                      std::uint32_t valid_cols) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t total_groups =
      std::size_t{NpuPaddedRows(tokens)} * cols / 8;
  __shared__ __align__(16) std::uint8_t staged[256 * 9];
  const bool full_block =
      (std::size_t{blockIdx.x} + 1) * blockDim.x <= total_groups;
  if (full_block) {
    const uint4* src = reinterpret_cast<const uint4*>(
        in + std::size_t{blockIdx.x} * blockDim.x * 9);
    if (threadIdx.x < 144) {
      reinterpret_cast<uint4*>(staged)[threadIdx.x] = src[threadIdx.x];
    }
    __syncthreads();
  } else if (g >= total_groups) {
    return;
  }
  constexpr std::uint32_t kGroupsPerTile = kNpuTileRowsC * kNpuTileN / 8;
  const std::size_t tile = g / kGroupsPerTile;
  const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
  const std::uint32_t tiles_n = cols / kNpuTileN;
  const std::uint32_t tile_row = static_cast<std::uint32_t>(tile / tiles_n);
  const std::uint32_t tile_col = static_cast<std::uint32_t>(tile % tiles_n);
  const std::uint32_t rib = gi & 7;
  const std::uint32_t bc = (gi >> 3) & 1;
  const std::uint32_t br = (gi >> 4) & 1;
  const std::uint32_t sc = (gi >> 5) & 7;
  const std::uint32_t sr = gi >> 8;
  const std::size_t row =
      std::size_t{tile_row} * kNpuTileRowsC + (sr * 2 + br) * 8 + rib;
  const std::uint32_t col = tile_col * kNpuTileN + (sc * 2 + bc) * 8;
  if (row >= tokens || (valid_cols != 0 && col >= valid_cols)) {
    return;
  }
  const std::uint8_t* p = full_block ? staged + threadIdx.x * 9 : in + g * 9;
  const float mult = ldexpf(1.0F, static_cast<int>(p[0]) - 127) / 64.0F;
  float* dst = out + row * out_pitch + col0 + col;
  if (((out_pitch | col0) & 3) != 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v =
          static_cast<float>(static_cast<std::int8_t>(p[1 + i])) * mult;
      dst[i] = accumulate ? dst[i] + v : v;
    }
    return;
  }
  float4 r[2];
  if (accumulate) {
    r[0] = *reinterpret_cast<const float4*>(dst);
    r[1] = *reinterpret_cast<const float4*>(dst + 4);
  } else {
    r[0] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    r[1] = r[0];
  }
  float* rf = reinterpret_cast<float*>(r);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v =
        static_cast<float>(static_cast<std::int8_t>(p[1 + i])) * mult;
    rf[i] = accumulate ? rf[i] + v : v;
  }
  *reinterpret_cast<float4*>(dst) = r[0];
  *reinterpret_cast<float4*>(dst + 4) = r[1];
}

// Whole-projection two-bank prefill reads the NPU C streams directly
// (ported from gufo-npu-ref): the convolution below consumes the staged
// block-float tiles through a device pointer table instead of a decoded
// F32 qkvz round-trip. Slice width is the NPU program's n (1024).
constexpr std::uint32_t kNpuStreamConvTokens = 8;

__global__ void SsmConv4StreamsKernel(
    const std::uint8_t* const* __restrict__ streams,
    std::uint32_t stream_stride, std::uint32_t stream_tokens,
    const float* __restrict__ w, float* __restrict__ conv_state,
    float* __restrict__ out, std::uint32_t n_tokens, std::uint32_t channels) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const std::uint32_t slice = c / 1024;
  const std::uint32_t col = c % 1024;
  const std::uint32_t t0 = blockIdx.y * kNpuStreamConvTokens;
  const float4 taps = *reinterpret_cast<const float4*>(w + c * kSsmConvTaps);

  float window[kSsmConvTaps - 1];
#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTaps - 1; ++i) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t0) - 3 + static_cast<std::int32_t>(i);
    if (src_t >= 0) {
      const std::uint32_t gt = static_cast<std::uint32_t>(src_t);
      const std::uint8_t* stream =
          streams[static_cast<std::size_t>(gt / stream_tokens) * stream_stride +
                  slice];
      window[i] = NpuStreamValue(stream, gt % stream_tokens, col);
    } else {
      window[i] =
          conv_state[static_cast<std::size_t>(kSsmConvTaps - 1 + src_t) *
                         channels +
                     c];
    }
  }

#pragma unroll
  for (std::uint32_t i = 0; i < kNpuStreamConvTokens; ++i) {
    const std::uint32_t t = t0 + i;
    if (t >= n_tokens) {
      break;
    }
    const std::uint8_t* stream =
        streams[static_cast<std::size_t>(t / stream_tokens) * stream_stride +
                slice];
    const float v = NpuStreamValue(stream, t % stream_tokens, col);
    const float acc = taps.x * window[0] + taps.y * window[1] +
                      taps.z * window[2] + taps.w * v;
    out[static_cast<std::size_t>(t) * channels + c] = SiluF(acc);
    window[0] = window[1];
    window[1] = window[2];
    window[2] = v;
  }
}

// Vectorized streams convolution (ported from gufo-npu-ref): one thread
// convolves eight adjacent channels over 32 tokens, loading each run's
// eight tokens of a group as nine aligned 64-bit words.
constexpr std::uint32_t kNpuStreamConvRuns = 2;
constexpr std::uint32_t kNpuStreamConvTokens32 = 16 * kNpuStreamConvRuns;

struct NpuStreamRunWords {
  unsigned long long w[9];
};

__device__ inline NpuStreamRunWords LoadNpuStreamWords(
    const std::uint8_t* stream, std::uint32_t tl, std::uint32_t cc) {
  constexpr std::uint32_t kGroupsPerTile = kNpuTileRowsC * kNpuTileN / 8;
  constexpr std::uint32_t kTilesN = 1024 / kNpuTileN;
  const std::uint32_t tile_row = tl / kNpuTileRowsC;
  const std::uint32_t r = tl % kNpuTileRowsC;
  const std::uint32_t tile_col = cc / kNpuTileN;
  const std::uint32_t c = cc % kNpuTileN;
  const std::uint32_t br = (r >> 3) & 1;
  const std::uint32_t sr = r >> 4;
  const std::uint32_t bc = (c >> 3) & 1;
  const std::uint32_t sc = c >> 4;
  const std::uint32_t gi = (bc << 3) | (br << 4) | (sc << 5) | (sr << 8);
  const auto* p = reinterpret_cast<const unsigned long long*>(
      stream +
      (std::size_t{tile_row * kTilesN + tile_col} * kGroupsPerTile + gi) * 9);
  NpuStreamRunWords words;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    words.w[i] = p[i];
  }
  return words;
}

__device__ inline void DecodeNpuStreamWords(const NpuStreamRunWords& words,
                                            float (&v)[8][8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const auto byte_at = [&](int j) {
      return static_cast<std::uint32_t>((words.w[j >> 3] >> ((j & 7) * 8)) &
                                        0xFFU);
    };
    const float scale =
        ldexpf(1.0F, static_cast<int>(byte_at(9 * i)) - 127) / 64.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      v[i][k] =
          static_cast<float>(static_cast<std::int8_t>(byte_at(9 * i + 1 + k))) *
          scale;
    }
  }
}

__global__ void SsmConv4StreamsV2Kernel(
    const std::uint8_t* const* __restrict__ streams,
    std::uint32_t stream_stride, std::uint32_t stream_tokens,
    const float* __restrict__ w, const float* __restrict__ conv_state,
    float* __restrict__ out, std::uint32_t n_tokens, std::uint32_t channels) {
  const std::uint32_t cg = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t c0 = cg * 8;
  if (c0 >= channels) {
    return;
  }
  const std::uint32_t slice = c0 / 1024;
  const std::uint32_t col0 = c0 % 1024;
  const std::uint32_t t0 = blockIdx.y * kNpuStreamConvTokens32;
  constexpr std::uint32_t kRuns = 2 * kNpuStreamConvRuns;
  // The tile's tokens never straddle two stream sets (stream_tokens is a
  // multiple of kNpuStreamConvTokens32), so one lookup serves the thread.
  const std::uint8_t* const tile_stream =
      streams[static_cast<std::size_t>(t0 / stream_tokens) * stream_stride +
              slice];
  const std::uint32_t tl0 = t0 % stream_tokens;
  NpuStreamRunWords cur = LoadNpuStreamWords(tile_stream, tl0, col0);
  float4 taps[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    taps[k] = *reinterpret_cast<const float4*>(w + (c0 + k) * kSsmConvTaps);
  }
  float win[8][3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t0) - 3 + static_cast<std::int32_t>(i);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (src_t >= 0) {
        const std::uint32_t gt = static_cast<std::uint32_t>(src_t);
        win[k][i] = NpuStreamValue(
            streams[static_cast<std::size_t>(gt / stream_tokens) *
                        stream_stride +
                    slice],
            gt % stream_tokens, col0 + k);
      } else {
        win[k][i] =
            conv_state[static_cast<std::size_t>(kSsmConvTaps - 1 + src_t) *
                           channels +
                       c0 + k];
      }
    }
  }
#pragma unroll 1
  for (std::uint32_t run = 0; run < kRuns; ++run) {
    const std::uint32_t tb = t0 + run * 8;
    if (tb >= n_tokens) {
      break;
    }
    NpuStreamRunWords next = cur;
    if (run + 1 < kRuns && tb + 8 < n_tokens) {
      next = LoadNpuStreamWords(tile_stream, tl0 + (run + 1) * 8, col0);
    }
    float v[8][8];
    DecodeNpuStreamWords(cur, v);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float res[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float x = v[i][k];
        const float acc = taps[k].x * win[k][0] + taps[k].y * win[k][1] +
                          taps[k].z * win[k][2] + taps[k].w * x;
        res[k] = SiluF(acc);
        win[k][0] = win[k][1];
        win[k][1] = win[k][2];
        win[k][2] = x;
      }
      float4* dst = reinterpret_cast<float4*>(
          out + static_cast<std::size_t>(tb + i) * channels + c0);
      dst[0] = make_float4(res[0], res[1], res[2], res[3]);
      dst[1] = make_float4(res[4], res[5], res[6], res[7]);
    }
    cur = next;
  }
}

__global__ void NpuDecodeStreamRowsKernel(
    const std::uint8_t* const* __restrict__ streams,
    std::uint32_t stream_stride, std::uint32_t stream_tokens,
    float* __restrict__ out, std::uint32_t row0, std::uint32_t rows,
    std::uint32_t cols, std::size_t out_pitch, std::uint32_t col0) {
  const std::uint32_t row = blockIdx.y;
  const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || col >= cols) {
    return;
  }
  const std::uint32_t gt = row0 + row;
  const std::uint32_t slice = col / 1024;
  const std::uint8_t* stream =
      streams[static_cast<std::size_t>(gt / stream_tokens) * stream_stride +
              slice];
  out[static_cast<std::size_t>(row) * out_pitch + col0 + col] =
      NpuStreamValue(stream, gt % stream_tokens, col % 1024);
}

void NpuDecodeOutput(const void* src, float* out, std::uint32_t tokens,
                     std::uint32_t cols, std::size_t out_pitch,
                     std::uint32_t col0, bool accumulate, hipStream_t stream,
                     std::uint32_t valid_cols) {
  const std::size_t groups = std::size_t{NpuPaddedRows(tokens)} * cols / 8;
  hipLaunchKernelGGL(NpuDecodeOutputKernel, dim3(Blocks(groups)),
                     dim3(kThreads), 0, stream,
                     static_cast<const std::uint8_t*>(src), out, tokens, cols,
                     out_pitch, col0, accumulate, valid_cols);
}

void SsmConv4Streams(const std::uint8_t* const* streams,
                     std::uint32_t stream_stride, std::uint32_t stream_tokens,
                     const float* w, float* conv_state, float* out,
                     std::uint32_t n_tokens, std::uint32_t channels,
                     hipStream_t stream) {
  if (streams == nullptr || stream_stride == 0 || stream_tokens == 0 ||
      n_tokens == 0 || channels == 0) {
    return;
  }
  if (n_tokens % kNpuStreamConvTokens32 == 0 && channels % 8 == 0 &&
      stream_tokens % kNpuStreamConvTokens32 == 0) {
    hipLaunchKernelGGL(
        SsmConv4StreamsV2Kernel,
        dim3(Blocks(channels / 8), n_tokens / kNpuStreamConvTokens32),
        dim3(kThreads), 0, stream, streams, stream_stride, stream_tokens, w,
        conv_state, out, n_tokens, channels);
    return;
  }
  hipLaunchKernelGGL(
      SsmConv4StreamsKernel,
      dim3(Blocks(channels),
           (n_tokens + kNpuStreamConvTokens - 1) / kNpuStreamConvTokens),
      dim3(kThreads), 0, stream, streams, stream_stride, stream_tokens, w,
      conv_state, out, n_tokens, channels);
}

void NpuDecodeStreamRows(const std::uint8_t* const* streams,
                         std::uint32_t stream_stride,
                         std::uint32_t stream_tokens, float* out,
                         std::uint32_t row0, std::uint32_t rows,
                         std::uint32_t cols, std::size_t out_pitch,
                         std::uint32_t col0, hipStream_t stream) {
  if (streams == nullptr || stream_stride == 0 || stream_tokens == 0 ||
      rows == 0 || cols == 0) {
    return;
  }
  hipLaunchKernelGGL(NpuDecodeStreamRowsKernel, dim3(Blocks(cols), rows),
                     dim3(kThreads), 0, stream, streams, stream_stride,
                     stream_tokens, out, row0, rows, cols, out_pitch, col0);
}

}  // namespace gufo::models::qwen4exp::rocm
