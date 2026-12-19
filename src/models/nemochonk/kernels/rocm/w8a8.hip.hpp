#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <cstdlib>

namespace gufo::models::nemochonk::w8a8_detail {
using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
using Q8_0Block = gufo::models::qwen4exp::rocm::Q8_0Block;
using gufo::models::qwen4exp::rocm::kQ8ActTileTokens;
using gufo::models::qwen4exp::rocm::kQ8ActTileBytes;
using gufo::models::qwen4exp::rocm::kQ8ActScaleOffset;
using gufo::models::qwen4exp::rocm::Q8ActTile;
__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b,
                                            int32x8_t c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
}
__device__ __forceinline__ float HcScaledSilu(float value) {
  float scaled = value * 0.25F;
  asm volatile("" : "+v"(scaled));
  float silu = scaled / (1.0F + expf(-scaled));
  asm volatile("" : "+v"(silu));
  return silu;
}
/// Tile order of the wide prefill GEMMs (grid.x token tiles, grid.y row
/// tiles): token tiles go in groups, and each group sweeps every row tile in
/// launch order before the next group starts, so a group's activations stay
/// in the caches while the weights stream past. A smaller group keeps them
/// cached more surely but streams the weights once more per group, so the
/// group size follows the weight bytes (RasterGroupTokens). Grids up to one
/// group keep their order. Only the block-to-tile assignment changes, so
/// every output tile is computed by the same code from the same operands.
struct RasterTile {
  unsigned token_tile;  // absolute token tile
  unsigned group_tile;  // token tile within its group
  unsigned row_tile;
  unsigned group_width;  // token tiles in this group
};

/// Token rows per raster group for an m x k weight matrix stored in
/// `block_bytes` per 32 values (34 for Q8_0, 64 for F16/BF16). Measured on
/// gfx1151 (dense GEMM bench, 4,096 and 14,208 tokens): matrices up to
/// 8 MiB (router, recurrent gates, indexer, shared-expert and HC
/// projections) are fastest with 256-token groups, larger ones (attention,
/// GDN input and output projections) with 1,024; a single 4,096-token group
/// was up to a third slower on the small matrices. The larger matrices keep
/// one group below 4,096 tokens: 1,024-token groups slowed Qwen4 prefill by
/// up to 2 % at 1,536 to 3,072 tokens.
__device__ __forceinline__ unsigned RasterGroupTokens(std::size_t batch,
                                                      std::size_t m,
                                                      std::size_t k,
                                                      unsigned block_bytes) {
  if (m * (k / 32) * block_bytes <= (std::size_t{8} << 20))
    return 256U;
  if (block_bytes == 64 && m * (k / 32) * block_bytes > (std::size_t{24} << 20))
    return 4096U;
  return batch >= 4096 ? 1024U : 4096U;
}

template<int BN>
__device__ __forceinline__ RasterTile GroupedRasterTile(unsigned group_tokens) {
  const unsigned group_tiles = max(1U, group_tokens / BN);
  const unsigned per_group = group_tiles * gridDim.y;
  const unsigned linear = (blockIdx.y * gridDim.x) + blockIdx.x;
  const unsigned group = linear / per_group;
  const unsigned first = group * group_tiles;
  const unsigned width = min(group_tiles, gridDim.x - first);
  const unsigned rem = linear - (group * per_group);
  return {first + (rem % width), rem % width, rem / width, width};
}

/// Two-dimensionally blocked W8A8 WMMA GEMM: block = BM rows x BN tokens, BK
/// 32-element K blocks per LDS stage, waves = WM row groups x WN token groups.
/// Out-of-range rows and K blocks are clamped and their scale zeroed, so
/// they contribute exactly zero without divergence. y is [batch][m].
/// kRowsFastest orders the grid (row blocks, token blocks), so the row
/// blocks of one activation tile run back to back and share it in L2.
template<int BM, int BN, int BK, int WM, int WN, bool kHcDown = false,
         bool kRowsFastest = false>
__launch_bounds__(256) __global__ void W8A8BlockedWmmaGEMMKernel(
    const void* __restrict__ w, const void* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::size_t batch, std::size_t m, std::size_t k) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  // One LDS plane: codes and scales of both operands; the epilogue reuses
  // the first 16 KB to transpose 16 x 32 result tiles per wave.
  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  static_assert(kLdsBytes >= 8 * 512 * 4, "epilogue transposes 16 KB");
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  const auto* w_blocks = static_cast<const Q8_0Block*>(w);
  const std::size_t num_blocks = k / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  // kRowsFastest launches keep their (row blocks, token blocks) grid; the
  // others take the grouped raster order.
  const RasterTile tile =
      GroupedRasterTile<BN>(RasterGroupTokens(batch, m, k, 34));
  const std::size_t r_block =
      static_cast<std::size_t>(kRowsFastest ? blockIdx.x : tile.row_tile) * BM;
  const std::size_t t_block =
      static_cast<std::size_t>(kRowsFastest ? blockIdx.y : tile.token_tile) *
      BN;
  const std::size_t tt_block = t_block / kQ8ActTileTokens;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[i][j][l] = 0.0F;
      }
    }
  }

  // Staging registers for the next K stage, fetched one stage ahead so the
  // scattered 34-byte block reads overlap the WMMA work.
  constexpr int kPrefetch = (BM * BK) / 256;
  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  float r_dw[kPrefetch];
  int32x4_t r_b[BK];
  float r_dx[BK];
  const int b_tile = wave_id;  // one wave per token subtile

  const int num_kb = static_cast<int>(num_blocks);
  const int m_i = static_cast<int>(m);
  const Q8_0Block* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int r = static_cast<int>(r_block) + (((p * 256) + tid) / BK);
    const int r_clamped = (r < m_i) ? r : (m_i - 1);
    w_row[p] = w_blocks + (static_cast<std::size_t>(r_clamped) * num_blocks);
    row_live[p] = (r < m_i) ? 1.0F : 0.0F;
  }
  const auto* b_base = static_cast<const std::int8_t*>(x_blocks) +
                       ((tt_block + static_cast<std::size_t>(b_tile)) *
                        num_blocks * kQ8ActTileBytes);
  const bool b_live = b_tile < kTokTiles;

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
      const Q8_0Block& blk = w_row[p][kb_clamped];
      __builtin_memcpy(&r_q0[p], blk.qs + 0, 16);
      __builtin_memcpy(&r_q1[p], blk.qs + 16, 16);
      r_dw[p] = __half2float(blk.d) * ((kb < num_kb) ? row_live[p] : 0.0F);
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        const auto* tile =
            b_base + (static_cast<std::size_t>(kb_clamped) * kQ8ActTileBytes);
        r_b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
        r_dx[i] = ((kb < num_kb) ? 1.0F : 0.0F) *
                  reinterpret_cast<const float*>(
                      tile + kQ8ActScaleOffset)[lane_id & 15];
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * 256) + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      s_dw[kk][rs][(rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2))] = r_dw[p];
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile][lane_id] = r_b[i];
        if (lane_id < 16) {
          s_dx[i][b_tile][lane_id] = r_dx[i];
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }

#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      int32x4_t a0[kWaveRowTiles];
      int32x4_t a1[kWaveRowTiles];
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
        const float4 lo =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][half_id * 8]);
        const float4 up =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][(half_id * 8) + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
      // Token-tile operands are read one tile at a time to keep the live
      // register set small enough for the BK=2 stage.
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
          c = WmmaI8(a0[i], b0, c);
          c = WmmaI8(a1[i], b1, c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            // The order fast-math compiled (dw * dx) * c to, written out
            // so W8A8TailKernel can repeat it: (dx * c), then one FMA.
            acc[i][j][l] = __fmaf_rn(__fmul_rn(dx, static_cast<float>(c[l])),
                                     dw[i][l], acc[i][j][l]);
          }
        }
      }
#if __clang_major__ >= 23
      // LLVM 23 hoists the next K block's operands above this one's WMMAs,
      // which spills registers on gfx1151. ROCm 7.2.3 (LLVM 22) does not, and
      // the fence costs it about 3%.
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    __syncthreads();
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  __syncthreads();
  constexpr unsigned kOutputStride = kHcDown ? 36 : 32;
  static_assert(8 * 16 * kOutputStride * sizeof(float) <= sizeof(lds));
  float* tile_scratch =
      reinterpret_cast<float*>(lds) + wave_id * 16 * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      // scratch[token][row] over 16 tokens x 32 rows.
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          r_block +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 =
          t_block +
          static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
      // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
      const int tok_l = lane_id >> 1;
      const int row_l = (lane_id & 1) * 16;
      const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tok_l * kOutputStride) + row_l);
      if (tok < batch && r0 + 32 <= m) {
        if constexpr (kHcDown) {
          auto* dst = y + tok * m + r0 + static_cast<std::size_t>(row_l);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 v = src[q];
            *reinterpret_cast<__half2*>(dst + 4 * q) =
                __floats2half2_rn(HcScaledSilu(v.x), HcScaledSilu(v.y));
            *reinterpret_cast<__half2*>(dst + 4 * q + 2) =
                __floats2half2_rn(HcScaledSilu(v.z), HcScaledSilu(v.w));
          }
        } else {
          auto* dst = reinterpret_cast<float4*>(
              y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            dst[q] = src[q];
          }
        }
      } else if (tok < batch) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
          if (r < m) {
            const float value =
                tile_scratch[(tok_l * kOutputStride) + row_l + q];
            if constexpr (kHcDown)
              y[(tok * m) + r] = __float2half_rn(HcScaledSilu(value));
            else
              y[(tok * m) + r] = value;
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

__device__ __forceinline__ void StoreQ8ActLane(void* y, std::size_t num_blocks,
                                               std::size_t tok,
                                               std::size_t blk,
                                               std::size_t lane_id, float d,
                                               std::int8_t q) {
  const std::size_t tt = tok / kQ8ActTileTokens;
  const std::size_t tl = tok % kQ8ActTileTokens;
  std::int8_t* tile = Q8ActTile(y, num_blocks, tt, blk);
  const std::size_t half = lane_id >> 4u;
  const std::size_t pos = lane_id & 15u;
  tile[(half * 256) + (tl * 16) + pos] = q;
  if (lane_id == 0)
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
}

__global__ void QuantizeF32ToQ8TiledKernel(const float* __restrict__ x,
                                           void* __restrict__ y,
                                           std::size_t batch,
                                           std::size_t k) {
  const std::size_t num_blocks = k / 32;
  const std::size_t padded = ((batch + kQ8ActTileTokens - 1) /
                              kQ8ActTileTokens) * kQ8ActTileTokens;
  const std::size_t b_idx =
      (blockIdx.x * (blockDim.x >> 5u)) + (threadIdx.x >> 5u);
  const std::size_t lane_id = threadIdx.x & 31u;
  if (b_idx >= padded * num_blocks)
    return;
  const std::size_t tok = b_idx / num_blocks;
  const std::size_t blk = b_idx % num_blocks;
  if (tok >= batch) {
    StoreQ8ActLane(y, num_blocks, tok, blk, lane_id, 0.0F, 0);
    return;
  }
  const float val = x[(tok * k) + (blk * 32) + lane_id];
  float max_abs = fabsf(val);
  for (int off = 16; off > 0; off >>= 1)
    max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off));
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const std::int8_t q = static_cast<std::int8_t>(roundf(val * id));
  StoreQ8ActLane(y, num_blocks, tok, blk, lane_id, d, q);
}

__global__ void QuantizeReluF32ToQ8TiledKernel(const float* __restrict__ x,
                                               void* __restrict__ y,
                                               std::size_t batch,
                                               std::size_t k, float limit) {
  const std::size_t num_blocks = k / 32;
  const std::size_t padded = ((batch + kQ8ActTileTokens - 1) /
                              kQ8ActTileTokens) * kQ8ActTileTokens;
  const std::size_t b_idx =
      (blockIdx.x * (blockDim.x >> 5u)) + (threadIdx.x >> 5u);
  const std::size_t lane_id = threadIdx.x & 31u;
  if (b_idx >= padded * num_blocks)
    return;
  const std::size_t tok = b_idx / num_blocks;
  const std::size_t blk = b_idx % num_blocks;
  if (tok >= batch) {
    StoreQ8ActLane(y, num_blocks, tok, blk, lane_id, 0.0F, 0);
    return;
  }
  float val = x[(tok * k) + (blk * 32) + lane_id];
  val = fmaxf(val, 0.0F);
  if (limit > 0.0F)
    val = limit * tanhf(val / limit);
  val = val * val;
  float max_abs = fabsf(val);
  for (int off = 16; off > 0; off >>= 1)
    max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off));
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const std::int8_t q = static_cast<std::int8_t>(roundf(val * id));
  StoreQ8ActLane(y, num_blocks, tok, blk, lane_id, d, q);
}

inline bool QuantizeReluF32ToQ8Tiled(const float* x, void* y,
                                     std::size_t batch, std::size_t k,
                                     float limit, hipStream_t stream) {
  if (batch == 0 || k == 0 || k % 32 != 0)
    return false;
  const std::size_t num_blocks = k / 32;
  const std::size_t padded = ((batch + kQ8ActTileTokens - 1) /
                              kQ8ActTileTokens) * kQ8ActTileTokens;
  const std::size_t warps = padded * num_blocks;
  constexpr unsigned kThreads = 256;
  const std::size_t grid = (warps + (kThreads / 32) - 1) / (kThreads / 32);
  QuantizeReluF32ToQ8TiledKernel<<<static_cast<unsigned>(grid), kThreads, 0,
                                   stream>>>(x, y, batch, k, limit);
  return hipGetLastError() == hipSuccess;
}

inline bool QuantizeF32ToQ8Tiled(const float* x, void* y, std::size_t batch,
                                 std::size_t k, hipStream_t stream) {
  if (batch == 0 || k == 0 || k % 32 != 0)
    return false;
  const std::size_t num_blocks = k / 32;
  const std::size_t padded = ((batch + kQ8ActTileTokens - 1) /
                              kQ8ActTileTokens) * kQ8ActTileTokens;
  const std::size_t warps = padded * num_blocks;
  constexpr unsigned kThreads = 256;
  const std::size_t grid = (warps + (kThreads / 32) - 1) / (kThreads / 32);
  QuantizeF32ToQ8TiledKernel<<<static_cast<unsigned>(grid), kThreads, 0,
                               stream>>>(x, y, batch, k);
  return hipGetLastError() == hipSuccess;
}

template<int BM, int BN, int BK, int WM, int WN>
inline void LaunchW8(const void* w, const void* x_tiled, float* out,
                     std::size_t batch, std::size_t m, std::size_t k,
                     hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>((batch + BN - 1) / BN),
                  static_cast<unsigned>((m + BM - 1) / BM));
  hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<BM, BN, BK, WM, WN>), grid,
                     dim3(256), 0, stream, w, x_tiled, out, batch, m, k);
}
inline bool W8A8Gemm(const void* w, const void* x_tiled, float* out,
                     std::size_t batch, std::size_t m, std::size_t k,
                     hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0)
    return false;
  int variant = -1;
  if (const char* env = std::getenv("NEMO_W8A8_TILE"))
    variant = std::atoi(env);
  if (variant < 0 && batch >= 96) variant = (m <= 512) ? 1 : 0;
  if (variant < 0) variant = 2;
  switch (variant) {
    case 0: LaunchW8<128, 128, 2, 4, 2>(w, x_tiled, out, batch, m, k, stream); break;
    case 1: LaunchW8<64, 128, 4, 2, 4>(w, x_tiled, out, batch, m, k, stream); break;
    case 2: LaunchW8<128, 64, 4, 4, 2>(w, x_tiled, out, batch, m, k, stream); break;
    case 3: LaunchW8<64, 64, 4, 2, 4>(w, x_tiled, out, batch, m, k, stream); break;
    case 4: LaunchW8<128, 128, 4, 4, 2>(w, x_tiled, out, batch, m, k, stream); break;
    case 5: LaunchW8<256, 64, 4, 4, 2>(w, x_tiled, out, batch, m, k, stream); break;
    default: return false;
  }
  return hipGetLastError() == hipSuccess;
}
}  // namespace gufo::models::nemochonk::w8a8_detail
