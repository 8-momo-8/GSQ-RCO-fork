#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_attention_merge.hip.hpp"

// qwen4exp tree-verification attention kernels: per-node positions and K/V
// scratch, path/ancestor key resolution, and the matching indexer and split
// reduction.

namespace gufo::models::qwen4exp::rocm {

namespace {

// Tree verification kernels. They mirror the linear attention and QSA
// kernels above with per-row absolute positions, per-node K/V and indexer
// scratch, and path/ancestor key resolution. Arithmetic is intentionally
// identical to the linear kernels so chain-shaped tree rows reproduce linear
// Forward rows bit for bit.

template<std::uint32_t kHeadsPerBlock, bool kYarn, bool kInt2 = false>
__global__ void PrepareAttentionTreeKernel(
    const float* __restrict__ packed, std::uint32_t stride,
    const float* __restrict__ q_gamma, const float* __restrict__ k_gamma,
    float* __restrict__ q, float* __restrict__ gate,
    __half* __restrict__ k_tree, __half* __restrict__ v_tree,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t rotary, const std::uint32_t* positions, float theta,
    float eps, const qwen::vision::DeviceRope* rope,
    [[maybe_unused]] YarnRope yarn) {
  __shared__ float partial[kHeadsPerBlock][8];
  __shared__ float norm[kHeadsPerBlock][256];
  __shared__ float vnorm[kInt2 ? kHeadsPerBlock : 1][kInt2 ? 256 : 1];
  const std::uint32_t t = blockIdx.x, first = blockIdx.y * kHeadsPerBlock,
                      tid = threadIdx.x;
  const std::uint32_t pos = positions[t];
  const std::uint32_t lane = tid % 32, wave = tid / 32;
  const std::uint32_t live = min(kHeadsPerBlock, heads + kv_heads - first);
  const std::size_t width = std::size_t(heads) * d,
                    kv_width = std::size_t(kv_heads) * d;
  const float* row = packed + std::size_t(t) * stride;
  float values[kHeadsPerBlock];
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
      total += partial[j][w];
    const float scale = rsqrtf(total / static_cast<float>(d) + eps);
    const float* gamma = query ? q_gamma : k_gamma;
    if (tid < d) {
      norm[j][tid] = values[j] * scale * (gamma != nullptr ? gamma[tid] : 1.0f);
      if (query)
        gate[std::size_t(t) * width + head * d + tid] =
            row[head * 2 * d + d + tid];
      else if constexpr (kInt2) {
        vnorm[j][tid] = row[2 * width + kv_width + head * d + tid];
      } else
        v_tree[std::size_t(t) * kv_width + head * d + tid] =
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
      } else {
        k_tree[std::size_t(t) * kv_width + head * d + tid] = __float2half(lo);
        k_tree[std::size_t(t) * kv_width + head * d + tid + half] =
            __float2half(hi);
      }
    }
    if (tid >= rotary && tid < d) {
      if constexpr (kInt2) {
      } else if (query)
        q[std::size_t(t) * width + head * d + tid] = norm[j][tid];
      else
        k_tree[std::size_t(t) * kv_width + head * d + tid] =
            __float2half(norm[j][tid]);
    }
  }
  if constexpr (kInt2) {
    __syncthreads();
    RotateSharedHeads<kHeadsPerBlock>(norm, live, d, lane, wave);
    RotateSharedHeads<kHeadsPerBlock>(vnorm, live, d, lane, wave);
    __syncthreads();
#pragma unroll
    for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
      if (j >= live)
        continue;
      const std::uint32_t h = first + j;
      const bool query = h < heads;
      const std::uint32_t head = query ? h : h - heads;
      if (tid < d) {
        if (query) {
          q[std::size_t(t) * width + head * d + tid] = norm[j][tid];
        } else {
          k_tree[std::size_t(t) * kv_width + head * d + tid] =
              __float2half_rn(norm[j][tid]);
          v_tree[std::size_t(t) * kv_width + head * d + tid] =
              __float2half_rn(vnorm[j][tid]);
        }
      }
    }
  }
}

template<bool kYarn>
__global__ void RopeTreeKernel(float* x, std::uint32_t heads, std::uint32_t d,
                               std::uint32_t rotary_dim,
                               const std::uint32_t* positions, float theta,
                               const qwen::vision::DeviceRope* rope,
                               [[maybe_unused]] YarnRope yarn) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t pos = positions[t];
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

__global__ void StoreRowsTreeKernel(const float* src, float* dst,
                                    std::uint32_t row_dim) {
  const std::uint32_t t = blockIdx.x;
  for (std::uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
    dst[static_cast<std::size_t>(t) * row_dim + i] =
        src[static_cast<std::size_t>(t) * row_dim + i];
  }
}

/// grid (overlay_blocks, n_nodes), block kThreads. Block b = first_block +
/// blockIdx.x pools keys [b*ratio, (b+1)*ratio), taking positions below
/// `base` from the live ring `raw` and positions at or above `base` from the
/// row's ancestor tree raw keys, then applies the exact PoolBlocksKernel
/// mean, RMSNorm, rotary and F16 rounding sequence.
template<bool kYarn>
__global__ void PoolTreeBlocksKernel(
    const float* raw, const float* tree_raw, const float* gamma, __half* blocks,
    const std::uint32_t* positions, const std::uint32_t* path,
    std::uint32_t base, std::uint32_t first_block, std::uint32_t overlay_blocks,
    std::uint32_t ratio, std::uint32_t dim, std::uint32_t rotary_dim,
    float theta, float eps, std::uint32_t capacity,
    const qwen::vision::DeviceRope* rope, [[maybe_unused]] YarnRope yarn) {
  __shared__ float v[256];
  __shared__ float shared[32];
  const std::uint32_t bx = blockIdx.x;
  const std::uint32_t node = blockIdx.y;
  const std::uint32_t b = first_block + bx;
  const std::uint32_t pos = positions[node];
  if (b >= (pos + 1) / ratio) {
    return;
  }
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t* node_path =
      path + static_cast<std::size_t>(node) * kAttentionTreePathStride;
  float mean = 0.0f;
  if (i < dim) {
    for (std::uint32_t r = 0; r < ratio; ++r) {
      const std::uint32_t key = b * ratio + r;
      float value;
      if (key < base) {
        const std::uint32_t row = key & (capacity - 1);
        value = raw[static_cast<std::size_t>(row) * dim + i];
      } else {
        const std::uint32_t slot = node_path[key - base];
        value = tree_raw[static_cast<std::size_t>(slot) * dim + i];
      }
      mean += value;
    }
    mean /= static_cast<float>(ratio);
  }
  const float ss = BlockSum(i < dim ? mean * mean : 0.0f, shared);
  const float scale = rsqrtf(ss / static_cast<float>(dim) + eps);
  if (i < dim) {
    v[i] = mean * scale * gamma[i];
  }
  __syncthreads();
  const std::uint32_t half = rotary_dim / 2;
  float outv = i < dim ? v[i] : 0.0f;
  if (i < rotary_dim) {
    const std::uint32_t p = i < half ? i : i - half;
    float freq = powf(
        theta, -2.0f * static_cast<float>(p) / static_cast<float>(rotary_dim));
    if constexpr (kYarn)
      freq = YarnFrequency(freq, p, yarn);
    float s = 0.0f;
    float c = 0.0f;
    qwen::vision::RopeSinCos(
        qwen::vision::RopePosition(rope, b * ratio, p) * freq, &s, &c);
    if constexpr (kYarn)
      YarnScale(s, c, yarn);
    const float a = v[p];
    const float bb = v[p + half];
    outv = i < half ? __fmaf_rn(a, c, -__fmul_rn(bb, s))
                    : __fmaf_rn(a, s, __fmul_rn(bb, c));
  }
  if (i < dim) {
    blocks[(static_cast<std::size_t>(node) * overlay_blocks + bx) * dim + i] =
        __float2half_rn(outv);
  }
}

/// CompactSelectionKernel for tree rows: each row's selected complete blocks
/// in ascending order, using its per-row absolute position.
__global__ void CompactSelectionTreeKernel(
    const std::uint32_t* mask, std::uint32_t mask_words,
    const std::uint32_t* positions, std::uint32_t ratio, std::uint32_t* lists,
    std::uint32_t* counts, std::uint32_t capacity) {
  constexpr std::uint32_t kWords = 4;
  constexpr std::uint32_t kChunk = 256 * kWords;  // words per pass
  __shared__ std::uint32_t wave_total[8];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
  const std::uint32_t n_kv = positions[t] + 1;
  const std::uint32_t n_complete = n_kv / ratio;  // tail_start / ratio
  const std::uint32_t n_words = min((n_complete + 31) / 32, mask_words);
  const std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  std::uint32_t* out = lists + static_cast<std::size_t>(t) * capacity;
  std::uint32_t written = 0;
  for (std::uint32_t c0 = 0; c0 < n_words; c0 += kChunk) {
    std::uint32_t bits[kWords];
    std::uint32_t count = 0;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      bits[j] = w < n_words ? words[w] : 0u;
      // Only complete blocks are listed.
      if ((w + 1) * 32 > n_complete) {
        bits[j] &= w * 32 >= n_complete ? 0u : (1u << (n_complete % 32)) - 1u;
      }
      count += __popc(bits[j]);
    }
    std::uint32_t incl = count;
    for (std::uint32_t off = 1; off < 32; off <<= 1) {
      const std::uint32_t v = __shfl_up(incl, off);
      incl += lane >= off ? v : 0u;
    }
    if (lane == 31) {
      wave_total[wave] = incl;
    }
    __syncthreads();
    std::uint32_t base = 0;
    for (std::uint32_t w = 0; w < wave; ++w) {
      base += wave_total[w];
    }
    std::uint32_t total = 0;
    for (std::uint32_t w = 0; w < 8; ++w) {
      total += wave_total[w];
    }
    std::uint32_t slot = written + base + incl - count;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      for (std::uint32_t b = bits[j]; b != 0; b &= b - 1) {
        if (slot < capacity) {
          out[slot] = (w * 32) + static_cast<std::uint32_t>(__builtin_ctz(b));
        }
        ++slot;
      }
    }
    written += total;
    __syncthreads();  // wave_total is rewritten by the next pass
  }
  if (i == 0) {
    counts[t] = min(written, capacity);
  }
}

/// Tree attention mirror of AttentionKernel: same query-head grouping,
/// 256-key tiles, ratio tail handling, split partials, and final reduction;
/// keys/values resolve to live cache rows below `base` and tree scratch rows
/// via `path` at or above `base`, limited to ancestors/self by `ancestors`.
template<std::uint32_t kGroup, KvFormat kKv = KvFormat::kF16>
__global__ void AttentionTreeKernel(
    const float* q, const __half* k_cache, const __half* v_cache,
    const __half* k_tree, const __half* v_tree, const std::uint32_t* mask,
    std::uint32_t mask_words, float* out, float* partials,
    const std::uint32_t* positions, const std::uint32_t* path,
    const std::uint32_t* ancestors, std::uint32_t base, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
    const std::uint32_t* lists, const std::uint32_t* counts,
    std::uint32_t capacity, std::uint32_t dense_extent) {
  constexpr std::uint32_t kTile = 256;
  constexpr std::uint32_t kWindow = 1024;  // blocks compacted per pass
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t splits = gridDim.z;
  __shared__ float qs[kGroup][256];
  __shared__ float p[kGroup][kTile];
  __shared__ float shared[kGroup][8];
  __shared__ std::uint32_t keys[kTile];
  constexpr std::uint32_t kCarry = kTile / 4;
  __shared__ std::uint32_t list[kWindow + kCarry];
  __shared__ std::uint32_t wave_total[8];
  const std::uint32_t h0 = blockIdx.x * kGroup;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t pos = positions[t];
  const std::uint32_t* node_path =
      path + static_cast<std::size_t>(t) * kAttentionTreePathStride;
  const std::uint32_t ancestor_mask = ancestors[t];
  const std::uint32_t kvh = h0 / (heads / kv_heads);
  const std::uint32_t n_kv = pos + 1;
  const std::uint32_t tail_start = (n_kv / ratio) * ratio;
  const std::uint32_t* words =
      mask == nullptr || n_kv <= dense_extent
          ? nullptr
          : mask + static_cast<std::size_t>(t) * mask_words;
  const float scale = rsqrtf(static_cast<float>(d));
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    qs[g][i] = i < d ? q[(static_cast<std::size_t>(t) * heads + h0 + g) * d + i]
                     : 0.0f;
  }
  __syncthreads();
  float m[kGroup];
  float l[kGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }
  // Every wave accumulates its own 32 keys of each tile into a partial
  // context row (eight dims per lane); the partials are summed at the end.
  float acc[kGroup][8] = {};
  const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * d;
  const std::size_t i8_row = KvI8RowBytes(kv_heads, d);
  const std::uint32_t i8_blocks = KvI8Blocks(d);
  const std::size_t i2_row = KvI2RowBytes(kv_heads, d);
  const std::uint32_t i2_blocks = KvI2Blocks(d);
  const std::uint32_t i2_data = KvI2DataBytes(kv_heads, d);
  const std::uint32_t i2_head_bytes = d / 4u;
  const auto* k_bytes = reinterpret_cast<const std::uint8_t*>(k_cache);
  const auto* v_bytes = reinterpret_cast<const std::uint8_t*>(v_cache);
  const __half* k_head = k_cache + kvh * d;
  const __half* v_head = v_cache + kvh * d;
  const __half* k_tree_head = k_tree + kvh * d;
  const __half* v_tree_head = v_tree + kvh * d;
  const auto visible_key = [&](std::uint32_t j) {
    if (j >= n_kv)
      return false;
    if (j < base)
      return true;
    return (ancestor_mask & (1u << node_path[j - base])) != 0u;
  };

  // Rows are read eight contiguous halves per lane, one 16-byte load, so a
  // wave reads a whole 256-wide row at once. A wave issues the rows of
  // `kBatch` consecutive keys of its 32 before using any, so their loads
  // overlap instead of each waiting out its own latency. Empty lanes read
  // the last key's row and are never used; a batch with no key at all is
  // skipped (returns false).
  constexpr std::uint32_t kBatch = 8;
  const auto load_batch = [&](const __half* live_head, const __half* tree_head,
                              const std::uint8_t* live_bytes,
                              std::uint32_t key_base, uint4* rows, bool is_key,
                              float* sigma2) {
    bool any = false;
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      any = any || keys[key_base + b] < n_kv;
    }
    if (!any) {
      return false;
    }
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      const std::uint32_t j = min(keys[key_base + b], n_kv - 1);
      if constexpr (kKv == KvFormat::kInt2) {
        if (is_key && sigma2 != nullptr)
          sigma2[b] = 0.0f;
        if (j < base) {
          const auto* row =
              live_bytes + static_cast<std::size_t>(j) * i2_row;
          const std::uint16_t packed = *reinterpret_cast<const std::uint16_t*>(
              row + static_cast<std::size_t>(kvh) * i2_head_bytes + lane * 2);
          const std::uint32_t off =
              i2_data + (kvh * i2_blocks + (lane * 8u) / KvInt2BlockSize) * 2u;
          const std::uint16_t header =
              *reinterpret_cast<const std::uint16_t*>(row + off);
          if (is_key && sigma2 != nullptr) {
            const float sig = KvI2HeaderSigma(header);
            sigma2[b] = sig * sig;
          }
          rows[b] = KvI2ToHalf8Key(packed, header);
        } else {
          const std::uint32_t slot = node_path[j - base];
          const __half* row =
              tree_head + static_cast<std::size_t>(slot) * kv_stride;
          rows[b] = *reinterpret_cast<const uint4*>(
              row + static_cast<std::size_t>(lane) * 8);
        }
      } else if constexpr (kKv == KvFormat::kInt8) {
        if (j < base) {
          const auto* row =
              live_bytes + static_cast<std::size_t>(j) * i8_row;
          const uint2 packed = *reinterpret_cast<const uint2*>(
              row + static_cast<std::size_t>(kvh) * d + lane * 8);
          const __half scale = *reinterpret_cast<const __half*>(
              row + kv_stride + (kvh * i8_blocks + (lane >> 3)) * 2);
          rows[b] = KvI8ToHalf8(packed, scale);
        } else {
          const std::uint32_t slot = node_path[j - base];
          const __half* row =
              tree_head + static_cast<std::size_t>(slot) * kv_stride;
          rows[b] = *reinterpret_cast<const uint4*>(
              row + static_cast<std::size_t>(lane) * 8);
        }
      } else {
        const __half* row =
            j < base
                ? live_head + static_cast<std::size_t>(j) * kv_stride
                : tree_head + static_cast<std::size_t>(node_path[j - base]) *
                                  kv_stride;
        rows[b] = *reinterpret_cast<const uint4*>(
            row + static_cast<std::size_t>(lane) * 8);
      }
    }
    return true;
  };
  const auto unpack8 = [](const uint4& packed, float* out8) {
    const auto* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h2[j]);
      out8[2 * j] = f.x;
      out8[2 * j + 1] = f.y;
    }
  };

  // One tile: lane i holds key position keys[i] (n_kv marks an empty lane).
  // Scores: wave w takes keys 32w..32w+31, a wave-wide dot product per key.
  // Values: the same split, eight dims per lane.
  // The block reductions of every head in one pass: each head keeps
  // BlockMax/BlockSum's order (lane tree, then waves in order).
  const auto group_max = [&](float* v) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v[g] = fmaxf(v[g], XorLane(v[g], offset));
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g)
        shared[g][wave] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float total = -INFINITY;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total = fmaxf(total, shared[g][w]);
      }
      v[g] = total;
    }
  };
  const auto group_sum = [&](float* v) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v[g] += XorLane(v[g], offset);
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g)
        shared[g][wave] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float total = 0.0f;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += shared[g][w];
      }
      v[g] = total;
    }
  };

  const auto tile_step = [&]() {
    float qv[kGroup][8];
    float qsq[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float ss = 0.0f;
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j) {
        qv[g][j] = qs[g][(lane * 8) + j];
        ss = fmaf(qv[g][j], qv[g][j], ss);
      }
      qsq[g] = ss;
    }
    float s_mine[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g)
      s_mine[g] = -INFINITY;
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      uint4 rows[kBatch];
      float sigma2[kBatch];
      if (!load_batch(k_head, k_tree_head, k_bytes, (wave * 32) + k0,
                      rows, true, sigma2)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        const std::uint32_t j = keys[(wave * 32) + k0 + b];
        float kv[8];
        unpack8(rows[b], kv);
        float pen = 0.0f;
        if constexpr (kKv == KvFormat::kInt2)
          pen = -0.5f * KvI2BmdGamma() * scale * sigma2[b];
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          // The lane's eight products in the order fast-math has always
          // summed them, spelled out so the scores stay bitwise.
          float dot = qv[g][7] * kv[7];
          dot = fmaf(qv[g][3], kv[3], dot);
          dot = fmaf(qv[g][5], kv[5], dot);
          dot = fmaf(qv[g][1], kv[1], dot);
          dot = fmaf(qv[g][6], kv[6], dot);
          dot = fmaf(qv[g][2], kv[2], dot);
          dot = fmaf(qv[g][4], kv[4], dot);
          dot = fmaf(qv[g][0], kv[0], dot);
          if constexpr (kKv == KvFormat::kInt2) {
            if (pen != 0.0f)
              dot = fmaf(pen, qsq[g], dot);
          }
          dot = WaveSum(dot);
          if (lane == k0 + b) {
            s_mine[g] = visible_key(j) ? dot * scale : -INFINITY;
          }
        }
      }
    }
    float tile_max[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g)
      tile_max[g] = s_mine[g];
    group_max(tile_max);
    float rescale[kGroup];
    float tile_sum[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      const float m_new = fmaxf(m[g], tile_max[g]);
      rescale[g] = m[g] == -INFINITY ? 0.0f : __expf(m[g] - m_new);
      const float pj =
          s_mine[g] == -INFINITY ? 0.0f : __expf(s_mine[g] - m_new);
      p[g][i] = pj;
      tile_sum[g] = pj;
      m[g] = m_new;
    }
    group_sum(tile_sum);
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      l[g] = l[g] * rescale[g] + tile_sum[g];
#pragma unroll
      for (std::uint32_t x = 0; x < 8; ++x) {
        acc[g][x] *= rescale[g];
      }
    }
    __syncthreads();
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      uint4 rows[kBatch];
      if (!load_batch(v_head, v_tree_head, v_bytes, (wave * 32) + k0,
                      rows, false, nullptr)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        float vv[8];
        unpack8(rows[b], vv);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          const float w = p[g][(wave * 32) + k0 + b];
          if (w != 0.0f) {
#pragma unroll
            for (std::uint32_t x = 0; x < 8; ++x) {
              acc[g][x] = fmaf(w, vv[x], acc[g][x]);
            }
          }
        }
      }
    }
    __syncthreads();
  };

  if (words == nullptr) {
    for (std::uint32_t tile = split * kTile; tile < n_kv;
         tile += kTile * splits) {
      keys[i] = tile + i < n_kv ? tile + i : n_kv;
      __syncthreads();
      tile_step();
    }
  } else {
    const std::uint32_t n_complete = tail_start / ratio;
    const std::uint32_t lane = i & 31u;
    const std::uint32_t wave = i >> 5u;
    const std::uint32_t per_tile = kTile / ratio;
    std::uint32_t carry = 0;
    std::uint32_t tile_no = 0;
    if (lists != nullptr) {
      const std::uint32_t n = counts[t];
      const std::uint32_t* row = lists + static_cast<std::size_t>(t) * capacity;
      const std::uint32_t entry = i / ratio;
      const std::uint32_t offset = i % ratio;
      for (std::uint32_t t0 = 0; t0 < n; t0 += per_tile, ++tile_no) {
        if (tile_no % splits != split) {
          continue;
        }
        const std::uint32_t len = min(per_tile, n - t0);
        keys[i] = entry < len ? (row[t0 + entry] * ratio) + offset : n_kv;
        __syncthreads();
        tile_step();
      }
    }
    for (std::uint32_t w0 = 0; lists == nullptr && w0 < n_complete;
         w0 += kWindow) {
      std::uint32_t flags = 0;
      std::uint32_t count = 0;
      const std::uint32_t b0 = w0 + (i * 4);
      const std::uint32_t word =
          b0 < n_complete && b0 / 32 < mask_words ? words[b0 / 32] : 0u;
      for (std::uint32_t k = 0; k < 4; ++k) {
        const std::uint32_t b = b0 + k;
        const bool set = b < n_complete && ((word >> (b % 32)) & 1u);
        flags |= (set ? 1u : 0u) << k;
        count += set ? 1u : 0u;
      }
      std::uint32_t incl = count;
      for (std::uint32_t off = 1; off < 32; off <<= 1) {
        const std::uint32_t v = __shfl_up(incl, off);
        incl += lane >= off ? v : 0u;
      }
      if (lane == 31) {
        wave_total[wave] = incl;
      }
      __syncthreads();
      std::uint32_t scan_base = 0;
      for (std::uint32_t w = 0; w < wave; ++w) {
        scan_base += wave_total[w];
      }
      std::uint32_t total = 0;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += wave_total[w];
      }
      std::uint32_t slot = carry + scan_base + incl - count;
      for (std::uint32_t k = 0; k < 4; ++k) {
        if ((flags >> k) & 1u) {
          list[slot++] = w0 + (i * 4) + k;
        }
      }
      __syncthreads();
      const std::uint32_t n = carry + total;
      std::uint32_t t0 = 0;
      for (; t0 < n; t0 += per_tile, ++tile_no) {
        const std::uint32_t len = min(per_tile, n - t0);
        if (len < per_tile && len <= kCarry) {
          break;  // carried into the next window
        }
        if (tile_no % splits != split) {
          continue;
        }
        const std::uint32_t entry = i / ratio;
        keys[i] = entry < len ? (list[t0 + entry] * ratio) + (i % ratio) : n_kv;
        __syncthreads();
        tile_step();
      }
      carry = t0 < n ? n - t0 : 0;
      if (t0 > 0) {
        const std::uint32_t moved = i < carry ? list[t0 + i] : 0u;
        __syncthreads();
        if (i < carry) {
          list[i] = moved;
        }
      }
      __syncthreads();
    }
    if (carry > 0 && tile_no % splits == split) {
      const std::uint32_t entry = i / ratio;
      keys[i] = entry < carry ? (list[entry] * ratio) + (i % ratio) : n_kv;
      __syncthreads();
      tile_step();
    }
    // The incomplete tail block is always visible.
    if (tail_start < n_kv && split == 0) {
      keys[i] = tail_start + i < n_kv ? tail_start + i : n_kv;
      __syncthreads();
      tile_step();
    }
  }
  // Sum the eight wave partials: wave w's lane holds dims 8*lane..+7.
  __shared__ float red[8][256];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    const std::uint32_t h = h0 + g;
#pragma unroll
    for (std::uint32_t x = 0; x < 8; ++x) {
      red[wave][(lane * 8) + x] = acc[g][x];
    }
    __syncthreads();
    float total = 0.0f;
    for (std::uint32_t w = 0; w < 8; ++w) {
      total += red[w][i];
    }
    if constexpr (kKv == KvFormat::kInt2) {
      if (splits == 1) {
        __syncthreads();
        if (i < d)
          red[0][i] = total;
        __syncthreads();
        if (wave < d / 128u)
          Hadamard128Shared(&red[0][wave * 128u], lane);
        __syncthreads();
        total = i < d ? red[0][i] : total;
      }
    }
    if (splits == 1) {
      if (i < d) {
        out[(static_cast<std::size_t>(t) * heads + h) * d + i] = total / l[g];
      }
    } else {
      float* part =
          partials +
          ((static_cast<std::size_t>(t) * heads + h) * splits + split) *
              (d + 2);
      if (i < d) {
        part[2 + i] = total;
      }
      if (i == 0) {
        part[0] = m[g];
        part[1] = l[g];
      }
    }
    __syncthreads();  // red is rewritten by the next head
  }
}

}  // namespace


bool PrepareAttentionTree(const float* packed, std::uint32_t stride,
                          const float* q_gamma, const float* k_gamma, float* q,
                          float* gate, __half* k_tree, __half* v_tree,
                          std::uint32_t n_nodes, const std::uint32_t* positions,
                          std::uint32_t heads, std::uint32_t kv_heads,
                          std::uint32_t d, std::uint32_t rotary_dim,
                          float theta, float eps, hipStream_t stream,
                          const qwen::vision::DeviceRope* rope, bool prefill,
                          const YarnRope& yarn, KvFormat kv) {
  if (d == 0 || d > 256 || rotary_dim == 0 || rotary_dim > d ||
      rotary_dim % 2 != 0 || kv_heads == 0 ||
      (kv == KvFormat::kInt2 && d % 128 != 0) ||
      stride < static_cast<std::size_t>(2) * (heads + kv_heads) * d ||
      (n_nodes != 0 && positions == nullptr)) {
    return false;
  }
  if (n_nodes == 0)
    return true;
  const auto launch = [&]<std::uint32_t kH, bool kYarn, bool kInt2>() {
    const dim3 grid(n_nodes, (heads + kv_heads + kH - 1) / kH);
    hipLaunchKernelGGL((PrepareAttentionTreeKernel<kH, kYarn, kInt2>), grid,
                       dim3(kThreads), 0, stream, packed, stride, q_gamma,
                       k_gamma, q, gate, k_tree, v_tree, heads, kv_heads, d,
                       rotary_dim, positions, theta, eps, rope, yarn);
  };
  const auto dispatch = [&]<bool kInt2>() {
    const bool narrow = !prefill && n_nodes < 32;
    if (yarn.enabled != 0) {
      if (narrow)
        launch.template operator()<1, true, kInt2>();
      else
        launch.template operator()<4, true, kInt2>();
    } else {
      if (narrow)
        launch.template operator()<1, false, kInt2>();
      else
        launch.template operator()<4, false, kInt2>();
    }
  };
  if (kv == KvFormat::kInt2)
    dispatch.template operator()<true>();
  else
    dispatch.template operator()<false>();
  return true;
}

void RopeTree(float* x, std::uint32_t n_nodes, const std::uint32_t* positions,
              std::uint32_t heads, std::uint32_t d, std::uint32_t rotary_dim,
              float theta, hipStream_t stream,
              const qwen::vision::DeviceRope* rope, const YarnRope& yarn) {
  if (n_nodes == 0 || positions == nullptr)
    return;
  if (yarn.enabled != 0)
    hipLaunchKernelGGL(RopeTreeKernel<true>, dim3(n_nodes), dim3(kThreads), 0,
                       stream, x, heads, d, rotary_dim, positions, theta, rope,
                       yarn);
  else
    hipLaunchKernelGGL(RopeTreeKernel<false>, dim3(n_nodes), dim3(kThreads), 0,
                       stream, x, heads, d, rotary_dim, positions, theta, rope,
                       yarn);
}

void StoreRowsTree(const float* src, float* dst, std::uint32_t n_nodes,
                   std::uint32_t row_dim, hipStream_t stream) {
  if (n_nodes == 0 || row_dim == 0)
    return;
  hipLaunchKernelGGL(StoreRowsTreeKernel, dim3(n_nodes), dim3(kThreads), 0,
                     stream, src, dst, row_dim);
}

void PoolTreeBlocks(const float* raw_keys, const float* tree_raw_keys,
                    const float* gamma, __half* blocks,
                    const std::uint32_t* positions, const std::uint32_t* path,
                    std::uint32_t n_nodes, std::uint32_t base,
                    std::uint32_t first_block, std::uint32_t overlay_blocks,
                    std::uint32_t ratio, std::uint32_t dim,
                    std::uint32_t rotary_dim, float theta, float eps,
                    std::uint32_t capacity, hipStream_t stream,
                    const qwen::vision::DeviceRope* rope,
                    const YarnRope& yarn) {
  if (n_nodes == 0 || overlay_blocks == 0 || ratio == 0 || dim == 0 ||
      dim > 256 || rotary_dim == 0 || rotary_dim > dim || rotary_dim % 2 != 0 ||
      positions == nullptr || path == nullptr)
    return;
  if (yarn.enabled != 0)
    hipLaunchKernelGGL((PoolTreeBlocksKernel<true>),
                       dim3(overlay_blocks, n_nodes), dim3(kThreads), 0, stream,
                       raw_keys, tree_raw_keys, gamma, blocks, positions, path,
                       base, first_block, overlay_blocks, ratio, dim,
                       rotary_dim, theta, eps, capacity, rope, yarn);
  else
    hipLaunchKernelGGL((PoolTreeBlocksKernel<false>),
                       dim3(overlay_blocks, n_nodes), dim3(kThreads), 0, stream,
                       raw_keys, tree_raw_keys, gamma, blocks, positions, path,
                       base, first_block, overlay_blocks, ratio, dim,
                       rotary_dim, theta, eps, capacity, rope, yarn);
}

void AttentionTree(const float* q, const __half* k_cache, const __half* v_cache,
                   const __half* k_tree, const __half* v_tree,
                   const std::uint32_t* mask, std::uint32_t mask_words,
                   float* out, float* partials, std::uint32_t splits,
                   std::uint32_t n_nodes, const std::uint32_t* positions,
                   const std::uint32_t* path, const std::uint32_t* ancestors,
                   std::uint32_t base, std::uint32_t heads,
                   std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
                   hipStream_t stream, std::uint32_t* lists,
                   std::uint32_t* counts, std::uint32_t list_capacity,
                   std::uint32_t dense_extent, KvFormat kv) {
  if (d != 256 || n_nodes == 0 || positions == nullptr || path == nullptr ||
      ancestors == nullptr)
    return;
  const std::uint32_t z = partials != nullptr ? std::max(splits, 1u) : 1u;
  if (ratio != 4 || mask == nullptr || lists == nullptr || counts == nullptr ||
      list_capacity == 0) {
    lists = nullptr;
    counts = nullptr;
    list_capacity = 0;
  }
  if (lists != nullptr) {
    hipLaunchKernelGGL(CompactSelectionTreeKernel, dim3(n_nodes),
                       dim3(kThreads), 0, stream, mask, mask_words, positions,
                       ratio, lists, counts, list_capacity);
  }
  if ((heads / kv_heads) % 4 != 0)
    return;
  const auto launch = [&](auto kernel, std::uint32_t group) {
    hipLaunchKernelGGL(kernel, dim3(heads / group, n_nodes, z), dim3(kThreads),
                       0, stream, q, k_cache, v_cache, k_tree, v_tree, mask,
                       mask_words, out, partials, positions, path, ancestors,
                       base, heads, kv_heads, d, ratio, lists, counts,
                       list_capacity, dense_extent);
  };
  const auto dispatch = [&]<KvFormat kFmt>() {
    if (n_nodes <= 2) {
      launch(AttentionTreeKernel<2, kFmt>, 2);
    } else {
      launch(AttentionTreeKernel<4, kFmt>, 4);
    }
  };
  if (kv == KvFormat::kInt2)
    dispatch.template operator()<KvFormat::kInt2>();
  else if (kv == KvFormat::kInt8)
    dispatch.template operator()<KvFormat::kInt8>();
  else
    dispatch.template operator()<KvFormat::kF16>();
  if (z > 1) {
    if (kv == KvFormat::kInt2)
      hipLaunchKernelGGL((AttentionMergeKernel<false, true>),
                         dim3(heads, n_nodes), dim3(kThreads), 0, stream,
                         partials, out, heads, d, z, nullptr, nullptr, nullptr);
    else
      hipLaunchKernelGGL((AttentionMergeKernel<false, false>),
                         dim3(heads, n_nodes), dim3(kThreads), 0, stream,
                         partials, out, heads, d, z, nullptr, nullptr, nullptr);
  }
}

}  // namespace gufo::models::qwen4exp::rocm
