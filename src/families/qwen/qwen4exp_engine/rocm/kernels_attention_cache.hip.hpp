#pragma once

__global__ void StoreKvKernel(const float* src, __half* cache,
                              std::uint32_t row_dim,
                              const std::uint32_t* start_pos) {
  const std::uint32_t t = blockIdx.x;
  for (std::uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
    cache[static_cast<std::size_t>(*start_pos + t) * row_dim + i] =
        __float2half(src[static_cast<std::size_t>(t) * row_dim + i]);
  }
}

__global__ void StoreKvInt8Kernel(const float* src, __half* cache,
                                  std::uint32_t kv_heads, std::uint32_t d,
                                  const std::uint32_t* start_pos) {
  const std::uint32_t t = blockIdx.x, head = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t pos = *start_pos + t;
  const std::size_t kv_width = static_cast<std::size_t>(kv_heads) * d;
  const float v =
      tid < d ? src[static_cast<std::size_t>(t) * kv_width + head * d + tid]
              : 0.0f;
  float amax = fabsf(v);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    amax = fmaxf(amax, XorLane(amax, offset));
  __shared__ float wave_max[8];
  const std::uint32_t lane = tid & 31u, wave = tid >> 5u;
  if (lane == 0)
    wave_max[wave] = amax;
  __syncthreads();
  const std::size_t stride = KvI8RowBytes(kv_heads, d);
  const std::uint32_t blocks = KvI8Blocks(d);
  auto* row = reinterpret_cast<std::uint8_t*>(cache) + pos * stride;
  const auto block_scale = [&](std::uint32_t b) {
    return KvI8ScaleHalf(fmaxf(wave_max[b * 2], wave_max[b * 2 + 1]));
  };
  if (tid < blocks)
    *reinterpret_cast<__half*>(row + kv_width + (head * blocks + tid) * 2) =
        block_scale(tid);
  if (tid < d) {
    const __half bs = block_scale(tid >> 6);
    row[head * d + tid] = static_cast<std::uint8_t>(
        KvI8Quant(v, __half2float(bs)));
  }
}

template<bool kRotate>
__global__ void StoreKvInt2Kernel(const float* src, __half* cache,
                                  std::uint32_t kv_heads, std::uint32_t d,
                                  const std::uint32_t* start_pos,
                                  KvSideCache side, bool key_rows,
                                  bool native_side) {
  const std::uint32_t t = blockIdx.x, head = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t pos = *start_pos + t;
  const std::size_t kv_width = static_cast<std::size_t>(kv_heads) * d;
  __shared__ float vals[256];
  __shared__ float wave_min[8];
  __shared__ float wave_max[8];
  const float v = tid < d ? src[static_cast<std::size_t>(t) * kv_width +
                                 head * d + tid]
                          : 0.0f;
  vals[tid] = tid < d ? __half2float(__float2half_rn(v)) : 0.0f;
  std::uint32_t side_slot = 0;
  const bool side_ok = KvSideWriteSlot(side, pos, &side_slot);
  if (native_side && side_ok) {
    if (tid < d) {
      const std::size_t at =
          (std::size_t{side_slot} * kv_heads + head) * d + tid;
      __half* dst = reinterpret_cast<__half*>(key_rows ? side.k : side.v);
      dst[at] = __float2half_rn(vals[tid]);
    }
    if (key_rows && head == 0 && tid == 0)
      side.tags[side_slot] = pos;
  }
  const std::uint32_t lane = tid & 31u, wave = tid >> 5u;
  if constexpr (kRotate) {
    __syncthreads();
    if (d % 128u == 0 && wave < d / 128u)
      Hadamard128Shared(&vals[wave * 128u], lane);
    __syncthreads();
  }
  const float qv = vals[tid];
  float ksum = tid < d ? qv : 0.0f;
  float kss = tid < d ? qv * qv : 0.0f;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    ksum += XorLane(ksum, offset);
    kss += XorLane(kss, offset);
  }
  if (lane == 0) {
    wave_min[wave] = ksum;
    wave_max[wave] = kss;
  }
  __syncthreads();
  const std::size_t stride = KvI2RowBytes(kv_heads, d);
  const std::uint32_t blocks = KvI2Blocks(d);
  const std::uint32_t data_bytes = KvI2DataBytes(kv_heads, d);
  const std::uint32_t head_bytes = d / 4u;
  auto* row = reinterpret_cast<std::uint8_t*>(cache) + pos * stride;
  std::uint16_t headers[2];
#pragma unroll
  for (std::uint32_t b = 0; b < blocks; ++b) {
    float sum = 0.0f, ss = 0.0f;
#pragma unroll
    for (std::uint32_t w = 0; w < 4; ++w) {
      sum += wave_min[b * 4 + w];
      ss += wave_max[b * 4 + w];
    }
    const float mean = sum * (1.0f / 128.0f);
    headers[b] = KvI2EncodeHeader(
        mean, sqrtf(fmaxf(ss * (1.0f / 128.0f) - mean * mean, 0.0f)));
  }
  if (tid < blocks) {
    *reinterpret_cast<std::uint16_t*>(row + data_bytes +
                                      (head * blocks + tid) * 2u) = headers[tid];
  }
  if (tid < head_bytes) {
    std::uint8_t byte = 0;
#pragma unroll
    for (std::uint32_t r = 0; r < 4; ++r) {
      const std::uint32_t col = tid * 4u + r;
      const std::uint32_t b = col / KvInt2BlockSize;
      const std::uint8_t code = KvI2QuantKey(vals[col], headers[b]);
      byte |= static_cast<std::uint8_t>(code << (2 * r));
    }
    row[head * head_bytes + tid] = byte;
  }
  if (!native_side && side_ok) {
    if (tid < d) {
      const std::size_t at =
          (std::size_t{side_slot} * kv_heads + head) * d + tid;
      __half* dst = reinterpret_cast<__half*>(key_rows ? side.k : side.v);
      dst[at] = __float2half_rn(vals[tid]);
    }
    if (key_rows && head == 0 && tid == 0)
      side.tags[side_slot] = pos;
  }
}

__global__ void RotateSideCacheInPlaceKernel(__half* data,
                                               std::uint32_t rows,
                                               std::uint32_t kv_heads,
                                               std::uint32_t d) {
  const std::uint32_t r = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  if (r >= rows || h >= kv_heads)
    return;
  __shared__ float vals[256];
  const std::size_t at =
      (std::size_t{r} * kv_heads + h) * d;
  if (tid < d)
    vals[tid] = __half2float(data[at + tid]);
  __syncthreads();
  const std::uint32_t lane = tid & 31u, wave = tid >> 5u;
  if (d % 128u == 0 && wave < d / 128u)
    Hadamard128Shared(&vals[wave * 128u], lane);
  __syncthreads();
  if (tid < d)
    data[at + tid] = __float2half_rn(vals[tid]);
}

template<bool kRows = false, bool kInt8 = false>
__global__ void StoreRowsKernel(
    const float* src, float* dst, std::uint32_t row_dim,
    const std::uint32_t* start_pos, std::uint32_t capacity,
    [[maybe_unused]] AttentionBatchTable table = {}) {
  const std::uint32_t t = blockIdx.x;
  if constexpr (kRows)
    dst = table.sessions[table.rows[t].session].ring;
  const std::uint32_t row =
      BatchPosition<kRows>(table, start_pos, t) & (capacity - 1);
  if constexpr (!kInt8) {
    for (std::uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
      dst[static_cast<std::size_t>(row) * row_dim + i] =
          src[static_cast<std::size_t>(t) * row_dim + i];
    }
  } else {
    __shared__ float wave_max[8];
    __shared__ float row_scale;
    const std::uint32_t stride = row_dim + 4u;
    auto* out = reinterpret_cast<std::uint8_t*>(dst) +
                static_cast<std::size_t>(row) * stride;
    float amax = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
      const float v = src[static_cast<std::size_t>(t) * row_dim + i];
      amax = fmaxf(amax, fabsf(v));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      amax = fmaxf(amax, XorLane(amax, offset));
    const std::uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5u;
    if (lane == 0)
      wave_max[wave] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
      float m = 0.0f;
      for (std::uint32_t w = 0; w < blockDim.x / 32u; ++w)
        m = fmaxf(m, wave_max[w]);
      row_scale = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
      *reinterpret_cast<float*>(out + row_dim) = row_scale;
    }
    __syncthreads();
    for (std::uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
      out[i] = static_cast<std::uint8_t>(
          IndexRawInt8Quant(src[static_cast<std::size_t>(t) * row_dim + i],
                            row_scale));
    }
  }
}

/// grid: the most blocks a batch can complete. Block b pools raw keys
/// [b*ratio, (b+1)*ratio) once every one of them is stored, i.e. for
/// b in [*first_block, (*start_pos + n_tokens) / ratio).
template<bool kYarn, bool kRows = false, bool kRawInt8 = false,
         bool kBlockInt8 = false>
__global__ void PoolBlocksKernel(
    const float* raw, const float* gamma, __half* blocks,
    const std::uint32_t* first_block, const std::uint32_t* start_pos,
    std::uint32_t n_tokens, std::uint32_t ratio, std::uint32_t dim,
    std::uint32_t rotary_dim, float theta, float eps, std::uint32_t capacity,
    const qwen::vision::DeviceRope* rope, [[maybe_unused]] YarnRope yarn,
    [[maybe_unused]] AttentionBatchTable table = {}) {
  __shared__ float v[256];
  __shared__ float shared[32];
  if constexpr (kRows) {
    // grid.y: the session. A session's own launch would have had
    // pool_blocks workgroups.
    const AttentionBatchSession& session = table.sessions[blockIdx.y];
    if (blockIdx.x >= session.pool_blocks)
      return;
    raw = session.ring;
    blocks = session.blocks;
    first_block = session.first_block;
    start_pos = session.start_pos;
    n_tokens = session.n_tokens;
  }
  const std::uint32_t b = *first_block + blockIdx.x;
  if (b >= (*start_pos + n_tokens) / ratio) {
    return;
  }
  const std::uint32_t i = threadIdx.x;
  float mean = 0.0f;
  if (i < dim) {
    for (std::uint32_t r = 0; r < ratio; ++r) {
      const std::uint32_t row = (b * ratio + r) & (capacity - 1);
      mean = Materialize(mean + IndexRawLoad<kRawInt8>(raw, row, i, dim));
    }
    mean /= static_cast<float>(ratio);
  }
  const float ss = BlockSum<true>(i < dim ? mean * mean : 0.0f, shared);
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
  if constexpr (!kBlockInt8) {
    if (i < dim) {
      blocks[static_cast<std::size_t>(b) * dim + i] = __float2half_rn(outv);
    }
  } else {
    __shared__ float wave_max[8];
    __shared__ float row_scale;
    const float val = __half2float(__float2half_rn(outv));
    float amax = i < dim ? fabsf(val) : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      amax = fmaxf(amax, XorLane(amax, offset));
    const std::uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5u;
    if (lane == 0)
      wave_max[wave] = amax;
    __syncthreads();
    auto* row = reinterpret_cast<std::uint8_t*>(blocks) +
                static_cast<std::size_t>(b) * (dim + 4u);
    if (threadIdx.x == 0) {
      float m = 0.0f;
      for (std::uint32_t w = 0; w < blockDim.x / 32u; ++w)
        m = fmaxf(m, wave_max[w]);
      row_scale = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
      *reinterpret_cast<float*>(row + dim) = row_scale;
    }
    __syncthreads();
    if (i < dim)
      row[i] = static_cast<std::uint8_t>(IndexBlockInt8Quant(val, row_scale));
  }
}

// Dynamic YaRN: turns cached post-RoPE keys written under `from` into the keys
// `to` would have written. Each pair recomputes both rounded angles exactly as
// the writing kernels do (base frequency, YarnFrequency, RopeSinCos of the rope
// position, YarnScale), inverts the old scaled rotation and applies the new
// one. Row r of `source` sits at rope position (first_row + r) * pos_stride;
// `destination` may alias it.
template<bool kFrom, bool kTo>
__global__ void RerotateKeysKernel(
    const __half* source, __half* destination, std::uint32_t first_row,
    std::uint32_t row_width, std::uint32_t head_dim, std::uint32_t rotary,
    std::uint32_t pos_stride, float theta, const qwen::vision::DeviceRope* rope,
    [[maybe_unused]] YarnRope from, [[maybe_unused]] YarnRope to,
    std::uint32_t ring_mask) {
  const std::uint32_t r = blockIdx.x, h = blockIdx.y, p = threadIdx.x;
  const std::uint32_t row =
      ring_mask != 0 ? ((first_row + r) & ring_mask) : r;
  const std::uint32_t half = rotary / 2;
  const float base =
      powf(theta, -2.0f * static_cast<float>(p) / static_cast<float>(rotary));
  const float position =
      qwen::vision::RopePosition(rope, (first_row + r) * pos_stride, p);
  float fa = base, fb = base;
  if constexpr (kFrom)
    fa = YarnFrequency(base, p, from);
  if constexpr (kTo)
    fb = YarnFrequency(base, p, to);
  float sa = 0.0f, ca = 0.0f, sb = 0.0f, cb = 0.0f;
  qwen::vision::RopeSinCos(position * fa, &sa, &ca);
  qwen::vision::RopeSinCos(position * fb, &sb, &cb);
  if constexpr (kFrom)
    YarnScale(sa, ca, from);
  if constexpr (kTo)
    YarnScale(sb, cb, to);
  const std::size_t offset = static_cast<std::size_t>(row) * row_width +
                             static_cast<std::size_t>(h) * head_dim;
  const __half* x = source + offset;
  __half* y = destination + offset;
  const float lo = __half2float(x[p]), hi = __half2float(x[p + half]);
  const float norm = ca * ca + sa * sa;
  const float a = (lo * ca + hi * sa) / norm;
  const float b = (hi * ca - lo * sa) / norm;
  y[p] = __float2half_rn(__fmaf_rn(a, cb, -__fmul_rn(b, sb)));
  y[p + half] = __float2half_rn(__fmaf_rn(a, sb, __fmul_rn(b, cb)));
  for (std::uint32_t i = rotary + p; i < head_dim; i += half)
    y[i] = x[i];
}

template<bool kFrom, bool kTo>
__global__ void RerotateKeysInt8Kernel(
    const __half* source, __half* destination, std::uint32_t first_row,
    std::uint32_t heads, std::uint32_t head_dim, std::uint32_t rotary,
    std::uint32_t pos_stride, float theta, const qwen::vision::DeviceRope* rope,
    [[maybe_unused]] YarnRope from, [[maybe_unused]] YarnRope to,
    std::uint32_t ring_mask) {
  const std::uint32_t r = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const std::uint32_t row =
      ring_mask != 0 ? ((first_row + r) & ring_mask) : r;
  const std::uint32_t kv_width = heads * head_dim;
  const std::size_t stride = KvI8RowBytes(heads, head_dim);
  const std::uint32_t blocks = KvI8Blocks(head_dim);
  const auto* src_row =
      reinterpret_cast<const std::uint8_t*>(source) + row * stride;
  auto* dst_row = reinterpret_cast<std::uint8_t*>(destination) + row * stride;
  __shared__ float buf[256];
  __shared__ float wave_max[8];
  if (tid < head_dim) {
    const __half old_scale = *reinterpret_cast<const __half*>(
        src_row + kv_width + (h * blocks + (tid >> 6)) * 2);
    buf[tid] = static_cast<float>(
                   reinterpret_cast<const std::int8_t*>(src_row +
                                                        h * head_dim)[tid]) *
               __half2float(old_scale);
  } else {
    buf[tid] = 0.0f;
  }
  __syncthreads();
  const std::uint32_t half = rotary / 2;
  if (tid < half) {
    const float base =
        powf(theta, -2.0f * static_cast<float>(tid) / static_cast<float>(rotary));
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
  const float v = tid < head_dim ? buf[tid] : 0.0f;
  float amax = fabsf(v);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    amax = fmaxf(amax, XorLane(amax, offset));
  const std::uint32_t lane = tid & 31u, wave = tid >> 5u;
  if (lane == 0)
    wave_max[wave] = amax;
  __syncthreads();
  const auto block_scale = [&](std::uint32_t b) {
    return KvI8ScaleHalf(fmaxf(wave_max[b * 2], wave_max[b * 2 + 1]));
  };
  if (tid < blocks)
    *reinterpret_cast<__half*>(dst_row + kv_width + (h * blocks + tid) * 2) =
        block_scale(tid);
  if (tid < head_dim) {
    const __half ns = block_scale(tid >> 6);
    dst_row[h * head_dim + tid] = static_cast<std::uint8_t>(
        KvI8Quant(v, __half2float(ns)));
  }
}

template<bool kFrom, bool kTo>
__global__ void RerotateKeysInt2Kernel(
    const __half* source, __half* destination, std::uint32_t first_row,
    std::uint32_t heads, std::uint32_t head_dim, std::uint32_t rotary,
    std::uint32_t pos_stride, float theta, const qwen::vision::DeviceRope* rope,
    [[maybe_unused]] YarnRope from, [[maybe_unused]] YarnRope to,
    std::uint32_t ring_mask) {
  const std::uint32_t r = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const std::uint32_t row =
      ring_mask != 0 ? ((first_row + r) & ring_mask) : r;
  const std::size_t stride = KvI2RowBytes(heads, head_dim);
  const std::uint32_t blocks = KvI2Blocks(head_dim);
  const std::uint32_t data_bytes = KvI2DataBytes(heads, head_dim);
  const std::uint32_t head_bytes = head_dim / 4u;
  const auto* src_row =
      reinterpret_cast<const std::uint8_t*>(source) + row * stride;
  auto* dst_row = reinterpret_cast<std::uint8_t*>(destination) + row * stride;
  __shared__ float buf[256];
  __shared__ float wave_min[8];
  __shared__ float wave_max[8];
  if (tid < head_dim) {
    const std::uint32_t block = tid / KvInt2BlockSize;
    const std::uint16_t header = *reinterpret_cast<const std::uint16_t*>(
        src_row + data_bytes + (h * blocks + block) * 2u);
    const std::uint8_t byte = src_row[h * head_bytes + (tid >> 2)];
    const std::uint32_t code = (byte >> (2 * (tid & 3u))) & 3u;
    buf[tid] = KvI2DequantKey(code, header);
  } else {
    buf[tid] = 0.0f;
  }
  __syncthreads();
  const std::uint32_t lane0 = tid & 31u, wave0 = tid >> 5u;
  if (head_dim % 128u == 0) {
    if (wave0 < blocks)
      Hadamard128Shared(&buf[wave0 * 128u], lane0);
    __syncthreads();
  }
  const std::uint32_t half = rotary / 2;
  if (tid < half) {
    const float base =
        powf(theta, -2.0f * static_cast<float>(tid) / static_cast<float>(rotary));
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
  if (head_dim % 128u == 0) {
    if (wave0 < blocks)
      Hadamard128Shared(&buf[wave0 * 128u], lane0);
    __syncthreads();
  }
  const float v = tid < head_dim ? buf[tid] : 0.0f;
  float ksum = tid < head_dim ? v : 0.0f;
  float kss = tid < head_dim ? v * v : 0.0f;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    ksum += XorLane(ksum, offset);
    kss += XorLane(kss, offset);
  }
  const std::uint32_t lane = tid & 31u, wave = tid >> 5u;
  if (lane == 0) {
    wave_min[wave] = ksum;
    wave_max[wave] = kss;
  }
  __syncthreads();
  std::uint16_t headers[2];
#pragma unroll
  for (std::uint32_t b = 0; b < blocks; ++b) {
    float sum = 0.0f, ss = 0.0f;
#pragma unroll
    for (std::uint32_t w = 0; w < 4; ++w) {
      sum += wave_min[b * 4 + w];
      ss += wave_max[b * 4 + w];
    }
    const float mean = sum * (1.0f / 128.0f);
    const float decoded_sigma =
        sqrtf(fmaxf(ss * (1.0f / 128.0f) - mean * mean, 0.0f));
    headers[b] = KvI2EncodeHeader(mean, decoded_sigma / KvI2DecodedRms());
  }
  if (tid < blocks) {
    *reinterpret_cast<std::uint16_t*>(dst_row + data_bytes +
                                      (h * blocks + tid) * 2u) = headers[tid];
  }
  if (tid < head_bytes) {
    std::uint8_t byte = 0;
#pragma unroll
    for (std::uint32_t rr = 0; rr < 4; ++rr) {
      const std::uint32_t col = tid * 4u + rr;
      const std::uint32_t b = col / KvInt2BlockSize;
      byte |= static_cast<std::uint8_t>(
          KvI2QuantDecoded(buf[col], headers[b]) << (2 * rr));
    }
    dst_row[h * head_bytes + tid] = byte;
  }
}

template<bool kRows = false>
__global__ void CompactSelectionKernel(
    const std::uint32_t* mask, std::uint32_t mask_words,
    const std::uint32_t* start_pos, std::uint32_t ratio, std::uint32_t* lists,
    std::uint32_t* counts, std::uint32_t capacity, AttentionBatchTable table) {
  const auto n_kv = BatchPosition<kRows>(table, start_pos, blockIdx.x) + 1;
  CompactSelection<kThreads, 4>(mask, mask_words, n_kv / ratio, lists, counts,
                                capacity);
}
