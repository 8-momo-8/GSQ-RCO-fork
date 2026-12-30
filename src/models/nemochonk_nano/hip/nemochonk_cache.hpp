// Packed context cache formats for NemoChonk-Nano.
//
// K/V rows use the Qwen4-fast style codec: each 256-value row is transformed
// in two 128-element blocks by the normalized Walsh-Hadamard transform, then
// each block is quantized with a 2-bit Lloyd-Max Gaussian codebook around its
// mean and standard deviation (E4M3 headers). A row is 64 code bytes (four
// 2-bit codes per byte) followed by two 16-bit headers (mean|sign, sigma),
// 68 bytes total. Keys, queries and values all live in the rotated basis;
// attention undoes the rotation on the output. Bias-matched decoding subtracts
// the expected logit variance of de-shrunk packed keys from their scores.
//
// Indexer keys use symmetric int8 with one F16 scale per 64 values: 128
// signed bytes followed by two F16 scales, 132 bytes total.
//
// A position-tagged F16 side cache holds a sink prefix and a recent ring so
// contexts inside the window run the exact native F16 path; the packed rows
// are always maintained for migration and restore.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace gufo::models::nemochonk::hipk {

inline constexpr int kKvCacheDim = 256;
inline constexpr int kIdxCacheDim = 128;
inline constexpr int kKv2DataBytes = 64;
inline constexpr int kKv2RowBytes = 68;
inline constexpr int kIdx8RowBytes = 132;

[[nodiscard]] __host__ __device__ constexpr int KvRowBytes() {
  return kKv2RowBytes;
}
[[nodiscard]] __host__ __device__ constexpr int IdxRowBytes() {
  return kIdx8RowBytes;
}

/// Position-tagged F16 side cache of one MQA cache (K or V rows of 256
/// halves each), with a sink prefix and a power-of-two recent ring.
struct KvSideCache {
  __half* k{nullptr};
  __half* v{nullptr};
  std::uint32_t* tags{nullptr};
  int sink{0};
  int recent{0};
  __device__ __forceinline__ bool Enabled() const {
    return k != nullptr && v != nullptr && tags != nullptr && recent > 0;
  }
  __device__ __forceinline__ int Slot(int pos) const {
    return pos < sink ? pos : sink + ((pos - sink) & (recent - 1));
  }
  __device__ __forceinline__ bool Lookup(int pos, int* slot) const {
    if (!Enabled())
      return false;
    const int at = Slot(pos);
    if (slot != nullptr)
      *slot = at;
    return tags[at] == static_cast<std::uint32_t>(pos);
  }
  __device__ __forceinline__ bool WriteSlot(int pos, int* slot) const {
    if (!Enabled())
      return false;
    *slot = Slot(pos);
    return true;
  }
};

#if defined(__HIPCC__)

// ---- Walsh-Hadamard transform ---------------------------------------------

// Strided layout: lane holds columns lane, lane+32, lane+64, lane+96.
__device__ __forceinline__ void Hadamard128Reg4(float (&v)[4], int lane) {
  float a = v[0] + v[1];
  float b = v[0] - v[1];
  v[0] = a;
  v[1] = b;
  a = v[2] + v[3];
  b = v[2] - v[3];
  v[2] = a;
  v[3] = b;
  a = v[0] + v[2];
  b = v[0] - v[2];
  v[0] = a;
  v[2] = b;
  a = v[1] + v[3];
  b = v[1] - v[3];
  v[1] = a;
  v[3] = b;
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float other = __shfl_xor(v[c], mask);
      v[c] = (lane & mask) ? (other - v[c]) : (v[c] + other);
    }
  }
  constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
#pragma unroll
  for (int c = 0; c < 4; ++c)
    v[c] *= kScale;
}

__device__ __forceinline__ void Hadamard128Shared(float* block, int lane) {
  float v[4];
#pragma unroll
  for (int c = 0; c < 4; ++c)
    v[c] = block[c * 32 + lane];
  Hadamard128Reg4(v, lane);
#pragma unroll
  for (int c = 0; c < 4; ++c)
    block[c * 32 + lane] = v[c];
}

// Contiguous 4 values per lane: lane holds columns 4*lane .. 4*lane+3.
__device__ __forceinline__ void Hadamard128Contig4(float (&v)[4], int lane) {
  float a = v[0] + v[1];
  float b = v[0] - v[1];
  float c = v[2] + v[3];
  float d = v[2] - v[3];
  v[0] = a + c;
  v[2] = a - c;
  v[1] = b + d;
  v[3] = b - d;
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = __shfl_xor(v[i], mask);
      v[i] = (lane & mask) ? (other - v[i]) : (v[i] + other);
    }
  }
  constexpr float kScale = 0.08838834764831845f;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] *= kScale;
}

// Eight contiguous values per lane, with lanes 0..15 and 16..31 forming two
// independent 128-element blocks (lane*8 .. lane*8+7).
__device__ __forceinline__ void Hadamard128Lane8(float (&v)[8], int lane) {
  // 8-point WHT within the lane.
  for (int step = 1; step < 8; step <<= 1) {
#pragma unroll
    for (int base = 0; base < 8; base += 2 * step) {
#pragma unroll
      for (int j = 0; j < step; ++j) {
        const float a = v[base + j];
        const float b = v[base + j + step];
        v[base + j] = a + b;
        v[base + j + step] = a - b;
      }
    }
  }
#pragma unroll
  for (int mask = 1; mask < 16; mask <<= 1) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float other = __shfl_xor(v[i], mask);
      v[i] = (lane & mask) ? (other - v[i]) : (v[i] + other);
    }
  }
  constexpr float kScale = 0.08838834764831845f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    v[i] *= kScale;
}

// ---- Lloyd-Max 2-bit codec ------------------------------------------------

__device__ __forceinline__ float I2ScaleFloat(std::uint8_t encoded) {
  const std::uint32_t e = (encoded >> 3) & 15u;
  const std::uint32_t m = encoded & 7u;
  if (e == 0)
    return static_cast<float>(m) * (1.0f / 512.0f);
  return __builtin_bit_cast(float, ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ std::uint8_t I2EncodeScale(float step) {
  if (!(step > 0.0f))
    return 0;
  constexpr float kMin = 1.0f / 512.0f;
  constexpr float kMax = 448.0f;
  if (step <= kMin) {
    const float sub = step * 512.0f;
    return static_cast<std::uint8_t>(sub >= 7.5f ? 7u
                                                 : sub <= 0.0f
                                                       ? 0u
                                                       : __float2int_rn(sub));
  }
  if (step >= kMax)
    return 0x7Eu;
  int exp = 0;
  const float f = frexpf(step, &exp);
  int mant = __float2int_rn((f - 0.5f) * 16.0f);
  int e = exp + 6;
  if (mant >= 8) {
    mant = 0;
    ++e;
  }
  if (e <= 0) {
    const float sub = step * 512.0f;
    return static_cast<std::uint8_t>(sub >= 7.5f ? 7u
                                                 : sub <= 0.0f
                                                       ? 0u
                                                       : __float2int_rn(sub));
  }
  if (e >= 15) {
    if (step >= 448.0f)
      return 0x7Eu;
    e = 15;
    mant = 6;
  }
  return static_cast<std::uint8_t>((e << 3) | mant);
}

__device__ __forceinline__ float I2HeaderMean(std::uint16_t header) {
  const float v = I2ScaleFloat(static_cast<std::uint8_t>(header & 0x7Fu));
  return (header & 0x80u) ? -v : v;
}
__device__ __forceinline__ float I2HeaderSigma(std::uint16_t header) {
  return I2ScaleFloat(static_cast<std::uint8_t>(header >> 8));
}
__device__ __forceinline__ std::uint16_t I2EncodeHeader(float mean,
                                                        float sigma) {
  const std::uint8_t sign = mean < 0.0f ? 0x80u : 0u;
  const std::uint8_t m = static_cast<std::uint8_t>(
      sign | I2EncodeScale(fabsf(mean)));
  const std::uint8_t s = I2EncodeScale(sigma);
  return static_cast<std::uint16_t>(m) |
         (static_cast<std::uint16_t>(s) << 8);
}

// Bias-matched decoding constants for the Lloyd-Max 2-bit codec.
__device__ __forceinline__ constexpr float I2BmdGamma() { return 0.1325f; }
__device__ __forceinline__ constexpr float I2BmdScale() { return 1.13217f; }
__device__ __forceinline__ constexpr float I2DecodedRms() { return 1.0635881f; }
__device__ __forceinline__ constexpr float I2DecodedDecision() {
  return 1.0440168f;
}

__device__ __forceinline__ float I2Level(std::uint32_t code) {
  constexpr float kScale = I2BmdScale();
  constexpr float kInner = 0.45278003f * kScale;
  constexpr float kOuter = 1.5104176f * kScale;
  const float mag = ((code ^ (code >> 1)) & 1u) ? kInner : kOuter;
  return code < 2u ? -mag : mag;
}

__device__ __forceinline__ std::uint8_t I2Quant(float v,
                                                std::uint16_t header) {
  const float sigma = I2HeaderSigma(header);
  if (!(sigma > 0.0f))
    return 1;
  constexpr float kDecision = 0.9815988f;
  const float t = (v - I2HeaderMean(header)) / sigma;
  return static_cast<std::uint8_t>(t < -kDecision ? 0u
                                   : t < 0.0f      ? 1u
                                   : t < kDecision ? 2u
                                                   : 3u);
}

/// Four code values of one header as two packed half2 words: codes 0,1 in
/// `lo` and 2,3 in `hi`. The arithmetic is I2ToHalf8's per-value expression.
struct I2HalfTable {
  std::uint32_t lo;
  std::uint32_t hi;
};

__device__ __forceinline__ float I2Value(float mean, float sigma,
                                         std::uint32_t code) {
  return mean + sigma * I2Level(code);
}

__device__ __forceinline__ I2HalfTable I2MakeHalfTable(float mean,
                                                      float sigma) {
  const std::uint32_t lo = __builtin_bit_cast(
      std::uint32_t,
      __floats2half2_rn(I2Value(mean, sigma, 0u), I2Value(mean, sigma, 1u)));
  const std::uint32_t hi = __builtin_bit_cast(
      std::uint32_t,
      __floats2half2_rn(I2Value(mean, sigma, 2u), I2Value(mean, sigma, 3u)));
  return {lo, hi};
}

/// Selects the two halves of the two 2-bit codes in `q`'s low nibble from the
/// four-entry half table. The permute table is eight bytes: table.lo's bytes
/// at indices 0..3 and table.hi's at 4..7.
__device__ __forceinline__ std::uint32_t I2Lookup2(std::uint32_t q,
                                                   const I2HalfTable& t) {
  const std::uint32_t ab = ((q & 3u) << 1) | ((q & 12u) << 15);
  const std::uint32_t sel = (ab * 0x0101u) | 0x01000100u;
  return __builtin_amdgcn_perm(t.hi, t.lo, sel);
}

/// Eight values from a packed uint16 using a prebuilt table (same half bits
/// as I2ToHalf8).
__device__ __forceinline__ uint4 I2Half8(std::uint16_t packed,
                                          const I2HalfTable& t) {
  uint4 out;
  out.x = I2Lookup2(packed & 0xFu, t);
  out.y = I2Lookup2((packed >> 4) & 0xFu, t);
  out.z = I2Lookup2((packed >> 8) & 0xFu, t);
  out.w = I2Lookup2((packed >> 12) & 0xFu, t);
  return out;
}

__device__ __forceinline__ uint4 I2ToHalf8(std::uint16_t packed,
                                           std::uint16_t header) {
  const float mean = I2HeaderMean(header);
  const float sigma = I2HeaderSigma(header);
  return I2Half8(packed, I2MakeHalfTable(mean, sigma));
}

__device__ __forceinline__ void I2Unpack8(std::uint16_t packed,
                                          std::uint16_t header, float* out8) {
  const float mean = I2HeaderMean(header);
  const float sigma = I2HeaderSigma(header);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    out8[i] = mean + sigma * I2Level((packed >> (2 * i)) & 3u);
}

/// Quantizes one 256-value K/V row (one value per thread, 256 threads) into
/// the packed 2-bit row `dst` and optionally writes the F16 side row. `vals`
/// and `red`/`hdr` are shared scratch: vals[256], red[16], hdr[2].
__device__ __forceinline__ void StoreKvRow256(float val, float* vals,
                                              std::uint8_t* dst,
                                              __half* side_row, bool store_side,
                                              bool native, float* red,
                                              std::uint16_t* hdr) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  vals[tid] = val;
  if (store_side && native)
    side_row[tid] = __float2half_rn(val);
  __syncthreads();
  if (wave < 2)
    Hadamard128Shared(&vals[wave * 128], lane);
  __syncthreads();
  if (store_side && !native)
    side_row[tid] = __float2half_rn(vals[tid]);
  // Per-block (128 values = four warps) mean and variance.
  float v = vals[tid];
  float s = v, ss = v * v;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s += __shfl_xor(s, off);
    ss += __shfl_xor(ss, off);
  }
  if (lane == 0) {
    red[wave] = s;
    red[8 + wave] = ss;
  }
  __syncthreads();
  if (tid == 0 || tid == 128) {
    const int b = tid >> 7;
    const int w0 = b * 4;
    const float sum = red[w0] + red[w0 + 1] + red[w0 + 2] + red[w0 + 3];
    const float sq =
        red[8 + w0] + red[8 + w0 + 1] + red[8 + w0 + 2] + red[8 + w0 + 3];
    const float mean = sum * (1.0f / 128.0f);
    const float var = fmaxf(sq * (1.0f / 128.0f) - mean * mean, 0.0f);
    hdr[b] = I2EncodeHeader(mean, sqrtf(var));
    *reinterpret_cast<std::uint16_t*>(dst + kKv2DataBytes + 2 * b) = hdr[b];
  }
  __syncthreads();
  if (tid < kKv2DataBytes) {
    const int col = tid * 4;
    const std::uint16_t h = hdr[col >> 7];
    const std::uint8_t c0 = I2Quant(vals[col + 0], h);
    const std::uint8_t c1 = I2Quant(vals[col + 1], h);
    const std::uint8_t c2 = I2Quant(vals[col + 2], h);
    const std::uint8_t c3 = I2Quant(vals[col + 3], h);
    dst[tid] = static_cast<std::uint8_t>(c0 | (c1 << 2) | (c2 << 4) |
                                         (c3 << 6));
  }
}

/// Quantizes one 128-value indexer row (symmetric int8, per-64 F16 scales).
/// All 256 threads call it; threads >= 128 pass valid=false.
__device__ __forceinline__ void StoreIdxRow128(float val, bool valid,
                                               std::uint8_t* dst, float* red) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  float mx = valid ? fabsf(val) : 0.0f;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    mx = fmaxf(mx, __shfl_xor(mx, off));
  if (lane == 0)
    red[wave] = mx;
  __syncthreads();
  if (tid < kIdxCacheDim) {
    const int b = tid >> 6;
    const float bmax = fmaxf(red[b * 2], red[b * 2 + 1]);
    const float scale = bmax > 0.0f ? bmax * (1.0f / 127.0f) : 0.0f;
    int q = scale > 0.0f ? __float2int_rn(val / scale) : 0;
    q = max(-127, min(127, q));
    dst[tid] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
    if (tid == 0)
      reinterpret_cast<__half*>(dst + kIdxCacheDim)[0] =
          __float2half_rn(scale);
    if (tid == 64)
      reinterpret_cast<__half*>(dst + kIdxCacheDim)[1] =
          __float2half_rn(scale);
  }
}

// ---- packed row loaders ---------------------------------------------------

/// Loads 8 consecutive values (d a multiple of 8) of a packed int2 K/V row as
/// F16 (uint4) and returns the block's squared sigma (0 for an F16 side row).
__device__ __forceinline__ uint4 KvPackedLoad8Half(const std::uint8_t* base,
                                                   int row, int d,
                                                   float* sigma2) {
  const std::uint8_t* p = base + static_cast<std::size_t>(row) * kKv2RowBytes;
  const std::uint16_t packed =
      *reinterpret_cast<const std::uint16_t*>(p + (d >> 2));
  const std::uint16_t header = *reinterpret_cast<const std::uint16_t*>(
      p + kKv2DataBytes + 2 * (d >> 7));
  if (sigma2 != nullptr) {
    const float sg = I2HeaderSigma(header);
    *sigma2 = sg * sg;
  }
  return I2ToHalf8(packed, header);
}

__device__ __forceinline__ void KvPackedLoad8F(const std::uint8_t* base,
                                               int row, int d, float* out8) {
  const std::uint8_t* p = base + static_cast<std::size_t>(row) * kKv2RowBytes;
  const std::uint16_t packed =
      *reinterpret_cast<const std::uint16_t*>(p + (d >> 2));
  const std::uint16_t header = *reinterpret_cast<const std::uint16_t*>(
      p + kKv2DataBytes + 2 * (d >> 7));
  I2Unpack8(packed, header, out8);
}

__device__ __forceinline__ void KvPackedLoad16Half(const std::uint8_t* base,
                                                   int row, int d,
                                                   _Float16* out) {
  const std::uint8_t* p = base + static_cast<std::size_t>(row) * kKv2RowBytes;
  const std::uint32_t packed =
      *reinterpret_cast<const std::uint32_t*>(p + (d >> 2));
  const std::uint16_t header = *reinterpret_cast<const std::uint16_t*>(
      p + kKv2DataBytes + 2 * (d >> 7));
  const uint4 lo = I2ToHalf8(static_cast<std::uint16_t>(packed & 0xFFFFu),
                             header);
  const uint4 hi = I2ToHalf8(static_cast<std::uint16_t>(packed >> 16), header);
  std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(out);
  dst[0] = lo.x;
  dst[1] = lo.y;
  dst[2] = lo.z;
  dst[3] = lo.w;
  dst[4] = hi.x;
  dst[5] = hi.y;
  dst[6] = hi.z;
  dst[7] = hi.w;
}

/// Loads 8 consecutive K/V values at position `pos`: F16 side row when
/// present (or directly indexed when `native`), else the packed int2 row.
/// `d` is a multiple of 8. Returns the key's block squared sigma (0 for side).
__device__ __forceinline__ void KvLoad8Half(const std::uint8_t* packed_base,
                                            const KvSideCache& side, bool native,
                                            bool is_key, int pos, int d,
                                            uint4* out, float* sigma2) {
  int slot = 0;
  const bool hit = native ? side.Enabled() : side.Lookup(pos, &slot);
  if (hit) {
    if (native)
      slot = pos;
    const __half* src =
        (is_key ? side.k : side.v) +
        static_cast<std::size_t>(slot) * kKvCacheDim + d;
    *out = *reinterpret_cast<const uint4*>(src);
    if (sigma2 != nullptr)
      *sigma2 = 0.0f;
    return;
  }
  if (sigma2 != nullptr) {
    *out = KvPackedLoad8Half(packed_base, pos, d, sigma2);
  } else {
    *out = KvPackedLoad8Half(packed_base, pos, d, nullptr);
  }
}

__device__ __forceinline__ void KvLoad8F(const std::uint8_t* packed_base,
                                         const KvSideCache& side, bool native,
                                         bool is_key, int pos, int d,
                                         float* out8) {
  int slot = 0;
  const bool hit = native ? side.Enabled() : side.Lookup(pos, &slot);
  if (hit) {
    if (native)
      slot = pos;
    const __half* src =
        (is_key ? side.k : side.v) +
        static_cast<std::size_t>(slot) * kKvCacheDim + d;
    const uint4 w = *reinterpret_cast<const uint4*>(src);
    const __half2* h2 = reinterpret_cast<const __half2*>(&w);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h2[j]);
      out8[2 * j] = f.x;
      out8[2 * j + 1] = f.y;
    }
    return;
  }
  KvPackedLoad8F(packed_base, pos, d, out8);
}

/// Loads one K/V value at dimension `d` (0..255).
__device__ __forceinline__ float KvLoad1(const std::uint8_t* packed_base,
                                         const KvSideCache& side, bool native,
                                         bool is_key, int pos, int d) {
  int slot = 0;
  const bool hit = native ? side.Enabled() : side.Lookup(pos, &slot);
  if (hit) {
    if (native)
      slot = pos;
    const __half* src = (is_key ? side.k : side.v) +
                        static_cast<std::size_t>(slot) * kKvCacheDim + d;
    return __half2float(*reinterpret_cast<const __half*>(src));
  }
  const std::uint8_t* p =
      packed_base + static_cast<std::size_t>(pos) * kKv2RowBytes;
  const unsigned byte = p[d >> 2];
  const int code = static_cast<int>((byte >> (2 * (d & 3))) & 3u);
  const std::uint16_t header = *reinterpret_cast<const std::uint16_t*>(
      p + kKv2DataBytes + 2 * (d >> 7));
  return I2HeaderMean(header) + I2HeaderSigma(header) * I2Level(code);
}

/// Loads 16 consecutive K/V values (d a multiple of 16) as F16 and returns
/// the block squared sigma (0 for side).
__device__ __forceinline__ void KvLoad16Half(const std::uint8_t* packed_base,
                                             const KvSideCache& side,
                                             bool native, bool is_key, int pos,
                                             int d, _Float16* out,
                                             float* sigma2) {
  int slot = 0;
  const bool hit = native ? side.Enabled() : side.Lookup(pos, &slot);
  if (hit) {
    if (native)
      slot = pos;
    const __half* src =
        (is_key ? side.k : side.v) +
        static_cast<std::size_t>(slot) * kKvCacheDim + d;
    const uint4 a = *reinterpret_cast<const uint4*>(src);
    const uint4 b = *reinterpret_cast<const uint4*>(src + 8);
    std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(out);
    dst[0] = a.x;
    dst[1] = a.y;
    dst[2] = a.z;
    dst[3] = a.w;
    dst[4] = b.x;
    dst[5] = b.y;
    dst[6] = b.z;
    dst[7] = b.w;
    if (sigma2 != nullptr)
      *sigma2 = 0.0f;
    return;
  }
  const std::uint8_t* p =
      packed_base + static_cast<std::size_t>(pos) * kKv2RowBytes;
  const std::uint16_t header = *reinterpret_cast<const std::uint16_t*>(
      p + kKv2DataBytes + 2 * (d >> 7));
  if (sigma2 != nullptr) {
    const float sg = I2HeaderSigma(header);
    *sigma2 = sg * sg;
  }
  KvPackedLoad16Half(packed_base, pos, d, out);
}

// ---- indexer int8 row loaders ---------------------------------------------

__device__ __forceinline__ float Idx8Scale(const std::uint8_t* row, int d) {
  return __half2float(*reinterpret_cast<const __half*>(
      row + kIdxCacheDim + 2 * (d >> 6)));
}

__device__ __forceinline__ void Idx8Load16Half(const std::uint8_t* base,
                                               int row, int d,
                                               _Float16* out) {
  const std::uint8_t* p =
      base + static_cast<std::size_t>(row) * kIdx8RowBytes;
  const float s = Idx8Scale(p, d);
#pragma unroll
  for (int j = 0; j < 16; ++j)
    out[j] = static_cast<_Float16>(
        static_cast<float>(static_cast<std::int8_t>(p[d + j])) * s);
}

__device__ __forceinline__ void Idx8Load8(const std::uint8_t* base, int row,
                                          int d, float* out) {
  const std::uint8_t* p =
      base + static_cast<std::size_t>(row) * kIdx8RowBytes;
  const float s = Idx8Scale(p, d);
#pragma unroll
  for (int j = 0; j < 8; ++j)
    out[j] = static_cast<float>(static_cast<std::int8_t>(p[d + j])) * s;
}

#endif  // __HIPCC__

}  // namespace gufo::models::nemochonk::hipk
