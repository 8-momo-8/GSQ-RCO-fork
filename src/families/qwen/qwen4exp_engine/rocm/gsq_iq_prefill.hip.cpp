// LLVM 24 (ROCm 10.1) generates gfx11 code with real-true16 by default and
// moves f16 values through register halves: the routed GEMMs take 13% and the
// dense ones 2.5% more time. The attribute covers every function defined from
// here on; the HIP math wrappers are included before this line and would not
// inline into it, so these kernels call the builtins directly.
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_mmq/ggml-common.h"

// Routed IQ expert projections on the FP16 matrix cores: IQ2_XXS, IQ2_XS,
// IQ2_S, IQ3_XXS and IQ3_S weights decode to F16 in registers and multiply the
// F16 activation rows with the same 16x16x16 WMMA the K-quant route uses. The
// activation rows are F16 (11-bit mantissa, against the 8-bit block
// quantization of MMQ's Q8_1 inputs) and each weight decodes with its
// sub-block scale folded in, so the K loop issues no per-block scale
// arithmetic beside the matrix-core products.
//
// Work is listed by the host: `rows` holds the (token, slot) rows grouped by
// expert (expert e owns rows[bounds[e] .. bounds[e + 1]); -1 marks the 16-row
// bucket padding), and each tile entry (expert | index << 16) names 64 of
// them. A workgroup takes one tile and 128 (gate/up pair) or 256 (single)
// weight rows; a wave holds 16 rows of each pair projection, or 32 rows, as
// the first operand (lane = weight row), so one decoded weight fragment feeds
// every live 16-slot tile and the stores of a token's rows are contiguous.
// The activations are read as token rows (`slot / x_div`, x_div = experts per
// token for gate/up) and the results land at `slot * m + row`, the layout the
// K-quant route leaves for the down projection and the epilogue.

namespace gufo::models::qwen4exp::rocm {
namespace {

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

constexpr int kSlots = 64;              // slots per tile
constexpr int kStageK = 64;             // activation values per LDS stage
constexpr int kStages = 256 / kStageK;  // stages per weight block
constexpr int kVec = kStageK / 32;      // 16-byte words staged per thread
constexpr int kActPitch = kStageK + 8;  // halves; rows land on distinct banks

/* The words of one block from the aligned word at or below it: kWords words,
 * enough for a 2-byte aligned block, the last of which never crosses a page
 * the block does not reach. */
template<int kWords>
struct Raw {
  uint32_t w[kWords];
};

template<int kWords>
__device__ __forceinline__ Raw<kWords> load_raw(const uint8_t* p) {
  const auto* a = reinterpret_cast<const uint32_t*>(
      reinterpret_cast<uintptr_t>(p) & ~uintptr_t{3});
  Raw<kWords> b;
#pragma unroll
  for (int i = 0; i < kWords / 4; ++i) {
    const u32x4 v = reinterpret_cast<const u32x4*>(a)[i];
    b.w[4 * i] = v.x;
    b.w[4 * i + 1] = v.y;
    b.w[4 * i + 2] = v.z;
    b.w[4 * i + 3] = v.w;
  }
#pragma unroll
  for (int i = kWords / 4 * 4; i < kWords; ++i)
    b.w[i] = a[i];
  return b;
}

/* Words starting at the block itself, `shift` bytes past the aligned word. */
template<int kWords>
__device__ __forceinline__ Raw<kWords> realign(const Raw<kWords>& raw,
                                               uint32_t shift) {
  Raw<kWords> b;
#pragma unroll
  for (int i = 0; i + 1 < kWords; ++i)
    b.w[i] = __builtin_amdgcn_alignbyte(raw.w[i + 1], raw.w[i], shift);
  b.w[kWords - 1] = raw.w[kWords - 1] >> (8 * shift);
  return b;
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
  return __builtin_bit_cast(
      uint32_t, half2_t{static_cast<_Float16>(lo), static_cast<_Float16>(hi)});
}

__device__ __forceinline__ float half_bits(uint32_t bits) {
  return static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<uint16_t>(bits & 0xffffu)));
}

/* Weight formats. Each gives its block size, the words loaded per block
 * (kAligned: blocks start on words), the LDS tables, the fields of one
 * 32-value sub-block (Sub) and the eight FP16 weights of group l of it.
 * kShareActivations: each half-wave reads its own 16 bytes of an activation
 * fragment and takes the other half's across lanes, trading LDS reads for
 * permutes; it pays for the IQ2/IQ3 formats, whose 16-byte random codebook
 * reads load LDS. */
template<int kType>
struct Format;

/* IQ2_XXS (66 bytes): d, 32 grid bytes and.a sub-block word of four 7-bit
 * sign indices plus a 4-bit scale. Each 32-value sub-block takes four
 * 8-bit codebook entries of eight magnitudes; weight = d (1/2 + s) / 4 *
 * +-magnitude. */
template<>
struct Format<16> {
  static constexpr int kBytes = 66, kWords = 17;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = true;
  struct Tables {
    uint4 grid[256];
    uint2 signs[128];
  };
  /* Codebook entries as eight FP16 magnitudes. */
  static __device__ void fill_grid(uint4* grid, const uint64_t* src, int n,
                                   int tid) {
    for (int i = tid; i < n; i += 256) {
      const uint64_t g = src[i];
      uint32_t w[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        w[j] = pack_half2(static_cast<float>((g >> (16 * j)) & 0xffu),
                          static_cast<float>((g >> (16 * j + 8)) & 0xffu));
      grid[i] = make_uint4(w[0], w[1], w[2], w[3]);
    }
  }
  /* Sign indices as eight bytes, 0x80 for a negative weight. */
  static __device__ void fill_signs(uint2* signs, int tid) {
    if (tid < 128) {
      const uint32_t bits = ksigns_iq2xs[tid];
      uint32_t w[2] = {0, 0};
#pragma unroll
      for (int j = 0; j < 8; ++j)
        w[j / 4] |= ((bits >> j) & 1u) << (8 * (j % 4) + 7);
      signs[tid] = make_uint2(w[0], w[1]);
    }
  }
  static __device__ void fill(Tables& t, int tid) {
    fill_grid(t.grid, iq2xxs_grid, 256, tid);
    fill_signs(t.signs, tid);
  }
  /* Eight weights: the magnitudes with sign bytes 2 i and 2 i + 1 moved onto
   * the sign bits of word i's halves, times the half2 scale. */
  static __device__ __forceinline__ void apply(uint4 g, uint2 sg,
                                               uint32_t scale_bits,
                                               uint32_t* out) {
    const half2_t scale = __builtin_bit_cast(half2_t, scale_bits);
    const uint32_t gw[4] = {
        g.x ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x010c000cu),
        g.y ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x030c020cu),
        g.z ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x050c040cu),
        g.w ^ __builtin_amdgcn_perm(sg.y, sg.x, 0x070c060cu)};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(uint32_t,
                                  __builtin_bit_cast(half2_t, gw[i]) * scale);
  }
  struct Sub {
    uint32_t idx, aux;
    uint32_t scale;  // half2 (s, s)
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const uint32_t aux =
        __builtin_amdgcn_alignbyte(b.w[2 * ib + 2], b.w[2 * ib + 1], 2);
    const float scale =
        half_bits(b.w[0]) * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
    return {__builtin_amdgcn_alignbyte(b.w[2 * ib + 1], b.w[2 * ib], 2), aux,
            pack_half2(scale, scale)};
  }
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables& t,
                                                uint32_t* out) {
    const uint4 g = t.grid[(s.idx >> (8 * l)) & 0xffu];
    apply(g, t.signs[(s.aux >> (7 * l)) & 127u], s.scale, out);
  }
};

/* IQ2_XS (74 bytes): d, qs[32] as u16 and eight scale bytes. Each
 * 32-value sub-block has four 9-bit codebook indices and four 7-bit sign
 * indices. The low and high scale nibbles apply to two groups each. */
template<>
struct Format<17> {
  static constexpr int kBytes = 74, kWords = 19;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = true;
  struct Tables {
    uint4 grid[512];
    uint2 signs[128];
  };
  static __device__ void fill(Tables& t, int tid) {
    Format<16>::fill_grid(t.grid, iq2xs_grid, 512, tid);
    Format<16>::fill_signs(t.signs, tid);
  }
  struct Sub {
    uint32_t qs[2], scale[2];
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const uint32_t sc = (b.w[(66 + ib) / 4] >> (8 * ((66 + ib) % 4))) & 0xffu;
    const float d = half_bits(b.w[0]) * 0.25f;
    const float lo = d * (0.5f + static_cast<float>(sc & 15u));
    const float hi = d * (0.5f + static_cast<float>(sc >> 4));
    return {{__builtin_amdgcn_alignbyte(b.w[2 * ib + 1], b.w[2 * ib], 2),
             __builtin_amdgcn_alignbyte(b.w[2 * ib + 2], b.w[2 * ib + 1], 2)},
            {pack_half2(lo, lo), pack_half2(hi, hi)}};
  }
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables& t,
                                                uint32_t* out) {
    const uint32_t q = (s.qs[l / 2] >> (16 * (l % 2))) & 0xffffu;
    const uint4 g = t.grid[q & 511u];
    Format<16>::apply(g, t.signs[q >> 9], s.scale[l / 2], out);
  }
};

/* IQ2_S (82 bytes): d, qs[32], signs[32], qh[8] and eight scale bytes. Group
 * l of sub-block ib takes codebook entry qs[4 ib + l] | ((qh[ib] >> 2 l) & 3)
 * << 8 of 1024 with the sign byte signs[4 ib + l] (a bit mask, not an index);
 * the scale nibbles apply as in IQ2_XS. */
template<>
struct Format<22> {
  static constexpr int kBytes = 82, kWords = 21;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = true;
  struct Tables {
    uint4 grid[1024];
    uint2 signs[256];
  };
  static __device__ void fill(Tables& t, int tid) {
    Format<16>::fill_grid(t.grid, iq2s_grid, 1024, tid);
    uint32_t w[2] = {0, 0};
#pragma unroll
    for (int j = 0; j < 8; ++j)
      w[j / 4] |= ((uint32_t)(tid >> j) & 1u) << (8 * (j % 4) + 7);
    t.signs[tid] = make_uint2(w[0], w[1]);
  }
  struct Sub {
    uint32_t qs, signs, qh, scale[2];
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const uint32_t qh = (b.w[(66 + ib) / 4] >> (8 * ((66 + ib) % 4))) & 0xffu;
    const uint32_t sc = (b.w[(74 + ib) / 4] >> (8 * ((74 + ib) % 4))) & 0xffu;
    const float d = half_bits(b.w[0]) * 0.25f;
    const float lo = d * (0.5f + static_cast<float>(sc & 15u));
    const float hi = d * (0.5f + static_cast<float>(sc >> 4));
    return {__builtin_amdgcn_alignbyte(b.w[ib + 1], b.w[ib], 2),
            __builtin_amdgcn_alignbyte(b.w[ib + 9], b.w[ib + 8], 2),
            qh,
            {pack_half2(lo, lo), pack_half2(hi, hi)}};
  }
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables& t,
                                                uint32_t* out) {
    const uint32_t idx =
        ((s.qs >> (8 * l)) & 0xffu) | (((s.qh >> (2 * l)) & 3u) << 8);
    Format<16>::apply(t.grid[idx], t.signs[(s.signs >> (8 * l)) & 0xffu],
                      s.scale[l / 2], out);
  }
};

/* IQ3_XXS (98 bytes): d, 64 codebook bytes (eight per sub-block) and per
 * sub-block a word of four 7-bit sign indices plus a 4-bit scale: weight =
 * d (1/2 + s) / 2 * +-magnitude. Group l takes entries 2 l and 2 l + 1 of
 * its sub-block, four magnitudes each; the LDS codebook holds each entry as
 * four FP16 magnitudes. */
template<>
struct Format<18> {
  static constexpr int kBytes = 98, kWords = 25;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = true;
  struct Tables {
    uint2 grid[256];
    uint2 signs[128];
  };
  static __device__ void fill(Tables& t, int tid) {
    const uint32_t g = iq3xxs_grid[tid];
    t.grid[tid] = make_uint2(pack_half2(static_cast<float>(g & 0xffu),
                                        static_cast<float>((g >> 8) & 0xffu)),
                             pack_half2(static_cast<float>((g >> 16) & 0xffu),
                                        static_cast<float>(g >> 24)));
    Format<16>::fill_signs(t.signs, tid);
  }
  struct Sub {
    uint32_t q[2], aux;
    uint32_t scale;  // half2 (s, s)
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const uint32_t aux =
        __builtin_amdgcn_alignbyte(b.w[17 + ib], b.w[16 + ib], 2);
    const float scale =
        half_bits(b.w[0]) * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    return {{__builtin_amdgcn_alignbyte(b.w[2 * ib + 1], b.w[2 * ib], 2),
             __builtin_amdgcn_alignbyte(b.w[2 * ib + 2], b.w[2 * ib + 1], 2)},
            aux,
            pack_half2(scale, scale)};
  }
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables& t,
                                                uint32_t* out) {
    const uint32_t q = s.q[l / 2] >> (16 * (l % 2));
    const uint2 g0 = t.grid[q & 0xffu], g1 = t.grid[(q >> 8) & 0xffu];
    Format<16>::apply(make_uint4(g0.x, g0.y, g1.x, g1.y),
                      t.signs[(s.aux >> (7 * l)) & 127u], s.scale, out);
  }
};

/* IQ3_S (110 bytes): d, qs[8 per sub-block], qh[1 per sub-block],
 * signs[4 per sub-block] and scales[2 sub-blocks per byte]. Group l takes the
 * two grid entries qs[8 ib + 2 l] and qs[8 ib + 2 l + 1] (their ninth bit is
 * qh[ib] bit 2 l and 2 l + 1) of 512, four odd magnitudes each, and the sign
 * byte signs[4 ib + l] as a bit mask; weight = d (1 + 2 s) * +-magnitude, s
 * the sub-block's scale nibble. */
template<>
struct Format<21> {
  static constexpr int kBytes = 110, kWords = 28;
  static constexpr bool kAligned = false;
  static constexpr bool kShareActivations = true;
  struct Tables {
    uint2 grid[512];
    uint2 signs[256];  // bit j of the sign byte -> bit 7 of byte j
  };
  static __device__ void fill(Tables& t, int tid) {
    for (int i = tid; i < 512; i += 256) {
      const uint32_t g = iq3s_grid[i];
      t.grid[i] = make_uint2(pack_half2(static_cast<float>(g & 0xffu),
                                        static_cast<float>((g >> 8) & 0xffu)),
                             pack_half2(static_cast<float>((g >> 16) & 0xffu),
                                        static_cast<float>(g >> 24)));
    }
    const uint32_t sg = static_cast<uint32_t>(tid);
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      w0 |= ((sg >> j) & 1u) << (8 * j + 7);
      w1 |= ((sg >> (4 + j)) & 1u) << (8 * j + 7);
    }
    t.signs[tid] = make_uint2(w0, w1);
  }
  struct Sub {
    uint32_t q[2], aux, signs;
    uint32_t scale;  // half2 (s, s)
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    // qs bytes 2 + 8 ib, qh byte 66 + ib, signs 74 + 4 ib, scale 106 + ib / 2.
    const uint32_t qh = (b.w[(66 + ib) / 4] >> (8 * ((66 + ib) % 4))) & 0xffu;
    const uint32_t sb =
        (b.w[(106 + ib / 2) / 4] >> (8 * ((106 + ib / 2) % 4))) & 0xffu;
    const float d =
        half_bits(b.w[0]) *
        static_cast<float>(1 + 2 * ((ib & 1) ? (sb >> 4) : (sb & 0x0fu)));
    return {{__builtin_amdgcn_alignbyte(b.w[2 * ib + 1], b.w[2 * ib], 2),
             __builtin_amdgcn_alignbyte(b.w[2 * ib + 2], b.w[2 * ib + 1], 2)},
            qh,
            __builtin_amdgcn_alignbyte(b.w[19 + ib], b.w[18 + ib], 2),
            pack_half2(d, d)};
  }
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables& t,
                                                uint32_t* out) {
    const int b0 = 2 * l, b1 = b0 + 1;
    const uint32_t i0 =
        ((s.q[b0 / 4] >> (8 * (b0 % 4))) & 0xffu) | (((s.aux >> b0) & 1u) << 8);
    const uint32_t i1 =
        ((s.q[b1 / 4] >> (8 * (b1 % 4))) & 0xffu) | (((s.aux >> b1) & 1u) << 8);
    const uint2 g0 = t.grid[i0], g1 = t.grid[i1];
    const uint32_t sg = (s.signs >> (8 * l)) & 0xffu;
    Format<16>::apply(make_uint4(g0.x, g0.y, g1.x, g1.y), t.signs[sg], s.scale,
                      out);
  }
};

/* IQ4_XS (136 bytes): d, scales_h (4 x 6-bit high scale bits), four
 * scales_l bytes (two 6-bit low nibbles each), then 128 nibble bytes. Each
 * 32-value sub-block ib has 16 qs bytes: byte j holds value j in its low
 * nibble and value j + 16 in its high nibble; its scale is
 * d * (ls - 32). The 16-entry codebook is small enough to pack every pair of
 * codes into one half2 word in LDS, so decode is two LDS loads per group. */
template<>
struct Format<23> {
  static constexpr int kBytes = 136, kWords = 34;
  static constexpr bool kAligned = true;
  static constexpr bool kShareActivations = false;
  struct Tables {
    uint32_t pair[256];
  };
  static __device__ void fill(Tables& t, int tid) {
    const int lo = tid >> 4, hi = tid & 15;
    t.pair[tid] = pack_half2(static_cast<float>(kvalues_iq4nl[lo]),
                             static_cast<float>(kvalues_iq4nl[hi]));
  }
  struct Sub {
    uint32_t q[4];   // the sub-block's 16 qs bytes
    uint32_t scale;  // half2 (s, s)
  };
  static __device__ __forceinline__ Sub sub(const Raw<kWords>& b, int ib) {
    const uint32_t sh = b.w[0] >> 16;
    const uint32_t sl = b.w[1];
    const uint32_t ls = ((sl >> (8 * (ib / 2) + 4 * (ib & 1))) & 0x0Fu) |
                        (((sh >> (2 * ib)) & 0x03u) << 4);
    const float scale =
        half_bits(b.w[0]) * (static_cast<float>(static_cast<int>(ls)) - 32.0f);
    Sub s;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      s.q[i] = b.w[2 + 4 * ib + i];
    s.scale = pack_half2(scale, scale);
    return s;
  }
  static __device__ __forceinline__ void decode(const Sub& s, int l,
                                                const Tables& t,
                                                uint32_t* out) {
    const int wbase = (l & 1) * 2;
    const int shift = l >= 2 ? 4 : 0;
    const half2_t scale = __builtin_bit_cast(half2_t, s.scale);
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      const uint32_t word = s.q[wbase + w];
      const uint32_t c0 = (word >> (shift + 0)) & 0x0Fu;
      const uint32_t c1 = (word >> (shift + 8)) & 0x0Fu;
      const uint32_t c2 = (word >> (shift + 16)) & 0x0Fu;
      const uint32_t c3 = (word >> (shift + 24)) & 0x0Fu;
      const half2_t a = __builtin_bit_cast(half2_t, t.pair[c0 * 16 + c1]);
      const half2_t b = __builtin_bit_cast(half2_t, t.pair[c2 * 16 + c3]);
      out[2 * w] = __builtin_bit_cast(uint32_t, a* scale);
      out[2 * w + 1] = __builtin_bit_cast(uint32_t, b* scale);
    }
  }
};

/* Lane L's word from lane L ^ 16, without the destination's old value
 * (fetch-inactive and bound-control set; every lane is active here), so no
 * register is copied for it before each permute. */
__device__ __forceinline__ uint32_t other_half(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true,
                                      true);
}

__device__ __forceinline__ float finite_or_zero(float v) {
  return __builtin_isfinite(v) ? v : 0.0f;
}

template<int kType, bool kPair>
__global__ __launch_bounds__(256) void routed_iq_f16_kernel(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    uint64_t expert_bytes, const uint16_t* __restrict__ x, uint32_t x_div,
    uint32_t x_stride, const int32_t* __restrict__ rows,
    const int32_t* __restrict__ bounds, const int32_t* __restrict__ tiles,
    _Float16* __restrict__ y, uint32_t m, uint32_t k) {
  using F = Format<kType>;
  using Block = Raw<F::kWords>;
  __shared__ typename F::Tables tables;
  __shared__ __attribute__((aligned(16))) _Float16 act[2][kSlots * kActPitch];
  __shared__ int32_t slot_of[kSlots];
  const int tile = tiles[blockIdx.y];
  if (tile < 0)
    return;  // unused entries in a bounded device-planned grid
  const int expert = tile & 0xffff;
  const int t0 = (tile >> 16) * kSlots;
  const int begin = bounds[expert] + t0;
  if (begin >= bounds[expert + 1])
    return;  // narrow decode maps may include experts with no rows
  const int count =
      kSlots < bounds[expert + 1] - begin ? kSlots : bounds[expert + 1] - begin;
  const int live = (count + 15) / 16;
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  F::fill(tables, tid);
  if (tid < kSlots)
    slot_of[tid] = tid < count ? rows[begin + tid] : -1;

  constexpr int kWaveRows = kPair ? 16 : 32;
  const uint32_t r_wave = blockIdx.x * 8 * kWaveRows + wave * kWaveRows;
  const uint64_t row_bytes = (uint64_t)k / 256 * F::kBytes;
  const uint8_t* wp[2];
  uint32_t row[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    row[p] = r_wave + (kPair ? 0 : 16 * p) + lane % 16;
    const uint8_t* base = (kPair && p) ? w1 + (uint64_t)expert * expert_bytes
                                       : w0 + (uint64_t)expert * expert_bytes;
    wp[p] = base + (uint64_t)(row[p] < m ? row[p] : m - 1) * row_bytes;
  }

  float8 acc[2][4];
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int t = 0; t < 4; ++t)
      acc[p][t] = float8{};

  /* Activation staging: a quarter of the stage (32 values) of one slot per
   * thread, consecutive slots in consecutive lanes. Stage `half` of each
   * block lives in buffer `half`; the next stage is loaded before the
   * current one's products and stored after them, so one barrier per stage
   * separates the writes from both buffers' reads. */
  const int st = tid % kSlots, sq = tid / kSlots;
  __syncthreads();
  const int32_t s_slot = slot_of[st];
  const uint16_t* xs =
      s_slot >= 0 ? x + (uint64_t)(s_slot / (int)x_div) * x_stride +
                        kStageK / 4 * sq
                  : nullptr;
  const int as = st * kActPitch + kStageK / 4 * sq;
  u32x4 next[kVec];
  if (xs) {
#pragma unroll
    for (int c = 0; c < kVec; ++c)
      reinterpret_cast<u32x4*>(act[0] + as)[c] =
          reinterpret_cast<const u32x4*>(xs)[c];
  }
  __syncthreads();

  /* Weights: half-wave h loads the blocks of projection h (gate or up, or
   * the second 16 rows) two blocks ahead; the halves swap their words across
   * lanes. Ordinary loads: the 50-byte blocks share cache lines with the
   * next block, which nontemporal loads fetched again from DRAM. */
  const int h = lane / 16;
  const uint8_t* own = h ? wp[1] : wp[0];
  const uint32_t blocks = k / 256;
  Block ring[2];
  ring[0] = load_raw<F::kWords>(own);
  if (blocks > 1)
    ring[1] = load_raw<F::kWords>(own + F::kBytes);
  /* One copy of the block body (the kernel's code stays within the
   * instruction cache); the ring shifts by register moves. */
  for (uint32_t sb = 0; sb < blocks; ++sb) {
    const Block mine = ring[0];
    ring[0] = ring[1];
    if (sb + 2 < blocks)
      ring[1] = load_raw<F::kWords>(own + (uint64_t)(sb + 2) * F::kBytes);
    Block blk[2];
#pragma unroll
    for (int i = 0; i < F::kWords; ++i) {
      const uint32_t other = other_half(mine.w[i]);
      blk[0].w[i] = h ? other : mine.w[i];
      blk[1].w[i] = h ? mine.w[i] : other;
    }
    if constexpr (!F::kAligned) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint32_t shift =
            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(wp[p]) +
                                  sb * F::kBytes) &
            3u;
        if (shift != 0)
          blk[p] = realign(blk[p], shift);
      }
    }
#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) {
      const uint32_t k_next = sb * 256 + (stage + 1) * kStageK;
      const bool more = xs && k_next < k;
      if (more) {
#pragma unroll
        for (int c = 0; c < kVec; ++c)
          next[c] = reinterpret_cast<const u32x4*>(xs + k_next)[c];
      }
      const _Float16* cur = act[stage % 2];
#pragma unroll
      for (int jj = 0; jj < kStageK / 32; ++jj) {
        const int ib = stage * (kStageK / 32) + jj;
        typename F::Sub sub[2];
#pragma unroll
        for (int p = 0; p < 2; ++p)
          sub[p] = F::sub(blk[p], ib);
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) {
          /* Each half-wave decodes one of the two groups (half h group
           * 2 e2 + h) and takes the other from the opposite half, so
           * half 1 holds the K16 step with its two groups swapped; its
           * activation fragment is read swapped to match. */
          half16 b[2];
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            uint32_t words[8];
            F::decode(sub[p], 2 * e2 + h, tables, words);
#pragma unroll
            for (int i = 0; i < 4; ++i)
              words[4 + i] = other_half(words[i]);
            b[p] = __builtin_bit_cast(half16, words);
          }
          const int kk = jj * 32 + e2 * 16;
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            if (t < live) {
              const _Float16* ar = cur + (t * 16 + lane % 16) * kActPitch + kk;
              typedef _Float16 half8 __attribute__((ext_vector_type(8)));
              const u32x4 a0 = *reinterpret_cast<const u32x4*>(ar + 8 * h);
              u32x4 a1;
              if constexpr (F::kShareActivations)
                a1 = u32x4{other_half(a0.x), other_half(a0.y), other_half(a0.z),
                           other_half(a0.w)};
              else
                a1 = *reinterpret_cast<const u32x4*>(ar + 8 - 8 * h);
              const half16 a = __builtin_bit_cast(
                  half16,
                  __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7));
#pragma unroll
              for (int p = 0; p < 2; ++p)
                acc[p][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    b[p], a, acc[p][t]);
            }
          }
        }
      }
      if (more) {
#pragma unroll
        for (int c = 0; c < kVec; ++c)
          reinterpret_cast<u32x4*>(act[1 - stage % 2] + as)[c] = next[c];
      }
      __syncthreads();
    }
  }

  /* The weights are the product's first operand: accumulator element e of a
   * lane is (weight row 2 e + lane / 16, slot lane % 16). Half 1 holds each
   * K16 step with its groups swapped, so a value's sum order follows the
   * parity of its weight row. */
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    if (t >= live)
      continue;
    const int32_t slot = slot_of[t * 16 + lane % 16];
    if (slot < 0)
      continue;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint32_t r = r_wave + 2 * e + lane / 16;
      if constexpr (kPair) {
        if (r >= m)
          continue;
        const float g = finite_or_zero(acc[0][t][e]),
                    u = finite_or_zero(acc[1][t][e]);
        const float v =
            g / (1.0f + __builtin_amdgcn_exp2f(0x1.715476p+0f * -g)) * u;
        y[(uint64_t)slot * m + r] = static_cast<_Float16>(v);
      } else {
#pragma unroll
        for (int p = 0; p < 2; ++p)
          if (r + 16 * p < m)
            y[(uint64_t)slot * m + r + 16 * p] =
                static_cast<_Float16>(finite_or_zero(acc[p][t][e]));
      }
    }
  }
}

template<int kType>
void launch_routed(const uint8_t* w, const uint8_t* w_up, uint64_t expert_bytes,
                   const uint16_t* x, uint32_t x_div, uint32_t x_stride,
                   const int32_t* rows, const int32_t* bounds,
                   const int32_t* tiles, uint32_t n_tiles, _Float16* y,
                   uint32_t m, uint32_t k, hipStream_t stream) {
  if (w_up)
    routed_iq_f16_kernel<kType, true>
        <<<dim3((m + 127) / 128, n_tiles), 256, 0, stream>>>(
            w, w_up, expert_bytes, x, x_div, x_stride, rows, bounds, tiles, y, m,
            k);
  else
    routed_iq_f16_kernel<kType, false>
        <<<dim3((m + 255) / 256, n_tiles), 256, 0, stream>>>(
            w, nullptr, expert_bytes, x, x_div, x_stride, rows, bounds, tiles,
            y, m, k);
}

}  // namespace

bool RoutedIqF16Gemm(const void* gate, const void* up, int type,
                     const __half* x, std::uint32_t x_div,
                     const std::int32_t* tiles, std::uint32_t n_tiles,
                     const std::int32_t* pad_bounds,
                     const std::int32_t* rows_slot, __half* out, std::size_t m,
                     std::size_t k, hipStream_t stream,
                     std::size_t input_stride) {
  if (x == nullptr || out == nullptr || rows_slot == nullptr ||
      pad_bounds == nullptr || m == 0 || k == 0 || k % 256 != 0 ||
      n_tiles == 0 || x_div == 0 || m > 65535) {
    return false;
  }
  const std::size_t stride = input_stride != 0 ? input_stride : k;
  if (stride < k || stride % 8 != 0)
    return false;
  const auto* a = static_cast<const uint8_t*>(gate);
  const auto* b = static_cast<const uint8_t*>(up);
  const auto* xs = reinterpret_cast<const uint16_t*>(x);
  auto* y = reinterpret_cast<_Float16*>(out);
  const auto blocks = static_cast<uint64_t>(k / 256);
  const auto call = [&](auto tag) {
    constexpr int kType = decltype(tag)::value;
    launch_routed<kType>(a, b, (uint64_t)m * blocks * Format<kType>::kBytes, xs,
                         x_div, static_cast<uint32_t>(stride), rows_slot,
                         pad_bounds, tiles, n_tiles, y,
                         static_cast<uint32_t>(m), static_cast<uint32_t>(k),
                         stream);
  };
  switch (type) {
    case 16:
      call(std::integral_constant<int, 16>{});
      break;
    case 17:
      call(std::integral_constant<int, 17>{});
      break;
    case 18:
      call(std::integral_constant<int, 18>{});
      break;
    case 21:
      call(std::integral_constant<int, 21>{});
      break;
    case 22:
      call(std::integral_constant<int, 22>{});
      break;
    case 23:
      call(std::integral_constant<int, 23>{});
      break;
    default:
      return false;
  }
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::qwen4exp::rocm

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif
