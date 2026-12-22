// Q6_K output head kernels: the full-logit int8 WMMA/chain head and its fused
// greedy block-argmax mode. Included by mmvq.hip.cpp inside namespace
// qwen4exp_mmq after the dense Q6_K projection kernels.
// Q6_K output head on int8 WMMA for 1..64 caller-quantized rows, after
// Loom's head_q6_k_wmma: one weight pass for a whole verification batch at
// about the DRAM roof. A workgroup of two waves owns 32 head rows. Per half
// super-block, each thread loads half a row's low bits (32 B) and the row's
// high bits (32 B) with 8-byte loads, decodes 64 int8 weights into an LDS
// tile and the row's eight sub-block scales d * sc into LDS; then each wave
// runs one v_wmma_i32_16x16x16_iu8 per 16-value sub-block and 16-input
// group (inputs as the M operand, its 16 head rows as the N operand). The
// integer dot of a sub-block is exact and the float update per input and
// head row is fixed, acc += float(dot) * (d8 * d * sc) in sub-block order,
// so no logit depends on the other inputs of the launch: every batch width
// gives an input its one-input logits bit for bit.
constexpr int kHeadWmmaRows = 32;                 // head rows per workgroup
constexpr int kHeadWmmaStride = 128 / 4 + 4;      // ints per LDS weight row

__device__ __forceinline__ uint2 head_load8(const uint8_t* p) {
  uint2 v;
  __builtin_memcpy(&v, p, sizeof(v));  // 2-byte aligned: one 8-byte load
  return v;
}

template<int groups>
__launch_bounds__(64 * groups) static __global__
    void mul_mat_q6k_head_wmma(const void* __restrict__ weights,
                               const block_q8_1* __restrict__ input,
                               float* __restrict__ output, const int k,
                               const int rows, const int input_stride,
                               const int tokens) {
  using Int4 = __attribute__((ext_vector_type(4))) int;
  using Int8 = __attribute__((ext_vector_type(8))) int;
  __shared__ int lds_w[kHeadWmmaRows * kHeadWmmaStride];
  __shared__ float lds_s[kHeadWmmaRows * 8];
  const int t = threadIdx.x;
  // Waves 2g and 2g + 1 take 16-input group g over the workgroup's two
  // 16-row halves; threads 0..63 load and decode the shared weight tile.
  const int wave = t / 32 % 2;
  const int group = t / 64;
  const bool loader = t < 64;
  const int lane = t % 32;
  const int sub = lane % 16;
  const int half = lane / 16;
  const int row_base = blockIdx.x * kHeadWmmaRows;
  const int halves = 2 * (k / QK_K);
  constexpr int kBlockBytes = 210;  // sizeof(block_q6_K)
  // Loader role: half `part` of LDS row `lrow`.
  const int lrow = t / 2;
  const int part = t % 2;
  const uint8_t* wrow =
      static_cast<const uint8_t*>(weights) +
      static_cast<std::size_t>(min(row_base + lrow, rows - 1)) *
          (k / QK_K) * kBlockBytes;
  // Compute role: the wave's 16 head rows as the N operand.
  const int crow = wave * 16 + sub;
  const block_q8_1* xrow =
      input + min(group * 16 + sub, tokens - 1) * input_stride;
  float acc[8] = {};
  // Weight registers of two half super-blocks: each set is refilled two
  // halves ahead, so two halves' DRAM latency hides behind the WMMAs.
  struct HalfRegs {
    uint2 ql[4], qh[4], sc8;
    __half dh;
  };
  const auto load_half = [&](HalfRegs& r, int step) {
    const uint8_t* blk = wrow + (step / 2) * kBlockBytes;
    const int h = step % 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      r.ql[j] = head_load8(blk + h * 64 + part * 32 + 8 * j);
      r.qh[j] = head_load8(blk + 128 + h * 32 + 8 * j);
    }
    r.sc8 = head_load8(blk + 192 + h * 8);
    __builtin_memcpy(&r.dh, blk + 208, sizeof(r.dh));
  };
  const auto run_half = [&](HalfRegs& r, int step) {
    // Quarter `part` takes the low nibbles, quarter part + 2 the high
    // ones; values 128h + 32q + l, l = 0..31.
    if (loader) {
      int* dst = lds_w + lrow * kHeadWmmaStride;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int lw =
            static_cast<int>(j % 2 ? r.ql[j / 2].y : r.ql[j / 2].x);
        const int hw =
            static_cast<int>(j % 2 ? r.qh[j / 2].y : r.qh[j / 2].x);
        const int lo = lw & 0x0F0F0F0F;
        const int hi = (lw >> 4) & 0x0F0F0F0F;
        const int hb_lo = ((hw >> (2 * part)) & 0x03030303) << 4;
        const int hb_hi = ((hw >> (2 * part + 4)) & 0x03030303) << 4;
        dst[part * 8 + j] = __vsubss4(lo | hb_lo, 0x20202020);
        dst[(part + 2) * 8 + j] = __vsubss4(hi | hb_hi, 0x20202020);
      }
      const float d = __half2float(r.dh);
      const int s4 = static_cast<int>(part ? r.sc8.y : r.sc8.x);
#pragma unroll
      for (int g = 0; g < 4; ++g)
        lds_s[lrow * 8 + part * 4 + g] =
            d * static_cast<float>(static_cast<int8_t>(s4 >> (8 * g)));
    }
    __syncthreads();
    if (loader && step + 2 < halves)
      load_half(r, step + 2);
    const int kb0 = step * 4;  // Q8_1 blocks of 32 per half super-block
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const int* wsrc = lds_w + crow * kHeadWmmaStride + 4 * g;
      const Int4 w = {wsrc[0], wsrc[1], wsrc[2], wsrc[3]};
      const float ds = lds_s[crow * 8 + g];
      const int q0 = (g % 2) * 4;
      const block_q8_1* x = xrow + kb0 + g / 2;
      const Int4 a = {get_int_b4(x->qs, q0), get_int_b4(x->qs, q0 + 1),
                      get_int_b4(x->qs, q0 + 2), get_int_b4(x->qs, q0 + 3)};
      const float d8_own = __low2float(x->ds);
      const Int8 dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
          true, a, true, w, Int8{}, false);
      // Pairs of inputs past the launch's last skip their scale exchange
      // and update (uniform: `tokens` is the launch's).
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (group * 16 + 2 * i >= tokens)
          break;
        const float d8 = __shfl(d8_own, 2 * i + half, 32);
        acc[i] = __fmaf_rn(static_cast<float>(dots[i]), __fmul_rn(d8, ds),
                           acc[i]);
      }
    }
    __syncthreads();
  };
  HalfRegs even, odd;
  if (loader) {
    load_half(even, 0);
    load_half(odd, 1);
  }
  // halves = 2 * k / QK_K is even.
  for (int step = 0; step < halves; step += 2) {
    run_half(even, step);
    run_half(odd, step + 1);
  }
  const int row = row_base + crow;
  if (row >= rows)
    return;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int token = group * 16 + 2 * i + half;
    if (token < tokens)
      output[static_cast<std::size_t>(token) * rows + row] = acc[i];
  }
}

// A single wave owns 16 output rows and up to 16 inputs. Both half-waves
// read the same packed rows directly, avoiding the LDS tile and barriers.
// Keep the original WMMA operands and one ordered FMA per 16 weights.
__launch_bounds__(32) static __global__
    void mul_mat_q6k_head_wave(const void* __restrict__ weights,
                               const block_q8_1* __restrict__ input,
                               float* __restrict__ output, int k, int rows,
                               int input_stride, int tokens) {
  using Int4 = __attribute__((ext_vector_type(4))) int;
  using Int8 = __attribute__((ext_vector_type(8))) int;
  using UInt4 = __attribute__((ext_vector_type(4))) unsigned;
  const int sub = threadIdx.x % 16;
  const int half = threadIdx.x / 16;
  const int row = blockIdx.x * 16 + sub;
  const auto* w = static_cast<const uint8_t*>(weights) +
                  static_cast<std::size_t>(min(row, rows - 1)) * (k / QK_K) *
                      sizeof(block_q6_K);
  const auto* x = input + min(sub, tokens - 1) * input_stride;
  float acc[8] = {};
#pragma unroll 1
  for (int b = 0; b < k / QK_K; ++b) {
    const auto* block = w + b * sizeof(block_q6_K);
    __half dh;
    __builtin_memcpy(&dh, block + 208, sizeof(dh));
    const float d = __half2float(dh);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint2 scales = head_load8(block + 192 + h * 8);
      UInt4 low[4], high[2];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        __builtin_memcpy(&low[i], block + h * 64 + i * 16, 16);
#pragma unroll
      for (int i = 0; i < 2; ++i)
        __builtin_memcpy(&high[i], block + 128 + h * 32 + i * 16, 16);
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const UInt4 lo = (low[g % 4] >> (4 * (g / 4))) & 0x0f0f0f0fu;
        const UInt4 hi = (high[g % 2] >> (2 * (g / 2))) & 0x03030303u;
        const UInt4 codes = q6_signed_codes(lo | (hi << 4));
        const auto& y = x[b * 8 + h * 4 + g / 2];
        Int4 a;
        __builtin_memcpy(&a, y.qs + (g % 2) * 16, 16);
        const auto sc = (g < 4 ? scales.x : scales.y) >> (8 * (g % 4));
        const float ds = d * static_cast<int8_t>(sc);
        const float d8 = __low2float(y.ds);
        const Int8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, a, true, __builtin_bit_cast(Int4, codes), Int8{}, false);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const float prod = __fmul_rn(__shfl(d8, 2 * p + half, 32), ds);
          acc[p] = __fmaf_rn(static_cast<float>(dot[p]), prod, acc[p]);
        }
      }
    }
  }
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int token = 2 * p + half;
    if (row < rows && token < tokens)
      output[static_cast<std::size_t>(token) * rows + row] = acc[p];
  }
}

// For narrow K2048 batches, share decoded weights across one to three
// inputs. Each wave reads its rows one at a time, coalesced
// as the dp4a head reads them: lane l takes values 64l..64l+63, the tiled
// kernel's sub-blocks g = 4 (l % 2) + s of half super-block l / 2, and forms
// each input's exact integer dots and scale products d8 * (d * sc) as it
// forms them. Lane p of wave 0 then updates the accumulator of input
// p / rows, row p % rows over the row's 128 sub-blocks in that order (half
// super-block, then g), so the logits equal the tiled kernel's bit for bit
// and every width keeps the verification head's numbers.
constexpr int kHeadChainPairs = 32;  // (input, row) accumulators per group
constexpr int kHeadChainWaves = 8;
constexpr int kHeadChainK = 2048;  // 32 lanes x 64 values

template<int inputs, int kRows, int waves>
__launch_bounds__(32 * waves) static __global__
    void mul_mat_q6k_head_chain(const void* __restrict__ weights,
                                const block_q8_1* __restrict__ input,
                                float* __restrict__ output, const int rows,
                                const int input_stride) {
  constexpr int kHeadChainPairs = inputs * kRows;
  static_assert(kHeadChainPairs <= 32 && kRows % waves == 0);
  constexpr int kSubs = kHeadChainK / 16;
  __shared__ int lds_dot[kSubs][kHeadChainPairs + 1];
  __shared__ float lds_prod[kSubs][kHeadChainPairs + 1];
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  const int row_base = blockIdx.x * kRows;
  constexpr int kBlockBytes = 210;  // sizeof(block_q6_K)
  constexpr int kBlocks = kHeadChainK / QK_K;
  const int step = lane / 2;  // half super-block
  const int h = step % 2;
  const int upper = lane % 2;
  // The lane's inputs: four sub-blocks of 16 values each, fixed for every
  // row.
  int xi[inputs][4][4];
  float d8[inputs][4];
#pragma unroll
  for (int t = 0; t < inputs; ++t) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int g = 4 * upper + s;
      const block_q8_1* x = input + t * input_stride + step * 4 + g / 2;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xi[t][s][i] = get_int_b4(x->qs, (g % 2) * 4 + i);
      d8[t][s] = __low2float(x->ds);
    }
  }
  constexpr int kWaveRows = kRows / waves;
  for (int rr = 0; rr < kWaveRows; ++rr) {
    const int r = wave * kWaveRows + rr;
    const uint8_t* blk =
        static_cast<const uint8_t*>(weights) +
        (static_cast<std::size_t>(min(row_base + r, rows - 1)) * kBlocks +
         step / 2) *
            kBlockBytes;
    // Lanes 2j and 2j + 1 read the same half and take quarters 0-1 and 2-3.
    uint2 ql[4], qh[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      ql[j] = head_load8(blk + h * 64 + 32 * (j / 2) + 8 * (j % 2) +
                         16 * 0);
      qh[j] = head_load8(blk + 128 + h * 32 + 8 * j);
    }
    uint2 ql_hi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      ql_hi[j] = head_load8(blk + h * 64 + 32 * (j / 2) + 16 + 8 * (j % 2));
    const uint2 sc8 = head_load8(blk + 192 + h * 8);
    __half dh;
    __builtin_memcpy(&dh, blk + 208, sizeof(dh));
    const float d = __half2float(dh);
    const int s4 = static_cast<int>(upper ? sc8.y : sc8.x);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int g = 4 * upper + s;
      const int q = g / 2;   // quarter: 2 upper + s / 2
      const int lh = g % 2;  // positions 16 lh.. of the quarter
      int w[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        // Low-bit bytes (q % 2) * 32 + 16 lh + 4i, high-bit bytes 16 lh + 4i.
        const uint2 lv = lh ? ql_hi[(q % 2) * 2 + i / 2]
                            : ql[(q % 2) * 2 + i / 2];
        const int lw = static_cast<int>(i % 2 ? lv.y : lv.x);
        const uint2 hv = qh[lh * 2 + i / 2];
        const int hw = static_cast<int>(i % 2 ? hv.y : hv.x);
        const int nib = q / 2 ? (lw >> 4) & 0x0F0F0F0F : lw & 0x0F0F0F0F;
        const int hb = ((hw >> (2 * q)) & 0x03030303) << 4;
        w[i] = __vsubss4(nib | hb, 0x20202020);
      }
      const float ds =
          d * static_cast<float>(static_cast<int8_t>(s4 >> (8 * s)));
#pragma unroll
      for (int t = 0; t < inputs; ++t) {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          sum = ggml_hip_dp4a(w[i], xi[t][s][i], sum);
        lds_dot[4 * lane + s][t * kRows + r] = sum;
        lds_prod[4 * lane + s][t * kRows + r] = __fmul_rn(d8[t][s], ds);
      }
    }
  }
  __syncthreads();
  if (wave != 0 || lane >= kHeadChainPairs)
    return;
  float acc = 0.0f;
#pragma unroll 16
  for (int i = 0; i < kSubs; ++i)
    acc = __fmaf_rn(static_cast<float>(lds_dot[i][lane]), lds_prod[i][lane],
                    acc);
  const int t = lane / kRows;
  const int row = row_base + lane % kRows;
  if (row < rows)
    output[static_cast<std::size_t>(t) * rows + row] = acc;
}

void mul_mat_q6k_head_wmma_dispatch(const void* weights,
                                    const block_q8_1* input, float* output,
                                    int k, int rows, int tokens,
                                    int input_stride, hipStream_t stream) {
  GGML_ASSERT(k % QK_K == 0 && rows > 0 && tokens >= 1 &&
              tokens <= kQ6KHeadWmmaTokens);
  const dim3 grid((rows + kHeadWmmaRows - 1) / kHeadWmmaRows);
  if (k == kHeadChainK && tokens == 1)
    mul_mat_q6k_head_chain<1, 32, 8><<<(rows + 31) / 32, 256, 0, stream>>>(
        weights, input, output, rows, input_stride);
  else if (k == kHeadChainK && tokens == 2)
    mul_mat_q6k_head_chain<2, 16, 8><<<(rows + 15) / 16, 256, 0, stream>>>(
        weights, input, output, rows, input_stride);
  else if (k == kHeadChainK && tokens == 3 &&
           input_stride == kHeadChainK / QK8_1 && is_gfx1151_wave32())
    mul_mat_q6k_head_chain<3, 8, 4><<<(rows + 7) / 8, 128, 0, stream>>>(
        weights, input, output, rows, input_stride);
  else if (tokens <= 16 && k == kHeadChainK && is_gfx1151_wave32())
    mul_mat_q6k_head_wave<<<(rows + 15) / 16, 32, 0, stream>>>(
        weights, input, output, k, rows, input_stride, tokens);
  else if (tokens <= 16)
    mul_mat_q6k_head_wmma<1><<<grid, 64, 0, stream>>>(
        weights, input, output, k, rows, input_stride, tokens);
  else
    mul_mat_q6k_head_wmma<2><<<grid, 128, 0, stream>>>(
        weights, input, output, k, rows, input_stride, tokens);
}

// Fused greedy argmax output mode of the Q6_K head WMMA/chain kernels: the
// projection keeps the full-logit kernels' exact per-input accumulator and
// FMA order, but each workgroup reduces its head rows to one
// {max logit, lowest row id} partial per input instead of writing every
// logit. The partial layout is partials[token * parts + block]; parts is
// mul_mat_q6k_head_argmax_parts(rows, tokens, k). A row-0 NaN preserves
// ArgmaxPartialKernel/ArgmaxFinishKernel's rule (id 0 wins) by storing row 0's
// raw NaN logit in block 0's partial, which the finish kernel recognizes.
struct Q6KHeadArgmax {
  float value;
  int32_t index;
};
static_assert(sizeof(Q6KHeadArgmax) == 8, "ArgmaxCandidate layout");

__device__ __forceinline__ void Q6KHeadArgmaxMerge(float value, int32_t index,
                                                   float& best_value,
                                                   int32_t& best_index) {
  if (value > best_value || (value == best_value && index < best_index)) {
    best_value = value;
    best_index = index;
  }
}

template<int groups>
__launch_bounds__(64 * groups) static __global__
    void mul_mat_q6k_head_wmma_argmax(const void* __restrict__ weights,
                                      const block_q8_1* __restrict__ input,
                                      Q6KHeadArgmax* __restrict__ partials,
                                      const int k, const int rows,
                                      const int input_stride,
                                      const int tokens, const int parts) {
  using Int4 = __attribute__((ext_vector_type(4))) int;
  using Int8 = __attribute__((ext_vector_type(8))) int;
  // The weight tile is dead once the half loop ends; its storage is reused
  // as [group][row][token] logits (17-word rows, bank-conflict-free: lane l
  // reads token l at row r, and l + 16 reads the other half of rows).
  union HeadTile {
    int w[kHeadWmmaRows * kHeadWmmaStride];
    float acc[2][kHeadWmmaRows][17];
  };
  __shared__ HeadTile lds_tile;
  __shared__ float lds_s[kHeadWmmaRows * 8];
  const int t = threadIdx.x;
  const int wave = t / 32 % 2;
  const int group = t / 64;
  const bool loader = t < 64;
  const int lane = t % 32;
  const int sub = lane % 16;
  const int half = lane / 16;
  const int row_base = blockIdx.x * kHeadWmmaRows;
  const int halves = 2 * (k / QK_K);
  constexpr int kBlockBytes = 210;
  const int lrow = t / 2;
  const int part = t % 2;
  const uint8_t* wrow =
      static_cast<const uint8_t*>(weights) +
      static_cast<std::size_t>(min(row_base + lrow, rows - 1)) *
          (k / QK_K) * kBlockBytes;
  const int crow = wave * 16 + sub;
  const block_q8_1* xrow =
      input + min(group * 16 + sub, tokens - 1) * input_stride;
  float acc[8] = {};
  struct HalfRegs {
    uint2 ql[4], qh[4], sc8;
    __half dh;
  };
  const auto load_half = [&](HalfRegs& r, int step) {
    const uint8_t* blk = wrow + (step / 2) * kBlockBytes;
    const int h = step % 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      r.ql[j] = head_load8(blk + h * 64 + part * 32 + 8 * j);
      r.qh[j] = head_load8(blk + 128 + h * 32 + 8 * j);
    }
    r.sc8 = head_load8(blk + 192 + h * 8);
    __builtin_memcpy(&r.dh, blk + 208, sizeof(r.dh));
  };
  const auto run_half = [&](HalfRegs& r, int step) {
    if (loader) {
      int* dst = lds_tile.w + lrow * kHeadWmmaStride;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int lw =
            static_cast<int>(j % 2 ? r.ql[j / 2].y : r.ql[j / 2].x);
        const int hw =
            static_cast<int>(j % 2 ? r.qh[j / 2].y : r.qh[j / 2].x);
        const int lo = lw & 0x0F0F0F0F;
        const int hi = (lw >> 4) & 0x0F0F0F0F;
        const int hb_lo = ((hw >> (2 * part)) & 0x03030303) << 4;
        const int hb_hi = ((hw >> (2 * part + 4)) & 0x03030303) << 4;
        dst[part * 8 + j] = __vsubss4(lo | hb_lo, 0x20202020);
        dst[(part + 2) * 8 + j] = __vsubss4(hi | hb_hi, 0x20202020);
      }
      const float d = __half2float(r.dh);
      const int s4 = static_cast<int>(part ? r.sc8.y : r.sc8.x);
#pragma unroll
      for (int g = 0; g < 4; ++g)
        lds_s[lrow * 8 + part * 4 + g] =
            d * static_cast<float>(static_cast<int8_t>(s4 >> (8 * g)));
    }
    __syncthreads();
    if (loader && step + 2 < halves)
      load_half(r, step + 2);
    const int kb0 = step * 4;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const int* wsrc = lds_tile.w + crow * kHeadWmmaStride + 4 * g;
      const Int4 w = {wsrc[0], wsrc[1], wsrc[2], wsrc[3]};
      const float ds = lds_s[crow * 8 + g];
      const int q0 = (g % 2) * 4;
      const block_q8_1* x = xrow + kb0 + g / 2;
      const Int4 a = {get_int_b4(x->qs, q0), get_int_b4(x->qs, q0 + 1),
                      get_int_b4(x->qs, q0 + 2), get_int_b4(x->qs, q0 + 3)};
      const float d8_own = __low2float(x->ds);
      const Int8 dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
          true, a, true, w, Int8{}, false);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (group * 16 + 2 * i >= tokens)
          break;
        const float d8 = __shfl(d8_own, 2 * i + half, 32);
        acc[i] = __fmaf_rn(static_cast<float>(dots[i]), __fmul_rn(d8, ds),
                           acc[i]);
      }
    }
    __syncthreads();
  };
  HalfRegs even, odd;
  if (loader) {
    load_half(even, 0);
    load_half(odd, 1);
  }
  for (int step = 0; step < halves; step += 2) {
    run_half(even, step);
    run_half(odd, step + 1);
  }
  // Each lane holds acc[i] for token group*16 + 2*i + half and row crow.
  // Stage only the tokens this launch has into the reused tile; a NaN row 0
  // lands raw in slot 0 so block 0 can preserve Argmax's row-0 NaN rule.
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int token = group * 16 + 2 * i + half;
    if (token < tokens)
      lds_tile.acc[group][crow][2 * i + half] = acc[i];
  }
  __syncthreads();
  // One wave of each group reduces its 16 tokens: lane l takes rows 0..15
  // of token l and lane l + 16 takes rows 16..31, then an xor-16 shuffle
  // merges the two halves.
  if (wave == 0) {
    const int token_local = lane % 16;
    const int token = group * 16 + token_local;
    const int r0 = half * 16;
    float best_value = -INFINITY;
    int32_t best_index = INT32_MAX;
    if (token < tokens) {
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const int row_id = row_base + r0 + r;
        if (row_id >= rows)
          break;
        const float v = lds_tile.acc[group][r0 + r][token_local];
        if (!isnan(v))
          Q6KHeadArgmaxMerge(v, row_id, best_value, best_index);
      }
    }
    const float ov = __shfl_xor(best_value, 16, 32);
    const int32_t oi = __shfl_xor(best_index, 16, 32);
    Q6KHeadArgmaxMerge(ov, oi, best_value, best_index);
    if (half == 0 && token < tokens) {
      Q6KHeadArgmax best{best_value, best_index};
      if (blockIdx.x == 0) {
        const float row0 = lds_tile.acc[group][0][token_local];
        if (isnan(row0)) {
          best.value = row0;
          best.index = 0;
        }
      }
      partials[static_cast<std::size_t>(token) * parts + blockIdx.x] = best;
    }
  }
}

template<int inputs>
__launch_bounds__(32 * kHeadChainWaves) static __global__
    void mul_mat_q6k_head_chain_argmax(const void* __restrict__ weights,
                                       const block_q8_1* __restrict__ input,
                                       Q6KHeadArgmax* __restrict__ partials,
                                       const int rows, const int input_stride,
                                       const int parts) {
  constexpr int kRows = kHeadChainPairs / inputs;
  static_assert(kRows % kHeadChainWaves == 0 || kHeadChainWaves % kRows == 0);
  constexpr int kSubs = kHeadChainK / 16;
  __shared__ int lds_dot[kSubs][kHeadChainPairs + 1];
  __shared__ float lds_prod[kSubs][kHeadChainPairs + 1];
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  const int row_base = blockIdx.x * kRows;
  constexpr int kBlockBytes = 210;
  constexpr int kBlocks = kHeadChainK / QK_K;
  const int step = lane / 2;
  const int h = step % 2;
  const int upper = lane % 2;
  int xi[inputs][4][4];
  float d8[inputs][4];
#pragma unroll
  for (int t = 0; t < inputs; ++t) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int g = 4 * upper + s;
      const block_q8_1* x = input + t * input_stride + step * 4 + g / 2;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xi[t][s][i] = get_int_b4(x->qs, (g % 2) * 4 + i);
      d8[t][s] = __low2float(x->ds);
    }
  }
  constexpr int kWaveRows =
      kRows >= kHeadChainWaves ? kRows / kHeadChainWaves : 1;
  for (int rr = 0; rr < kWaveRows; ++rr) {
    const int r = wave * kWaveRows + rr;
    if (r >= kRows)
      break;
    const uint8_t* blk =
        static_cast<const uint8_t*>(weights) +
        (static_cast<std::size_t>(min(row_base + r, rows - 1)) * kBlocks +
         step / 2) *
            kBlockBytes;
    uint2 ql[4], qh[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      ql[j] = head_load8(blk + h * 64 + 32 * (j / 2) + 8 * (j % 2) + 16 * 0);
      qh[j] = head_load8(blk + 128 + h * 32 + 8 * j);
    }
    uint2 ql_hi[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      ql_hi[j] = head_load8(blk + h * 64 + 32 * (j / 2) + 16 + 8 * (j % 2));
    const uint2 sc8 = head_load8(blk + 192 + h * 8);
    __half dh;
    __builtin_memcpy(&dh, blk + 208, sizeof(dh));
    const float d = __half2float(dh);
    const int s4 = static_cast<int>(upper ? sc8.y : sc8.x);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int g = 4 * upper + s;
      const int q = g / 2;
      const int lh = g % 2;
      int w[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint2 lv = lh ? ql_hi[(q % 2) * 2 + i / 2]
                            : ql[(q % 2) * 2 + i / 2];
        const int lw = static_cast<int>(i % 2 ? lv.y : lv.x);
        const uint2 hv = qh[lh * 2 + i / 2];
        const int hw = static_cast<int>(i % 2 ? hv.y : hv.x);
        const int nib = q / 2 ? (lw >> 4) & 0x0F0F0F0F : lw & 0x0F0F0F0F;
        const int hb = ((hw >> (2 * q)) & 0x03030303) << 4;
        w[i] = __vsubss4(nib | hb, 0x20202020);
      }
      const float ds =
          d * static_cast<float>(static_cast<int8_t>(s4 >> (8 * s)));
#pragma unroll
      for (int t = 0; t < inputs; ++t) {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          sum = ggml_hip_dp4a(w[i], xi[t][s][i], sum);
        lds_dot[4 * lane + s][t * kRows + r] = sum;
        lds_prod[4 * lane + s][t * kRows + r] = __fmul_rn(d8[t][s], ds);
      }
    }
  }
  __syncthreads();
  if (wave != 0)
    return;
  float acc = 0.0f;
#pragma unroll 16
  for (int i = 0; i < kSubs; ++i)
    acc = __fmaf_rn(static_cast<float>(lds_dot[i][lane]), lds_prod[i][lane],
                    acc);
  const int t = lane / kRows;
  const int row_index = lane % kRows;
  const int row = row_base + row_index;
  const bool valid = row < rows;
  float best_value = valid && !isnan(acc) ? acc : -INFINITY;
  int32_t best_index = valid && !isnan(acc) ? row : INT32_MAX;
#pragma unroll
  for (int offset = kRows / 2; offset > 0; offset >>= 1) {
    const float ov = __shfl_xor(best_value, offset, 32);
    const int32_t oi = __shfl_xor(best_index, offset, 32);
    Q6KHeadArgmaxMerge(ov, oi, best_value, best_index);
  }
  if (row_index == 0) {
    Q6KHeadArgmax best{best_value, best_index};
    if (blockIdx.x == 0 && isnan(acc)) {
      best.value = acc;
      best.index = 0;
    }
    partials[static_cast<std::size_t>(t) * parts + blockIdx.x] = best;
  }
}

int mul_mat_q6k_head_argmax_parts(int rows, int tokens, int k) {
  const int block_rows = (k == kHeadChainK && (tokens == 1 || tokens == 2))
                             ? kHeadChainPairs / tokens
                             : kHeadWmmaRows;
  return (rows + block_rows - 1) / block_rows;
}

void mul_mat_q6k_head_wmma_argmax_dispatch(const void* weights,
                                           const block_q8_1* input,
                                           void* partials, int k, int rows,
                                           int tokens, int input_stride,
                                           hipStream_t stream) {
  GGML_ASSERT(k % QK_K == 0 && rows > 0 && tokens >= 1 &&
              tokens <= kQ6KHeadWmmaTokens);
  auto* out = static_cast<Q6KHeadArgmax*>(partials);
  const int parts = mul_mat_q6k_head_argmax_parts(rows, tokens, k);
  const dim3 grid((rows + kHeadWmmaRows - 1) / kHeadWmmaRows);
  const auto chain = [&](auto inputs) {
    constexpr int kInputs = decltype(inputs)::value;
    constexpr int kRows = kHeadChainPairs / kInputs;
    mul_mat_q6k_head_chain_argmax<kInputs>
        <<<(rows + kRows - 1) / kRows, 32 * kHeadChainWaves, 0, stream>>>(
            weights, input, out, rows, input_stride, parts);
  };
  if (k == kHeadChainK && tokens == 1)
    chain(std::integral_constant<int, 1>{});
  else if (k == kHeadChainK && tokens == 2)
    chain(std::integral_constant<int, 2>{});
  else if (tokens <= 16)
    mul_mat_q6k_head_wmma_argmax<1><<<grid, 64, 0, stream>>>(
        weights, input, out, k, rows, input_stride, tokens, parts);
  else
    mul_mat_q6k_head_wmma_argmax<2><<<grid, 128, 0, stream>>>(
        weights, input, out, k, rows, input_stride, tokens, parts);
}

constexpr int kHeadArgmaxFinishThreads = 1024;

__launch_bounds__(kHeadArgmaxFinishThreads) static __global__
    void mul_mat_q6k_head_argmax_finish(const Q6KHeadArgmax* __restrict__ partials,
                                        Q6KHeadArgmax* __restrict__ out,
                                        const int tokens, const int parts) {
  __shared__ Q6KHeadArgmax shared[kHeadArgmaxFinishThreads / 32];
  const int token = blockIdx.x;
  const Q6KHeadArgmax* src =
      partials + static_cast<std::size_t>(token) * parts;
  float best_value = -INFINITY;
  int32_t best_index = INT32_MAX;
  for (int i = threadIdx.x; i < parts; i += kHeadArgmaxFinishThreads) {
    const Q6KHeadArgmax c = src[i];
    Q6KHeadArgmaxMerge(c.value, c.index, best_value, best_index);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_xor(best_value, offset, 32);
    const int32_t oi = __shfl_xor(best_index, offset, 32);
    Q6KHeadArgmaxMerge(ov, oi, best_value, best_index);
  }
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  if (lane == 0)
    shared[wave] = {best_value, best_index};
  __syncthreads();
  if (threadIdx.x == 0) {
    Q6KHeadArgmax total = shared[0];
    for (unsigned w = 1; w < kHeadArgmaxFinishThreads / 32; ++w)
      Q6KHeadArgmaxMerge(shared[w].value, shared[w].index, total.value,
                         total.index);
    const Q6KHeadArgmax first = src[0];
    if (isnan(first.value)) {
      out[token].value = first.value;
      out[token].index = 0;
    } else {
      out[token] = total;
    }
  }
}

void mul_mat_q6k_head_argmax_finish_dispatch(const void* partials, void* out,
                                             int tokens, int parts,
                                             hipStream_t stream) {
  GGML_ASSERT(tokens >= 1 && tokens <= kQ6KHeadWmmaTokens && parts >= 1);
  mul_mat_q6k_head_argmax_finish<<<tokens, kHeadArgmaxFinishThreads, 0,
                                   stream>>>(
      static_cast<const Q6KHeadArgmax*>(partials),
      static_cast<Q6KHeadArgmax*>(out), tokens, parts);
}

extern "C" int qwen4exp_mmq_q6_K_head_argmax_parts(int M, int N, int K) {
  if (M <= 0 || N <= 0 || N > kQ6KHeadWmmaTokens || K <= 0 || K % QK_K != 0)
    return 0;
  return mul_mat_q6k_head_argmax_parts(M, N, K);
}

extern "C" int qwen4exp_mmq_q6_K_head_wmma_argmax_preq(
    const void* W, const void* X_q8, void* partials, int M, int N, int K,
    hipStream_t stream) {
  if (!W || !X_q8 || !partials || M <= 0 || N <= 0 ||
      N > kQ6KHeadWmmaTokens || K <= 0 || K % QK_K != 0) {
    fprintf(stderr,
            "qwen4exp_mmq_q6_K_head_wmma_argmax_preq: bad arguments M=%d N=%d "
            "K=%d\n",
            M, N, K);
    return -1;
  }
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  mul_mat_q6k_head_wmma_argmax_dispatch(
      W, static_cast<const block_q8_1*>(X_q8), partials, K, M, N, input_stride,
      stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

extern "C" int qwen4exp_mmq_q6_K_head_argmax_finish_preq(
    const void* partials, void* out, int N, int parts, hipStream_t stream) {
  if (!partials || !out || N <= 0 || N > kQ6KHeadWmmaTokens || parts < 1) {
    fprintf(stderr,
            "qwen4exp_mmq_q6_K_head_argmax_finish_preq: bad arguments N=%d "
            "parts=%d\n",
            N, parts);
    return -1;
  }
  mul_mat_q6k_head_argmax_finish_dispatch(partials, out, N, parts, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}
