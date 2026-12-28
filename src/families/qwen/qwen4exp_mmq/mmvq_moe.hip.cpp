// Fork-specific grouped MoE and IQ vector kernels split out of mmvq.hip.cpp:
// IQ3_S/IQ3_XXS routed fragments, the wider-row grouped gate/up kernel, the
// tiled IQ3_S gate/up kernel, and the paired IQ down-projection kernel.
#include "qwen4exp_mmq_prelude.h"
namespace qwen4exp_mmq {
#include "qwen4exp_mmq.h"
#include "mmvq.hpp"
#include "unary.hpp"
#include "vecdotq.hpp"
#include "mmvq_moe.hpp"

// IQ3 weight fragments for routed kernels that reuse one expert across the
// token rows of a verify batch. Each fragment holds the per-lane grid words
// and scales vec_dot_iq3_* decodes; Dot uses the same integer chain and float
// multiply so a row's logit does not depend on the batch width.
template<ggml_type type> struct Iq3MoeFragment;

template<> struct Iq3MoeFragment<GGML_TYPE_IQ3_S> {
  int grid_lo[4], grid_hi[4];
  int scale;
  ggml_half d;
  Iq3MoeFragment() = default;

  __device__ __forceinline__ Iq3MoeFragment(const void* weights, int block,
                                            int iqs) {
    const auto* bq3 = static_cast<const block_iq3_s*>(weights) + block;
    const int2 qs_packed =
        make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 =
        reinterpret_cast<const uint8_t*>(&signs_packed_32);
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
      const int2 grid_pos = make_int2(
          iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
          iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
      const int signs0 = __vcmpne4(
          ((signs_packed_8[l0 / 2] & 0x03) << 7) |
              ((signs_packed_8[l0 / 2] & 0x0C) << 21),
          0x00000000);
      const int signs1 = __vcmpne4(
          ((signs_packed_8[l0 / 2] & 0x30) << 3) |
              ((signs_packed_8[l0 / 2] & 0xC0) << 17),
          0x00000000);
      grid_lo[l0 / 2] = __vsub4(grid_pos.x ^ signs0, signs0);
      grid_hi[l0 / 2] = __vsub4(grid_pos.y ^ signs1, signs1);
    }
    scale = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    d = bq3->d;
  }

  __device__ __forceinline__ float Dot(const int u[8], float d8) const {
    int sumi = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      sumi = ggml_hip_dp4a(grid_lo[p], u[2 * p], sumi);
      sumi = ggml_hip_dp4a(grid_hi[p], u[2 * p + 1], sumi);
    }
    sumi *= scale;
    const float dd = __half2float(d) * d8;
    return dd * sumi;
  }
};

template<> struct Iq3MoeFragment<GGML_TYPE_IQ3_XXS> {
  int grid_lo[4], grid_hi[4];
  int halves;
  ggml_half d;
  Iq3MoeFragment() = default;

  __device__ __forceinline__ Iq3MoeFragment(const void* weights, int block,
                                            int iqs) {
    const auto* bq3 = static_cast<const block_iq3_xxs*>(weights) + block;
    const int2 q3_packed =
        make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = reinterpret_cast<const uint8_t*>(&q3_packed);
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
      const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]],
                                      iq3xxs_grid[q3[l0 + 1]]);
      const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
      const int signs0 = __vcmpne4(signs & 0x08040201, 0);
      const int signs1 = __vcmpne4(signs & 0x80402010, 0);
      grid_lo[l0 / 2] = __vsub4(grid_pos.x ^ signs0, signs0);
      grid_hi[l0 / 2] = __vsub4(grid_pos.y ^ signs1, signs1);
    }
    halves = static_cast<int>(aux32 >> 28);
    d = bq3->d;
  }

  __device__ __forceinline__ float Dot(const int u[8], float d8) const {
    int sumi = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      sumi = ggml_hip_dp4a(grid_lo[p], u[2 * p], sumi);
      sumi = ggml_hip_dp4a(grid_hi[p], u[2 * p + 1], sumi);
    }
    sumi = (halves * sumi + sumi / 2) / 2;
    const float dd = __half2float(d) * d8;
    return dd * sumi;
  }
};

// Grouped gate/up kernel with a wider output-row tile: each wave holds the
// fragments of `row_tile` rows and loads each token's int8 input once for the
// whole tile. The arithmetic per (token, row) is the old two-row kernel's;
// only the shared input loads and weight decodes are amortized.
template<ggml_type type, int tokens, int row_tile, bool single_request = false>
__launch_bounds__(64) static __global__
    void mul_mat_vec_moe_grouped_rows(const void* __restrict__ gate,
                                      const void* __restrict__ up,
                                      const block_q8_1* __restrict__ input,
                                      const int32_t* __restrict__ groups,
                                      const int32_t* __restrict__ list,
                                      float* __restrict__ output, int k,
                                      int rows, int experts_used,
                                      int input_stride) {
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  constexpr int blocks_per_iter = vdr * 32 / qi;
  constexpr auto dot = get_vec_dot_q_hip(type);
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const bool is_up = tid >= 32;
  const int row0 = blockIdx.x * row_tile;
  const int listed = list != nullptr ? list[0] : static_cast<int>(gridDim.y);
  for (int entry = blockIdx.y; entry < listed; entry += gridDim.y) {
    const int anchor = list != nullptr ? list[1 + entry] : entry;
    const int32_t* group = groups + anchor * (tokens + 1);
    const int expert = group[0];
    if (expert < 0) {
      if (!single_request && expert == -2 && tid < row_tile &&
          row0 + tid < rows)
        output[anchor * rows + row0 + tid] = 0.0f;
      continue;
    }
    constexpr bool split = type == GGML_TYPE_Q4_K && tokens >= 3;
    constexpr int columns = single_request ? 1 : tokens;
    int token = 0;
    if constexpr (split) {
      int active = 0;
#pragma unroll
      for (int t = 0; t < tokens; ++t) {
        if (group[t + 1] != 0) {
          ++active;
          token = t;
        }
      }
      if (single_request ? active != 1 : active <= 1)
        continue;
    }
    const void* weights = is_up ? up : gate;
    const int blocks_per_row = k / qk;
    uint32_t slots[columns];
#pragma unroll
    for (int t = 0; t < columns; ++t)
      slots[t] = static_cast<uint32_t>(group[(single_request ? token : t) + 1]);
    float sum[columns][row_tile] = {};
    for (int kb = lane / (qi / vdr); kb < blocks_per_row;
         kb += blocks_per_iter) {
      const int kqs = vdr * (lane % (qi / vdr));
      const int kby = kb * (qk / QK8_1);
      if constexpr (type == GGML_TYPE_Q4_K) {
        Q4MoeFragment w[row_tile];
#pragma unroll
        for (int r = 0; r < row_tile; ++r)
          w[r] = Q4MoeFragment(
              weights,
              (expert * rows + min(row0 + r, rows - 1)) * blocks_per_row + kb,
              kqs);
#pragma unroll
        for (int t = 0; t < columns; ++t) {
          if (slots[t] == 0)
            continue;
          const auto* x = input + (single_request ? token : t) * input_stride +
                          kby;
          int u[4];
          float d8[2];
          w[0].Load(x, kqs, u, d8);
#pragma unroll
          for (int r = 0; r < row_tile; ++r)
            sum[t][r] += w[r].DotLoaded(u, d8);
        }
      } else if constexpr (type == GGML_TYPE_Q5_K && !single_request) {
        Q5MoeFragment<false> w[row_tile];
#pragma unroll
        for (int r = 0; r < row_tile; ++r)
          w[r] = Q5MoeFragment<false>(
              weights,
              (expert * rows + min(row0 + r, rows - 1)) * blocks_per_row + kb,
              kqs);
#pragma unroll
        for (int t = 0; t < columns; ++t) {
          if (slots[t] == 0)
            continue;
          const auto* x = input + t * input_stride + kby;
          int u[2 * QR5_K];
          float d8[QR5_K];
          w[0].LoadX(x, kqs, u, d8);
#pragma unroll
          for (int r = 0; r < row_tile; ++r)
            sum[t][r] += w[r].DotLoaded(u, d8);
        }
      } else if constexpr (type == GGML_TYPE_Q8_0 && !single_request) {
        int v[row_tile][vdr];
        float d0[row_tile];
#pragma unroll
        for (int r = 0; r < row_tile; ++r) {
          const block_q8_0* b =
              static_cast<const block_q8_0*>(weights) +
              (expert * rows + min(row0 + r, rows - 1)) * blocks_per_row + kb;
#pragma unroll
          for (int i = 0; i < vdr; ++i)
            v[r][i] = get_int_b2(b->qs, kqs + i);
          d0[r] = b->d;
        }
#pragma unroll
        for (int t = 0; t < columns; ++t) {
          if (slots[t] == 0)
            continue;
          const block_q8_1* x = input + t * input_stride + kby;
          int u[vdr];
#pragma unroll
          for (int i = 0; i < vdr; ++i)
            u[i] = get_int_b4(x->qs, kqs + i);
          const float d1 = __low2half(x->ds);
#pragma unroll
          for (int r = 0; r < row_tile; ++r) {
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < vdr; ++i)
              sumi = ggml_hip_dp4a(v[r][i], u[i], sumi);
            sum[t][r] += (d0[r] * d1) * static_cast<float>(sumi);
          }
        }
      } else if constexpr (type == GGML_TYPE_IQ3_S && !single_request) {
        Iq3MoeFragment<type> w[row_tile];
#pragma unroll
        for (int r = 0; r < row_tile; ++r)
          w[r] = Iq3MoeFragment<type>(
              weights,
              (expert * rows + min(row0 + r, rows - 1)) * blocks_per_row + kb,
              kqs);
#pragma unroll
        for (int t = 0; t < columns; ++t) {
          if (slots[t] == 0)
            continue;
          const block_q8_1* q =
              input + t * input_stride + kby + kqs / 2;
          int u[8];
#pragma unroll
          for (int i = 0; i < 8; ++i)
            u[i] = get_int_b4(q->qs, i);
          const float d8 = __low2float(q->ds);
#pragma unroll
          for (int r = 0; r < row_tile; ++r)
            sum[t][r] += w[r].Dot(u, d8);
        }
      } else {
#pragma unroll
        for (int t = 0; t < columns; ++t) {
          if (slots[t] == 0)
            continue;
#pragma unroll
          for (int r = 0; r < row_tile; ++r)
            sum[t][r] += dot(
                weights,
                input + (single_request ? token : t) * input_stride + kby,
                (expert * rows + min(row0 + r, rows - 1)) * blocks_per_row + kb,
                kqs);
        }
      }
    }
    __shared__ float values[columns][2][row_tile];
#pragma unroll
    for (int t = 0; t < columns; ++t) {
      if (slots[t] == 0)
        continue;
#pragma unroll
      for (int r = 0; r < row_tile; ++r)
        sum[t][r] = warp_reduce_sum<32>(sum[t][r]);
      if (lane < row_tile)
        values[t][is_up][lane] =
            isfinite(sum[t][lane]) ? sum[t][lane] : 0.0f;
    }
    __syncthreads();
    if (!is_up && lane < row_tile && row0 + lane < rows) {
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
        const float g = values[t][0][lane];
        const float u = values[t][1][lane];
        uint32_t bits = slots[t];
        while (bits) {
          const int slot = __ffs(static_cast<int>(bits)) - 1;
          output[((single_request ? token : t) * experts_used + slot) * rows +
                 row0 + lane] =
              (g * (1.0f / (1.0f + __expf(-g)))) * u;
          bits &= bits - 1;
        }
      }
    }
    __syncthreads();
  }
}

// Output-row tile of the grouped MoE kernel; GUFO_MOE_ROWS overrides for
// diagnostics (0 keeps the two-row kernel, 2 or 4 selects the shared-input
// tile).
int mmvq_moe_group_rows() {
  static const int value = [] {
    const char* env = std::getenv("GUFO_MOE_ROWS");
    return env != nullptr ? std::atoi(env) : 2;
  }();
  return value;
}

template<ggml_type type, int tokens, int row_tile>
static void launch_grouped_rows_tile(const void* gate, const void* up,
                                     const block_q8_1* input,
                                     const int32_t* groups,
                                     const int32_t* lists, float* output,
                                     int k, int rows, int experts_used,
                                     int input_stride, hipStream_t stream) {
  constexpr bool split = type == GGML_TYPE_Q4_K && tokens >= 3;
  constexpr bool listed = split || (type == GGML_TYPE_Q8_0 && tokens >= 3);
  const int anchors = tokens * experts_used;
  const dim3 grid((rows + row_tile - 1) / row_tile,
                  listed ? std::min(40, anchors) : anchors);
  mul_mat_vec_moe_grouped_rows<type, tokens, row_tile>
      <<<grid, 64, 0, stream>>>(gate, up, input, groups, lists, output, k, rows,
                                experts_used, input_stride);
  if constexpr (split) {
    mul_mat_vec_moe_grouped_rows<type, tokens, row_tile, true>
        <<<grid, 64, 0, stream>>>(gate, up, input, groups, lists + anchors + 1,
                                  output, k, rows, experts_used, input_stride);
  }
}

template<ggml_type type, int tokens>
static void launch_grouped_rows_tokens(const void* gate, const void* up,
                                       const block_q8_1* input,
                                       const int32_t* groups,
                                       const int32_t* lists, float* output,
                                       int k, int rows, int experts_used,
                                       int input_stride, int row_tile,
                                       hipStream_t stream) {
  if (row_tile == 2)
    launch_grouped_rows_tile<type, tokens, 2>(
        gate, up, input, groups, lists, output, k, rows, experts_used,
        input_stride, stream);
  else if (row_tile == 4)
    launch_grouped_rows_tile<type, tokens, 4>(
        gate, up, input, groups, lists, output, k, rows, experts_used,
        input_stride, stream);
  else
    GGML_ABORT("invalid grouped MoE row tile");
}

template<ggml_type type>
static void launch_grouped_rows_type(const void* gate, const void* up,
                                     const block_q8_1* input,
                                     const int32_t* groups,
                                     const int32_t* lists, float* output,
                                     int k, int rows, int tokens,
                                     int experts_used, int input_stride,
                                     int row_tile, hipStream_t stream) {
  switch (tokens) {
    case 2:
      launch_grouped_rows_tokens<type, 2>(gate, up, input, groups, lists,
                                          output, k, rows, experts_used,
                                          input_stride, row_tile, stream);
      break;
    case 3:
      launch_grouped_rows_tokens<type, 3>(gate, up, input, groups, lists,
                                          output, k, rows, experts_used,
                                          input_stride, row_tile, stream);
      break;
    case 4:
      launch_grouped_rows_tokens<type, 4>(gate, up, input, groups, lists,
                                          output, k, rows, experts_used,
                                          input_stride, row_tile, stream);
      break;
    case 5:
      launch_grouped_rows_tokens<type, 5>(gate, up, input, groups, lists,
                                          output, k, rows, experts_used,
                                          input_stride, row_tile, stream);
      break;
    case 6:
      launch_grouped_rows_tokens<type, 6>(gate, up, input, groups, lists,
                                          output, k, rows, experts_used,
                                          input_stride, row_tile, stream);
      break;
    case 7:
      launch_grouped_rows_tokens<type, 7>(gate, up, input, groups, lists,
                                          output, k, rows, experts_used,
                                          input_stride, row_tile, stream);
      break;
    case 8:
      launch_grouped_rows_tokens<type, 8>(gate, up, input, groups, lists,
                                          output, k, rows, experts_used,
                                          input_stride, row_tile, stream);
      break;
    default:
      if constexpr (type == GGML_TYPE_Q8_0) {
        switch (tokens) {
          case 9:
            launch_grouped_rows_tokens<type, 9>(gate, up, input, groups,
                                                lists, output, k, rows,
                                                experts_used, input_stride,
                                                row_tile, stream);
            break;
          case 10:
            launch_grouped_rows_tokens<type, 10>(gate, up, input, groups,
                                                 lists, output, k, rows,
                                                 experts_used, input_stride,
                                                 row_tile, stream);
            break;
          case 11:
            launch_grouped_rows_tokens<type, 11>(gate, up, input, groups,
                                                 lists, output, k, rows,
                                                 experts_used, input_stride,
                                                 row_tile, stream);
            break;
          case 12:
            launch_grouped_rows_tokens<type, 12>(gate, up, input, groups,
                                                 lists, output, k, rows,
                                                 experts_used, input_stride,
                                                 row_tile, stream);
            break;
          case 13:
            launch_grouped_rows_tokens<type, 13>(gate, up, input, groups,
                                                 lists, output, k, rows,
                                                 experts_used, input_stride,
                                                 row_tile, stream);
            break;
          case 14:
            launch_grouped_rows_tokens<type, 14>(gate, up, input, groups,
                                                 lists, output, k, rows,
                                                 experts_used, input_stride,
                                                 row_tile, stream);
            break;
          case 15:
            launch_grouped_rows_tokens<type, 15>(gate, up, input, groups,
                                                 lists, output, k, rows,
                                                 experts_used, input_stride,
                                                 row_tile, stream);
            break;
          case 16:
            launch_grouped_rows_tokens<type, 16>(gate, up, input, groups,
                                                 lists, output, k, rows,
                                                 experts_used, input_stride,
                                                 row_tile, stream);
            break;
          default:
            GGML_ABORT("invalid gated vector batch width");
        }
      } else {
        GGML_ABORT("invalid gated vector batch width");
      }
  }
}

void mmvq_launch_moe_grouped_rows(ggml_type type, const void* gate,
                                  const void* up, const block_q8_1* input,
                                  const int32_t* groups, const int32_t* lists,
                                  float* output, int k, int rows, int tokens,
                                  int experts_used, int input_stride,
                                  int row_tile, hipStream_t stream) {
  switch (type) {
    case GGML_TYPE_Q4_K:
      launch_grouped_rows_type<GGML_TYPE_Q4_K>(
          gate, up, input, groups, lists, output, k, rows, tokens,
          experts_used, input_stride, row_tile, stream);
      break;
    case GGML_TYPE_Q8_0:
      launch_grouped_rows_type<GGML_TYPE_Q8_0>(
          gate, up, input, groups, lists, output, k, rows, tokens,
          experts_used, input_stride, row_tile, stream);
      break;
    case GGML_TYPE_Q5_K:
      launch_grouped_rows_type<GGML_TYPE_Q5_K>(
          gate, up, input, groups, lists, output, k, rows, tokens,
          experts_used, input_stride, row_tile, stream);
      break;
    case GGML_TYPE_Q6_K:
      launch_grouped_rows_type<GGML_TYPE_Q6_K>(
          gate, up, input, groups, lists, output, k, rows, tokens,
          experts_used, input_stride, row_tile, stream);
      break;
    case GGML_TYPE_IQ4_XS:
      launch_grouped_rows_type<GGML_TYPE_IQ4_XS>(
          gate, up, input, groups, lists, output, k, rows, tokens,
          experts_used, input_stride, row_tile, stream);
      break;
    case GGML_TYPE_IQ2_XXS:
      launch_grouped_rows_type<GGML_TYPE_IQ2_XXS>(
          gate, up, input, groups, lists, output, k, rows, tokens,
          experts_used, input_stride, row_tile, stream);
      break;
    case GGML_TYPE_IQ2_XS:
      launch_grouped_rows_type<GGML_TYPE_IQ2_XS>(
          gate, up, input, groups, lists, output, k, rows, tokens,
          experts_used, input_stride, row_tile, stream);
      break;
    case GGML_TYPE_IQ2_S:
      launch_grouped_rows_type<GGML_TYPE_IQ2_S>(
          gate, up, input, groups, lists, output, k, rows, tokens,
          experts_used, input_stride, row_tile, stream);
      break;
    case GGML_TYPE_IQ3_XXS:
      launch_grouped_rows_type<GGML_TYPE_IQ3_XXS>(
          gate, up, input, groups, lists, output, k, rows, tokens,
          experts_used, input_stride, row_tile, stream);
      break;
    case GGML_TYPE_IQ3_S:
      launch_grouped_rows_type<GGML_TYPE_IQ3_S>(
          gate, up, input, groups, lists, output, k, rows, tokens,
          experts_used, input_stride, row_tile, stream);
      break;
    default:
      GGML_ABORT("unsupported gated vector weight format");
  }
}

// One-token IQ3_S gate/up with an output-row tile: all rows in a wave share
// one decoded Q8_1 input block and the IQ3_S grid decode is hoisted out of
// the input loop, while each row keeps the routed kernel's dot and reduction.
template<int row_tile>
__launch_bounds__(64) static __global__
    void mul_mat_vec_moe_gated_iq3s_tile(const void* __restrict__ gate,
                                         const void* __restrict__ up,
                                         const block_q8_1* __restrict__ input,
                                         const int32_t* __restrict__ ids,
                                         float* __restrict__ output,
                                         const int k, const int rows,
                                         const int experts_used,
                                         const int input_stride) {
  constexpr int qk = QK_K;
  constexpr int qi = QI3_S;
  constexpr int vdr = VDR_IQ3_S_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const bool is_up = tid >= 32;
  const int row0 = blockIdx.x * row_tile;
  const int channel_dst = blockIdx.y;
  const int expert = ids[channel_dst];
  const int blocks_per_row = k / qk;
  const int kqs = vdr * (lane % (qi / vdr));
  const void* weights = is_up ? up : gate;
  float sum[row_tile] = {};
  if (expert >= 0) {
    for (int kb = lane / (qi / vdr); kb < blocks_per_row;
         kb += blocks_per_iter) {
      const int kby = kb * (qk / QK8_1);
      Iq3MoeFragment<GGML_TYPE_IQ3_S> w[row_tile];
#pragma unroll
      for (int r = 0; r < row_tile; ++r) {
        const int row = min(row0 + r, rows - 1);
        w[r] = Iq3MoeFragment<GGML_TYPE_IQ3_S>(
            weights, (expert * rows + row) * blocks_per_row + kb, kqs);
      }
      const block_q8_1* q = input + kby + kqs / 2;
      int u[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        u[i] = get_int_b4(q->qs, i);
      const float d8 = __low2float(q->ds);
#pragma unroll
      for (int r = 0; r < row_tile; ++r)
        sum[r] += w[r].Dot(u, d8);
    }
  }
  __shared__ float values[2][row_tile];
#pragma unroll
  for (int r = 0; r < row_tile; ++r) {
    sum[r] = warp_reduce_sum<32>(sum[r]);
    if (lane == 0)
      values[is_up][r] = isfinite(sum[r]) ? sum[r] : 0.0f;
  }
  __syncthreads();
  if (!is_up && lane < row_tile && row0 + lane < rows) {
    const float g = values[0][lane];
    const float u = values[1][lane];
    output[channel_dst * rows + row0 + lane] =
        (g * (1.0f / (1.0f + __expf(-g)))) * u;
  }
}

static int GateTileRows() {
  static const int value = [] {
    const char* env = std::getenv("GUFO_GATE_ROWS");
    return env != nullptr ? std::atoi(env) : 4;
  }();
  return value;
}

bool mmvq_launch_moe_gated_iq3s_tile(const void* gate, const void* up,
                                       const block_q8_1* input,
                                       const int32_t* ids, float* output,
                                       int k, int rows, int experts_used,
                                       int input_stride, hipStream_t stream) {
  const auto launch = [&](auto tile) {
    constexpr int kTile = decltype(tile)::value;
    const dim3 grid((rows + kTile - 1) / kTile, experts_used);
    mul_mat_vec_moe_gated_iq3s_tile<kTile><<<grid, 64, 0, stream>>>(
        gate, up, input, ids, output, k, rows, experts_used, input_stride);
  };
  const int tile = GateTileRows();
  if (tile == 2) {
    launch(std::integral_constant<int, 2>{});
    return true;
  }
  if (tile == 4) {
    launch(std::integral_constant<int, 4>{});
    return true;
  }
  if (tile == 8) {
    launch(std::integral_constant<int, 8>{});
    return true;
  }
  return false;
}

// IQ3_S down projections (K = 512, two weight blocks per row): the generic
// wave kernel leaves half of its 32 lanes idle because one weight block takes
// 8 lanes and a row has only two blocks. Pair two output rows on the same
// wave instead: lanes 0..15 compute row0, lanes 16..31 row1. Each half keeps
// the original lane mapping, vec_dot arithmetic and reduction order (with the
// other half zero in the warp tree, offsets 16 then 8..1 are identical to the
// half-warp offsets 8..1).
template<ggml_type type, int tokens_per_block>
__launch_bounds__(tokens_per_block * 32, 1) static __global__
    void mul_mat_vec_iq3s_down_pairs(const void* __restrict__ weights,
                                     const block_q8_1* __restrict__ input,
                                     const int32_t* __restrict__ ids,
                                     float* __restrict__ dst,
                                     const uint32_t stride_col_y,
                                     const uint32_t stride_col_dst,
                                     const uint32_t stride_row_x,
                                     const uint32_t stride_channel_x,
                                     const uint32_t stride_channel_dst,
                                     const uint32_t nrows_x,
                                     const uint32_t ncols_dst,
                                     const uint32_t ids_stride) {
  constexpr int qk = QK_K;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  static_assert(qi / vdr == 8, "one 256-value block per 8 lanes");
  constexpr vec_dot_q_hip_t dot = get_vec_dot_q_hip(type);
  const int lane = threadIdx.x;
  const int half = lane >> 4;
  const int lane16 = lane & 15;
  const uint32_t token_idx = blockIdx.z * tokens_per_block + threadIdx.y;
  if (token_idx >= ncols_dst)
    return;
  const uint32_t channel_dst = blockIdx.y;
  const int32_t id_raw = ids[channel_dst + token_idx * ids_stride];
  const bool invalid_id = id_raw < 0;
  const uint32_t expert = invalid_id ? 0u : static_cast<uint32_t>(id_raw);
  const uint32_t row0 = blockIdx.x * 2;
  const uint32_t row = row0 + half;
  const uint32_t row_clamped = min(row, nrows_x - 1);
  const uint32_t block_idx =
      expert * stride_channel_x + row_clamped * stride_row_x;
  const int kbx = lane16 / (qi / vdr);  // 0 or 1
  const int kby = kbx * (qk / QK8_1);
  const int kqs = vdr * (lane16 % (qi / vdr));
  float tmp = 0.0f;
  if (!invalid_id) {
    const block_q8_1* y = input + token_idx * stride_col_y;
    tmp = dot(weights, &y[kby], static_cast<int>(block_idx + kbx), kqs);
  }
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1)
    tmp += __shfl_xor(tmp, offset);
  if (lane16 == 0 && row < nrows_x) {
    dst[channel_dst * stride_channel_dst +
        token_idx * stride_col_dst + row] = isfinite(tmp) ? tmp : 0.0f;
  }
}

static bool IqDownPairsEnabled() {
  static const bool on = [] {
    const char* v = std::getenv("GUFO_IQ_DOWN_PAIRS");
    return v == nullptr || std::atoi(v) != 0;
  }();
  return on;
}

template<ggml_type type>
static void launch_moe_iq_down_pairs(const void* weights,
                                     const block_q8_1* input,
                                     const int32_t* ids, float* output,
                                     int rows, int tokens, int experts_used,
                                     int input_stride, hipStream_t stream) {
  constexpr int kBlockTokens = 8;
  const uint32_t row_stride = 2;   // 512 / QK_K
  const dim3 grid((rows + 1) / 2, experts_used,
                  (tokens + kBlockTokens - 1) / kBlockTokens);
  mul_mat_vec_iq3s_down_pairs<type, kBlockTokens>
      <<<grid, dim3(32, kBlockTokens), 0, stream>>>(
          weights, input, ids, output, input_stride, rows * experts_used,
          row_stride, rows * row_stride, rows, rows, tokens, experts_used);
}

bool mmvq_launch_moe_iq_down_pairs_if_enabled(
    ggml_type type, const void* weights, const block_q8_1* input,
    const int32_t* ids, float* output, int rows, int tokens, int experts_used,
    int input_stride, hipStream_t stream) {
  if (!IqDownPairsEnabled())
    return false;
  switch (type) {
    case GGML_TYPE_IQ2_XXS:
      launch_moe_iq_down_pairs<GGML_TYPE_IQ2_XXS>(
          weights, input, ids, output, rows, tokens, experts_used,
          input_stride, stream);
      return true;
    case GGML_TYPE_IQ2_XS:
      launch_moe_iq_down_pairs<GGML_TYPE_IQ2_XS>(
          weights, input, ids, output, rows, tokens, experts_used,
          input_stride, stream);
      return true;
    case GGML_TYPE_IQ2_S:
      launch_moe_iq_down_pairs<GGML_TYPE_IQ2_S>(
          weights, input, ids, output, rows, tokens, experts_used,
          input_stride, stream);
      return true;
    case GGML_TYPE_IQ3_XXS:
      launch_moe_iq_down_pairs<GGML_TYPE_IQ3_XXS>(
          weights, input, ids, output, rows, tokens, experts_used,
          input_stride, stream);
      return true;
    case GGML_TYPE_IQ3_S:
      launch_moe_iq_down_pairs<GGML_TYPE_IQ3_S>(
          weights, input, ids, output, rows, tokens, experts_used,
          input_stride, stream);
      return true;
    default:
      return false;
  }
}

}  // namespace qwen4exp_mmq
