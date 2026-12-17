// GSQ-RCO: dense IQ4_XS projections at the narrow (1..8 row) decode widths.
//
// The GSQ-RCO IQ3_XXS trunk keeps its attention, SSM and shared-expert rows in
// IQ4_XS. At decode widths those rows are read natively, at 4.5 bits per
// weight, instead of through a Q8_0 copy's 8.5 bits. This file is the whole of
// that route: the kernel, its width dispatch and the extern "C" entry the
// executor calls. No other model family uses it, so a gufo update only has to
// keep the dispatch case in Executor::DenseNative.
//
// One wave per weight row; each lane walks its format's dot over its column
// group, so a row's result does not depend on the batch width.
#include "qwen4exp_mmq_prelude.h"

namespace qwen4exp_mmq {
#include "common.hpp"
#include "vecdotq.hpp"

// IQ4_XS only, so this file carries its own constants instead of the tier's
// format tables: 256 weights per block, 32 per lane group, four columns per
// dot, and the two-block dot of vecdotq.hpp.
constexpr int kQk = QK_K;
constexpr int kQi = QI4_XS;
constexpr int kVdr = VDR_IQ4_XS_Q8_1_MMVQ;
constexpr int kBlocksPerIter = kVdr * 32 / kQi;

// One lane's IQ4_XS weight fragment and a dot retaining
// vec_dot_iq4_xs_q8_1's operations and order. Decoding the fragment once per
// block shares it across the token rows; grouping adjacent weight rows shares
// each token's int8 input loads across the group as well.
struct Iq4XsDenseFragment {
  int vx[4], vy[4];
  int scale;
  ggml_half d;

  Iq4XsDenseFragment() = default;

  __device__ __forceinline__ Iq4XsDenseFragment(const void* weights, int block,
                                                int iqs) {
    const auto* bq4 = static_cast<const block_iq4_xs*>(weights) + block;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
      const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
      vx[j] = v.x;
      vy[j] = v.y;
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) |
                   (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    scale = ls - 32;
    d = bq4->d;
  }

  __device__ __forceinline__ float Dot(const int u[8], float d8) const {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sumi = ggml_hip_dp4a(vx[j], u[j], sumi);
      sumi = ggml_hip_dp4a(vy[j], u[j + 4], sumi);
    }
    sumi *= scale;
    const float dd = __half2float(d) * d8;
    return dd * sumi;
  }
};

template<int rows_per_warp, int ncols_dst>
__launch_bounds__(64, 1) static __global__
    void mul_mat_vec_iq4xs_dense_rows(const void* __restrict__ weights,
                                      const block_q8_1* __restrict__ input,
                                      float* __restrict__ output,
                                      const uint32_t ncols_x,
                                      const uint32_t nrows_x,
                                      const uint32_t stride_col_y) {
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int row0 = (blockIdx.x * 2 + wave) * rows_per_warp;
  const int blocks_per_row = ncols_x / kQk;
  const int iqs = kVdr * (lane % (kQi / kVdr));
  float sum[rows_per_warp][ncols_dst] = {};
  for (int kbx = lane / (kQi / kVdr); kbx < blocks_per_row;
       kbx += kBlocksPerIter) {
    const int kby = kbx * (kQk / QK8_1);
    Iq4XsDenseFragment w[rows_per_warp] = {};
#pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
      const int row = min(row0 + r, static_cast<int>(nrows_x) - 1);
      w[r] = Iq4XsDenseFragment(weights, row * blocks_per_row + kbx, iqs);
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      const block_q8_1* bq8 = input + j * stride_col_y + kby + iqs / 4;
      int u[8];
#pragma unroll
      for (int k = 0; k < 8; ++k)
        u[k] = get_int_b4(bq8->qs, k);
      const float d8 = __low2float(bq8->ds);
#pragma unroll
      for (int r = 0; r < rows_per_warp; ++r)
        sum[r][j] += w[r].Dot(u, d8);
    }
  }
#pragma unroll
  for (int r = 0; r < rows_per_warp; ++r) {
    const int row = row0 + r;
    if (row >= static_cast<int>(nrows_x))
      break;
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      sum[r][j] = warp_reduce_sum<32>(sum[r][j]);
      if (lane == 0)
        output[j * nrows_x + row] = sum[r][j];
    }
  }
}

// Rows per wave of the grouped IQ4_XS dense kernel; GUFO_IQ_ROWS overrides
// for diagnostics (2 or 4).
static int IqDenseRows() {
  static const int value = [] {
    const char* env = std::getenv("GUFO_IQ_ROWS");
    return env != nullptr ? std::atoi(env) : 4;
  }();
  return value;
}

template<int ncols_dst>
__launch_bounds__(32, 1) static __global__
    void mul_mat_vec_iq4xs_dense(const void* __restrict__ weights,
                                 const block_q8_1* __restrict__ input,
                                 float* __restrict__ output,
                                 const uint32_t ncols_x, const uint32_t nrows_x,
                                 const uint32_t stride_col_y) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int blocks_per_row = ncols_x / kQk;
  const int row_offset = row * blocks_per_row;
  const int kqs = kVdr * (lane % (kQi / kVdr));
  float sum[ncols_dst] = {};
  for (int kbx = lane / (kQi / kVdr); kbx < blocks_per_row;
       kbx += kBlocksPerIter) {
    const int kby = kbx * (kQk / QK8_1);
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j)
      sum[j] += vec_dot_iq4_xs_q8_1(weights,
                                    input + j * stride_col_y + kby,
                                    row_offset + kbx, kqs);
  }
#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
    sum[j] = warp_reduce_sum<32>(sum[j]);
    if (lane == 0)
      output[j * nrows_x + row] = sum[j];
  }
}

template<int tokens, int rows_per_warp>
static void launch_iq4xs_rows(const void* weights, const block_q8_1* input,
                              float* output, int k, int rows,
                              int input_stride, hipStream_t stream) {
  const int groups = (rows + 2 * rows_per_warp - 1) / (2 * rows_per_warp);
  mul_mat_vec_iq4xs_dense_rows<rows_per_warp, tokens>
      <<<groups, 64, 0, stream>>>(weights, input, output, k, rows,
                                  input_stride);
}

template<int tokens>
static void launch_iq4xs(const void* weights, const block_q8_1* input,
                         float* output, int k, int rows, int input_stride,
                         hipStream_t stream) {
  if constexpr (tokens > 1) {
    const int group = IqDenseRows();
    if (group == 2) {
      launch_iq4xs_rows<tokens, 2>(weights, input, output, k, rows,
                                   input_stride, stream);
      return;
    }
    if (group == 4) {
      launch_iq4xs_rows<tokens, 4>(weights, input, output, k, rows,
                                   input_stride, stream);
      return;
    }
  }
  mul_mat_vec_iq4xs_dense<tokens><<<rows, 32, 0, stream>>>(
      weights, input, output, k, rows, input_stride);
}

static void mul_mat_vec_iq4xs_dense_dispatch(const void* weights,
                                             const block_q8_1* input,
                                             float* output, int k, int rows,
                                             int tokens, int input_stride,
                                             hipStream_t stream) {
  GGML_ASSERT(k % QK_K == 0 && rows > 0 && tokens >= 1 && tokens <= 8);
  switch (tokens) {
    case 1:
      launch_iq4xs<1>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 2:
      launch_iq4xs<2>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 3:
      launch_iq4xs<3>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 4:
      launch_iq4xs<4>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 5:
      launch_iq4xs<5>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 6:
      launch_iq4xs<6>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 7:
      launch_iq4xs<7>(weights, input, output, k, rows, input_stride, stream);
      break;
    case 8:
      launch_iq4xs<8>(weights, input, output, k, rows, input_stride, stream);
      break;
  }
}

extern "C" int qwen4exp_mmq_iq4_xs_dense_vec_preq(const void* W,
                                                  const void* X_q8,
                                                  float* out_f32, int M, int N,
                                                  int K, hipStream_t stream) {
  if (!W || !X_q8 || !out_f32 || M <= 0 || N <= 0 || N > 8 || K <= 0 ||
      K % QK_K != 0) {
    fprintf(stderr,
            "qwen4exp_mmq_iq4_xs_dense_vec_preq: bad arguments M=%d N=%d K=%d\n",
            M, N, K);
    return -1;
  }
  const int input_stride = GGML_PAD(K, MATRIX_ROW_PADDING) / QK8_1;
  mul_mat_vec_iq4xs_dense_dispatch(W, static_cast<const block_q8_1*>(X_q8),
                                   out_f32, K, M, N, input_stride, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

}  // namespace qwen4exp_mmq
