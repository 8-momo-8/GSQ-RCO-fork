#pragma once

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

// Shared split-attention reduction kernel for the linear and tree attention
// units (kernels_attention.hip.cpp, kernels_attention_tree.hip.cpp).

namespace gufo::models::qwen4exp::rocm {
namespace {

/// grid (heads, queries): merges the split partials of one row with the
/// usual log-sum-exp rescaling.
template<bool kGated, bool kRotate = false>
__global__ void AttentionMergeKernel(const float* partials, float* out,
                                     std::uint32_t heads, std::uint32_t d,
                                     std::uint32_t splits, const float* gate,
                                     void* gated_q8,
                                     const std::uint32_t* direct_pos) {
  __shared__ float rotated[kRotate ? 256 : 1];
  if (direct_pos && *direct_pos + blockIdx.y < 256)
    return;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = threadIdx.x;
  const float* base =
      partials + (static_cast<std::size_t>(t) * heads + h) * splits * (d + 2);
  float m = -INFINITY;
  for (std::uint32_t s = 0; s < splits; ++s) {
    m = fmaxf(m, base[s * (d + 2)]);
  }
  float l = 0.0f;
  float acc = 0.0f;
  for (std::uint32_t s = 0; s < splits; ++s) {
    const float* part = base + s * (d + 2);
    const float ms = part[0];
    const float scale = ms == -INFINITY ? 0.0f : __expf(ms - m);
    l += part[1] * scale;
    if (i < d) {
      acc += part[2 + i] * scale;
    }
  }
  if (i < d) {
    if constexpr (kRotate) {
      rotated[i] = acc / l;
    } else {
      const auto at = (static_cast<std::size_t>(t) * heads + h) * d + i;
      if constexpr (kGated) {
        // Keep the FP32 rounding boundary of the separate gate launch.
        const float v = Materialize(acc / l) * SigmoidF(gate[at]);
        out[at] = v;
        QuantizeQ8_1Lane(v, gated_q8, at);
      } else {
        out[at] = acc / l;
      }
    }
  }
  if constexpr (kRotate) {
    __syncthreads();
    const std::uint32_t wave = i >> 5u;
    const std::uint32_t lane = i & 31u;
    if (wave < d / 128u)
      Hadamard128Shared(&rotated[wave * 128u], lane);
    __syncthreads();
    if (i < d) {
      const auto at = (static_cast<std::size_t>(t) * heads + h) * d + i;
      if constexpr (kGated) {
        const float v = Materialize(rotated[i]) * SigmoidF(gate[at]);
        out[at] = v;
        QuantizeQ8_1Lane(v, gated_q8, at);
      } else {
        out[at] = rotated[i];
      }
    }
  }
}

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm
