#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_layers_internal.hpp"

// Executor's gated-delta linear attention layer (the GDN mixer): input
// projection, convolution, recurrence and output projection.

namespace gufo::models::qwen4exp::rocm {

bool Executor::DefaultLinearAttention(const DeviceLayer& l,
                                      Session::LinearState& s, const float* x,
                                      float* out, std::uint32_t n_tokens,
                                      bool speculative, std::string* error_msg,
                                      bool projections_ready,
                                      bool project_output,
                                      GdnCheckpoint checkpoint) const {
  const Config& c = config();
  const MixerHeads& heads = l.heads;
  const std::uint32_t channels = heads.SsmConvChannels();
  // GSQ-RCO: ssm_in projection and convolution (0), alpha/beta (1), the
  // gated-delta recurrence and epilogue (2), the output projection (3).
  const bool gdn_timed = OperatorTimesEnabled();
  double gdn_ms[4] = {0.0, 0.0, 0.0, 0.0};
  std::chrono::steady_clock::time_point gdn_mark;
  const auto gdn_lap = [&](int region) {
    if (!gdn_timed)
      return;
    (void)hipStreamSynchronize(stream_);
    const auto now = std::chrono::steady_clock::now();
    gdn_ms[region] +=
        std::chrono::duration<double, std::milli>(now - gdn_mark).count();
    gdn_mark = now;
  };
  const auto gdn_report = [&] {
    if (gdn_timed)
      std::fprintf(stderr,
                   "GDN rows=%u proj=%.3f ab=%.3f scan=%.3f out=%.3f ms\n",
                   n_tokens, gdn_ms[0], gdn_ms[1], gdn_ms[2], gdn_ms[3]);
  };
  if (gdn_timed) {
    (void)hipStreamSynchronize(stream_);
    gdn_mark = std::chrono::steady_clock::now();
  }
  const float* qkv = s_.qkv;
  const float* z = s_.z;
  std::uint32_t qkv_stride = channels;
  std::uint32_t z_stride = heads.SsmValueDim();
  GdnZTail tail;
  // A prepared two-bank pass already convolved from the NPU streams.
  bool convolved = projections_ready && proj_convolved_;
  proj_convolved_ = false;
  const std::uint8_t* const* z_streams = prepared_z_streams_;
  const std::uint32_t z_stream_stride = prepared_z_stream_stride_;
  const std::uint32_t z_stream_tokens = prepared_z_stream_tokens_;
  const std::uint32_t z_stream_col0 = prepared_z_stream_col0_;
  prepared_z_streams_ = nullptr;
  bool whole_done = false;
  bool in_parts = false;
  hipEvent_t z_ready = nullptr;
  // Until GatedDeltaNet queues its wait for the Z rows, every exit orders
  // the main stream after them: the side stream still writes s_.qkvz.
  struct ZJoin {
    hipStream_t stream;
    hipEvent_t event = nullptr;
    ~ZJoin() {
      if (event != nullptr)
        (void)hipStreamWaitEvent(stream, event, 0);
    }
  } z_join{stream_};
  if (!l.ssm_in.empty()) {
    // Wide prefill convolves QKV in the projection's LDS tile. The raw
    // boundary rows remain available for the rolling history update.
    if (!projections_ready && !speculative && WideProjections(n_tokens) &&
        n_tokens <= options_.max_batch && DenseF16Route(l.ssm_in, n_tokens) &&
        !HasMixerInputLora(l)) {
      PrepareHalfInput(x, n_tokens, l.ssm_in.cols);
      // Long passes run in two parts below (RecurrenceInParts), after the
      // alpha/beta GEMM.
      in_parts = n_tokens >= kRecurrencePartsMinTokens &&
                 c.MatchGeometry().has_value();
      PassCheckpoints pass_cp;
      pass_cp.count = checkpoint.count;
      for (std::uint32_t i = 0; i < checkpoint.count; ++i)
        pass_cp.tokens[i] = checkpoint.tokens[i];
      // NPU Z offload (ported from gufo-npu-ref): the NPU computes the Z
      // projection (the value-dim rows of ssm_in) while the GPU computes the
      // QKV rows and the convolution. Falls back to the GPU side-stream path
      // on any NPU failure.
      NpuGemm* npu = model_ != nullptr ? model_->npu() : nullptr;
      // NPU whole-projection offload (GUFO_NPU_WHOLE=1, ported from
      // gufo-npu-ref): odd token groups run whole on the NPU while the GPU
      // computes the even groups with the plain F16 GEMM; GatedDeltaNet then
      // convolves the QKV rows itself (convolved stays false). Whole token
      // groups only, and never with checkpoints (the fused epilogue's
      // snapshot rows are skipped). Falls back below on any failure.
      NpuWholePlan whole_plan;
      if (checkpoint.count == 0 && NpuWholeEnabled() && npu != nullptr &&
          npu->Healthy() && npu->tokens() != 0 && npu->n() != 0 &&
          !l.npu_ssm_all.empty() && l.npu_ssm_all.size() <= 12 &&
          l.npu_ssm_all.size() * npu->n() == l.ssm_in.rows &&
          l.ssm_in.cols == npu->k() &&
          PlanNpuWhole(*model_, *npu, n_tokens, npu_a_.size(), &whole_plan)) {
        const std::uint32_t groups = whole_plan.chunks;
        const std::uint32_t slices = l.npu_ssm_all.size();
        const std::uint32_t m = l.ssm_in.rows;
        const std::uint32_t k = l.ssm_in.cols;
        const std::size_t half_stride = HalfStride(k);
        // Odd chunks run on the NPU while the GPU computes the even ones
        // beside them (the planner guarantees at least two chunks).
        const auto on_npu = [](std::uint32_t g) { return (g & 1u) != 0; };
        {
          ZeroNpuPaddingRows(s_.x_half, n_tokens, whole_plan.end, k, stream_,
                             half_stride);
          bool submitted = true;
          for (std::uint32_t g = 0; g < groups && submitted; ++g) {
            if (!on_npu(g))
              continue;
            const __half* src = static_cast<const __half*>(s_.x_half) +
                                std::size_t{whole_plan.offset[g]} * half_stride;
            NpuEncodeActivations(src, half_stride, whole_plan.run[g], npu->k(),
                                 0, npu->k(), npu->Device(npu_a_[g]), stream_);
            submitted =
                npu->Submit(stream_, npu_a_[g], l.npu_ssm_all.data(),
                            npu_c_.data() + std::size_t{g} * 12,
                            static_cast<int>(slices), whole_plan.program[g]);
          }
          if (!submitted) {
            npu->MarkFailed();
          } else {
            const std::uint64_t ticket = npu->Ticket();
            const __half* x_half = static_cast<const __half*>(s_.x_half);
            bool gemm_ok = true;
            for (std::uint32_t g = 0; g < groups && gemm_ok; ++g) {
              if (on_npu(g))
                continue;
              gemm_ok = DenseF16Gemm(
                  WeightsOf(l.ssm_in), DenseRowsOf(l.ssm_in),
                  x_half + std::size_t{whole_plan.offset[g]} * half_stride,
                  s_.qkvz + std::size_t{whole_plan.offset[g]} * m,
                  whole_plan.rows[g], m, k, stream_, half_stride);
            }
            if (gemm_ok && npu->Wait(stream_, ticket)) {
              for (std::uint32_t g = 0; g < groups; ++g) {
                if (!on_npu(g))
                  continue;
                for (std::uint32_t i = 0; i < slices; ++i) {
                  NpuDecodeOutput(
                      npu->Staged(stream_, npu_c_[std::size_t{g} * 12 + i]),
                      s_.qkvz + std::size_t{whole_plan.offset[g]} * m,
                      whole_plan.run[g], npu->n(), m, i * npu->n(), false,
                      stream_);
                }
              }
              whole_done = true;
              static bool whole_log_done = false;
              if (!whole_log_done) {
                std::fprintf(
                    stderr,
                    "NPU: whole ssm_in engaged (n_tokens=%u groups=%u)\n",
                    n_tokens, groups);
                whole_log_done = true;
              }
            } else {
              npu->MarkFailed();
            }
          }
        }
      }
      NpuGroupPlan z_plan;
      bool npu_z = npu != nullptr && npu->Healthy() && !npu_a_.empty() &&
                   !l.npu_z.empty() && l.ssm_in.cols == npu->k() &&
                   PlanNpuGroups(*model_, *npu, n_tokens, scratch_rows_,
                                 npu_a_.size(), &z_plan);
      if (!whole_done && npu_z) {
        static bool z_log_done = false;
        if (!z_log_done) {
          std::fprintf(stderr,
                       "NPU: z offload engaged (n_tokens=%u groups=%u)\n",
                       n_tokens, z_plan.groups);
          z_log_done = true;
        }
        const std::uint32_t group_tokens = npu->tokens();
        const std::size_t half_stride = HalfStride(l.ssm_in.cols);
        ZeroNpuPadding(s_.x_half, z_plan, group_tokens, n_tokens, l.ssm_in.cols,
                       stream_, half_stride);
        bool submitted = true;
        for (std::uint32_t g = 0; g < z_plan.groups && submitted; ++g) {
          const __half* src =
              static_cast<const __half*>(s_.x_half) +
              static_cast<std::size_t>(g) * group_tokens * half_stride;
          NpuEncodeActivations(src, half_stride,
                               z_plan.Run(g, group_tokens), npu->k(), 0,
                               npu->k(), npu->Device(npu_a_[g]), stream_);
          submitted =
              npu->Submit(stream_, npu_a_[g], l.npu_z.data(),
                          npu_c_.data() + std::size_t{g} * 12,
                          static_cast<int>(l.npu_z.size()), z_plan.Program(g));
        }
        if (submitted) {
          // The GPU computes the QKV rows [0, channels); the NPU computes the
          // Z rows [channels, m) and decodes them into qkvz. No Z side stream.
          convolved = DenseF16SsmGemm(
              WeightsOf(l.ssm_in), DenseRowsOf(l.ssm_in),
              static_cast<const __half*>(s_.x_half), l.ssm_conv1d.f32(),
              s.conv_state, s_.qkvz, s_.conv_scratch, n_tokens, l.ssm_in.rows,
              l.ssm_in.cols, channels, c.ssm_conv_kernel, stream_, pass_cp,
              nullptr, nullptr, HalfStride(l.ssm_in.cols), channels);
          if (convolved && npu->Wait(stream_)) {
            const std::uint32_t m = l.ssm_in.rows;
            for (std::uint32_t g = 0; g < z_plan.groups; ++g) {
              for (std::size_t i = 0; i < l.npu_z.size(); ++i) {
                NpuDecodeOutput(
                    npu->Staged(stream_, npu_c_[std::size_t{g} * 12 + i]),
                    s_.qkvz + channels +
                        static_cast<std::size_t>(g) * group_tokens * m,
                    z_plan.Run(g, group_tokens), npu->n(), m,
                    static_cast<std::uint32_t>(i) * npu->n(), false, stream_);
              }
            }
            // Z lands on the main stream; GatedDeltaNet reads it in order.
          } else {
            npu->MarkFailed();
            convolved = false;
          }
        } else {
          npu->MarkFailed();
        }
      }
      if (whole_done || convolved)
        in_parts = false;
      if (!whole_done && !convolved && in_parts) {
        // The placeholder skips the one-shot projection below; the two parts
        // run their own input projection and convolution.
        convolved = true;
      }
      if (!whole_done && !convolved) {
        // The Z rows feed only the output norm: the side stream computes them
        // beside the convolution boundary, the alpha/beta GEMM and the
        // recurrence; the epilogue waits for them before it reads z. With the
        // shared-expert overlap on ROCm 10.1: pp512 1,287 -> 1,330 tok/s,
        // pp2048 and pp4096 within 1 %.
        convolved = DenseF16SsmGemm(
            WeightsOf(l.ssm_in), DenseRowsOf(l.ssm_in),
            static_cast<const __half*>(s_.x_half), l.ssm_conv1d.f32(),
            s.conv_state, s_.qkvz, s_.conv_scratch, n_tokens, l.ssm_in.rows,
            l.ssm_in.cols, channels, c.ssm_conv_kernel, stream_, pass_cp,
            side_stream_, side_start_, HalfStride(l.ssm_in.cols));
        if (convolved) {
          if (!Check(hipEventRecord(side_done_, side_stream_),
                     "side stream join", error_msg)) {
            (void)hipStreamSynchronize(side_stream_);
            return false;
          }
          z_ready = side_done_;
          z_join.event = side_done_;
        }
      }
    }
    const auto& w = l.ssm_in;
    if (project_output && PrefetchOutputEarly(w, n_tokens))
      Prefetch(n_tokens, &l.ssm_out, kPrefetchOutputBytes);
    qkv_stride = z_stride = w.rows;
    if (!projections_ready && !convolved && !whole_done) {
      // Only the epilogue needs Z. Keep a compact [QKV | Z prefix]
      // matrix, then project the remaining gates beside the recurrence.
      // No intervening stage may update either the input or the gates.
      const auto& ab = l.ssm_alpha_beta;
      const bool split =
          halo_wave32_ && default_stages_ && n_tokens >= 2 && n_tokens <= 8 &&
          !MatrixRows(n_tokens) && gdn_fused_state_ && !checkpoint.count &&
          c.ssm_conv_kernel == 4 && heads.ssm_k == 16 && heads.ssm_v == 32 &&
          heads.ssm_dim == 128 && w.rows == channels + heads.SsmValueDim() &&
          w.cols == GdnZTail::kCols && w.type == GgmlType::kQ8_0 &&
          w.native == nullptr && !w.format_state && !HasMixerInputLora(l) &&
          !ab.format_state &&
          ab.type == GgmlType::kF16 && ab.rows == 2 * heads.ssm_v &&
          ab.cols == w.cols &&
          (reinterpret_cast<std::uintptr_t>(ab.data) |
           reinterpret_cast<std::uintptr_t>(x)) %
                  16 ==
              0;
      const auto* input = split ? ReadyQ8(x, n_tokens, w.cols) : nullptr;
      if (input) {
        const auto prefix = w.rows - GdnZTail::kRows;
        const std::size_t row_bytes = core::QuantizedRowBytes(w.type, w.cols);
        auto* const launch = TrackLaunch();
        if (qwen4exp_mmq_q8_0_dense_vec_preq(w.data, nullptr, input, s_.qkvz,
                                             prefix, n_tokens, w.cols, stream_,
                                             launch)) {
          AssignError(error_msg, "Q8_0 QKV/Z prefix projection failed");
          return false;
        }
        TrackedReads(launch, w.data, prefix * row_bytes);
        qkv_stride = z_stride = prefix;
        tail = {static_cast<const std::byte*>(w.data) + prefix * row_bytes,
                input, s_.qkvz + n_tokens * prefix};
        // The recurrence beside them takes the rest.
        step_reader_.Reads(tail.weights, GdnZTail::kRows * row_bytes);
      } else if (!Dense(w, x, s_.qkvz, n_tokens, error_msg)) {
        return false;
      }
    }
    qkv = s_.qkvz;
    z = s_.qkvz + channels;
  } else if (!projections_ready) {
    if (l.ssm_qkv.format_state != nullptr || l.ssm_gate.format_state != nullptr)
        [[unlikely]] {
      const ext::qwen::qwen4exp::LinearJob jobs[] = {
          {ToTensor(l.ssm_qkv), s_.qkv}, {ToTensor(l.ssm_gate), s_.z}};
      if (!StageGroup(jobs, {x, n_tokens, 1, nullptr}, n_tokens, error_msg))
        return false;
    } else {
      Q8Input xq;
      if (!Quantize(x, n_tokens, c.hidden_size, &xq, error_msg) ||
          !Dense(l.ssm_qkv, xq, s_.qkv, error_msg) ||
          !Dense(l.ssm_gate, xq, s_.z, error_msg)) {
        return false;
      }
    }
  }
  gdn_lap(0);
  if (!projections_ready && !convolved)
    AddMixerInputs(l, x, n_tokens, LoraRegime(n_tokens));
  if (project_output && !PrefetchOutputEarly(l.ssm_in, n_tokens))
    Prefetch(
        n_tokens, &l.ssm_out,
        n_tokens == 1 || l.ssm_out.c12 ? kPrefetchOutputBytes
                                       : kPrefetchRowsOutputBytes,
        nullptr, 0,
        n_tokens == 1 && l.ssm_out.c12 ? kPrefetchBf16Blocks : kPrefetchBlocks);
  // GatedDeltaNet runs a decode pass's alpha/beta projection itself, inside
  // its fused launch where it has one.
  GdnAlphaBeta alpha_beta;
  if (!projections_ready) {
    const auto& w = l.ssm_alpha_beta;
    if (w.format_state == nullptr && !MatrixRows(n_tokens) &&
        !LoraAt(l, kLoraAlphaBeta) && w.rows == 2 * heads.ssm_v &&
        (w.type == GgmlType::kF32 || w.type == GgmlType::kF16 ||
         w.type == GgmlType::kBF16)) {
      alpha_beta = {w.data, SmallType(w.type), x, s_.alpha_beta, w.cols};
    } else {
      if (!Dense(w, x, s_.alpha_beta, n_tokens, error_msg)) {
        return false;
      }
      if (const auto site = LoraAt(l, kLoraAlphaBeta))
        pass_lora_->Add(*site, x, s_.alpha_beta, n_tokens, LoraRegime(n_tokens),
                        stream_);
    }
  }
  gdn_lap(1);
  // An adapted output projection keeps rows the update reads: F32, or
  // contiguous F16 rows (LaunchLowRankAddFp16), never only tiled Q8 rows.
  const auto lora = project_output ? LoraAt(l, kLoraMixerOut) : std::nullopt;
  // Keep the same activation precision across prefill chunk boundaries.
  // The F16 epilogue reuses the F32 output allocation. Switching this
  // projection to Q8 for a short tail changes every subsequent layer.
  // A BF16 output projection uploaded as F16 takes only the F16 epilogue.
  const bool half_ssm_out =
      l.ssm_out.f16_projection && c.MatchGeometry().has_value() &&
      l.ssm_out.rows == c.hidden_size && l.ssm_out.cols == c.SsmValueDim();
  const bool tiled = MatrixRows(n_tokens) &&
                     (l.ssm_out.type == GgmlType::kQ8_0 || half_ssm_out) &&
                     n_tokens <= options_.max_batch;
  const bool half_output = tiled && c.MatchGeometry().has_value() &&
                           l.ssm_out.rows == c.hidden_size &&
                           l.ssm_out.cols == heads.SsmValueDim();
  auto* out_half =
      half_output ? reinterpret_cast<__half*>(s_.gdn_out) : nullptr;
  // Shift successive rows off the 12 KiB pitch while retaining every half.
  // The existing F32 scratch has room for these slightly padded F16 rows.
  // Only the shapes the padded GEMM takes (DenseF16PaddedStride).
  const auto half_stride =
      half_output && !lora ? static_cast<std::uint32_t>(DenseF16PaddedStride(
                                 n_tokens, l.ssm_out.rows, l.ssm_out.cols))
                           : 0U;
  // A decode batch's output projection reads the epilogue's Q8_1 rows.
  const std::uint32_t value_dim = heads.SsmValueDim();
  const bool out_q8_1 = project_output && !tiled && !MatrixRows(n_tokens) &&
                        c.ssm_head_dim == 128 &&
                        l.ssm_out.type == GgmlType::kQ8_0 &&
                        l.ssm_out.cols == value_dim && UnpaddedQ8(value_dim);
  if (in_parts) {
    // Two parts of whole 128-token tiles, the second with the rest.
    const bool output_too = project_output && half_output && !lora;
    if (!RecurrenceInParts(l, s, output_too ? out : nullptr, n_tokens,
                           n_tokens / 256 * 128, out_half, half_stride,
                           checkpoint, error_msg))
      return false;
    if (output_too)
      return true;
  } else if (!GatedDeltaNet(
                 qkv, qkv_stride, z, z_stride, s_.alpha_beta,
                 l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(),
                 l.ssm_norm.f32(), s.conv_state, s_.conv_scratch, s_.qn,
                 s_.kn, s_.gdn_raw, s.state, s_.gdn_out,
                 tiled && !half_output && !lora ? s_.x_q8t : nullptr,
                 speculative ? s.state_snapshots : RollbackRows{},
                 speculative ? s.conv_snapshots : RollbackRows{}, n_tokens,
                 heads.ssm_k, heads.ssm_v, heads.ssm_dim, c.ssm_conv_kernel,
                 MatrixRows(n_tokens) && !speculative, convolved, c.rms_eps,
                 stream_, out_half, checkpoint, half_stride,
                 out_q8_1 ? s_.gdn_q8_1 : nullptr, z_ready,
                 n_tokens <= kVecBatch ? gdn_fused_state_ : nullptr, alpha_beta,
                 PendingFor(s), tail, z_streams, z_stream_stride,
                 z_stream_tokens, z_stream_col0)) {
    AssignError(error_msg, "DeltaNet launch failed");
    return false;
  }
  z_join.event = nullptr;  // GatedDeltaNet waited for the Z rows
  gdn_lap(2);
  if (!project_output) {
    gdn_report();
    return true;
  }
  if (half_output) {
    if (!DenseF16Gemm(WeightsOf(l.ssm_out), DenseRowsOf(l.ssm_out), out_half,
                      out, n_tokens, l.ssm_out.rows, l.ssm_out.cols, stream_,
                      half_stride)) {
      AssignError(error_msg, "SSM output F16 GEMM failed");
      return false;
    }
    if (lora) {
      pass_lora_->AddFp16(*lora, out_half, out, n_tokens, LoraRegime(n_tokens),
                          stream_);
      ++lora_half_adds_;
    }
    gdn_lap(3);
    gdn_report();
    return true;
  }
  if (tiled && !lora) {
    q8t_src_ = nullptr;
    if (!W8A8Gemm(l.ssm_out.data, s_.x_q8t, out, n_tokens, l.ssm_out.rows,
                  l.ssm_out.cols, stream_)) {
      AssignError(error_msg, "W8A8 GEMM failed");
      return false;
    }
    gdn_lap(3);
    gdn_report();
    return true;
  }
  const bool ok =
      out_q8_1 ? Dense(l.ssm_out,
                       Q8Input{s_.gdn_out, s_.gdn_q8_1, n_tokens, value_dim},
                       out, error_msg)
               : Dense(l.ssm_out, s_.gdn_out, out, n_tokens, error_msg);
  if (ok && lora)
    pass_lora_->Add(*lora, s_.gdn_out, out, n_tokens, LoraRegime(n_tokens),
                    stream_);
  gdn_lap(3);
  gdn_report();
  return ok;
}

}  // namespace gufo::models::qwen4exp::rocm
