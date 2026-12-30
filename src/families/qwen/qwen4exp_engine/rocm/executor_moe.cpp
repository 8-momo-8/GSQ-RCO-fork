#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_layers_internal.hpp"

// Executor's mixture-of-experts layer operators: routed expert formats and
// launches, the expert epilogue, and the optional expert-statistics study.

namespace gufo::models::qwen4exp::rocm {

namespace {

/// Number of trunk layers whose expert statistics are retained for the
/// 28-layer student study.  Enabled by GUFO_REAP_STATS=<binary snapshot>.
inline constexpr std::uint32_t kReapStudyLayers = 40;

struct ReapStatsCollector {
  ReapStatsCollector() {
    const char* path = std::getenv("GUFO_REAP_STATS");
    if (path != nullptr && path[0] != '\0') {
      enabled = true;
      this->path = path;
    }
  }

  void Reserve(std::uint32_t n_experts) {
    if (!counts.empty() || n_experts == 0 || n_experts > kExpertReapMaxExperts)
      return;
    experts = n_experts;
    const std::size_t one = std::size_t{kReapStudyLayers} * n_experts;
    const std::size_t matrix =
        std::size_t{kReapStudyLayers} * n_experts * n_experts;
    counts.assign(one, 0.0);
    reap.assign(one, 0.0);
    reap_sq.assign(one, 0.0);
    rcs_sq.assign(one, 0.0);
    pair_sum.assign(matrix, 0.0);
    pair_count.assign(matrix, 0.0);
  }

  void Collect(std::uint32_t layer, const std::int32_t* ids,
               const float* weights, const void* down, bool half_rows,
               std::uint32_t slots, std::uint32_t used, std::uint32_t hidden,
               std::uint32_t num_experts, hipStream_t stream) {
    if (!enabled || layer >= kReapStudyLayers)
      return;
    std::scoped_lock lock{mutex};
    Reserve(num_experts);
    if (experts != num_experts)
      return;
    const std::size_t offset = std::size_t{layer} * experts;
    const std::size_t matrix_offset = std::size_t{layer} * experts * experts;
    if (!CollectExpertReapStats(
            ids, weights, down, half_rows, slots, used, hidden, num_experts,
            counts.data() + offset, reap.data() + offset,
            reap_sq.data() + offset, pair_sum.data() + matrix_offset,
            pair_count.data() + matrix_offset, rcs_sq.data() + offset, stream))
      return;
    const auto now = std::chrono::steady_clock::now();
    if (!have_snapshot || now - last_snapshot >= std::chrono::seconds(2)) {
      WriteSnapshot();
      last_snapshot = now;
      have_snapshot = true;
    }
  }

  void WriteSnapshot() {
    if (!enabled || experts == 0)
      return;
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr)
      return;
    static constexpr char kMagic[8] = {'G', 'U', 'F', 'O', 'R', 'A', 'P', '2'};
    const std::uint32_t layers = kReapStudyLayers;
    bool ok = std::fwrite(kMagic, 1, sizeof(kMagic), f) == sizeof(kMagic) &&
              std::fwrite(&layers, sizeof(layers), 1, f) == 1 &&
              std::fwrite(&experts, sizeof(experts), 1, f) == 1;
    auto write_all = [&](const std::vector<double>& data) {
      if (ok && !data.empty())
        ok = std::fwrite(data.data(), sizeof(double), data.size(), f) ==
             data.size();
    };
    write_all(counts);
    write_all(reap);
    write_all(reap_sq);
    write_all(pair_sum);
    write_all(pair_count);
    write_all(rcs_sq);
    ok = std::fclose(f) == 0 && ok;
    if (ok)
      std::rename(tmp.c_str(), path.c_str());
    else
      std::remove(tmp.c_str());
  }

  std::mutex mutex;
  bool enabled{false};
  std::string path;
  std::uint32_t experts{0};
  std::vector<double> counts;
  std::vector<double> reap;
  std::vector<double> reap_sq;
  std::vector<double> rcs_sq;
  std::vector<double> pair_sum;
  std::vector<double> pair_count;
  std::chrono::steady_clock::time_point last_snapshot{};
  bool have_snapshot{false};
};

ReapStatsCollector& ReapStats() {
  static ReapStatsCollector collector;
  return collector;
}

}  // namespace

namespace {
/// The expert weight formats RoutedIqF16Gemm decodes to F16 on the fly.
bool RoutedIqType(GgmlType type) {
  return type == GgmlType::kIQ2_XXS || type == GgmlType::kIQ2_XS ||
         type == GgmlType::kIQ2_S || type == GgmlType::kIQ3_XXS ||
         type == GgmlType::kIQ3_S || type == GgmlType::kIQ4_XS;
}
bool IqPairRows(GgmlType type) {
  return type == GgmlType::kIQ2_XXS || type == GgmlType::kIQ2_XS ||
         type == GgmlType::kIQ2_S || type == GgmlType::kIQ3_XXS ||
         type == GgmlType::kIQ4_XS;
}
bool IqDownRows(GgmlType type) {
  return IqPairRows(type) || type == GgmlType::kIQ3_S ||
         type == GgmlType::kIQ4_XS;
}
bool WordAligned(const void* p) {
  return reinterpret_cast<std::uintptr_t>(p) % 4 == 0;
}
WeightType IqWeightType(GgmlType type) {
  return static_cast<WeightType>(static_cast<std::uint32_t>(type));
}
}  // namespace

bool Executor::WmmaExperts(const DeviceLayer& l, std::uint32_t n_tokens) const {
  const Config& c = config();
  const GgmlType gate = l.ffn_gate_exps.type;
  const GgmlType up = l.ffn_up_exps.type;
  const GgmlType down = l.ffn_down_exps.type;
  // Q8_0 gate/up (UD-Q8_K_XL, llama.cpp's Q8_0 conversion) pair only on
  // the 128-token tiles of wide prefill (RoutedPairQ8F16Kernel).
  const bool q8_0 = (WideProjections(n_tokens) && gate == GgmlType::kQ8_0 &&
                     up == GgmlType::kQ8_0) ||
                    (prefill_phase && gate == GgmlType::kQ8_0 &&
                     up == GgmlType::kQ8_0 && down == GgmlType::kQ8_0);
  // IQ weights decode to F16 inside the routed kernels (RoutedIqF16Gemm), so
  // the GSQ-RCO builds keep their expert tensors and their prefill tiles.
  const bool iq_gate = up == gate && RoutedIqType(gate);
  // Native F16 experts stage their stored halves in the same tiles (the
  // F16 loaders in kernels_gemm.hip.cpp); no requantization either way.
  const bool f16 =
      gate == GgmlType::kF16 && up == gate && down == GgmlType::kF16;
  const bool rows_ok = ExpertMatrixRows(n_tokens);
  return rows_ok &&
         (gate == GgmlType::kQ4_K || gate == GgmlType::kQ5_K || q8_0 ||
          iq_gate || f16) &&
         up == gate &&
         (down == GgmlType::kQ5_1 || down == GgmlType::kQ4_K ||
          down == GgmlType::kQ5_K || down == GgmlType::kQ6_K ||
          down == GgmlType::kQ8_0 || RoutedIqType(down) || f16) &&
         c.hidden_size % 256 == 0 && l.ffn_gate_exps.rows % 64 == 0 &&
         (down != GgmlType::kQ6_K || l.ffn_gate_exps.rows % 256 == 0);
}

bool Executor::Int8Experts(const DeviceLayer& l) const {
  const auto q4k = [](const DeviceTensor& w) {
    return w.format_state == nullptr && w.type == GgmlType::kQ4_K &&
           w.rows % 256 == 0 && w.cols % 256 == 0;
  };
  return hidden_pass_ && prefill_phase && !gated_ready_ && !down_ready_ &&
         q4k(l.ffn_gate_exps) && q4k(l.ffn_up_exps) && q4k(l.ffn_down_exps);
}

bool Executor::FusedMoeF32(const DeviceLayer& l,
                           std::uint32_t n_tokens) const {
  const Config& c = config();
  // MoeExpertsHalf materializes F16 rows through the F16 epilogue path.
  const bool f16_experts = l.ffn_gate_exps.type == GgmlType::kF16 &&
                           l.ffn_up_exps.type == GgmlType::kF16 &&
                           l.ffn_down_exps.type == GgmlType::kF16;
  return !f16_experts && !WmmaExperts(l, n_tokens) && prefill_phase &&
         wide_mixer_ && MatrixRows(n_tokens) && c.hc_count == 4 &&
         c.hidden_size % 128 == 0 && c.hidden_size <= 3 * 4 * 256;
}

bool Executor::MoeExpertsHalf(const DeviceLayer& l, const float* x, float* out,
                              std::uint32_t n_tokens,
                              std::string* error_msg) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  const std::size_t slots = std::size_t{n_tokens} * used;
  RoutedCompact(s_.ids, s_.expert_counts, s_.routed_bounds, s_.routed_cursors,
                s_.rows_token, s_.rows_slot, n_tokens, used, c.num_experts,
                stream_);
  if (!(half_src_ == x && half_rows_ == n_tokens &&
        half_cols_ == c.hidden_size && half_stride_ == c.hidden_size &&
        !half_bf16_)) {
    NarrowActivations(x, s_.x_half, false,
                      static_cast<std::size_t>(n_tokens) * c.hidden_size,
                      stream_);
    half_src_ = x;
    half_rows_ = n_tokens;
    half_cols_ = c.hidden_size;
    half_stride_ = c.hidden_size;
    half_bf16_ = false;
  }
  const auto* x_half = static_cast<const __half*>(s_.x_half);
  const std::int32_t* tiles_ptr = s_.routed_tiles;
  std::uint32_t n_tiles = 0;
  if (ExpertMatrixRows(n_tokens)) {
    // RouteHints already built and uploaded the 128-token tile maps.
    if (WideProjections(n_tokens)) {
      n_tiles = routed_wide_tiles_;
    } else {
      tiles_ptr = s_.routed_tiles + routed_n_tiles_;
      n_tiles = routed_down_tiles_;
    }
  } else {
    // Narrow passes build no tile map (RouteHints returns early): cover
    // every expert with a fixed tile grid sized from the slot count. The
    // kernels early-out on empty buckets, and every launch argument is
    // shape-derived only, so decode graph capture stays valid.
    const std::uint32_t per_expert = static_cast<std::uint32_t>(
        std::max<std::size_t>(1, (slots + 127) / 128));
    n_tiles = c.num_experts * per_expert;
    if (n_tiles > tiles_host_capacity_) {
      AssignError(error_msg, "F16 narrow tile map overflows its staging");
      return false;
    }
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
      for (std::uint32_t j = 0; j < per_expert; ++j) {
        tiles_host_[e * per_expert + j] =
            static_cast<std::int32_t>(e | (j << 16));
      }
    }
    if (!Check(hipMemcpyAsync(s_.routed_tiles, tiles_host_,
                              n_tiles * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               "F16 narrow tile map upload", error_msg)) {
      return false;
    }
  }
  auto* up_half = reinterpret_cast<__half*>(s_.up_e);
  if (!RoutedF16GroupedGateUp(l.ffn_gate_exps.data, l.ffn_up_exps.data, x_half,
                              tiles_ptr, n_tiles, s_.routed_bounds,
                              s_.rows_token, s_.rows_slot, up_half, c.expert_ff,
                              c.hidden_size, stream_) ||
      !RoutedF16GroupedDown(l.ffn_down_exps.data, up_half, tiles_ptr, n_tiles,
                            s_.routed_bounds, s_.rows_slot, s_.rows_slot,
                            reinterpret_cast<__half*>(s_.down_e), c.hidden_size,
                            c.expert_ff, stream_)) {
    AssignError(error_msg, "F16 grouped expert GEMM failed");
    return false;
  }
  if (!JoinSide(error_msg)) {
    return false;
  }
  MoeEpilogueRows(out, n_tokens, true);
  return true;
}

bool Executor::MoeExperts(const DeviceLayer& l, const float* x, float* out,
                          std::uint32_t n_tokens,
                          std::string* error_msg) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  const std::uint32_t slots = n_tokens * used;
  // GSQ-RCO: route prologue (0), paired gate/up (1), down (2).
  const bool moe_timed = OperatorTimesEnabled();
  double moe_ms[3] = {0.0, 0.0, 0.0};
  std::chrono::steady_clock::time_point moe_mark;
  const auto moe_lap = [&](int region) {
    if (!moe_timed)
      return;
    (void)hipStreamSynchronize(stream_);
    const auto now = std::chrono::steady_clock::now();
    moe_ms[region] +=
        std::chrono::duration<double, std::milli>(now - moe_mark).count();
    moe_mark = now;
  };
  if (moe_timed) {
    (void)hipStreamSynchronize(stream_);
    moe_mark = std::chrono::steady_clock::now();
  }
  // This rank's share of each expert under TP=2; the draft block's whole.
  const std::uint32_t expert_ff = l.ffn_gate_exps.rows;
  if (!RouteHints(n_tokens, error_msg, &l)) {
    const auto index = LayerHandle(l).index();
    if (error_msg)
      *error_msg += index == ext::qwen::qwen4exp::Layer::kMtp
                        ? " (MTP layer)"
                        : " (layer " + std::to_string(index) + ")";
    return false;
  }
  // Native F16 experts take the WMMA routed tiles whenever WmmaExperts
  // accepts the pass (exact stored halves, no requantization); narrower
  // passes keep the grouped fallback, whose fabricated tile map needs no
  // RouteHints upload. Existing quantized models never take either branch.
  const bool f16_experts = l.ffn_gate_exps.type == GgmlType::kF16 &&
                           l.ffn_up_exps.type == GgmlType::kF16 &&
                           l.ffn_down_exps.type == GgmlType::kF16;
  if (f16_experts && !WmmaExperts(l, n_tokens)) {
    return MoeExpertsHalf(l, x, out, n_tokens, error_msg);
  }
  // An adapted down projection updates each unweighted (token, slot) row;
  // the epilogue weights it with the base row.
  const auto lora = LoraAt(l, kLoraRoutedDown);
  // Tiled batches take the WMMA route: assignments compacted by expert
  // into 16-row padded buckets, token rows narrowed to F16 once, then the
  // F16 matrix-core GEMM per (expert, row tile).
  const bool wmma_experts = WmmaExperts(l, n_tokens);
  if (wmma_experts) {
    RoutedCompact(s_.ids, s_.expert_counts, s_.routed_bounds, s_.routed_cursors,
                  s_.rows_token, s_.rows_slot, n_tokens, used, c.num_experts,
                  stream_);
    // The GEMMs read F16 token rows: the router's F16 GEMM (or the mix)
    // usually left them in s_.x_half already.
    PrepareHalfInput(x, n_tokens, c.hidden_size);
    const std::size_t x_stride = HalfStride(c.hidden_size);
    const auto* x_half = static_cast<const __half*>(s_.x_half);
    moe_lap(0);
    // Prefill pairs the gate/up projections and applies SwiGLU without
    // materializing the gate; decode-time batches keep separate projections.
    auto* up_half = reinterpret_cast<__half*>(s_.up_e);
    const WeightType gate_type =
        l.ffn_gate_exps.type == GgmlType::kF16    ? WeightType::kF16
        : l.ffn_gate_exps.type == GgmlType::kQ8_0 ? WeightType::kQ8_0
        : l.ffn_gate_exps.type == GgmlType::kQ5_K ? WeightType::kQ5_K
                                                  : WeightType::kQ4_K;
    // The paired rows stay in expert order for the down projection, unless an
    // adapter reads them by slot, their padded buckets outgrow the scratch, or
    // an IQ kernel reads or writes slot order.
    const bool in_place =
        routed_wide_tiles_ != 0 && !lora && expert_ff % 64 == 0 &&
        !RoutedIqType(l.ffn_gate_exps.type) &&
        !RoutedIqType(l.ffn_down_exps.type) &&
        RoutedCompactRows(slots, c.num_experts) <= std::size_t{2} * slots;
    const bool iq_prefill_pair =
        prefill_phase && routed_wide_tiles_ != 0 &&
        IqPairRows(l.ffn_gate_exps.type) &&
        WordAligned(l.ffn_gate_exps.data) && WordAligned(l.ffn_up_exps.data);
    const bool gated_ok =
        iq_prefill_pair
            ? RoutedIqGatedGemm(
                  l.ffn_gate_exps.data, l.ffn_up_exps.data,
                  IqWeightType(l.ffn_gate_exps.type), x_half, s_.routed_tiles,
                  routed_wide_tiles_, s_.routed_bounds, s_.rows_token,
                  s_.rows_slot, up_half, c.expert_ff, c.hidden_size, stream_,
                  x_stride)
        : RoutedIqType(l.ffn_gate_exps.type)
            ? RoutedIqF16Gemm(l.ffn_gate_exps.data, l.ffn_up_exps.data,
                              static_cast<int>(l.ffn_gate_exps.type), x_half,
                              used, s_.routed_tiles + routed_iq_tiles_,
                              routed_iq_n_tiles_, s_.routed_bounds,
                              s_.rows_slot, up_half, c.expert_ff, c.hidden_size,
                              stream_, x_stride)
        : routed_wide_tiles_ != 0
            ? RoutedGatedF16Gemm(
                  l.ffn_gate_exps.data, l.ffn_up_exps.data, gate_type, x_half,
                  s_.routed_tiles, routed_wide_tiles_, s_.routed_bounds,
                  s_.rows_token, in_place ? nullptr : s_.rows_slot, up_half,
                  expert_ff, c.hidden_size, stream_, x_stride)
            : (RoutedF16Gemm(l.ffn_gate_exps.data, gate_type, x_half,
                             s_.routed_tiles, routed_n_tiles_,
                             routed_tile_rows_, s_.routed_bounds, s_.rows_token,
                             s_.rows_slot, nullptr, s_.gate_e, nullptr,
                             expert_ff, c.hidden_size, stream_, x_stride) &&
               RoutedF16Gemm(l.ffn_up_exps.data, gate_type, x_half,
                             s_.routed_tiles, routed_n_tiles_,
                             routed_tile_rows_, s_.routed_bounds, s_.rows_token,
                             s_.rows_slot, s_.gate_e, nullptr, up_half,
                             expert_ff, c.hidden_size, stream_, x_stride));
    if (!gated_ok) {
      AssignError(error_msg, "routed F16 gate/up GEMM failed");
      return false;
    }
    moe_lap(1);
    const WeightType down_type =
        l.ffn_down_exps.type == GgmlType::kF16    ? WeightType::kF16
        : l.ffn_down_exps.type == GgmlType::kQ8_0 ? WeightType::kQ8_0
        : l.ffn_down_exps.type == GgmlType::kQ4_K ? WeightType::kQ4_K
        : l.ffn_down_exps.type == GgmlType::kQ5_K ? WeightType::kQ5_K
        : l.ffn_down_exps.type == GgmlType::kQ6_K ? WeightType::kQ6_K
                                                  : WeightType::kQ5_1;
    // Prefill takes the gate/up map's 128-token tiles: each wave decodes its
    // rows' weights once for up to 128 tokens.
    const bool wide_down = routed_wide_tiles_ != 0;
    // Q6_K rows take the 128-row tiles at every width (routed_down_tiles_).
    const bool q6k_down = !wide_down && down_type == WeightType::kQ6_K;
    // The down projection's rows are F16 too: the epilogue reads half the
    // bytes of the largest routed intermediate. An adapter updates them
    // packed; IQ kernels always write contiguous slot rows.
    expert_stride_ =
        wide_down && !lora && !RoutedIqType(l.ffn_down_exps.type)
            ? PaddedExpertStride()
            : c.hidden_size;
    const bool iq_prefill_down =
        prefill_phase && routed_wide_tiles_ != 0 &&
        IqDownRows(l.ffn_down_exps.type) &&
        WordAligned(l.ffn_down_exps.data) && expert_ff % 256 == 0;
    const bool down_ok =
        iq_prefill_down
            ? RoutedIqGemm(l.ffn_down_exps.data,
                           IqWeightType(l.ffn_down_exps.type), up_half,
                           s_.routed_tiles, routed_wide_tiles_,
                           s_.routed_bounds, s_.rows_slot, s_.rows_slot,
                           reinterpret_cast<__half*>(s_.down_e), c.hidden_size,
                           expert_ff, stream_)
        : RoutedIqType(l.ffn_down_exps.type)
            ? RoutedIqF16Gemm(l.ffn_down_exps.data, nullptr,
                              static_cast<int>(l.ffn_down_exps.type), up_half,
                              1, s_.routed_tiles + routed_iq_tiles_,
                              routed_iq_n_tiles_, s_.routed_bounds,
                              s_.rows_slot,
                              reinterpret_cast<__half*>(s_.down_e),
                              c.hidden_size, expert_ff, stream_)
            : RoutedF16Gemm(
                  l.ffn_down_exps.data, down_type, up_half,
                  q6k_down ? s_.routed_tiles + routed_n_tiles_
                           : s_.routed_tiles,
                  wide_down  ? routed_wide_tiles_
                  : q6k_down ? routed_down_tiles_
                             : routed_n_tiles_,
                  wide_down || q6k_down ? 128 : routed_tile_rows_,
                  s_.routed_bounds, in_place ? nullptr : s_.rows_slot,
                  s_.rows_slot, nullptr, nullptr,
                  reinterpret_cast<__half*>(s_.down_e), c.hidden_size, expert_ff,
                  stream_, 0, expert_stride_);
    if (!down_ok) {
      AssignError(error_msg, "routed F16 down GEMM failed");
      return false;
    }
    // Both GEMMs scattered their rows to (token, slot) order.
    if (lora)
      pass_lora_->AddIndexedFp16(
          *lora, up_half, s_.down_e, slots,
          {s_.ids,
           nullptr,
           nullptr,
           LoraRegime(n_tokens),
           {s_.routed_bounds, c.num_experts, s_.rows_slot}},
          stream_);
    moe_lap(2);
    if (moe_timed)
      std::fprintf(stderr, "MOE rows=%u route=%.3f gated=%.3f down=%.3f ms\n",
                   n_tokens, moe_ms[0], moe_ms[1], moe_ms[2]);
  } else if (routed_int8_tiles_ != 0) {
    // The mmq arithmetic of the branch below in tiles of up to 128 rows.
    // Every row is quantized once: a token's for all of its experts, then a
    // slot's SwiGLU. up_e holds both tables (16 KiB per token; 2.25 and 4.5).
    const auto quantized = [](std::size_t values) {
      return values / 128 * 144;
    };
    auto* x_q8 = reinterpret_cast<std::uint8_t*>(s_.up_e);
    auto* mid_q8 = x_q8 + n_tokens * quantized(c.hidden_size);
    if (qwen4exp_mmq_routed_rows(s_.ids, s_.routed_bounds, s_.rows_token,
                                 s_.rows_slot, static_cast<int>(n_tokens),
                                 static_cast<int>(c.num_experts),
                                 static_cast<int>(used), stream_) != 0 ||
        qwen4exp_mmq_quantize_rows(x, x_q8, static_cast<int>(c.hidden_size),
                                   static_cast<int>(n_tokens), stream_) != 0 ||
        !RoutedInt8Q4K(l.ffn_gate_exps.data, l.ffn_up_exps.data, x_q8,
                       s_.routed_tiles, routed_int8_tiles_, s_.routed_bounds,
                       s_.rows_token, s_.rows_slot, s_.gate_e, expert_ff,
                       c.hidden_size, routed_tile_cols_, stream_) ||
        qwen4exp_mmq_quantize_rows(s_.gate_e, mid_q8,
                                   static_cast<int>(expert_ff),
                                   static_cast<int>(slots), stream_) != 0 ||
        !RoutedInt8Q4K(l.ffn_down_exps.data, nullptr, mid_q8, s_.routed_tiles,
                       routed_int8_tiles_, s_.routed_bounds, s_.rows_slot,
                       s_.rows_slot, s_.down_e, c.hidden_size, expert_ff,
                       routed_tile_cols_, stream_)) {
      AssignError(error_msg, "routed Q4_K GEMM failed");
      return false;
    }
    if (lora)
      AddLoraSlots(*lora, s_.gate_e, s_.down_e, slots, s_.ids);
  } else if (const void* ready = ReadyQ8(x, n_tokens, c.hidden_size);
             !gated_ready_ && ready != nullptr && FusedDownInput(l) &&
             (n_tokens == 1 || OneExpertLaunch(l, n_tokens))) {
    // The gated launch also quantizes the down input, or computes both.
    const auto& g = l.ffn_gate_exps;
    const auto& d = l.ffn_down_exps;
    if (qwen4exp_mmq_moe_gated_down_vec(
            static_cast<int>(g.type), g.data, l.ffn_up_exps.data, ready, s_.ids,
            s_.gate_e, static_cast<int>(d.type), d.data, s_.down_e,
            static_cast<int>(g.rows), static_cast<int>(g.cols),
            static_cast<int>(g.experts), static_cast<int>(used),
            static_cast<int>(n_tokens),
            static_cast<std::uint32_t*>(moe_down_q8_state_), stream_) != 0) {
      AssignError(error_msg, "routed expert vector projections failed");
      return false;
    }
    if (step_reader_.active() && OneExpertLaunch(l, n_tokens)) {
      std::uint32_t units = 0;
      const std::uint32_t* taken = qwen4exp_mmq_moe_one_launch_taken(
          static_cast<const std::uint32_t*>(moe_down_q8_state_),
          static_cast<int>(n_tokens), &units);
      const std::size_t expert =
          (WeightBytes(l.ffn_gate_exps) + WeightBytes(l.ffn_up_exps) +
           WeightBytes(l.ffn_down_exps)) /
          l.ffn_gate_exps.experts;
      step_reader_.Counts(taken, units, slots * expert, false);
    }
    if (lora)
      AddLoraSlots(*lora, s_.gate_e, s_.down_e, slots, s_.ids);
  } else {
    const auto expert_bytes = [](const DeviceTensor& w) {
      return w.rows * core::QuantizedRowBytes(w.type, w.cols);
    };
    if (!gated_ready_) {
      auto* const launch = TrackLaunch();
      if (!GatedExperts(l.ffn_gate_exps, l.ffn_up_exps, x, s_.ids, s_.gate_e,
                        n_tokens, used, error_msg, launch)) {
        return false;
      }
      TrackedReads(launch, nullptr,
                   slots * (expert_bytes(l.ffn_gate_exps) +
                            expert_bytes(l.ffn_up_exps)));
    }
    // The routed gate left its masks at the start of up_e. The second
    // half has 1024 bytes per slot, enough for a 576-byte Q8_1 row.
    const auto& down = l.ffn_down_exps;
    if (!down_ready_ && !gated_ready_ && gate_groups_ &&
        down.format_state == nullptr && down.cols == 512 && down.rows == 2048 &&
        (down.type == GgmlType::kQ5_K || down.type == GgmlType::kQ6_K)) {
      if (qwen4exp_mmq_moe_down_vec_masks(
              static_cast<int>(down.type), down.data, s_.gate_e,
              s_.up_e + slots * 256, gate_groups_ + slots * kRouterDownOffset,
              s_.down_e, slots, stream_) != 0) {
        AssignError(error_msg, "grouped down projection failed");
        return false;
      }
    } else if (!down_ready_) {
      auto* const launch = TrackLaunch();
      if (!Experts(down, s_.gate_e, s_.ids, s_.down_e, slots, 1, n_tokens,
                   error_msg, launch)) {
        return false;
      }
      TrackedReads(launch, nullptr, slots * expert_bytes(down));
    }
    if (lora)
      AddLoraSlots(*lora, s_.gate_e, s_.down_e, slots, s_.ids);
  }
  // The epilogue reads the shared expert's output.
  if (!JoinSide(error_msg))
    return false;
  if (n_tokens > 1 && !capturing_) {
    if (const auto layer_index = LayerHandle(l).index();
        layer_index != ext::qwen::qwen4exp::Layer::kMtp) {
      ReapStats().Collect(layer_index, s_.ids, s_.weights, s_.down_e,
                          wmma_experts, slots, used, c.hidden_size,
                          c.num_experts, stream_);
    }
  }
  MoeEpilogueRows(out, n_tokens, wmma_experts);
  return true;
}

void Executor::MoeEpilogueRows(float* out, std::uint32_t n_tokens,
                               bool half_down) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  if (half_down) {
    // The combine that follows folds this epilogue into its own pass when
    // it takes the F16 route (Combine); otherwise it runs here.
    moe_pending_ = !KeepsOutputs() && out == s_.block_out;
    if (!moe_pending_) {
      MoeEpilogueVec4F16(reinterpret_cast<const __half*>(s_.down_e), s_.weights,
                         s_.shexp_out, s_.router + c.num_experts,
                         c.num_experts + 1, out, n_tokens, used, c.hidden_size,
                         stream_, expert_stride_);
    }
  } else if (routed_int8_tiles_ != 0 && !KeepsOutputs() &&
             MatrixRows(n_tokens) && out == s_.block_out) {
    // As above, with F32 rows.
    moe_pending_ = true;
    moe_pending_f32_ = true;
  } else if (MatrixRows(n_tokens)) {
    if (prefill_phase && wide_mixer_ && c.hc_count == 4 &&
        c.hidden_size % 128 == 0 && c.hidden_size <= 3 * 4 * 256 &&
        !KeepsOutputs() && out == s_.block_out) {
      // The combine that follows folds this epilogue into its own pass
      // (HcCombineMoeF32); it and the deferred attention update are applied
      // there.
      moe_vec_pending_ = true;
    } else {
      MoeEpilogueVec4(s_.down_e, s_.weights, s_.shexp_out,
                      s_.router + c.num_experts, c.num_experts + 1, out,
                      n_tokens, used, c.hidden_size, stream_);
    }
  } else if (!KeepsOutputs() && moe_defer_ok_ && out == s_.block_out &&
             used <= kFusedMoeEpilogueSlots) {
    // The combine that follows computes it inside the next fused mixer
    // (Combine), or launches it there.
    moe_vec_pending_ = true;
  } else {
    MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out, s_.router + c.num_experts,
                c.num_experts + 1, out, n_tokens, used, c.hidden_size, stream_);
  }
}

void Executor::PendingMoeEpilogue(std::uint32_t n_tokens) const {
  const Config& c = config();
  MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out, s_.router + c.num_experts,
              c.num_experts + 1, s_.block_out, n_tokens, c.num_experts_used,
              c.hidden_size, stream_);
}

}  // namespace gufo::models::qwen4exp::rocm
