#include <algorithm>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"

// DFlash2 capture helpers: feature row count, wide-pass window planning and
// the mixed/residual feature capture called by the forward passes.

namespace gufo::models::qwen4exp::rocm {

std::size_t Executor::DflashFeatureValues() const noexcept {
  return std::size_t{d2::kFeatures} * config().hidden_size;
}

Executor::DflashWindowPlan Executor::PlanDflashWindows(
    std::uint32_t n, std::span<PrefillCheckpoint* const> checkpoints,
    std::uint32_t token_offset) {
  // windows ending at each in-range checkpoint and at the pass end, merged
  std::array<std::pair<std::uint32_t, std::uint32_t>, kMaxPassCheckpoints + 1>
      w{};
  std::size_t nw = 0;
  for (const auto* c : checkpoints) {
    if (nw >= kMaxPassCheckpoints || c->tokens < token_offset)
      continue;
    const std::uint32_t rel = c->tokens - token_offset;
    if (rel > n || (rel == 0 && token_offset != 0))
      continue;
    w[nw++] = {rel > kDflashPrefillRows ? rel - kDflashPrefillRows : 0U, rel};
  }
  w[nw++] = {n > kDflashPrefillRows ? n - kDflashPrefillRows : 0U, n};
  std::sort(w.begin(), w.begin() + nw);
  DflashWindowPlan plan;
  std::uint32_t row = 0;
  for (std::size_t i = 0; i < nw; ++i) {
    auto [lo, hi] = w[i];
    if (plan.count && lo < plan.ranges[plan.count - 1].first +
                               plan.ranges[plan.count - 1].rows -
                               token_offset) {
      auto& last = plan.ranges[plan.count - 1];
      const auto end = std::max(last.first + last.rows - token_offset, hi);
      row += end - (last.first + last.rows - token_offset);
      last.rows = end + token_offset - last.first;
      continue;
    }
    plan.ranges[plan.count++] = {lo + token_offset, hi - lo, row};
    row += hi - lo;
  }
  plan.rows = row;
  return plan;
}

void Executor::CaptureDflash(std::uint32_t il, const float* res,
                             const float* mixed, std::uint32_t n, bool wide,
                             std::span<PrefillCheckpoint* const> checkpoints,
                             const DflashWindowPlan* plan,
                             std::uint32_t first_offset) const {
  const auto& layers = options_.dflash2_layers;
  const auto it = std::find(layers.begin(), layers.end(), il);
  if (it == layers.end() || n == 0)
    return;
  DflashFeatures f;
  if (!wide) {
    f = LastDflashFeatures(false);
    f.ranges[0].rows = std::min(n, kWideRows);
  } else {
    f.data = dflash_wide_;
    const DflashWindowPlan computed =
        plan != nullptr ? *plan : PlanDflashWindows(n, checkpoints, 0);
    f.ranges = computed.ranges;
    f.count = computed.count;
  }
  const int hidden = static_cast<int>(config().hidden_size);
  const std::size_t ld = DflashFeatureValues();
  const int slot = static_cast<int>(it - layers.begin());
  for (std::uint32_t i = 0; i < f.count; ++i) {
    const int first = static_cast<int>(wide ? f.ranges[i].first - first_offset
                                            : f.ranges[i].first);
    const int rows = static_cast<int>(f.ranges[i].rows);
    _Float16* out = (wide ? dflash_wide_ : dflash_small_) +
                    std::size_t{f.ranges[i].row} * ld;
    if (options_.dflash2_mixed)
      d2::MixedFeature(stream_, hidden, mixed, first, rows, out,
                       static_cast<int>(ld), slot);
    else {
      EnsureRes32(n);
      d2::HcMean(stream_, hidden, res, first, rows, out, static_cast<int>(ld),
                 slot);
    }
  }
  dflash_last_[wide ? 1 : 0] = f;
}

}  // namespace gufo::models::qwen4exp::rocm
