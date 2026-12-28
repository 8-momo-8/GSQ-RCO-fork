#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

// Session's per-step decode bookkeeping (PendingDecode): shared by engine.cpp
// and the lookup/draft helpers in engine_lookup.cpp.

namespace gufo::models::qwen4exp {

struct Session::PendingDecode {
  std::vector<std::int32_t> chain;
  /// The step's target pass was screened (rocm::Executor::ScreenedPass).
  std::uint64_t screened_pass{0};
  /// This chain's rows of a batch's greedy predictions
  /// (Executor::BatchGreedyPredictions), or null.
  const rocm::ArgmaxCandidate* batch_predictions{nullptr};
  /// Compact sampled verification rows selected for the whole batch
  /// (Executor::BatchVerificationSelections), and their penalty offsets.
  std::vector<sampling::LogitCandidate> batch_candidates;
  std::array<std::uint32_t, 8> batch_candidate_offsets{};
  bool batch_candidates_ready{false};
  std::vector<MtpProposal> proposals;
  std::uint32_t base{0};
  bool speculative{false};
  bool sampled{false};
  bool gpu_greedy{false};
  bool gpu_verification{false};
  std::size_t width{0};
  /// The chain stops after a proposal below its gate (GateStops).
  bool gated{false};
  /// The greedy gate: kMtpAloneGateProbability for a request decoding alone.
  float gate{kMtpGateProbability};
  /// Greedy and decoding alone (the gate is kMtpAloneGateProbability).
  bool alone{false};
  float draft_confidence{1.0F};
  /// The model's survival fit when it replaces the gates, and the chain's
  /// reach under it.
  const MtpSurvival* survival{nullptr};
  bool batched{false};  ///< priced beside other requests
  float reach{1.0F};
  std::optional<sampling::SamplerState> draft_sampler;
  std::uint64_t draft_rng{0};
  MtpCandidateLogits candidates;
  std::int32_t draft{0};
  bool draft_subset{false};  ///< this cycle drafts through the subset head
  bool sampled_subset_cost{false};
  MtpBackoff backoff_mode{MtpBackoff::kDefault};
  /// Trailing chain tokens copied by prompt lookup (after the MTP drafts).
  std::uint32_t lookup{0};
  /// Trailing chain tokens drafted from deterministic grammar prefixes.
  std::uint32_t grammar_draft{0};
  /// Grammar draft row budget (identical in isolated and batched execution).
  std::size_t grammar_cap{0};
  /// An MTP session's backoff step that verifies grammar forced tokens: its
  /// kept tokens count as AR tokens toward the length controller's retry.
  bool backoff{false};
  /// Calibrated estimate that every DFlash2 draft survives, when grammar
  /// tokens follow them, and whether the last draft was the drafter's own
  /// choice rather than a grammar literal.
  float d2_chain{1.0F};
  bool d2_free_last{false};
  /// Committed index the copied tokens were taken from, or with lookup_view
  /// the index in view_tokens_.
  std::size_t lookup_start{0};
  bool lookup_view{false};
  /// The step may copy numbered prompt lines without their numbers.
  bool view{false};
  /// A sampled request whose copies have mostly been kept matches new
  /// sources as a greedy one does.
  bool copying{false};
  /// Identical copy budget in isolated and batched execution; zero on the
  /// request's first speculative step.
  std::size_t lookup_cap{0};
  std::uint32_t policy_concurrency{0};
  /// A copy-only cycle here may verify more than max_speculative() rows.
  bool wide{false};
  /// DFlash2 proposes this cycle's drafts (D2Append); their positions'
  /// top-candidate probabilities feed the acceptance calibration.
  bool d2{false};
  bool d2_proposed{false};
  std::uint32_t d2_drafts{0};
  std::array<float, Dflash2::kMaxDraft> d2_top{};
  /// The session's first row in a batched pass (DecodeBatchImpl).
  std::uint32_t batch_offset{0};
  /// PrepareDecode start, for `--speculative auto` EMA accounting.
  std::chrono::steady_clock::time_point auto_started{};
};

}  // namespace gufo::models::qwen4exp
