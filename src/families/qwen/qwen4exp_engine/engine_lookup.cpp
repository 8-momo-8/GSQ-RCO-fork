#include "src/families/qwen/qwen4exp_engine/engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/memory_need.hpp>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>
#include <utility>

#include "src/families/qwen/draft_vocab/draft_vocab.hpp"
#include "src/families/qwen/qwen4exp_engine/dflash2_tree.hpp"
#include "src/families/qwen/qwen4exp_engine/engine_pending.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"

// Session's lookup, view-lookup and grammar draft candidates: appends prompt
// copies, grammar-forced tokens and DFlash2 draft chains to PendingDecode.

namespace gufo::models::qwen4exp {
namespace {

/// Single-token decimal digits of the loaded tokenizer, cached per thread for
/// the counter-aware greedy copy extension. Invalid for tokenizers that do
/// not split decimal digits into ten single tokens; the extension then stays
/// inactive and ordinary lookup is unchanged.
struct DigitTokens {
  std::array<std::int32_t, 10> id{};
  bool valid{false};
};

DigitTokens ModelDigitTokens(const Model& model) {
  struct Cache {
    const tokenization::QwenTokenizer* tokenizer{nullptr};
    std::size_t vocab{0};
    std::array<std::int32_t, 10> id{};
    bool valid{false};
  };
  static thread_local Cache cache;
  const auto& tokenizer = model.tokenizer();
  const std::size_t vocab = tokenizer.GetVocabSize();
  if (cache.tokenizer != &tokenizer || cache.vocab != vocab) {
    cache.tokenizer = &tokenizer;
    cache.vocab = vocab;
    cache.valid = true;
    for (int d = 0; d < 10; ++d) {
      const char ch = static_cast<char>('0' + d);
      const auto ids = tokenizer.Encode(std::string_view(&ch, 1),
                                        {.parse_special_tokens = false});
      if (ids.size() != 1 ||
          ids[0] > static_cast<std::uint32_t>(
                       std::numeric_limits<std::int32_t>::max())) {
        cache.valid = false;
        cache.id[d] = -1;
      } else {
        cache.id[d] = static_cast<std::int32_t>(ids[0]);
      }
    }
    for (int a = 0; a < 10 && cache.valid; ++a) {
      if (cache.id[a] < 0)
        cache.valid = false;
      for (int b = a + 1; b < 10 && cache.valid; ++b) {
        if (cache.id[a] == cache.id[b])
          cache.valid = false;
      }
    }
  }
  return {cache.id, cache.valid};
}

}  // namespace

bool Session::SkipsDraft(PendingDecode& pending) {
  if (pending.survival == nullptr)
    return false;
  const bool first = pending.chain.size() == 1;
  pending.reach *= MtpSurvivalProbability(
      *pending.survival,
      pending.sampled ? MtpHeadConfidence(pending.candidates)
                      : pending.draft_confidence,
      first);
  return !first &&
         pending.reach < (pending.batched ? pending.survival->batch_verify
                                          : pending.survival->verify);
}

bool Session::GateStops(const PendingDecode& pending) {
  if (!pending.gated)
    return false;
  if (pending.survival != nullptr)
    return pending.reach < (pending.batched ? pending.survival->batch_draft
                                            : pending.survival->draft);
  return pending.sampled
             ? pending.proposals.back().probability < MtpSampledGate()
             : pending.draft_confidence < pending.gate;
}

void Session::AppendDraft(PendingDecode& pending) {
  if (pending.sampled) {
    pending.proposals.push_back(SampleMtpProposal(
        pending.candidates, *pending.draft_sampler, &pending.draft_rng));
    pending.draft = static_cast<std::int32_t>(pending.proposals.back().token);
    pending.draft_sampler->Accept(pending.proposals.back().token);
  }
  pending.chain.push_back(pending.draft);
}

std::size_t Session::SampledLookupSourceEnd() {
  const std::uint32_t request_start = lookup_.Save().request_start;
  if (request_start == speculative::PromptLookup<>::kNoState ||
      request_start > tokens_.size()) {
    return tokens_.size();
  }
  const std::int32_t think_end = model_->ThinkEndToken();
  if (think_end < 0) {
    return request_start;
  }
  if (think_scan_request_start_ != request_start ||
      think_scan_pos_ > tokens_.size()) {
    think_scan_request_start_ = request_start;
    think_scan_pos_ = request_start;
    think_close_pos_ = std::numeric_limits<std::size_t>::max();
  }
  if (think_close_pos_ == std::numeric_limits<std::size_t>::max()) {
    for (; think_scan_pos_ < tokens_.size(); ++think_scan_pos_) {
      if (tokens_[think_scan_pos_] == think_end) {
        think_close_pos_ = think_scan_pos_;
        break;
      }
    }
  }
  if (think_close_pos_ != std::numeric_limits<std::size_t>::max() &&
      think_close_pos_ > request_start) {
    return think_close_pos_;
  }
  return request_start;
}

void Session::AppendCopied(PendingDecode& pending, std::int32_t token) {
  pending.chain.push_back(token);
  if (!pending.sampled)
    return;
  // A point-mass proposal: accepted with the target's p(token), and a
  // rejection resamples from the target with the token removed.
  MtpProposal proposal;
  proposal.ids[0] = static_cast<sampling::TokenId>(token);
  proposal.probabilities[0] = 1.0F;
  proposal.size = 1;
  proposal.token = proposal.ids[0];
  proposal.probability = 1.0F;
  pending.proposals.push_back(proposal);
}

bool Session::AppendLookup(PendingDecode& pending, bool stop_at_eos,
                           std::size_t minimum, bool require_resume,
                           bool long_match) {
  const auto cap = pending.lookup_cap;
  if (pending.chain.size() >= cap) {
    return false;
  }
  if (stop_at_eos && model_->IsStopToken(pending.chain.back())) {
    return false;
  }
  const std::size_t shortest =
      long_match || (pending.sampled && !pending.copying)
          ? speculative::PromptLookup<>::kSampledMinMatch
          : speculative::PromptLookup<>::kMinMatch;
  auto match = lookup_.Find(tokens_, pending.chain, shortest, require_resume);
  std::size_t source_indexed = lookup_.IndexedTokens();
  if (match.length == 0 && sam_enabled_ && !require_resume) {
    // Suffix-automaton fallback: longest earlier suffix over the whole
    // indexed source, under the same gate (opt-in: default-on measured
    // harmful in repetitive contexts; see EXPERIMENTS.md).
    const auto sm = sam_.Find(tokens_, pending.chain, shortest);
    if (sm.length >= shortest) {
      match = speculative::PromptLookup<>::Match{sm.start, sm.length};
      source_indexed = sam_.IndexedTokens();
    }
  }
  // A greedy copy of numbered prompt lines finds them without their numbers;
  // the longer match wins. Before any neural draft (chain = anchor), a view
  // copy only resumes one: a diff copying numbered lines marks each line,
  // and a fresh view match there displaced better MTP drafts.
  bool view = false;
  if (pending.view && !view_tokens_.empty()) {
    const auto viewed = view_lookup_.FindIn(
        std::span<const std::int32_t>(view_tokens_), tokens_, pending.chain,
        shortest, [](std::size_t) { return true; },
        require_resume || pending.chain.size() == 1);
    if (viewed.length > match.length) {
      match = viewed;
      view = true;
    }
  }
  if (view)
    return AppendViewLookup(pending, match.start, stop_at_eos, minimum);
  // Greedy counter-aware extension: extrapolate recurring incrementing
  // identifiers/line numbers from two earlier anchored occurrences. It is
  // proposal-only and reuses this function's copy budget, resume/trust
  // observation and fallback to exact lookup/DFlash/MTP; sampled lookup
  // keeps its established neural-proposal policy unchanged.
  const std::size_t history = tokens_.size();
  const std::size_t indexed = source_indexed;
  const std::size_t room = cap - pending.chain.size();
  std::vector<std::int32_t> counter;
  speculative::PromptLookup<>::Match counter_match{};
  bool counter_rewrote = false;
  bool counter_ready = false;
  if (!pending.sampled && room != 0) {
    const auto digits = ModelDigitTokens(*model_);
    if (digits.valid) {
      counter_match =
          lookup_.FindCounter(tokens_, pending.chain, minimum, long_match,
                              digits.id, room, counter, &counter_rewrote);
      counter_ready = counter_match.length != 0 && counter.size() >= minimum;
    }
  }
  const auto append_counter = [&]() {
    std::size_t count = 0;
    while (count < counter.size() && count < room) {
      const std::int32_t token = counter[count++];
      pending.chain.push_back(token);
      if (stop_at_eos && model_->IsStopToken(token))
        break;
    }
    pending.lookup = static_cast<std::uint32_t>(count);
    pending.lookup_start = counter_match.start;
    pending.lookup_view = false;
    pending.width = pending.chain.size();
    return count != 0;
  };
  if (match.length == 0) {
    return counter_ready ? append_counter() : false;
  }
  // A source that ends where the context does repeats it with period
  // context - match.start: past the committed history, the copy continues
  // from the chain and its own proposals. Within a repeated token or short
  // cycle (padding, separators) the newest, longest match is one period
  // back; capped at the history, it copied one period a cycle and never
  // reached the copy-first or wide-copy widths. A sampled request indexes
  // only its prompt, and its copies stay within that source.
  const std::size_t available = pending.sampled || indexed < history
                                    ? std::min(room, indexed - match.start)
                                    : room;
  if (available < minimum) {
    return counter_ready && counter_rewrote ? append_counter() : false;
  }
  // Greedy copies of this answer's previous line take the prompt list's next
  // entry where that line had its own (PromptLookup::Splice).
  std::vector<std::int32_t> spliced;
  const bool splice =
      !pending.sampled &&
      lookup_.Splice(
          std::span<const std::int32_t>(tokens_), match.start, room,
          [&](std::int32_t t) { return model_->IsLineBreakToken(t); },
          [&](std::int32_t t) { return model_->IsBlankToken(t); }, spliced) &&
      spliced.size() >= minimum;
  if (!splice && counter_ready && counter_rewrote)
    return append_counter();
  const std::size_t copy = splice ? spliced.size() : available;
  std::size_t count = 0;
  for (; count < copy; ++count) {
    const std::size_t at = match.start + count;
    const std::int32_t token =
        splice ? spliced[count]
               : (at < history ? tokens_[at] : pending.chain[at - history]);
    AppendCopied(pending, token);
    if (stop_at_eos && model_->IsStopToken(token)) {
      ++count;
      break;
    }
  }
  pending.lookup = static_cast<std::uint32_t>(count);
  pending.lookup_start = match.start;
  pending.lookup_view = false;
  pending.width = pending.chain.size();
  return count != 0;
}

bool Session::AppendViewLookup(PendingDecode& pending, std::size_t start,
                               bool stop_at_eos, std::size_t minimum) {
  // A copy ends with its block (at the separator) or the copy budget.
  const std::size_t room = pending.lookup_cap - pending.chain.size();
  std::size_t available = 0;
  while (available < room && start + available < view_tokens_.size() &&
         view_tokens_[start + available] >= 0)
    ++available;
  if (available < minimum || available == 0)
    return false;
  std::size_t count = 0;
  while (count < available) {
    const std::int32_t token = view_tokens_[start + count++];
    AppendCopied(pending, token);
    if (stop_at_eos && model_->IsStopToken(token))
      break;
  }
  pending.lookup = static_cast<std::uint32_t>(count);
  pending.lookup_start = start;
  pending.lookup_view = true;
  pending.width = pending.chain.size();
  return true;
}

std::size_t Session::D2GrammarRows(PendingDecode& pending,
                                   const sampling::SamplerState& sampler,
                                   std::size_t available) {
  // Grammar tokens survive only with every DFlash2 draft before them, and
  // each adds a verification row: verify them as the width policy would a
  // draft of that survival, learned from the cycles that verified grammar
  // tokens. A last draft of the drafter's own choice (ending a string or
  // picking a value) succeeds by request: code strings rarely end where
  // guessed, enum values usually do. Its estimate follows recent outcomes.
  {
    auto walk = sampler;
    for (std::uint32_t j = 0; j < pending.d2_drafts; ++j)
      walk.Accept(static_cast<sampling::TokenId>(pending.chain[j]));
    const auto forced = walk.DraftGrammarTokens(1);
    pending.d2_free_last =
        forced.empty() || static_cast<std::int32_t>(forced.front()) !=
                              pending.chain[pending.d2_drafts];
  }
  const auto& cal = pending.sampled ? d2_cal_sampled_ : D2Calibration();
  double estimate = 1, expect = 1;
  for (std::uint32_t j = 0; j < pending.d2_drafts; ++j) {
    estimate *= cal.Estimate(pending.d2_top[j]);
    expect += estimate;
  }
  pending.d2_chain = static_cast<float>(estimate);
  double survive =
      (pending.sampled ? d2_chain_cal_sampled_ : D2ChainCalibration())
          .Estimate(pending.d2_chain);
  if (pending.d2_free_last)
    survive *= (pending.sampled ? d2_free_sampled_ : d2_free_).Ratio();
  const int rows = static_cast<int>(pending.chain.size());
  const auto context = static_cast<std::uint32_t>(pending.base);
  const double verify = d2_costs_.Verify(rows, context);
  std::size_t best = 0;
  if (d2_costs_.long_run_rate()) {
    const double rate = (pending.sampled ? d2_rate_sampled_ : D2Rate()).rate();
    double best_gain = 0;
    for (std::size_t k = 1; k <= available; ++k) {
      const double gain =
          static_cast<double>(k) * survive -
          rate *
              (d2_costs_.Verify(rows + static_cast<int>(k), context) - verify);
      if (gain > best_gain) {
        best_gain = gain;
        best = k;
      }
    }
  } else {
    const double draft = d2_costs_.Draft(1);
    double best_rate = expect / (draft + verify);
    for (std::size_t k = 1; k <= available; ++k) {
      const double rate =
          (expect + static_cast<double>(k) * survive) /
          (draft + d2_costs_.Verify(rows + static_cast<int>(k), context));
      if (rate > best_rate) {
        best_rate = rate;
        best = k;
      }
    }
  }
  return best;
}

void Session::AppendForcedSpan(PendingDecode& pending,
                               const sampling::SamplerState& sampler,
                               bool stop_at_eos, std::size_t cap) {
  // A step without drafts (an autoregressive session, or MTP backing off)
  // still verifies the grammar's forced tokens after the anchor in the same
  // pass. Verification makes the choice of a one-token step at every row, a
  // sampled request's with the draw that step would make, and undoes a draw
  // that ends the span: the reply is that of one-token steps, bit for bit.
  // A sampled request with a drafter drafts these tokens in its own cycles,
  // and one that reports log probabilities keeps one-token steps.
  if (cap < 2 || !sampler.HasConstraint() ||
      (sampler.config().uses_random_sampling() &&
       (MtpEnabled() || D2Enabled() || sampler.config().logprobs))) {
    return;
  }
  pending.grammar_cap = cap;
  if (!AppendGrammarDraft(pending, sampler, stop_at_eos, 1))
    return;
  // Rows are checked on the host with the sampler's own selection.
  pending.gpu_greedy = false;
  pending.gpu_verification = false;
  pending.backoff = MtpEnabled();
  const auto rows = pending.chain.size() * model_->VocabSize();
  if (verify_logits_.size() < rows)
    verify_logits_.resize(rows);
}

bool Session::AppendGrammarDraft(PendingDecode& pending,
                                 const sampling::SamplerState& sampler,
                                 bool stop_at_eos, std::size_t minimum) {
  if (!sampler.HasConstraint() || pending.chain.empty() ||
      pending.chain.size() >= pending.grammar_cap) {
    return false;
  }
  if (stop_at_eos && model_->IsStopToken(pending.chain.back()))
    return false;
  const std::size_t room = pending.grammar_cap - pending.chain.size();
  if (room < minimum)
    return false;
  auto tentative = sampler;
  for (const auto token : pending.chain) {
    if (token < 0 ||
        !tentative.AllowsToken(static_cast<sampling::TokenId>(token))) {
      return false;
    }
    tentative.Accept(static_cast<sampling::TokenId>(token));
  }
  auto drafted = tentative.DraftGrammarTokens(room);
  if (pending.d2 && pending.d2_drafts != 0 && !drafted.empty())
    drafted.resize(D2GrammarRows(pending, sampler, drafted.size()));
  if (drafted.size() < minimum)
    return false;
  std::uint32_t count = 0;
  for (const auto token : drafted) {
    if (token >= model_->VocabSize())
      break;
    pending.chain.push_back(static_cast<std::int32_t>(token));
    if (pending.sampled) {
      MtpProposal proposal;
      proposal.ids[0] = token;
      proposal.probabilities[0] = 1.0F;
      proposal.size = 1;
      proposal.token = token;
      proposal.probability = 1.0F;
      pending.proposals.push_back(proposal);
      pending.draft_sampler->Accept(token);
    }
    ++count;
    if (stop_at_eos && model_->IsStopToken(static_cast<std::int32_t>(token)))
      break;
  }
  if (count == 0)
    return false;
  pending.grammar_draft += count;
  pending.width = pending.chain.size();
  pending.speculative = pending.chain.size() > 1;
  return true;
}

}  // namespace gufo::models::qwen4exp
