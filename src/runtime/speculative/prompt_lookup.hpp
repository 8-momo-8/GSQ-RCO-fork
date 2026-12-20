#ifndef GUFO_CORE_SPECULATIVE_PROMPT_LOOKUP_HPP_
#define GUFO_CORE_SPECULATIVE_PROMPT_LOOKUP_HPP_

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace gufo::speculative {

/// Prompt lookup: proposals copied from the session's own committed tokens.
/// The drafter's context (committed tokens plus the cycle's chain so far)
/// ends in a key of kKeyTokens; among the most recent earlier occurrences
/// of that key, the one whose preceding tokens match the context furthest
/// back wins, and the tokens that followed it are the proposals. Greedy
/// requests require kMinMatch tokens; sampled requests require the longer
/// kSampledMinMatch. Common code syntax and field names alone poorly predict
/// their continuation at temperature and can displace useful neural drafts.
/// Sampled requests index only their starting context: earlier parts of a
/// freshly generated answer are especially poor sources for new prose/code.
/// Greedy requests can also copy repetition within their current answer.
///
/// Where the last verified copy left off, kResumeMinMatch tokens are
/// enough: output that edits a line of the text it is copying rejoins it a
/// few tokens later, and waiting for 12 fresh matching tokens would draft
/// that stretch with MTP alone. A copy that keeps fewer than half of its
/// tokens cannot enable this shorter gate: even a long matching prefix can
/// precede a different field value or a new function body. A new request
/// starts with nothing to resume.
///
/// A request's first speculative step copies nothing. Its position also
/// bounds later query matches: a shared chat wrapper or tool header must not
/// count as a long matching answer before that answer has been generated.
///
/// Proposals depend only on the prefix, so rejection sampling (with the
/// proposal as a point mass) keeps the target distribution exact.
template<typename TokenId = std::int32_t>
class PromptLookup {
public:
  static constexpr std::size_t kKeyTokens = 3;
  static constexpr std::size_t kMinMatch = 12;
  /// Sampled code and field extraction often share short syntax without
  /// sharing the continuation. Establish a longer match before resuming.
  static constexpr std::size_t kSampledMinMatch = 24;
  static constexpr std::size_t kMaxMatch = 64;
  static constexpr std::size_t kMaxCandidates = 16;
  static constexpr std::size_t kResumeMinMatch = 5;
  /// A resumed copy continues at most this far past the last copy's end,
  /// or kResumeBack tokens before it (the output repeated a few tokens).
  static constexpr std::size_t kResumeWindow = 512;
  static constexpr std::size_t kResumeBack = 8;
  /// Structured copies (Splice): a field is at least this many tokens of an
  /// earlier answer line matching a whole prompt line up to its line break.
  static constexpr std::size_t kSpliceMinField = 6;
  /// Prompt occurrences of a field's first tokens examined, and the longest
  /// list entry spliced in.
  static constexpr std::size_t kSpliceCandidates = 64;
  static constexpr std::size_t kSpliceMaxField = 64;
  /// Counter-aware copies: a numeric token run is anchored by at least
  /// kCounterMinAnchor unchanged context tokens before it and
  /// kCounterAnchorAfter unchanged template tokens after it. A strict copy
  /// (low copy trust beside DFlash2) keeps the sampled match gate instead.
  static constexpr std::size_t kCounterMinAnchor = kKeyTokens;
  static constexpr std::size_t kCounterAnchorAfter = 2;
  /// Longer numeric runs are not treated as incrementing identifiers/line
  /// numbers; parsing them stops before uint64_t overflow concerns.
  static constexpr std::size_t kCounterMaxDigits = 9;

  struct Match {
    std::size_t start{0};   ///< committed index of the first proposal
    std::size_t length{0};  ///< matched context tokens (>= kKeyTokens)
  };

  /// Copy state the index cannot rebuild from the tokens. Session snapshots
  /// carry it, so a restored session copies as the original would have and
  /// seeded sampled output replays.
  struct State {
    std::uint32_t resume{kNoState};         ///< Observe()'s resume point
    std::uint32_t request_start{kNoState};  ///< first speculative position
  };
  static constexpr std::uint32_t kNoState =
      std::numeric_limits<std::uint32_t>::max();

  void Clear() {
    ClearIndex();
    request_start_ = kNoResume;
  }

  /// Called when a request starts: nothing to resume yet.
  void BeginRequest() {
    resume_ = kNoResume;
    request_start_ = kNoResume;
  }

  /// Structured copy (greedy): an answer repeating a line template over a
  /// list in the prompt (tool calls over listed files) copies its previous
  /// line, which holds the previous entry. When the copy from `start` holds
  /// a run of kSpliceMinField+ tokens ending a prompt line (entry j), and the
  /// next prompt line starts like that line (not only blanks), `out` gets the
  /// copy with entry j + 1 in place of the run, up to `limit` tokens.
  /// Returns false with `out` empty otherwise.
  template<std::predicate<TokenId> IsBreak, std::predicate<TokenId> IsBlank>
  bool Splice(std::span<const TokenId> committed, std::size_t start,
              std::size_t limit, IsBreak is_break, IsBlank is_blank,
              std::vector<TokenId>& out) const {
    out.clear();
    if (request_start_ == kNoResume || start < request_start_ ||
        start >= committed.size() || limit <= kKeyTokens)
      return false;
    const std::size_t source_end = std::min(committed.size(), start + limit);
    for (std::size_t a = start; a + kKeyTokens <= source_end; ++a) {
      std::uint32_t end = head_.Find(Key(committed.subspan(a, kKeyTokens)));
      for (std::size_t n = 0; n < kSpliceCandidates && end != kNone;
           ++n, end = prev_[end]) {
        const std::size_t ps = end - kKeyTokens;  // prompt run start
        if (end >= request_start_ || ps == 0)
          continue;
        // Extend the run forward to the prompt line's break.
        std::size_t len = kKeyTokens;
        while (end + (len - kKeyTokens) < request_start_ &&
               a + len < committed.size() && !is_break(committed[ps + len]) &&
               committed[a + len] == committed[ps + len])
          ++len;
        const std::size_t brk = ps + len;
        if (len < kSpliceMinField || brk >= request_start_ ||
            !is_break(committed[brk]))
          continue;
        // The run's offset in its prompt line, and the next line's same span.
        // The template before the run is short: a line starting further back
        // (minified JSON, base64) is not walked.
        std::size_t line = ps;
        while (line > 0 && ps - line < kSpliceMaxField &&
               !is_break(committed[line - 1]))
          --line;
        if (line > 0 && !is_break(committed[line - 1]))
          continue;
        const std::size_t offset = ps - line, next = brk + 1;
        if (next + offset >= request_start_)
          continue;
        bool same = offset != 0, marked = false;
        for (std::size_t i = 0; i < offset && same; ++i) {
          same = committed[line + i] == committed[next + i];
          marked = marked || !is_blank(committed[line + i]);
        }
        if (!same || !marked)
          continue;
        std::size_t next_end = next + offset;
        while (next_end < request_start_ &&
               next_end - next - offset < kSpliceMaxField &&
               !is_break(committed[next_end]))
          ++next_end;
        if (next_end >= request_start_ || !is_break(committed[next_end]) ||
            next_end == next + offset)
          continue;
        // Template before the run, entry j + 1, template after the run.
        for (std::size_t i = start; i < a && out.size() < limit; ++i)
          out.push_back(committed[i]);
        for (std::size_t i = next + offset; i < next_end && out.size() < limit;
             ++i)
          out.push_back(committed[i]);
        for (std::size_t i = a + len;
             i < committed.size() && out.size() < limit; ++i)
          out.push_back(committed[i]);
        return true;
      }
    }
    return false;
  }

  /// Called once per decode step; false on a request's first step.
  [[nodiscard]] bool Step(std::size_t position) {
    if (request_start_ != kNoResume)
      return true;
    request_start_ = position;
    return false;
  }

  [[nodiscard]] State Save() const {
    return {.resume = resume_ == kNoResume
                          ? kNoState
                          : static_cast<std::uint32_t>(resume_),
            .request_start = request_start_ == kNoResume
                                 ? kNoState
                                 : static_cast<std::uint32_t>(request_start_)};
  }
  /// Whether `state` can belong to a history of `tokens` committed tokens.
  [[nodiscard]] static bool Valid(const State& state, std::size_t tokens) {
    return (state.request_start == kNoState || state.request_start <= tokens) &&
           (state.resume == kNoState || state.resume <= tokens);
  }
  /// Clears the index and adopts `state` (checked with Valid()).
  void Restore(const State& state) {
    Clear();
    resume_ = state.resume == kNoState ? kNoResume : state.resume;
    request_start_ =
        state.request_start == kNoState ? kNoResume : state.request_start;
  }

  /// Records a verified copy of `proposed` tokens from committed index
  /// `start` of which `accepted` were kept; the copied text continues at
  /// start + accepted. Only a mostly accepted copy enables short matches.
  /// After a splice the accepted tokens need not map 1:1 onto the source
  /// (entries differ in length); the resume window absorbs the offset.
  void Observe(std::size_t start, std::size_t proposed, std::size_t accepted) {
    resume_ = 2 * accepted < proposed ? kNoResume : start + accepted;
  }

  /// Indexes committed tokens appended since the last call. `committed`
  /// must extend what was indexed before (Clear() after anything else).
  /// A shorter history, or one whose last indexed token changed, restarts
  /// the index; proposals are verified anyway, so this only keeps a missed
  /// Clear() from proposing stale copies.
  void Extend(std::span<const TokenId> committed, bool prompt_only = false) {
    if (prompt_only && request_start_ != kNoResume) {
      committed = committed.first(std::min(committed.size(), request_start_));
    }
    if (committed.size() < prev_.size() ||
        (!prev_.empty() && committed[prev_.size() - 1] != last_)) {
      // BeginRequest/Step may already have established the new request's
      // boundary before its shorter restored history is indexed.
      ClearIndex();
    }
    for (std::size_t end = prev_.size(); end < committed.size(); ++end) {
      // prev_[end] chains occurrences of the key ending just before `end`.
      std::uint32_t previous = kNone;
      if (end >= kKeyTokens) {
        previous =
            head_.Exchange(Key(committed.subspan(end - kKeyTokens, kKeyTokens)),
                           static_cast<std::uint32_t>(end));
      }
      prev_.push_back(previous);
    }
    if (!prev_.empty()) {
      last_ = committed[prev_.size() - 1];
    }
    // The newest key (ending at committed.size()) has no continuation yet;
    // it is indexed once the next token commits.
  }

  /// Copies must end inside the indexed source, even when the query's
  /// committed history has grown beyond a sampled request's source boundary.
  [[nodiscard]] std::size_t IndexedTokens() const { return prev_.size(); }

  /// Counter-aware continuation (greedy extension): finds an earlier
  /// occurrence of the context before an incrementing decimal run and a
  /// still earlier occurrence one less, both anchored by unchanged context
  /// before and kCounterAnchorAfter tokens after the run, and proposes the
  /// next increment plus the latest source's continuation in `out`. A
  /// two-digit carry (19 -> 20 -> 21) is formatted through the supplied
  /// digit-token table; optional leading zeros keep their width. A context
  /// that already ends in part or all of the next number consumes that
  /// prefix and keeps only its remainder and the unchanged template, which
  /// also bridges a short repeated line whose full new number is no longer
  /// an exact source key. `strict_anchor` keeps the sampled match gate for
  /// low-trust DFlash2 copies. `out` is cleared when no proposal is made;
  /// `rewrote` reports whether an emitted token differs from the latest
  /// source continuation (a template bridge may only copy unchanged tokens).
  /// The target's exact verification remains authoritative.
  [[nodiscard]] Match FindCounter(std::span<const TokenId> committed,
                                  std::span<const TokenId> tail,
                                  std::size_t minimum, bool strict_anchor,
                                  const std::array<TokenId, 10>& digits,
                                  std::size_t limit, std::vector<TokenId>& out,
                                  bool* rewrote = nullptr) const {
    out.clear();
    if (rewrote != nullptr)
      *rewrote = false;
    const std::size_t context = committed.size() + tail.size();
    if (context < kKeyTokens || limit == 0 || minimum > limit)
      return {};
    const auto at = [&](std::size_t i) {
      return i < committed.size() ? committed[i] : tail[i - committed.size()];
    };
    const auto digit_of = [&](TokenId t) -> int {
      for (int d = 0; d < 10; ++d) {
        if (digits[d] == t)
          return d;
      }
      return -1;
    };
    // Trailing digits of the context are a generated prefix of the next
    // counter value (the anchor can be its first digit, or more).
    std::size_t consumed = 0;
    while (consumed < kCounterMaxDigits && consumed < context &&
           digit_of(at(context - 1 - consumed)) >= 0)
      ++consumed;
    if (consumed == kCounterMaxDigits && consumed < context &&
        digit_of(at(context - 1 - consumed)) >= 0)
      return {};
    const std::size_t anchor_end = context - consumed;
    if (anchor_end < kKeyTokens)
      return {};
    const std::size_t available =
        request_start_ == kNoResume
            ? context
            : context - std::min(context, request_start_);
    if (consumed > available)
      return {};
    const std::size_t anchor_available = available - consumed;
    const std::size_t required =
        strict_anchor ? kSampledMinMatch : kCounterMinAnchor;
    if (anchor_available < required)
      return {};
    const std::size_t max_anchor = std::min(kMaxMatch, anchor_available);
    TokenId key_tokens[kKeyTokens];
    for (std::size_t i = 0; i < kKeyTokens; ++i)
      key_tokens[i] = at(anchor_end - kKeyTokens + i);

    struct Candidate {
      std::size_t end{0};     ///< source continuation start
      std::size_t anchor{0};  ///< unchanged anchor tokens matched
    };
    const auto parse_candidate = [&](std::uint32_t end, Candidate& c) {
      if (end >= committed.size())
        return false;
      std::size_t len = kKeyTokens;
      while (len < max_anchor && end > len &&
             committed[end - len - 1] == at(anchor_end - len - 1))
        ++len;
      if (len < required)
        return false;
      c = {.end = end, .anchor = len};
      return true;
    };
    std::array<Candidate, kMaxCandidates> candidates{};
    std::size_t count = 0;
    std::uint32_t end = head_.Find(Key(std::span<const TokenId>(key_tokens)));
    for (std::size_t seen = 0;
         seen < kMaxCandidates && end != kNone && end < prev_.size(); ++seen) {
      const std::uint32_t next_end = prev_[end];
      Candidate candidate;
      if (count < candidates.size() && parse_candidate(end, candidate))
        candidates[count++] = candidate;
      end = next_end;
    }
    if (count < 2)
      return {};

    constexpr std::size_t kMaxFormatted = kCounterMaxDigits + 2;
    const auto format_value =
        [&](std::uint64_t value, bool padded, std::size_t width,
            std::array<TokenId, kMaxFormatted>& tokens) -> std::size_t {
      if (value == 0) {
        tokens[0] = digits[0];
        return 1;
      }
      std::array<int, kMaxFormatted> reversed{};
      std::size_t digits_count = 0;
      while (value != 0 && digits_count < reversed.size()) {
        reversed[digits_count++] = static_cast<int>(value % 10);
        value /= 10;
      }
      if (value != 0)
        return 0;
      if (padded && digits_count < width) {
        if (width > reversed.size())
          return 0;
        for (std::size_t i = digits_count; i < width; ++i)
          reversed[i] = 0;
        digits_count = width;
      }
      for (std::size_t i = 0; i < digits_count; ++i)
        tokens[i] = digits[reversed[digits_count - 1 - i]];
      return digits_count;
    };
    const auto parse_run = [&](std::size_t pos, std::uint64_t& value,
                               std::size_t& dlen, std::size_t& after,
                               bool& padded) -> bool {
      value = 0;
      dlen = 0;
      std::size_t at_pos = pos;
      while (at_pos < committed.size()) {
        const int digit = digit_of(committed[at_pos]);
        if (digit < 0)
          break;
        if (dlen >= kCounterMaxDigits)
          return false;
        value = value * 10 + static_cast<std::uint64_t>(digit);
        ++dlen;
        ++at_pos;
      }
      if (dlen == 0)
        return false;
      after = at_pos;
      padded = digit_of(committed[pos]) == 0 && dlen > 1;
      return true;
    };
    const auto anchored_after = [&](std::size_t newer_after,
                                    std::size_t older_after) {
      if (newer_after + kCounterAnchorAfter > committed.size() ||
          older_after + kCounterAnchorAfter > committed.size())
        return false;
      for (std::size_t k = 0; k < kCounterAnchorAfter; ++k) {
        if (committed[newer_after + k] != committed[older_after + k])
          return false;
      }
      return true;
    };

    for (std::size_t i = 0; i < count; ++i) {
      for (std::size_t j = i + 1; j < count; ++j) {
        out.clear();
        std::array<TokenId, kMaxFormatted> next_digits{};
        std::size_t next_count = 0;
        std::size_t new_after = 0;
        std::size_t old_after = 0;
        std::size_t start = 0;
        bool changed = false;
        bool pair = false;
        if (consumed != 0) {
          std::uint64_t new_value = 0, old_value = 0;
          std::size_t new_dlen = 0, old_dlen = 0;
          bool new_padded = false, old_padded = false;
          if (!parse_run(candidates[i].end, new_value, new_dlen, new_after,
                         new_padded) ||
              !parse_run(candidates[j].end, old_value, old_dlen, old_after,
                         old_padded) ||
              old_value == std::numeric_limits<std::uint64_t>::max() ||
              new_value != old_value + 1 ||
              !anchored_after(new_after, old_after))
            continue;
          next_count =
              format_value(new_value + 1, new_padded, new_dlen, next_digits);
          if (next_count == 0 || consumed > next_count)
            continue;
          bool matches = true;
          for (std::size_t k = 0; k < consumed; ++k) {
            if (at(anchor_end + k) != next_digits[k]) {
              matches = false;
              break;
            }
          }
          if (!matches)
            continue;
          for (std::size_t k = consumed; k < next_count && out.size() < limit;
               ++k) {
            out.push_back(next_digits[k]);
            if (k >= new_dlen ||
                committed[candidates[i].end + k] != next_digits[k])
              changed = true;
          }
          start = candidates[i].end + std::min(consumed, new_dlen);
          pair = true;
        } else {
          // The context ends before the incrementing run: the newer and older
          // occurrences share an unchanged template up to the run (a line end
          // before the next numbered line, or any anchored literal before the
          // next identifier).
          std::size_t new_pos = candidates[i].end;
          std::size_t old_pos = candidates[j].end;
          for (std::size_t scan = 0;
               scan < kMaxMatch && new_pos < committed.size() &&
               old_pos < committed.size();
               ++scan) {
            const bool new_digit = digit_of(committed[new_pos]) >= 0;
            const bool old_digit = digit_of(committed[old_pos]) >= 0;
            if (new_digit && old_digit) {
              std::uint64_t new_value = 0, old_value = 0;
              std::size_t new_dlen = 0, old_dlen = 0;
              std::size_t new_run_after = 0, old_run_after = 0;
              bool new_padded = false, old_padded = false;
              if (!parse_run(new_pos, new_value, new_dlen, new_run_after,
                             new_padded) ||
                  !parse_run(old_pos, old_value, old_dlen, old_run_after,
                             old_padded))
                break;
              if (new_value == old_value && new_dlen == old_dlen) {
                bool same = true;
                for (std::size_t k = 0; k < new_dlen; ++k) {
                  if (committed[new_pos + k] != committed[old_pos + k]) {
                    same = false;
                    break;
                  }
                }
                if (!same)
                  break;
                new_pos = new_run_after;
                old_pos = old_run_after;
                continue;
              }
              if (old_value == std::numeric_limits<std::uint64_t>::max() ||
                  new_value != old_value + 1 ||
                  !anchored_after(new_run_after, old_run_after))
                break;
              next_count = format_value(new_value + 1, new_padded, new_dlen,
                                        next_digits);
              if (next_count == 0)
                break;
              for (std::size_t p = candidates[i].end;
                   p < new_pos && out.size() < limit; ++p)
                out.push_back(committed[p]);
              for (std::size_t k = 0; k < next_count && out.size() < limit;
                   ++k) {
                out.push_back(next_digits[k]);
                if (k >= new_dlen || committed[new_pos + k] != next_digits[k])
                  changed = true;
              }
              new_after = new_run_after;
              old_after = old_run_after;
              start = candidates[i].end;
              pair = true;
              break;
            }
            if (committed[new_pos] == committed[old_pos]) {
              ++new_pos;
              ++old_pos;
              continue;
            }
            break;
          }
          if (!pair)
            continue;
        }
        // Continue with the latest occurrence's template; a later incrementing
        // run is rewritten while both occurrences remain aligned and anchored.
        // Anything else copies the latest source, as the ordinary lookup
        // would.
        std::size_t new_cur = new_after;
        std::size_t old_cur = old_after;
        while (out.size() < limit && new_cur < committed.size()) {
          const bool new_digit = digit_of(committed[new_cur]) >= 0;
          const bool old_digit =
              old_cur < committed.size() && digit_of(committed[old_cur]) >= 0;
          if (new_digit && old_digit) {
            std::uint64_t new_value = 0, old_value = 0;
            std::size_t new_dlen = 0, old_dlen = 0;
            std::size_t new_run_after = 0, old_run_after = 0;
            bool new_padded = false, old_padded = false;
            if (parse_run(new_cur, new_value, new_dlen, new_run_after,
                          new_padded) &&
                parse_run(old_cur, old_value, old_dlen, old_run_after,
                          old_padded)) {
              if (new_value == old_value) {
                for (std::size_t p = new_cur;
                     p < new_run_after && out.size() < limit; ++p)
                  out.push_back(committed[p]);
                new_cur = new_run_after;
                old_cur = old_run_after;
                continue;
              }
              if (old_value != std::numeric_limits<std::uint64_t>::max() &&
                  new_value == old_value + 1 &&
                  anchored_after(new_run_after, old_run_after)) {
                std::array<TokenId, kMaxFormatted> run_digits{};
                const std::size_t run_count = format_value(
                    new_value + 1, new_padded, new_dlen, run_digits);
                if (run_count != 0) {
                  for (std::size_t k = 0; k < run_count && out.size() < limit;
                       ++k) {
                    out.push_back(run_digits[k]);
                    if (k >= new_dlen ||
                        committed[new_cur + k] != run_digits[k])
                      changed = true;
                  }
                  new_cur = new_run_after;
                  old_cur = old_run_after;
                  continue;
                }
              }
            }
          }
          if (old_cur < committed.size() &&
              committed[new_cur] == committed[old_cur]) {
            out.push_back(committed[new_cur]);
            ++new_cur;
            ++old_cur;
            continue;
          }
          while (out.size() < limit && new_cur < committed.size())
            out.push_back(committed[new_cur++]);
          break;
        }
        if (out.size() < minimum)
          continue;
        if (rewrote != nullptr)
          *rewrote = changed;
        return {.start = start, .length = candidates[i].anchor};
      }
    }
    out.clear();
    return {};
  }

  /// Best match for the context `committed` + `tail` among the indexed
  /// committed tokens, or a zero-length match. `tail` holds the uncommitted
  /// chain (anchor and drafts); `committed` must extend the indexed prefix.
  [[nodiscard]] Match Find(std::span<const TokenId> committed,
                           std::span<const TokenId> tail,
                           std::size_t minimum = kMinMatch,
                           bool require_resume = false) const {
    return Find(
        committed, tail, minimum, [](std::size_t) { return true; },
        require_resume);
  }

  /// A backend may reject a source whose continuation crosses message framing.
  /// Keep searching earlier matches instead of repeatedly proposing the same
  /// rejected boundary. The ordinary Flash-Next policy accepts every source.
  template<std::predicate<std::size_t> AcceptSource>
  [[nodiscard]] Match Find(std::span<const TokenId> committed,
                           std::span<const TokenId> tail, std::size_t minimum,
                           AcceptSource accept_source,
                           bool require_resume = false) const {
    return FindIn(committed, committed, tail, minimum, accept_source,
                  require_resume);
  }

  /// Find with the indexed tokens in `source` instead of the context's own
  /// committed history: a view of the context, such as its numbered lines
  /// without their numbers (StripNumberedLines).
  template<std::predicate<std::size_t> AcceptSource>
  [[nodiscard]] Match FindIn(std::span<const TokenId> source,
                             std::span<const TokenId> committed,
                             std::span<const TokenId> tail, std::size_t minimum,
                             AcceptSource accept_source,
                             bool require_resume = false) const {
    const std::size_t context = committed.size() + tail.size();
    const std::size_t available =
        request_start_ == kNoResume
            ? context
            : context - std::min(context, request_start_);
    const std::size_t max_match = std::min(kMaxMatch, available);
    if (max_match < kKeyTokens ||
        (require_resume && (resume_ == kNoResume || max_match < minimum))) {
      return {};
    }
    const auto at = [&](std::size_t i) {
      return i < committed.size() ? committed[i] : tail[i - committed.size()];
    };
    TokenId key_tokens[kKeyTokens];
    for (std::size_t i = 0; i < kKeyTokens; ++i) {
      key_tokens[i] = at(context - kKeyTokens + i);
    }
    Match best{};
    std::uint32_t end = head_.Find(Key(std::span<const TokenId>(key_tokens)));
    for (std::size_t n = 0; n < kMaxCandidates && end != kNone;
         ++n, end = prev_[end]) {
      std::size_t length = kKeyTokens;
      while (length < max_match && end > length &&
             source[end - length - 1] == at(context - length - 1)) {
        ++length;
      }
      const bool resumes = resume_ != kNoResume &&
                           end + kResumeBack >= resume_ &&
                           end <= resume_ + kResumeWindow;
      const bool allowed =
          require_resume
              ? resumes && length >= minimum
              : length >= minimum || (resumes && length >= kResumeMinMatch);
      if (end < prev_.size() && length > best.length && allowed &&
          accept_source(end)) {
        best = {end, length};
      }
    }
    return best;
  }

private:
  void ClearIndex() {
    head_.Clear();
    prev_.clear();
    resume_ = kNoResume;
  }

  static constexpr std::uint32_t kNone =
      std::numeric_limits<std::uint32_t>::max();
  static constexpr std::size_t kNoResume =
      std::numeric_limits<std::size_t>::max();

  /// Key -> end of its most recent occurrence: open addressing with linear
  /// probing, at most half full. Clear() keeps the capacity, so a session
  /// re-indexing after a restore allocates nothing.
  class Heads {
  public:
    /// Sets `key` to `value` and returns its previous value, or kNone.
    std::uint32_t Exchange(std::uint64_t key, std::uint32_t value) {
      if (2 * (size_ + 1) > keys_.size()) {
        Grow();
      }
      std::size_t i = Slot(key);
      while (keys_[i] != kEmpty && keys_[i] != key) {
        i = (i + 1) & (keys_.size() - 1);
      }
      if (keys_[i] == kEmpty) {
        keys_[i] = key;
        ++size_;
        values_[i] = value;
        return kNone;
      }
      const std::uint32_t previous = values_[i];
      values_[i] = value;
      return previous;
    }

    [[nodiscard]] std::uint32_t Find(std::uint64_t key) const {
      if (size_ == 0) {
        return kNone;
      }
      for (std::size_t i = Slot(key);; i = (i + 1) & (keys_.size() - 1)) {
        if (keys_[i] == key) {
          return values_[i];
        }
        if (keys_[i] == kEmpty) {
          return kNone;
        }
      }
    }

    void Clear() {
      if (size_ != 0) {
        std::fill(keys_.begin(), keys_.end(), kEmpty);
        size_ = 0;
      }
    }

  private:
    /// Keys use 63 bits (three 21-bit ids), so all ones is never a key.
    static constexpr std::uint64_t kEmpty = ~std::uint64_t{0};

    [[nodiscard]] std::size_t Slot(std::uint64_t key) const {
      // Fibonacci hashing: the multiply's top bits index the table.
      return static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ULL) >> shift_);
    }

    void Grow() {
      const std::size_t capacity = keys_.empty() ? 1024 : 2 * keys_.size();
      std::vector<std::uint64_t> keys(capacity, kEmpty);
      std::vector<std::uint32_t> values(capacity);
      keys.swap(keys_);
      values.swap(values_);
      shift_ = 64;
      for (std::size_t c = capacity; c > 1; c >>= 1) {
        --shift_;
      }
      size_ = 0;
      for (std::size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] != kEmpty) {
          std::size_t j = Slot(keys[i]);
          while (keys_[j] != kEmpty) {
            j = (j + 1) & (keys_.size() - 1);
          }
          keys_[j] = keys[i];
          values_[j] = values[i];
          ++size_;
        }
      }
    }

    std::vector<std::uint64_t> keys_;
    std::vector<std::uint32_t> values_;
    std::size_t size_{0};
    unsigned shift_{64};
  };

  /// Token ids fit in 21 bits (vocabularies up to 2M), so a key packs
  /// exactly: equal keys are equal token triples.
  static std::uint64_t Key(std::span<const TokenId> tokens) {
    std::uint64_t key = 0;
    for (const auto t : tokens) {
      key = (key << 21) |
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(t)) &
             0x1FFFFF);
    }
    return key;
  }

  Heads head_;
  std::vector<std::uint32_t> prev_;
  TokenId last_{0};                ///< committed[prev_.size() - 1] when indexed
  std::size_t resume_{kNoResume};  ///< where the last copy's source continues
  std::size_t request_start_{kNoResume};
};

}  // namespace gufo::speculative

#endif  // GUFO_CORE_SPECULATIVE_PROMPT_LOOKUP_HPP_
