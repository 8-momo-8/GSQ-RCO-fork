#ifndef GUFO_RUNTIME_SPECULATIVE_SAM_LOOKUP_HPP_
#define GUFO_RUNTIME_SPECULATIVE_SAM_LOOKUP_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace gufo::speculative {

/// Suffix-automaton prompt lookup: proposals copied from the session's own
/// indexed tokens, located by the exact longest suffix of the recent
/// context occurring anywhere earlier in the indexed source.
///
/// Complement to PromptLookup (which hashes the trailing kKeyTokens and
/// examines the most recent occurrences): the automaton finds the longest
/// suffix match over the whole indexed history in one walk, so a long
/// continuation whose trailing key has many recent occurrences is still
/// found. Selection policy (minimum match, trust, wide verification) stays
/// with the caller; proposals depend only on the prefix, so rejection
/// sampling keeps the target distribution exact.
///
/// The index mirrors PromptLookup's contract: Extend() receives a growing
/// committed prefix (optionally truncated to the request start for sampled
/// requests), Step() marks request boundaries, and a history that does not
/// extend what was indexed restarts the index. Freshest occurrence per
/// equivalence class is tracked so continuations come from the latest
/// verbatim repeat.
template <typename TokenId = std::int32_t>
class SamLookup {
 public:
  struct Match {
    std::size_t start{0};   ///< source start in committed coordinates
    std::size_t length{0};  ///< matched context tokens
  };

  static constexpr std::size_t kMinMatch = 3;
  /// Tokens of recent context fed to the automaton walk.
  static constexpr std::size_t kWindow = 64;

  void Clear() {
    ClearIndex();
    request_start_ = kNoState;
  }

  bool Empty() const { return indexed_.empty(); }
  [[nodiscard]] std::size_t IndexedTokens() const { return indexed_.size(); }

  /// Same contract as PromptLookup::Step: false on a request's first step.
  [[nodiscard]] bool Step(std::size_t position) {
    if (request_start_ != kNoState) return true;
    request_start_ = position;
    return false;
  }

  void Restore() { Clear(); }

  /// Indexes committed tokens appended since the last call; see the class
  /// comment. `prompt_only` truncates the indexed source at the request
  /// start (sampled requests index only their starting context).
  void Extend(std::span<const TokenId> committed, bool prompt_only = false) {
    if (prompt_only && request_start_ != kNoState) {
      committed = committed.first(std::min(committed.size(), request_start_));
    }
    if (committed.size() < indexed_.size() ||
        (!indexed_.empty() && committed[indexed_.size() - 1] !=
                                  indexed_.back())) {
      ClearIndex();
    }
    for (std::size_t i = indexed_.size(); i < committed.size(); ++i) {
      Append(committed[i]);
    }
  }

  /// Longest suffix of (committed + tail) occurring strictly earlier in the
  /// indexed source. Zero-length match when nothing of length >= minimum
  /// matches. The continuation follows the match in the indexed source.
  [[nodiscard]] Match Find(std::span<const TokenId> committed,
                           std::span<const TokenId> tail,
                           std::size_t minimum = kMinMatch) const {
    const std::size_t context = committed.size() + tail.size();
    if (context < minimum + 1 || states_.size() <= 1 || indexed_.empty()) {
      return {};
    }
    const std::size_t window = std::min(context, kWindow);
    std::int32_t v = 0;
    std::size_t l = 0;
    for (std::size_t i = context - window; i < context; ++i) {
      const TokenId c = i < committed.size() ? committed[i]
                                             : tail[i - committed.size()];
      while (v != 0 && states_[v].next.find(c) == states_[v].next.end()) {
        v = states_[v].link;
        l = static_cast<std::size_t>(states_[v].len);
      }
      const auto it = states_[v].next.find(c);
      if (it != states_[v].next.end()) {
        v = it->second;
        ++l;
      } else {
        v = 0;
        l = 0;
      }
    }
    while (v > 0 && l >= minimum) {
      std::size_t ep = states_[v].endpos;
      if (ep >= context || ep == 0) ep = states_[v].prev_endpos;
      if (ep > 0 && ep < context && ep >= l && ep <= indexed_.size()) {
        return Match{.start = ep - l, .length = l};
      }
      v = states_[v].link;
      l = static_cast<std::size_t>(states_[v].len);
    }
    return {};
  }

 private:
  static constexpr std::size_t kNoState = static_cast<std::size_t>(-1);

  void ClearIndex() {
    states_.clear();
    states_.push_back(State{});
    indexed_.clear();
    last_ = 0;
  }

  struct State {
    std::int32_t len{0};
    std::int32_t link{-1};
    std::uint32_t endpos{0};       // 1-based end of most recent occurrence
    std::uint32_t prev_endpos{0};  // previous occurrence end (< endpos)
    std::unordered_map<TokenId, std::int32_t> next;
  };

  void Append(TokenId c) {
    const std::uint32_t pos = static_cast<std::uint32_t>(indexed_.size()) + 1;
    indexed_.push_back(c);
    const std::int32_t cur = static_cast<std::int32_t>(states_.size());
    states_.push_back(State{states_[last_].len + 1, 0, pos, 0, {}});

    std::int32_t p = last_;
    while (p != -1 && states_[p].next.find(c) == states_[p].next.end()) {
      states_[p].next[c] = cur;
      p = states_[p].link;
    }
    if (p == -1) {
      states_[cur].link = 0;
    } else {
      const std::int32_t q = states_[p].next[c];
      if (states_[p].len + 1 == states_[q].len) {
        states_[cur].link = q;
      } else {
        const std::int32_t clone = static_cast<std::int32_t>(states_.size());
        states_.push_back(states_[q]);
        states_[clone].len = states_[p].len + 1;
        // The clone inherits q's endpos set: it represents the shorter
        // substrings whose latest occurrence ends where q's did.
        while (p != -1) {
          auto it = states_[p].next.find(c);
          if (it == states_[p].next.end() || it->second != q) break;
          it->second = clone;
          p = states_[p].link;
        }
        states_[q].link = states_[cur].link = clone;
      }
    }
    for (std::int32_t u = states_[cur].link;
         u > 0 && states_[u].endpos < pos; u = states_[u].link) {
      states_[u].prev_endpos = states_[u].endpos;
      states_[u].endpos = pos;
    }
    last_ = cur;
  }

  std::vector<State> states_{{}};
  std::vector<TokenId> indexed_;
  std::int32_t last_{0};
  std::size_t request_start_{kNoState};
};

}  // namespace gufo::speculative

#endif  // GUFO_RUNTIME_SPECULATIVE_SAM_LOOKUP_HPP_
