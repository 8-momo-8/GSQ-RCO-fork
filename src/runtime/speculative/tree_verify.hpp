#ifndef GUFO_RUNTIME_SPECULATIVE_TREE_VERIFY_HPP_
#define GUFO_RUNTIME_SPECULATIVE_TREE_VERIFY_HPP_

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace gufo::speculative {

/// Result of a greedy verification walk over a DFS-ordered draft tree.
/// `path` holds the accepted root-to-node row indices (path.front() is the
/// anchor root when the tree is non-empty); `accepted` is path.size() - 1.
/// `tokens` holds the corresponding accepted draft tokens after the anchor.
template<typename TokenId = std::int32_t>
struct GreedyTreeWalkResult {
  std::vector<std::size_t> path;
  std::vector<TokenId> tokens;
  std::size_t accepted{0};
  bool stopped{false};
  bool has_stop_token{false};
  TokenId stop_token{};
  bool has_correction{false};
  TokenId correction{};
};

namespace detail {

/// Core greedy walk. Predictions[row] is the target's argmax token after
/// consuming that row (0 is the anchor). At each step the walk accepts the
/// child of the current row whose token equals that row's prediction, up to
/// `budget` draft tokens. A stop prediction terminates the path before that
/// token is accepted; a non-stop mismatch records the prediction as the
/// correction token and terminates the path.
template<typename Row, typename TokenId, typename IsStop>
[[nodiscard]] GreedyTreeWalkResult<TokenId> GreedyTreeWalkRows(
    std::span<const Row> rows, std::span<const TokenId> predictions,
    std::size_t budget, IsStop&& is_stop) {
  GreedyTreeWalkResult<TokenId> result;
  if (rows.empty())
    return result;
  result.path.push_back(0);
  std::size_t current = 0;
  while (result.accepted < budget) {
    if (current >= predictions.size())
      break;
    const TokenId predicted = predictions[current];
    if (is_stop(predicted)) {
      result.stopped = true;
      result.has_stop_token = true;
      result.stop_token = predicted;
      break;
    }
    std::size_t child = rows.size();
    for (std::size_t i = 1; i < rows.size(); ++i) {
      if (static_cast<std::int64_t>(rows[i].parent) !=
          static_cast<std::int64_t>(current)) {
        continue;
      }
      if (static_cast<TokenId>(rows[i].token) == predicted) {
        child = i;
        break;
      }
    }
    if (child == rows.size()) {
      result.has_correction = true;
      result.correction = predicted;
      break;
    }
    current = child;
    result.path.push_back(current);
    result.tokens.push_back(predicted);
    ++result.accepted;
  }
  return result;
}

}  // namespace detail

/// Greedy tree walk over a row range (vector, array, or span).
template<typename Rows, typename Predictions, typename IsStop>
  requires std::ranges::contiguous_range<Rows> &&
           std::ranges::contiguous_range<Predictions> &&
           std::invocable<IsStop&,
                          const std::ranges::range_value_t<Predictions>&>
[[nodiscard]] auto GreedyTreeWalk(const Rows& rows,
                                  const Predictions& predictions,
                                  std::size_t budget, IsStop&& is_stop) {
  using Row = std::ranges::range_value_t<Rows>;
  using TokenId = std::ranges::range_value_t<Predictions>;
  return detail::GreedyTreeWalkRows<Row, TokenId>(
      std::span<const Row>(rows), std::span<const TokenId>(predictions), budget,
      std::forward<IsStop>(is_stop));
}

template<typename Rows, typename Predictions>
  requires std::ranges::contiguous_range<Rows> &&
           std::ranges::contiguous_range<Predictions>
[[nodiscard]] auto GreedyTreeWalk(const Rows& rows,
                                  const Predictions& predictions,
                                  std::size_t budget) {
  using Row = std::ranges::range_value_t<Rows>;
  using TokenId = std::ranges::range_value_t<Predictions>;
  return detail::GreedyTreeWalkRows<Row, TokenId>(
      std::span<const Row>(rows), std::span<const TokenId>(predictions), budget,
      [](const TokenId&) { return false; });
}

template<typename Rows, typename Predictions, typename TokenId>
  requires std::ranges::contiguous_range<Rows> &&
           std::ranges::contiguous_range<Predictions> &&
           std::same_as<std::ranges::range_value_t<Predictions>, TokenId>
[[nodiscard]] auto GreedyTreeWalk(const Rows& rows,
                                  const Predictions& predictions,
                                  std::size_t budget, TokenId stop_token) {
  using Row = std::ranges::range_value_t<Rows>;
  return detail::GreedyTreeWalkRows<Row, TokenId>(
      std::span<const Row>(rows), std::span<const TokenId>(predictions), budget,
      [stop_token](const TokenId& token) { return token == stop_token; });
}

/// Greedy tree walk over a tree plan-like object exposing `rows` and `count`
/// (for example qwen4exp's TreePlan). Only the first `plan.count` rows are
/// visited.
template<typename Tree, typename Predictions, typename IsStop>
  requires requires(const Tree& tree) {
    tree.rows;
    tree.count;
  } && std::ranges::contiguous_range<Predictions> &&
           std::invocable<IsStop&,
                          const std::ranges::range_value_t<Predictions>&>
[[nodiscard]] auto GreedyTreeWalk(const Tree& tree,
                                  const Predictions& predictions,
                                  std::size_t budget, IsStop&& is_stop) {
  using Row = std::ranges::range_value_t<decltype(tree.rows)>;
  using TokenId = std::ranges::range_value_t<Predictions>;
  return detail::GreedyTreeWalkRows<Row, TokenId>(
      std::span<const Row>(tree.rows.data(),
                           static_cast<std::size_t>(tree.count)),
      std::span<const TokenId>(predictions), budget,
      std::forward<IsStop>(is_stop));
}

template<typename Tree, typename Predictions>
  requires requires(const Tree& tree) {
    tree.rows;
    tree.count;
  } && std::ranges::contiguous_range<Predictions>
[[nodiscard]] auto GreedyTreeWalk(const Tree& tree,
                                  const Predictions& predictions,
                                  std::size_t budget) {
  using Row = std::ranges::range_value_t<decltype(tree.rows)>;
  using TokenId = std::ranges::range_value_t<Predictions>;
  return detail::GreedyTreeWalkRows<Row, TokenId>(
      std::span<const Row>(tree.rows.data(),
                           static_cast<std::size_t>(tree.count)),
      std::span<const TokenId>(predictions), budget,
      [](const TokenId&) { return false; });
}

template<typename Tree, typename Predictions, typename TokenId>
  requires requires(const Tree& tree) {
    tree.rows;
    tree.count;
  } && std::ranges::contiguous_range<Predictions> &&
           std::same_as<std::ranges::range_value_t<Predictions>, TokenId>
[[nodiscard]] auto GreedyTreeWalk(const Tree& tree,
                                  const Predictions& predictions,
                                  std::size_t budget, TokenId stop_token) {
  using Row = std::ranges::range_value_t<decltype(tree.rows)>;
  return detail::GreedyTreeWalkRows<Row, TokenId>(
      std::span<const Row>(tree.rows.data(),
                           static_cast<std::size_t>(tree.count)),
      std::span<const TokenId>(predictions), budget,
      [stop_token](const TokenId& token) { return token == stop_token; });
}

}  // namespace gufo::speculative

#endif  // GUFO_RUNTIME_SPECULATIVE_TREE_VERIFY_HPP_
