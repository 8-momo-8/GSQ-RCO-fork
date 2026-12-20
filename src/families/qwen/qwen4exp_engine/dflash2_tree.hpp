// Host-side DFlash2 draft-tree construction from a proposal's candidate
// lattice. The drafter returns per-position candidate ids and 2^24-unit
// masses after Propose; TreeBuilder turns them into a DFS-ordered tree with
// ancestor masks for branch-aware target verification.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/dflash2.hpp"
#include "src/runtime/speculative/tree_builder.hpp"

namespace gufo::models::qwen4exp {

/// Builds the best-first tree over `rq`'s draft positions. `rq` must have
/// been filled by Dflash2::Propose with candidate ids/masses available.
[[nodiscard]] inline speculative::TreeBuilder<>::Tree BuildDflash2Tree(
    std::int32_t anchor, const Dflash2::Request& rq,
    std::size_t budget = speculative::TreeBuilder<>::kMaxNodes) {
  using Builder = speculative::TreeBuilder<>;
  const int n = std::clamp(rq.n, 0, Dflash2::kMaxDraft);
  const int k = std::clamp(rq.top_k, 1, Dflash2::kMaxTopK);
  std::vector<Builder::Position> positions;
  positions.reserve(static_cast<std::size_t>(n));
  for (int j = 0; j < n; ++j) {
    Builder::Position p;
    p.count = static_cast<std::size_t>(k);
    for (int c = 0; c < k; ++c) {
      p.ids[c] = rq.ids[j][c];
      p.probs[c] =
          static_cast<float>(rq.mass[j][c]) / static_cast<float>(1U << 24);
    }
    positions.push_back(p);
  }
  return Builder::Build(anchor, positions, budget);
}

/// Verification rows for a conditional draft tree, in DFS order. The root
/// row is the anchor (depth 0, parent -1); each draft node records its tree
/// depth, absolute target position, DFS parent index, ancestor bitmask
/// (including itself), and path probability from the anchor.
struct TreePlan {
  static constexpr std::size_t kMaxRows = speculative::TreeBuilder<>::kMaxNodes;

  struct Row {
    std::int32_t token{0};
    std::size_t depth{0};
    std::size_t position{0};
    std::int32_t parent{-1};
    std::uint16_t ancestors{0};
    double path{0.0};
  };

  std::array<Row, kMaxRows> rows{};
  std::size_t count{0};
  double expected_accepted{0.0};
  double chain_expected_accepted{0.0};
};

/// Maps an already-built conditional tree to verification rows.
/// `anchor_position` is the absolute target position of the anchor root; a node
/// at depth `d` gets position `anchor_position + d`.
[[nodiscard]] inline TreePlan PlanFromTree(
    const speculative::TreeBuilder<>::Tree& tree,
    std::size_t anchor_position = 0) {
  TreePlan plan;
  plan.count = std::min(tree.count, TreePlan::kMaxRows);
  plan.expected_accepted = tree.expected_accepted;
  plan.chain_expected_accepted = tree.chain_expected_accepted;
  for (std::size_t i = 0; i < plan.count; ++i) {
    const auto& node = tree.nodes[i];
    auto& row = plan.rows[i];
    row.token = node.token;
    row.depth = node.position;
    row.position = anchor_position + node.position;
    row.parent = node.parent;
    row.ancestors = node.ancestors;
    row.path = node.path;
  }
  return plan;
}

/// Builds a DFS verification plan from a conditional transition lattice.
[[nodiscard]] inline TreePlan BuildTreePlan(
    std::int32_t anchor, std::size_t anchor_position,
    const std::vector<speculative::TreeBuilder<>::ConditionalPosition>& lattice,
    std::size_t budget = speculative::TreeBuilder<>::kMaxNodes) {
  return PlanFromTree(
      speculative::TreeBuilder<>::BuildConditional(anchor, lattice, budget),
      anchor_position);
}

/// Convenience overload with the anchor at position 0.
[[nodiscard]] inline TreePlan BuildTreePlan(
    std::int32_t anchor,
    const std::vector<speculative::TreeBuilder<>::ConditionalPosition>& lattice,
    std::size_t budget = speculative::TreeBuilder<>::kMaxNodes) {
  return BuildTreePlan(anchor, 0, lattice, budget);
}

/// Builds a DFlash2 verification plan from a conditional lattice.
[[nodiscard]] inline TreePlan BuildDflash2TreePlan(
    std::int32_t anchor, std::size_t anchor_position,
    const std::vector<speculative::TreeBuilder<>::ConditionalPosition>& lattice,
    std::size_t budget = speculative::TreeBuilder<>::kMaxNodes) {
  return BuildTreePlan(anchor, anchor_position, lattice, budget);
}

[[nodiscard]] inline TreePlan BuildDflash2TreePlan(
    std::int32_t anchor,
    const std::vector<speculative::TreeBuilder<>::ConditionalPosition>& lattice,
    std::size_t budget = speculative::TreeBuilder<>::kMaxNodes) {
  return BuildTreePlan(anchor, lattice, budget);
}

}  // namespace gufo::models::qwen4exp
