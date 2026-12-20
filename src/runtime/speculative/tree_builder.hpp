#ifndef GUFO_RUNTIME_SPECULATIVE_TREE_BUILDER_HPP_
#define GUFO_RUNTIME_SPECULATIVE_TREE_BUILDER_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gufo::speculative {

/// Best-first draft-tree builder over a block drafter's per-position
/// candidate lattice (step 1 of tree verification; see
/// docs/internal/models/qwen4-35b-a3b/TREE_VERIFY_DESIGN.md).
///
/// The drafter proposes, per draft position, a shortlist of candidates
/// with probabilities (the selector's exact-scored masses). A linear
/// chain spends the whole node budget on the greedy path; when one
/// position is uncertain its runner-up is worth more expected accepted
/// tokens than the confident tail of the greedy path. This builder
/// spends a fixed node budget best-first by expected acceptance
/// (product of per-position probabilities along a path, positions
/// treated as conditionally independent — the selector's transition
/// lattice refines this later), guaranteeing the greedy path is always
/// included and the tree's expected accepted length is at least the
/// chain's under the same estimates.
///
/// Output is DFS-ordered with ancestor masks, ready for a tree-aware
/// verification forward. Model-generic: inputs are candidate ids and
/// probabilities only.
template<typename TokenId = std::int32_t>
class TreeBuilder {
public:
  static constexpr std::size_t kMaxNodes = 8;
  static constexpr std::size_t kMaxPositions = 7;
  static constexpr std::size_t kMaxCandidates = 32;

  struct Node {
    TokenId token{0};
    std::int32_t parent{-1};     // -1 for the anchor (root)
    std::size_t position{0};     // draft position (0 = anchor slot)
    std::uint16_t ancestors{0};  // bitmask of ancestors incl. self, DFS ids
    double path{0.0};            // probability of reaching this node (root = 1)
  };

  struct Tree {
    std::array<Node, kMaxNodes> nodes{};
    std::size_t count{0};  // includes the anchor root at index 0
    // Expected accepted drafts (excluding anchor) under the input
    // probabilities, for this tree vs the greedy chain.
    double expected_accepted{0.0};
    double chain_expected_accepted{0.0};
  };

  /// One draft position's candidates: ids with probabilities (any order;
  /// need not sum to 1 — they are renormalized over the shortlist plus
  /// the residual "none of these" mass implied by the caller).
  struct Position {
    std::array<TokenId, kMaxCandidates> ids{};
    std::array<float, kMaxCandidates> probs{};
    std::size_t count{0};
  };

  /// One draft position's parent-conditioned transitions. Each entry is a
  /// transition from `parents[j]` (the token at the previous position, or
  /// the anchor for the first position) to `ids[j]` with mass `probs[j]`.
  /// Probabilities are renormalized separately for each parent token over
  /// the entries sharing it; duplicate (parent, token) entries keep their
  /// largest mass and collapse to one transition.
  struct ConditionalPosition {
    std::array<TokenId, kMaxCandidates> parents{};
    std::array<TokenId, kMaxCandidates> ids{};
    std::array<float, kMaxCandidates> probs{};
    std::size_t count{0};
  };

  /// Builds the best-first tree over `positions` (draft positions after
  /// the anchor) within `budget` total nodes including the anchor.
  /// `anchor` is the last committed token (DFS root, position 0).
  [[nodiscard]] static Tree Build(TokenId anchor,
                                  const std::vector<Position>& positions,
                                  std::size_t budget = kMaxNodes) {
    Tree tree;
    budget = std::min(budget, kMaxNodes);
    // Renormalize each position; drop zero-probability candidates.
    struct Cand {
      TokenId id;
      double p;
    };
    std::vector<std::vector<Cand>> cand(positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
      double sum = 0.0;
      for (std::size_t j = 0; j < positions[i].count; ++j)
        sum += std::max(0.0f, positions[i].probs[j]);
      if (sum <= 0.0)
        continue;
      for (std::size_t j = 0; j < positions[i].count; ++j) {
        const double p = std::max(0.0f, positions[i].probs[j]) / sum;
        if (p > 0.0)
          cand[i].push_back(Cand{positions[i].ids[j], p});
      }
      std::sort(cand[i].begin(), cand[i].end(),
                [](const Cand& a, const Cand& b) { return a.p > b.p; });
    }

    tree.nodes[0] = Node{anchor, -1, 0, 1, 1.0};
    tree.count = 1;
    if (budget <= 1 || cand.empty())
      return Finish(tree, cand);

    // Frontier entries: (path probability, node index, next position).
    // Best-first expansion: repeatedly extend the highest-probability
    // open leaf with its best untried candidate at that leaf's next
    // position. The greedy path expands first because its leaf always
    // carries the highest product until a branch beats the tail.
    struct Leaf {
      double prob;
      std::size_t node;
      std::size_t next_pos;
      std::size_t next_cand;  // next untried candidate index at next_pos
    };
    std::vector<Leaf> open{{1.0, 0, 0, 0}};
    // Greedy chain expectation for reporting.
    {
      double run = 1.0, total = 0.0;
      for (const auto& cs : cand) {
        if (cs.empty())
          break;
        run *= cs[0].p;
        total += run;
      }
      tree.chain_expected_accepted = total;
    }
    // Score an expansion by its marginal expected-accepted contribution:
    // P(reach the leaf) x candidate probability at the leaf's next position.
    const auto score = [&cand](const Leaf& leaf) {
      if (leaf.next_pos >= cand.size() ||
          leaf.next_cand >= cand[leaf.next_pos].size()) {
        return -1.0;
      }
      return leaf.prob * cand[leaf.next_pos][leaf.next_cand].p;
    };
    while (tree.count < budget && !open.empty()) {
      std::size_t best = 0;
      double best_score = score(open[0]);
      for (std::size_t i = 1; i < open.size(); ++i) {
        const double s = score(open[i]);
        if (s > best_score) {
          best_score = s;
          best = i;
        }
      }
      if (best_score <= 0.0)
        break;
      Leaf leaf = open[best];
      open.erase(open.begin() + static_cast<std::ptrdiff_t>(best));
      if (leaf.next_pos >= cand.size() ||
          leaf.next_cand >= cand[leaf.next_pos].size()) {
        continue;  // exhausted leaf (should not usually happen)
      }
      const Cand& c = cand[leaf.next_pos][leaf.next_cand];
      Node& node = tree.nodes[tree.count];
      node.token = c.id;
      node.parent = static_cast<std::int32_t>(leaf.node);
      node.position = leaf.next_pos + 1;
      node.ancestors = static_cast<std::uint16_t>(
          tree.nodes[leaf.node].ancestors | (1u << tree.count));
      const std::size_t new_index = tree.count++;
      const double path_prob = leaf.prob * c.p;
      // The extended leaf stays open for its next position; the branching
      // alternatives at this position remain via a sibling leaf.
      open.push_back(Leaf{path_prob, new_index, leaf.next_pos + 1, 0});
      if (leaf.next_cand + 1 < cand[leaf.next_pos].size()) {
        open.push_back(
            Leaf{leaf.prob, leaf.node, leaf.next_pos, leaf.next_cand + 1});
      }
    }
    Tree ordered = DepthFirst(tree);
    return Finish(ordered, cand);
  }

  /// Builds a DFS-ordered tree over a conditional transition lattice.
  /// `positions[i]` holds transitions from a token at draft position i to a
  /// token at draft position i + 1 (the anchor is position 0). A token's
  /// outgoing distribution depends on its parent token, so siblings may
  /// carry different transitions into the next position.
  ///
  /// The greedy spine (best transition for each successive parent, starting
  /// at `anchor`) is always included first, up to the node budget, then the
  /// remaining slots are filled best-first by marginal path probability.
  /// Duplicate sibling tokens are never emitted, every node carries its path
  /// probability, and the result is reordered into DFS order with rebuilt
  /// parent ids and ancestor masks.
  [[nodiscard]] static Tree BuildConditional(
      TokenId anchor, const std::vector<ConditionalPosition>& positions,
      std::size_t budget = kMaxNodes) {
    struct Cand {
      TokenId id;
      double p;
    };
    struct Group {
      TokenId parent;
      std::vector<Cand> cands;
    };
    std::vector<std::vector<Group>> groups(positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
      const ConditionalPosition& src = positions[i];
      const std::size_t n = std::min(src.count, kMaxCandidates);
      for (std::size_t j = 0; j < n; ++j) {
        const double p = std::max(0.0f, src.probs[j]);
        if (!(p > 0.0))
          continue;
        Group* group = nullptr;
        for (auto& g : groups[i]) {
          if (g.parent == src.parents[j]) {
            group = &g;
            break;
          }
        }
        if (group == nullptr) {
          groups[i].push_back(Group{src.parents[j], {}});
          group = &groups[i].back();
        }
        Cand* duplicate = nullptr;
        for (auto& c : group->cands) {
          if (c.id == src.ids[j]) {
            duplicate = &c;
            break;
          }
        }
        if (duplicate != nullptr) {
          duplicate->p = std::max(duplicate->p, p);
        } else {
          group->cands.push_back(Cand{src.ids[j], p});
        }
      }
      // Renormalize each parent's shortlist and sort it deterministically,
      // preserving first-seen order for equal masses.
      auto& pos_groups = groups[i];
      for (auto it = pos_groups.begin(); it != pos_groups.end();) {
        double sum = 0.0;
        for (const auto& c : it->cands)
          sum += c.p;
        if (!(sum > 0.0)) {
          it = pos_groups.erase(it);
          continue;
        }
        for (auto& c : it->cands)
          c.p /= sum;
        std::stable_sort(
            it->cands.begin(), it->cands.end(),
            [](const Cand& a, const Cand& b) { return a.p > b.p; });
        ++it;
      }
    }
    const auto find_group = [](const std::vector<Group>& gs,
                               TokenId parent) -> const Group* {
      for (const auto& g : gs)
        if (g.parent == parent)
          return &g;
      return nullptr;
    };

    Tree tree;
    budget = std::min(budget, kMaxNodes);
    tree.nodes[0] = Node{anchor, -1, 0, 1, 1.0};
    tree.count = 1;
    if (budget <= 1)
      return DepthFirst(tree);

    // Deterministic greedy spine first: follow each parent's most likely
    // transition, consuming at most the whole node budget.
    double chain_total = 0.0;
    TokenId parent_token = anchor;
    std::int32_t parent_index = 0;
    for (std::size_t pos = 0; pos < groups.size() && tree.count < budget;
         ++pos) {
      const Group* group = find_group(groups[pos], parent_token);
      if (group == nullptr || group->cands.empty())
        break;
      const Cand& c = group->cands.front();
      Node node;
      node.token = c.id;
      node.parent = parent_index;
      node.position = pos + 1;
      node.path = tree.nodes[parent_index].path * c.p;
      const std::size_t index = tree.count++;
      tree.nodes[index] = node;
      chain_total += node.path;
      parent_token = c.id;
      parent_index = static_cast<std::int32_t>(index);
    }
    tree.chain_expected_accepted = chain_total;

    // Fill remaining slots best-first over every selected node's outgoing
    // transitions, skipping children already present on the greedy spine.
    while (tree.count < budget) {
      bool found = false;
      double best_score = 0.0;
      std::size_t best_parent = 0;
      std::size_t best_cand = 0;
      for (std::size_t p = 0; p < tree.count; ++p) {
        const std::size_t next_pos = tree.nodes[p].position;
        if (next_pos >= groups.size())
          continue;
        const Group* group = find_group(groups[next_pos], tree.nodes[p].token);
        if (group == nullptr)
          continue;
        for (std::size_t ci = 0; ci < group->cands.size(); ++ci) {
          const Cand& c = group->cands[ci];
          bool existing = false;
          for (std::size_t child = 1; child < tree.count; ++child) {
            if (tree.nodes[child].parent == static_cast<std::int32_t>(p) &&
                tree.nodes[child].token == c.id) {
              existing = true;
              break;
            }
          }
          if (existing)
            continue;
          const double score = tree.nodes[p].path * c.p;
          if (!(score > 0.0))
            continue;
          if (!found || score > best_score) {
            found = true;
            best_score = score;
            best_parent = p;
            best_cand = ci;
          }
        }
      }
      if (!found)
        break;
      const Node& parent = tree.nodes[best_parent];
      const Group* group = find_group(groups[parent.position], parent.token);
      const Cand& c = group->cands[best_cand];
      Node node;
      node.token = c.id;
      node.parent = static_cast<std::int32_t>(best_parent);
      node.position = parent.position + 1;
      node.path = parent.path * c.p;
      const std::size_t index = tree.count++;
      tree.nodes[index] = node;
    }

    double expected = 0.0;
    for (std::size_t i = 1; i < tree.count; ++i)
      expected += tree.nodes[i].path;
    tree.expected_accepted = expected;
    return DepthFirst(tree);
  }

private:
  /// The best-first frontier determines which nodes fit the budget, but its
  /// insertion order is not a DFS walk. Reorder the selected tree before
  /// handing it to a verifier, and rebuild parent indices and ancestor masks
  /// for the new node ids.
  static Tree DepthFirst(const Tree& input) {
    Tree output;
    output.expected_accepted = input.expected_accepted;
    output.chain_expected_accepted = input.chain_expected_accepted;
    if (input.count == 0)
      return output;

    std::array<std::size_t, kMaxNodes> order{};
    std::size_t count = 0;
    const auto visit = [&](auto&& self, std::size_t parent) -> void {
      order[count++] = parent;
      for (std::size_t i = 1; i < input.count; ++i)
        if (input.nodes[i].parent == static_cast<std::int32_t>(parent))
          self(self, i);
    };
    visit(visit, 0);
    output.count = count;

    std::array<std::int32_t, kMaxNodes> remap{};
    for (std::size_t i = 0; i < count; ++i)
      remap[order[i]] = static_cast<std::int32_t>(i);
    for (std::size_t i = 0; i < count; ++i) {
      const Node& old = input.nodes[order[i]];
      Node& node = output.nodes[i];
      node.token = old.token;
      node.position = old.position;
      node.path = old.path;
      node.parent = old.parent < 0 ? -1 : remap[old.parent];
      node.ancestors =
          node.parent < 0
              ? 1
              : static_cast<std::uint16_t>(output.nodes[node.parent].ancestors |
                                           (1u << i));
    }
    return output;
  }

  // Expected accepted drafts of a tree: sum over nodes (excluding root)
  // of P(all ancestors accepted), where a node's path probability is the
  // product of candidate probabilities along the path.
  template<typename Cands>
  static Tree Finish(Tree& tree, const Cands& cand) {
    double total = 0.0;
    if (tree.count > 0)
      tree.nodes[0].path = 1.0;
    for (std::size_t i = 1; i < tree.count; ++i) {
      double run = 1.0;
      for (std::int32_t n = static_cast<std::int32_t>(i); n > 0;
           n = tree.nodes[n].parent) {
        const std::size_t pos = tree.nodes[n].position - 1;
        double p = 0.0;
        if (pos < cand.size()) {
          for (const auto& c : cand[pos])
            if (c.id == tree.nodes[n].token)
              p = c.p;
        }
        run *= p;
      }
      tree.nodes[i].path = run;
      total += run;
    }
    tree.expected_accepted = total;
    return tree;
  }
};

}  // namespace gufo::speculative

#endif  // GUFO_RUNTIME_SPECULATIVE_TREE_BUILDER_HPP_
