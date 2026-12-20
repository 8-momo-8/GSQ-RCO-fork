// Host-only checks for DFlash2 candidate-lattice -> DFS tree conversion.
#include "src/families/qwen/qwen4exp_engine/dflash2_tree.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

#include "src/runtime/speculative/tree_verify.hpp"

namespace {
using gufo::models::qwen4exp::BuildDflash2Tree;
using gufo::models::qwen4exp::BuildTreePlan;
using gufo::models::qwen4exp::Dflash2;
using gufo::models::qwen4exp::TreePlan;
using gufo::speculative::TreeBuilder;
int failures = 0;

TreeBuilder<>::ConditionalPosition CPos(std::vector<int> parents,
                                        std::vector<int> ids,
                                        std::vector<float> ps) {
  TreeBuilder<>::ConditionalPosition p;
  p.count = ids.size();
  for (std::size_t i = 0; i < ids.size(); ++i) {
    p.parents[i] = parents[i];
    p.ids[i] = ids[i];
    p.probs[i] = ps[i];
  }
  return p;
}

void Expect(bool ok, std::string_view what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}
}  // namespace

int main() {
  Dflash2::Request rq;
  rq.n = 4;
  rq.top_k = 4;
  // Position 0 uncertain, later positions confident: the tree should branch
  // at position 0 rather than spend all nodes on the decaying tail.
  const int ids[4][4] = {
      {10, 11, 12, 13}, {20, 21, 22, 23}, {30, 31, 32, 33}, {40, 41, 42, 43}};
  const float probs[4][4] = {{0.45f, 0.35f, 0.15f, 0.05f},
                             {0.7f, 0.2f, 0.05f, 0.05f},
                             {0.1f, 0.3f, 0.4f, 0.2f},
                             {0.5f, 0.3f, 0.1f, 0.1f}};
  for (int j = 0; j < rq.n; ++j) {
    for (int c = 0; c < rq.top_k; ++c) {
      rq.ids[j][c] = ids[j][c];
      rq.mass[j][c] =
          static_cast<std::uint32_t>(std::lround(probs[j][c] * (1U << 24)));
    }
  }
  const auto tree = BuildDflash2Tree(7, rq);
  Expect(tree.count == 8, "8-node budget used");
  Expect(tree.nodes[0].token == 7 && tree.nodes[0].parent == -1, "anchor root");
  Expect(tree.expected_accepted > tree.chain_expected_accepted,
         "tree improves expected accepted over chain");
  for (std::size_t i = 1; i < tree.count; ++i) {
    const auto& nd = tree.nodes[i];
    Expect(nd.parent >= 0 && static_cast<std::size_t>(nd.parent) < i,
           "DFS parent before child");
    Expect((nd.ancestors & (1U << i)) != 0, "self ancestor bit");
    Expect(nd.position >= 1 && nd.position <= static_cast<std::size_t>(rq.n),
           "depth in draft range");
    Expect(nd.token == ids[nd.position - 1][0] ||
               nd.token == ids[nd.position - 1][1] ||
               nd.token == ids[nd.position - 1][2] ||
               nd.token == ids[nd.position - 1][3],
           "node token candidate at its depth");
  }
  // Budget smaller than the proposal count and zero-draft requests.
  Expect(BuildDflash2Tree(7, rq, 4).count == 4, "budget respected");
  Dflash2::Request empty;
  Expect(BuildDflash2Tree(9, empty).count == 1, "empty proposal is root");

  // Conditional lattice -> DFS verification rows with depths, absolute
  // positions, parents, ancestor masks, and path probabilities.
  const std::vector<TreeBuilder<>::ConditionalPosition> lattice = {
      CPos({7, 7}, {10, 11}, {0.75f, 0.25f}),
      CPos({10, 10, 11, 11}, {20, 21, 30, 31}, {0.9f, 0.1f, 0.9f, 0.1f}),
      CPos({20, 20, 21, 30}, {40, 41, 50, 60}, {0.5f, 0.5f, 1.0f, 1.0f})};
  {
    const auto plan = BuildTreePlan(7, 100, lattice, 3);
    Expect(plan.count == 3, "plan: budget three respected");
    Expect(plan.rows[0].token == 7 && plan.rows[0].depth == 0 &&
               plan.rows[0].position == 100 && plan.rows[0].parent == -1 &&
               plan.rows[0].ancestors == 1 && plan.rows[0].path == 1.0,
           "plan: anchor root row");
    Expect(plan.rows[1].token == 10 && plan.rows[1].depth == 1 &&
               plan.rows[1].position == 101 && plan.rows[1].parent == 0 &&
               plan.rows[1].ancestors == 3 &&
               std::fabs(plan.rows[1].path - 0.75) < 1e-6,
           "plan: first draft row");
    Expect(plan.rows[2].token == 20 && plan.rows[2].depth == 2 &&
               plan.rows[2].position == 102 && plan.rows[2].parent == 1 &&
               plan.rows[2].ancestors == 7 &&
               std::fabs(plan.rows[2].path - 0.675) < 1e-6,
           "plan: conditional second draft row");
    Expect(std::fabs(plan.expected_accepted - 1.425) < 1e-6 &&
               std::fabs(plan.chain_expected_accepted - 1.425) < 1e-6,
           "plan: expectations");
  }
  {
    const auto plan = BuildTreePlan(7, 100, lattice, 8);
    const int tokens[8] = {7, 10, 20, 40, 41, 11, 30, 60};
    const std::size_t depths[8] = {0, 1, 2, 3, 3, 1, 2, 3};
    const int parents[8] = {-1, 0, 1, 2, 2, 0, 5, 6};
    const double paths[8] = {1.0,    0.75, 0.675, 0.3375,
                             0.3375, 0.25, 0.225, 0.225};
    Expect(plan.count == 8, "plan: full budget rows");
    for (std::size_t i = 0; i < plan.count; ++i) {
      const auto& row = plan.rows[i];
      Expect(row.token == tokens[i], "plan: DFS token order");
      Expect(row.depth == depths[i], "plan: depth");
      Expect(row.position == 100 + row.depth, "plan: absolute position");
      Expect(row.parent == parents[i], "plan: DFS parent");
      Expect(std::fabs(row.path - paths[i]) < 1e-6, "plan: path");
      std::uint16_t expect = static_cast<std::uint16_t>(1u << i);
      for (int p = row.parent; p >= 0; p = plan.rows[p].parent)
        expect |= static_cast<std::uint16_t>(1u << static_cast<unsigned>(p));
      Expect(row.ancestors == expect, "plan: ancestor mask");
    }
    Expect(std::fabs(plan.expected_accepted - 2.8) < 1e-6,
           "plan: expected accepted");
    Expect(std::fabs(plan.chain_expected_accepted - 1.7625) < 1e-6,
           "plan: chain expected accepted");

    // Greedy walk accepts the longest matching root-to-node path and
    // reports the first non-stop mismatch as a correction token.
    {
      const std::array<std::int32_t, 8> pred = {10, 20, 40, 999, 0, 0, 0, 0};
      const auto walk = gufo::speculative::GreedyTreeWalk(plan, pred, 8);
      Expect(walk.accepted == 3 && walk.path.size() == 4,
             "walk: accepts matching root-to-node path");
      Expect(walk.path[0] == 0 && walk.path[1] == 1 && walk.path[2] == 2 &&
                 walk.path[3] == 3,
             "walk: accepted row indices");
      Expect(walk.tokens.size() == 3 && walk.tokens[0] == 10 &&
                 walk.tokens[1] == 20 && walk.tokens[2] == 40,
             "walk: accepted tokens");
      Expect(walk.has_correction && walk.correction == 999 && !walk.stopped,
             "walk: mismatch records correction");
    }
    {
      const std::array<std::int32_t, 8> pred = {11, 0, 0, 0, 0, 30, 60, 888};
      const auto walk = gufo::speculative::GreedyTreeWalk(plan, pred, 8);
      Expect(walk.accepted == 3 && walk.path.size() == 4 && walk.path[1] == 5 &&
                 walk.path[2] == 6 && walk.path[3] == 7,
             "walk: follows alternate branch");
      Expect(walk.has_correction && walk.correction == 888,
             "walk: alternate branch correction");
    }
    {
      const std::array<std::int32_t, 8> pred = {10, 20, 40, 999, 0, 0, 0, 0};
      const auto walk = gufo::speculative::GreedyTreeWalk(plan, pred, 2);
      Expect(
          walk.accepted == 2 && walk.path.size() == 3 && !walk.has_correction,
          "walk: budget caps accepted drafts");
    }
    {
      const std::array<std::int32_t, 8> pred = {2, 20, 40, 0, 0, 0, 0, 0};
      const auto walk = gufo::speculative::GreedyTreeWalk(plan, pred, 8, 2);
      Expect(walk.accepted == 0 && walk.path.size() == 1 && walk.stopped &&
                 walk.has_stop_token && walk.stop_token == 2 &&
                 !walk.has_correction,
             "walk: stop token before first draft");
      const std::array<std::int32_t, 8> pred2 = {10, 2, 40, 0, 0, 0, 0, 0};
      const auto walk2 = gufo::speculative::GreedyTreeWalk(plan, pred2, 8, 2);
      Expect(walk2.accepted == 1 && walk2.path.size() == 2 && walk2.stopped &&
                 walk2.stop_token == 2,
             "walk: stop token mid-path");
    }
    {
      const std::array<std::int32_t, 8> pred = {777, 0, 0, 0, 0, 0, 0, 0};
      const auto walk = gufo::speculative::GreedyTreeWalk(plan, pred, 8);
      Expect(walk.accepted == 0 && walk.path.size() == 1 &&
                 walk.has_correction && walk.correction == 777,
             "walk: root mismatch correction");
    }
  }

  if (failures == 0)
    std::cout << "dflash2_tree: all tests pass\n";
  return failures == 0 ? 0 : 1;
}
