// TreeBuilder: best-first draft-tree construction over per-position
// candidate lattices (see TREE_VERIFY_DESIGN.md in the model docs).
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

#include "src/runtime/speculative/tree_builder.hpp"

namespace {

using TB = gufo::speculative::TreeBuilder<int>;
int failures = 0;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

TB::Position Pos(std::vector<int> ids, std::vector<float> ps) {
  TB::Position p;
  p.count = ids.size();
  for (std::size_t i = 0; i < ids.size(); ++i) {
    p.ids[i] = ids[i];
    p.probs[i] = ps[i];
  }
  return p;
}

TB::ConditionalPosition CPos(std::vector<int> parents, std::vector<int> ids,
                             std::vector<float> ps) {
  TB::ConditionalPosition p;
  p.count = ids.size();
  for (std::size_t i = 0; i < ids.size(); ++i) {
    p.parents[i] = parents[i];
    p.ids[i] = ids[i];
    p.probs[i] = ps[i];
  }
  return p;
}

void ExpectAncestorsAndDfs(const TB::Tree& t) {
  for (std::size_t i = 1; i < t.count; ++i) {
    const auto& nd = t.nodes[i];
    std::uint16_t expect = static_cast<std::uint16_t>(1u << i);
    for (std::int32_t p = nd.parent; p >= 0; p = t.nodes[p].parent)
      expect |= static_cast<std::uint16_t>(1u << static_cast<unsigned>(p));
    Expect(nd.ancestors == expect, "conditional: ancestor mask consistent");
    Expect(nd.parent >= 0 && static_cast<std::size_t>(nd.parent) < i,
           "conditional: parent precedes child in DFS order");
  }
  for (std::size_t root = 1; root < t.count; ++root) {
    const auto bit = static_cast<std::uint16_t>(1u << root);
    std::size_t last = root;
    for (std::size_t i = root + 1; i < t.count; ++i)
      if (t.nodes[i].ancestors & bit)
        last = i;
    for (std::size_t i = root; i <= last; ++i)
      Expect((t.nodes[i].ancestors & bit) != 0,
             "conditional: DFS subtree is contiguous");
  }
}

}  // namespace

int main() {
  // Confident everywhere -> linear chain, no branching.
  {
    std::vector<TB::Position> pos;
    for (int i = 0; i < 7; ++i)
      pos.push_back(Pos({100 + i, 200 + i}, {1.0f, 0.0f}));
    const auto t = TB::Build(42, pos);
    Expect(t.count == 8, "confident: 8 nodes");
    for (std::size_t i = 1; i < t.count; ++i) {
      Expect(t.nodes[i].parent == static_cast<int32_t>(i) - 1,
             "confident: linear chain");
      Expect(t.nodes[i].token == 100 + static_cast<int>(i) - 1,
             "confident: greedy tokens");
    }
    Expect(std::fabs(t.expected_accepted - 7.0) < 1e-9,
           "confident: expected == 7");
    Expect(std::fabs(t.chain_expected_accepted - 7.0) < 1e-9,
           "confident: chain expected == 7");
  }
  // Confidence decays with position -> branch wins budget over the tail.
  {
    const std::vector<TB::Position> pos = {
        Pos({10, 11}, {0.95f, 0.05f}), Pos({20, 21}, {0.9f, 0.1f}),
        Pos({30, 31}, {0.5f, 0.45f}),  Pos({40, 41}, {0.4f, 0.3f}),
        Pos({50, 51}, {0.4f, 0.3f}),   Pos({60, 61}, {0.4f, 0.3f}),
        Pos({70, 71}, {0.4f, 0.3f})};
    const auto t = TB::Build(1, pos);
    Expect(t.count == 8, "decaying: budget respected");
    bool branched = false;
    for (std::size_t i = 1; i < t.count; ++i)
      for (std::size_t j = i + 1; j < t.count; ++j)
        if (t.nodes[i].parent == t.nodes[j].parent)
          branched = true;
    Expect(branched, "decaying: tree branches");
    Expect(t.expected_accepted > t.chain_expected_accepted,
           "decaying: tree beats chain in expectation");
    for (std::size_t i = 1; i < t.count; ++i) {
      const auto& nd = t.nodes[i];
      bool ok = false;
      for (std::size_t j = 0; j < pos[nd.position - 1].count; ++j)
        if (pos[nd.position - 1].ids[j] == nd.token)
          ok = true;
      Expect(ok, "decaying: node token is a candidate at its position");
      std::uint16_t expect = static_cast<std::uint16_t>(1u << i);
      for (std::int32_t p = nd.parent; p >= 0; p = t.nodes[p].parent)
        expect |= static_cast<std::uint16_t>(1u << static_cast<unsigned>(p));
      Expect(nd.ancestors == expect, "decaying: ancestor mask consistent");
      Expect(nd.parent >= 0 && static_cast<std::size_t>(nd.parent) < i,
             "decaying: parent precedes child in DFS order");
    }
    // Every subtree must be a contiguous interval in the emitted DFS order.
    for (std::size_t root = 1; root < t.count; ++root) {
      const auto bit = static_cast<std::uint16_t>(1u << root);
      std::size_t last = root;
      for (std::size_t i = root + 1; i < t.count; ++i)
        if (t.nodes[i].ancestors & bit)
          last = i;
      for (std::size_t i = root; i <= last; ++i)
        Expect((t.nodes[i].ancestors & bit) != 0,
               "decaying: DFS subtree is contiguous");
    }
  }
  // Smaller budget.
  {
    std::vector<TB::Position> pos;
    for (int i = 0; i < 7; ++i)
      pos.push_back(Pos({i, i + 50}, {0.9f, 0.1f}));
    const auto t = TB::Build(0, pos, 4);
    Expect(t.count == 4, "budget 4 respected");
  }
  // Degenerate inputs.
  {
    const auto t = TB::Build(7, {});
    Expect(t.count == 1 && t.expected_accepted == 0.0, "empty positions");
    const auto t2 = TB::Build(7, {Pos({5}, {0.0f})});
    Expect(t2.count == 1, "zero-probability position dropped");
  }

  // Conditional lattice: transitions depend on the parent token.
  {
    const std::vector<TB::ConditionalPosition> lattice = {
        CPos({1, 1}, {10, 11}, {0.6f, 0.4f}),
        CPos({10, 10, 11}, {20, 21, 30}, {0.8f, 0.2f, 1.0f}),
        CPos({20, 20, 21, 30}, {40, 41, 50, 31}, {0.5f, 0.5f, 1.0f, 1.0f})};
    const auto t = TB::BuildConditional(1, lattice);
    Expect(t.count == 8, "conditional: 8-node budget used");
    Expect(t.nodes[0].token == 1 && t.nodes[0].parent == -1 &&
               t.nodes[0].path == 1.0,
           "conditional: anchor root with unit path");
    // Greedy spine 1 -> 10 -> 20 -> 40, then best-first branches:
    // 1 -> 11 (.40), 11 -> 30 (.40), 30 -> 31 (.40), 20 -> 41 (.24).
    const int tokens[8] = {1, 10, 20, 40, 41, 11, 30, 31};
    const int parents[8] = {-1, 0, 1, 2, 2, 0, 5, 6};
    const std::size_t depths[8] = {0, 1, 2, 3, 3, 1, 2, 3};
    for (std::size_t i = 0; i < t.count; ++i) {
      Expect(t.nodes[i].token == tokens[i], "conditional: DFS token order");
      Expect(t.nodes[i].parent == parents[i], "conditional: DFS parent");
      Expect(t.nodes[i].position == depths[i], "conditional: depth");
    }
    const double paths[8] = {1.0, 0.6, 0.48, 0.24, 0.24, 0.4, 0.4, 0.4};
    for (std::size_t i = 0; i < t.count; ++i)
      Expect(std::fabs(t.nodes[i].path - paths[i]) < 1e-6,
             "conditional: path probability product");
    Expect(std::fabs(t.expected_accepted - 2.76) < 1e-6,
           "conditional: expected accepted sums paths");
    Expect(std::fabs(t.chain_expected_accepted - 1.32) < 1e-6,
           "conditional: greedy chain expectation");
    ExpectAncestorsAndDfs(t);
    ExpectAncestorsAndDfs(t);  // no state carried between builds
    const auto again = TB::BuildConditional(1, lattice);
    Expect(again.count == t.count, "conditional: deterministic repeat count");
    for (std::size_t i = 0; i < t.count; ++i) {
      Expect(again.nodes[i].token == t.nodes[i].token &&
                 again.nodes[i].parent == t.nodes[i].parent &&
                 again.nodes[i].position == t.nodes[i].position &&
                 again.nodes[i].ancestors == t.nodes[i].ancestors &&
                 again.nodes[i].path == t.nodes[i].path,
             "conditional: deterministic repeat rows");
    }
  }
  // Greedy spine is included even when a shallower sibling outscores its
  // continuation at the budget boundary.
  {
    const std::vector<TB::ConditionalPosition> lattice = {
        CPos({9, 9}, {1, 2}, {0.5f, 0.5f}),
        CPos({1, 1}, {3, 4}, {0.01f, 0.99f})};
    const auto t = TB::BuildConditional(9, lattice, 3);
    Expect(t.count == 3, "conditional spine: budget respected");
    Expect(t.nodes[1].token == 1 && t.nodes[2].token == 4,
           "conditional spine: greedy continuation kept");
    Expect(t.nodes[2].parent == 1, "conditional spine: chain parent");
    Expect(std::fabs(t.chain_expected_accepted - 0.995) < 1e-6,
           "conditional spine: chain expected");
    const auto full = TB::BuildConditional(9, lattice, 4);
    Expect(full.count == 4, "conditional spine: extra slot filled");
    const int order[4] = {9, 1, 4, 2};
    for (std::size_t i = 0; i < full.count; ++i)
      Expect(full.nodes[i].token == order[i],
             "conditional spine: DFS order after fill");
  }
  // Duplicate (parent, token) entries collapse to one child keeping the
  // largest mass; duplicate tokens under different parents stay distinct.
  {
    const std::vector<TB::ConditionalPosition> lattice = {
        CPos({5, 5, 5, 5, 5}, {7, 7, 8, 9, 10},
             {0.2f, 0.8f, 0.2f, 0.0f, -1.0f}),
        CPos({7, 8}, {20, 20}, {1.0f, 1.0f}),
        CPos({20, 20}, {30, 31}, {0.5f, 0.5f})};
    const auto t = TB::BuildConditional(5, lattice, 8);
    Expect(t.count == 8, "conditional duplicates: budget filled");
    int count7 = 0, count8 = 0, count20 = 0;
    for (std::size_t i = 1; i < t.count; ++i) {
      if (t.nodes[i].position == 1) {
        Expect(t.nodes[i].token == 7 || t.nodes[i].token == 8,
               "conditional duplicates: zero/negative dropped");
        if (t.nodes[i].token == 7)
          ++count7;
        if (t.nodes[i].token == 8)
          ++count8;
      }
      if (t.nodes[i].token == 20)
        ++count20;
    }
    Expect(count7 == 1 && count8 == 1,
           "conditional duplicates: one sibling per token");
    Expect(count20 == 2,
           "conditional duplicates: same token allowed under distinct parents");
    for (std::size_t i = 1; i < t.count; ++i) {
      const auto& nd = t.nodes[i];
      for (std::size_t j = i + 1; j < t.count; ++j) {
        const auto& other = t.nodes[j];
        Expect(!(nd.parent == other.parent && nd.token == other.token),
               "conditional duplicates: no duplicate siblings");
      }
      if (nd.position == 1 && nd.token == 7)
        Expect(std::fabs(nd.path - 0.8) < 1e-6,
               "conditional duplicates: max duplicate mass kept");
    }
  }
  // Degenerate conditional inputs and budget one.
  {
    const auto empty = TB::BuildConditional(7, {});
    Expect(empty.count == 1 && empty.expected_accepted == 0.0 &&
               empty.nodes[0].path == 1.0,
           "conditional: empty lattice is root");
    const auto one = TB::BuildConditional(7, {CPos({7}, {5}, {1.0f})}, 1);
    Expect(one.count == 1, "conditional: budget one is root");
    const auto missing = TB::BuildConditional(7, {CPos({99}, {5}, {1.0f})});
    Expect(missing.count == 1, "conditional: missing parent has no child");
  }

  if (failures == 0)
    std::cout << "tree_builder: all tests pass\n";
  return failures == 0 ? 0 : 1;
}
