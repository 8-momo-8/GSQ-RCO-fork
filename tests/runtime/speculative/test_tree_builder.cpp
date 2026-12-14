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
  if (failures == 0)
    std::cout << "tree_builder: all tests pass\n";
  return failures == 0 ? 0 : 1;
}
