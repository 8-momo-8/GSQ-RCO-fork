// Tree verification attention/QSA operator tests.
//
// Every tree operator is compared byte for byte (memcmp) against its linear
// counterpart: PrepareAttentionTree/RopeTree/AttentionTree against the linear
// prepare/rope/attention kernels, StoreRowsTree against StoreRows,
// PoolTreeBlocks against PoolIndexerBlocks and SelectBlocksTree against
// SelectBlocks. Chain-shaped trees must reproduce the linear Forward rows
// exactly; branching trees are checked row by row against a linear cache
// materialized from that row's ancestor path, across dense/sparse, base
// alignment 0..3, depths up to 7, sibling visibility, block straddling base,
// selection budgets and splits.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace qfn = gufo::models::qwen4exp;

namespace {

constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kDim = 256;
constexpr std::uint32_t kRotary = 64;
constexpr std::uint32_t kRatio = 4;
constexpr float kTheta = 1e7F;
constexpr float kEps = 1e-6F;
constexpr std::uint32_t kQWidth = kHeads * kDim;
constexpr std::uint32_t kKvWidth = kKvHeads * kDim;
constexpr std::uint32_t kIndexerHeads = 4;
constexpr std::uint32_t kIndexerDim = 128;
constexpr std::uint32_t kMaxBlocks = 256;
constexpr std::uint32_t kMaskWords = (kMaxBlocks + 31) / 32;
constexpr std::uint32_t kPathStride = q::kAttentionTreePathStride;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count)
      : count_(std::max<std::size_t>(count, 1)) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    CheckHip(hipMemset(allocation, 0, bytes()), "hipMemset");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr)
      (void)hipFree(data_);
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;
  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] const T* get() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return count_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  return values;
}

std::vector<__half> MakeHalves(std::size_t count, std::uint32_t seed,
                               float scale) {
  const auto floats = MakeValues(count, seed, scale);
  std::vector<__half> values(count);
  for (std::size_t i = 0; i < count; ++i)
    values[i] = __float2half(floats[i]);
  return values;
}

template<typename T>
void Upload(HipBuffer<T>* destination, const std::vector<T>& source) {
  if (source.size() * sizeof(T) > destination->bytes())
    throw std::runtime_error("upload exceeds buffer");
  if (!source.empty()) {
    CheckHip(hipMemcpy(destination->get(), source.data(),
                       source.size() * sizeof(T), hipMemcpyHostToDevice),
             "upload");
  }
}

template<typename T>
std::vector<T> Download(const HipBuffer<T>& source, std::size_t count) {
  std::vector<T> values(count);
  if (count != 0) {
    CheckHip(hipMemcpy(values.data(), source.get(), count * sizeof(T),
                       hipMemcpyDeviceToHost),
             "download");
  }
  return values;
}

void CompareHostBytes(const void* expected, const void* actual,
                      std::size_t bytes, const std::string& what) {
  const auto* a = static_cast<const unsigned char*>(expected);
  const auto* b = static_cast<const unsigned char*>(actual);
  if (std::memcmp(a, b, bytes) == 0)
    return;
  std::size_t first = 0;
  while (first < bytes && a[first] == b[first])
    ++first;
  throw std::runtime_error(what + " differs at byte " + std::to_string(first));
}

void CompareDeviceBytes(const void* expected, const void* actual,
                        std::size_t bytes, const std::string& what) {
  std::vector<unsigned char> a(bytes), b(bytes);
  if (bytes != 0) {
    CheckHip(hipMemcpy(a.data(), expected, bytes, hipMemcpyDeviceToHost),
             "compare device expected");
    CheckHip(hipMemcpy(b.data(), actual, bytes, hipMemcpyDeviceToHost),
             "compare device actual");
  }
  CompareHostBytes(a.data(), b.data(), bytes, what);
}

template<typename T>
void CompareDevice(const HipBuffer<T>& expected, const HipBuffer<T>& actual,
                   std::size_t count, const std::string& what) {
  CheckHip(hipDeviceSynchronize(), "compare sync");
  CompareDeviceBytes(expected.get(), actual.get(), count * sizeof(T), what);
}

template<typename T>
void CompareDeviceSlice(const HipBuffer<T>& expected, std::size_t expected_off,
                        const HipBuffer<T>& actual, std::size_t actual_off,
                        std::size_t count, const std::string& what) {
  CheckHip(hipDeviceSynchronize(), "compare slice sync");
  CompareDeviceBytes(expected.get() + expected_off, actual.get() + actual_off,
                     count * sizeof(T), what);
}

qfn::YarnRope Yarn(float factor) {
  return qfn::MakeYarnRope({.factor = factor, .original_context = 262144}, 64,
                           1e7F);
}

struct TreeSpec {
  std::uint32_t count{0};
  std::uint32_t max_depth{0};
  std::array<std::uint32_t, 8> depth{};
  std::array<std::int32_t, 8> parent{};
  std::array<std::uint32_t, 8> ancestors{};
  std::array<std::array<std::uint32_t, 8>, 8> path{};
};

TreeSpec MakeTree(const std::vector<std::uint32_t>& depth,
                  const std::vector<std::int32_t>& parent) {
  if (depth.empty() || depth.size() != parent.size() || depth.size() > 8)
    throw std::runtime_error("bad tree construction");
  TreeSpec tree;
  tree.count = static_cast<std::uint32_t>(depth.size());
  for (std::uint32_t i = 0; i < tree.count; ++i) {
    tree.depth[i] = depth[i];
    tree.parent[i] = parent[i];
    tree.max_depth = std::max(tree.max_depth, depth[i]);
  }
  for (std::uint32_t i = 0; i < tree.count; ++i) {
    tree.path[i].fill(0);
    if (parent[i] < 0) {
      if (depth[i] != 0 || i != 0)
        throw std::runtime_error("non-root anchor");
      tree.ancestors[i] = 1U << i;
      tree.path[i][0] = i;
      continue;
    }
    const auto p = static_cast<std::uint32_t>(parent[i]);
    if (p >= i || depth[i] != depth[p] + 1)
      throw std::runtime_error("parent outside earlier depth");
    tree.ancestors[i] = tree.ancestors[p] | (1U << i);
    tree.path[i] = tree.path[p];
    tree.path[i][depth[i]] = i;
  }
  if (tree.depth[0] != 0 || tree.parent[0] != -1)
    throw std::runtime_error("root is not depth zero");
  return tree;
}

TreeSpec MakeChain(std::uint32_t width) {
  std::vector<std::uint32_t> depth(width);
  std::vector<std::int32_t> parent(width);
  for (std::uint32_t i = 0; i < width; ++i) {
    depth[i] = i;
    parent[i] = i == 0 ? -1 : static_cast<std::int32_t>(i - 1);
  }
  return MakeTree(depth, parent);
}

struct TreeTables {
  HipBuffer<std::uint32_t> positions;
  HipBuffer<std::uint32_t> path;
  HipBuffer<std::uint32_t> ancestors;
  TreeTables(const TreeSpec& spec, std::uint32_t base)
      : positions(spec.count),
        path(spec.count * kPathStride),
        ancestors(spec.count) {
    std::vector<std::uint32_t> pos(spec.count);
    std::vector<std::uint32_t> pth(spec.count * kPathStride);
    std::vector<std::uint32_t> anc(spec.count);
    for (std::uint32_t t = 0; t < spec.count; ++t) {
      pos[t] = base + spec.depth[t];
      anc[t] = spec.ancestors[t];
      for (std::uint32_t d = 0; d < kPathStride; ++d)
        pth[t * kPathStride + d] = spec.path[t][d];
    }
    Upload(&positions, pos);
    Upload(&path, pth);
    Upload(&ancestors, anc);
  }
};

std::uint32_t NextCapacity(std::uint32_t rows) {
  std::uint32_t cap = 1;
  while (cap < rows)
    cap <<= 1;
  return cap;
}

struct PreparedTree {
  HipBuffer<float> q;
  HipBuffer<float> gate;
  HipBuffer<__half> k;
  HipBuffer<__half> v;
  PreparedTree(std::uint32_t width)
      : q(static_cast<std::size_t>(width) * kQWidth),
        gate(static_cast<std::size_t>(width) * kQWidth),
        k(static_cast<std::size_t>(width) * kKvWidth),
        v(static_cast<std::size_t>(width) * kKvWidth) {}
};

/// Shared geometry/input preparation for one tree.
struct TreeInputs {
  std::uint32_t width;
  std::uint32_t stride;
  HipBuffer<float> packed;
  HipBuffer<float> q_gamma;
  HipBuffer<float> k_gamma;
  TreeInputs(std::uint32_t width_in, std::uint32_t seed)
      : width(width_in),
        stride(2 * (kQWidth + kKvWidth)),
        packed(static_cast<std::size_t>(width) * stride),
        q_gamma(kDim),
        k_gamma(kDim) {
    Upload(&packed, MakeValues(static_cast<std::size_t>(width) * stride,
                               seed ^ 0x1234U, 4.0F));
    auto qg = MakeValues(kDim, seed ^ 0x5678U, 0.5F);
    auto kg = MakeValues(kDim, seed ^ 0x9ABCU, 0.5F);
    for (auto& x : qg)
      x += 1.0F;
    for (auto& x : kg)
      x += 1.0F;
    Upload(&q_gamma, qg);
    Upload(&k_gamma, kg);
  }
};

/// Runs PrepareAttentionTree and checks every row's K/V against linear
/// PrepareAttention for a chain or per-row for a branching tree.
void CheckPrepareTree(const TreeSpec& spec, std::uint32_t base,
                      const TreeInputs& in, const TreeTables& tbl,
                      PreparedTree* out, const qfn::YarnRope& yarn) {
  if (!q::PrepareAttentionTree(
          in.packed.get(), in.stride, in.q_gamma.get(), in.k_gamma.get(),
          out->q.get(), out->gate.get(), out->k.get(), out->v.get(), spec.count,
          tbl.positions.get(), kHeads, kKvHeads, kDim, kRotary, kTheta, kEps,
          nullptr, nullptr, false, yarn)) {
    throw std::runtime_error("PrepareAttentionTree rejected geometry");
  }
  CheckHip(hipDeviceSynchronize(), "tree prepare");
  // Linear reference, one row at a time at its absolute position. For a
  // chain this is also the multi-row linear PrepareAttention result because
  // each row's arithmetic is independent of the batch.
  HipBuffer<float> q_row(kQWidth), gate_row(kQWidth);
  const std::uint32_t max_pos = base + spec.max_depth;
  HipBuffer<__half> k_cache(static_cast<std::size_t>(max_pos + 1) * kKvWidth);
  HipBuffer<__half> v_cache(static_cast<std::size_t>(max_pos + 1) * kKvWidth);
  for (std::uint32_t t = 0; t < spec.count; ++t) {
    HipBuffer<std::uint32_t> pos(1);
    const std::uint32_t position = base + spec.depth[t];
    Upload(&pos, {position});
    if (!q::PrepareAttention(
            in.packed.get() + static_cast<std::size_t>(t) * in.stride,
            in.stride, in.q_gamma.get(), in.k_gamma.get(), q_row.get(),
            gate_row.get(), k_cache.get(), v_cache.get(), 1, kHeads, kKvHeads,
            kDim, kRotary, pos.get(), kTheta, kEps, nullptr, nullptr, false,
            yarn)) {
      throw std::runtime_error("linear PrepareAttention rejected geometry");
    }
    CheckHip(hipDeviceSynchronize(), "linear prepare row");
    CompareDeviceSlice(q_row, 0, out->q, static_cast<std::size_t>(t) * kQWidth,
                       kQWidth, "tree prepare q row " + std::to_string(t));
    CompareDeviceSlice(gate_row, 0, out->gate,
                       static_cast<std::size_t>(t) * kQWidth, kQWidth,
                       "tree prepare gate row " + std::to_string(t));
    CompareDeviceSlice(k_cache, static_cast<std::size_t>(position) * kKvWidth,
                       out->k, static_cast<std::size_t>(t) * kKvWidth, kKvWidth,
                       "tree prepare k row " + std::to_string(t));
    CompareDeviceSlice(v_cache, static_cast<std::size_t>(position) * kKvWidth,
                       out->v, static_cast<std::size_t>(t) * kKvWidth, kKvWidth,
                       "tree prepare v row " + std::to_string(t));
  }
}

void CheckRopeTree(const TreeSpec& spec, std::uint32_t base,
                   const TreeTables& tbl, std::uint32_t seed,
                   const qfn::YarnRope& yarn) {
  const std::size_t count =
      static_cast<std::size_t>(spec.count) * kIndexerHeads * kIndexerDim;
  HipBuffer<float> x_tree(count), x_row(kIndexerHeads * kIndexerDim);
  const auto host = MakeValues(count, seed ^ 0xA11CEU, 4.0F);
  Upload(&x_tree, host);
  q::RopeTree(x_tree.get(), spec.count, tbl.positions.get(), kIndexerHeads,
              kIndexerDim, kRotary, kTheta, nullptr, nullptr, yarn);
  CheckHip(hipDeviceSynchronize(), "tree rope");
  for (std::uint32_t t = 0; t < spec.count; ++t) {
    HipBuffer<std::uint32_t> pos(1);
    Upload(&pos, {base + spec.depth[t]});
    std::vector<float> row(
        host.begin() + std::size_t(t) * kIndexerHeads * kIndexerDim,
        host.begin() + std::size_t(t + 1) * kIndexerHeads * kIndexerDim);
    Upload(&x_row, row);
    q::Rope(x_row.get(), 1, kIndexerHeads, kIndexerDim, kRotary, pos.get(),
            kTheta, nullptr, nullptr, yarn);
    CheckHip(hipDeviceSynchronize(), "linear rope row");
    CompareDeviceBytes(x_row.get(),
                       x_tree.get() + static_cast<std::size_t>(t) *
                                          kIndexerHeads * kIndexerDim,
                       kIndexerHeads * kIndexerDim * sizeof(float),
                       "tree rope row " + std::to_string(t));
  }
}

void CheckSelectTree(const TreeSpec& spec, std::uint32_t base,
                     const HipBuffer<float>& iq,
                     const HipBuffer<__half>& live_blocks,
                     const HipBuffer<__half>& linear_blocks,
                     const HipBuffer<__half>& overlay,
                     std::uint32_t first_block, std::uint32_t overlay_blocks,
                     const TreeTables& tbl, std::uint32_t sparse_budget,
                     HipBuffer<std::uint32_t>* sparse_mask_out,
                     std::uint32_t* selected_budget_out) {
  const std::uint32_t width = spec.count;
  const std::uint32_t complete_last = (base + spec.max_depth + 1) / kRatio;
  std::vector<std::uint32_t> budgets{1, 7, sparse_budget, complete_last, 512};
  std::sort(budgets.begin(), budgets.end());
  budgets.erase(std::unique(budgets.begin(), budgets.end()), budgets.end());
  if (budgets.size() > 6)
    budgets.resize(6);
  HipBuffer<std::uint32_t> mask_lin(width * kMaskWords),
      mask_tree(width * kMaskWords);
  HipBuffer<float> scores_lin(width * kMaxBlocks),
      scores_tree(width * kMaxBlocks);
  HipBuffer<std::uint32_t> pos_dev(1);
  Upload(&pos_dev, {base});
  bool saved = false;
  for (const std::uint32_t budget : budgets) {
    CheckHip(hipMemset(scores_lin.get(), 0, scores_lin.bytes()),
             "scores lin zero");
    CheckHip(hipMemset(scores_tree.get(), 0, scores_tree.bytes()),
             "scores tree zero");
    q::SelectBlocks(iq.get(), linear_blocks.get(), mask_lin.get(),
                    scores_lin.get(), width, pos_dev.get(), 0, kIndexerHeads,
                    kIndexerDim, kRatio, budget, kMaskWords, kMaxBlocks,
                    nullptr, 0);
    q::SelectBlocksTree(iq.get(), live_blocks.get(), overlay.get(),
                        mask_tree.get(), scores_tree.get(), tbl.positions.get(),
                        width, first_block, overlay_blocks, kIndexerHeads,
                        kIndexerDim, kRatio, budget, kMaskWords, kMaxBlocks,
                        nullptr, 0);
    CheckHip(hipDeviceSynchronize(), "tree select");
    CompareDevice(mask_lin, mask_tree, width * kMaskWords,
                  "tree select mask budget " + std::to_string(budget));
    CompareDevice(scores_lin, scores_tree, width * kMaxBlocks,
                  "tree select scores budget " + std::to_string(budget));
    if (budget == sparse_budget && sparse_mask_out != nullptr) {
      CheckHip(hipMemcpy(sparse_mask_out->get(), mask_tree.get(),
                         width * kMaskWords * sizeof(std::uint32_t),
                         hipMemcpyDeviceToDevice),
               "save tree mask");
      saved = true;
    }
  }
  if (!saved && sparse_mask_out != nullptr) {
    // sparse_budget was clamped into the tested budgets above.
    q::SelectBlocksTree(iq.get(), live_blocks.get(), overlay.get(),
                        sparse_mask_out->get(), scores_tree.get(),
                        tbl.positions.get(), width, first_block, overlay_blocks,
                        kIndexerHeads, kIndexerDim, kRatio, sparse_budget,
                        kMaskWords, kMaxBlocks, nullptr, 0);
    CheckHip(hipDeviceSynchronize(), "save tree mask fallback");
  }
  if (selected_budget_out != nullptr)
    *selected_budget_out = sparse_budget;
}

/// Explicit tie test: all-zero queries make every block score exactly zero,
/// so the exact selector must keep the lowest indices and match linear.
void CheckSelectionTies(std::uint32_t base) {
  constexpr std::uint32_t width = 3;
  const TreeSpec spec = MakeChain(width);
  TreeTables tbl(spec, base);
  HipBuffer<float> iq(static_cast<std::size_t>(width) * kIndexerHeads *
                      kIndexerDim);
  const auto zeros = std::vector<float>(
      static_cast<std::size_t>(width) * kIndexerHeads * kIndexerDim, 0.0F);
  Upload(&iq, zeros);
  const std::uint32_t first_block = base / kRatio;
  const std::uint32_t overlay_blocks =
      std::max(1U, (base + spec.max_depth + 1) / kRatio > first_block
                       ? (base + spec.max_depth + 1) / kRatio - first_block
                       : 1U);
  HipBuffer<__half> live_blocks(kMaxBlocks * kIndexerDim);
  HipBuffer<__half> linear_blocks(kMaxBlocks * kIndexerDim);
  HipBuffer<__half> overlay(static_cast<std::size_t>(width) * overlay_blocks *
                            kIndexerDim);
  Upload(&live_blocks, MakeHalves(kMaxBlocks * kIndexerDim, 0x7171U, 1.0F));
  Upload(&linear_blocks, MakeHalves(kMaxBlocks * kIndexerDim, 0x7171U, 1.0F));
  HipBuffer<std::uint32_t> mask(static_cast<std::size_t>(width) * kMaskWords);
  CheckSelectTree(spec, base, iq, live_blocks, linear_blocks, overlay,
                  first_block, overlay_blocks, tbl, 7, nullptr, nullptr);
  // Inspect the last mask written for budget 7 is not retained; rerun.
  HipBuffer<float> scores(width * kMaxBlocks);
  HipBuffer<std::uint32_t> pos_dev(1);
  Upload(&pos_dev, {base});
  q::SelectBlocksTree(iq.get(), live_blocks.get(), overlay.get(), mask.get(),
                      scores.get(), tbl.positions.get(), width, first_block,
                      overlay_blocks, kIndexerHeads, kIndexerDim, kRatio, 7,
                      kMaskWords, kMaxBlocks, nullptr, 0);
  CheckHip(hipDeviceSynchronize(), "tie select");
  const auto host_mask = Download(mask, width * kMaskWords);
  for (std::uint32_t t = 0; t < width; ++t) {
    const std::uint32_t complete = (base + t + 1) / kRatio;
    if (complete <= 7)
      continue;
    const std::uint32_t* row = host_mask.data() + t * kMaskWords;
    for (std::uint32_t b = 0; b < complete; ++b) {
      const bool set = ((row[b / 32] >> (b % 32)) & 1U) != 0;
      if (set != (b < 7))
        throw std::runtime_error("tree tie selection is not lowest-index");
    }
  }
}

void CheckChainCase(std::uint32_t base, std::uint32_t width, std::uint32_t seed,
                    const qfn::YarnRope& yarn) {
  const TreeSpec spec = MakeChain(width);
  TreeTables tbl(spec, base);
  TreeInputs in(width, seed);
  PreparedTree prep(width);
  CheckPrepareTree(spec, base, in, tbl, &prep, yarn);
  CheckRopeTree(spec, base, tbl, seed ^ 0x2222U, yarn);

  // StoreRowsTree vs StoreRows and PoolTreeBlocks vs PoolIndexerBlocks.
  const std::uint32_t capacity = NextCapacity(base + width + 8);
  const auto ring_host = MakeValues(
      static_cast<std::size_t>(capacity) * kIndexerDim, seed ^ 0x3333U, 1.0F);
  HipBuffer<float> ring_live(capacity * kIndexerDim),
      ring_lin(capacity * kIndexerDim);
  Upload(&ring_live, ring_host);
  Upload(&ring_lin, ring_host);
  HipBuffer<float> raw_in(static_cast<std::size_t>(width) * kIndexerDim);
  Upload(&raw_in, MakeValues(static_cast<std::size_t>(width) * kIndexerDim,
                             seed ^ 0x4444U, 1.0F));
  HipBuffer<std::uint32_t> pos_base(1);
  Upload(&pos_base, {base});
  q::StoreRows(raw_in.get(), ring_lin.get(), width, kIndexerDim, pos_base.get(),
               capacity, nullptr);
  HipBuffer<float> tree_raw(static_cast<std::size_t>(width) * kIndexerDim);
  q::StoreRowsTree(raw_in.get(), tree_raw.get(), width, kIndexerDim, nullptr);
  CheckHip(hipDeviceSynchronize(), "tree store rows");
  for (std::uint32_t t = 0; t < width; ++t) {
    CompareDeviceSlice(
        ring_lin,
        static_cast<std::size_t>((base + t) & (capacity - 1)) * kIndexerDim,
        tree_raw, static_cast<std::size_t>(t) * kIndexerDim, kIndexerDim,
        "tree store row " + std::to_string(t));
  }

  const std::uint32_t first_block = base / kRatio;
  const std::uint32_t overlay_blocks =
      (base + spec.max_depth + 1) / kRatio > first_block
          ? (base + spec.max_depth + 1) / kRatio - first_block
          : 0;
  const std::uint32_t overlay_stride = std::max(1U, overlay_blocks);
  const auto blocks_host =
      MakeHalves(kMaxBlocks * kIndexerDim, seed ^ 0x5555U, 1.0F);
  HipBuffer<__half> blocks_lin(kMaxBlocks * kIndexerDim),
      live_blocks(kMaxBlocks * kIndexerDim);
  Upload(&blocks_lin, blocks_host);
  Upload(&live_blocks, blocks_host);
  HipBuffer<__half> overlay(static_cast<std::size_t>(width) * overlay_stride *
                            kIndexerDim);
  if (overlay_blocks != 0) {
    HipBuffer<std::uint32_t> first_block_dev(1);
    Upload(&first_block_dev, {first_block});
    q::PoolIndexerBlocks(ring_lin.get(), in.k_gamma.get(), blocks_lin.get(),
                         first_block_dev.get(), pos_base.get(), width,
                         overlay_blocks, kRatio, kIndexerDim, kRotary, kTheta,
                         kEps, capacity, nullptr, nullptr, yarn);
    q::PoolTreeBlocks(ring_live.get(), tree_raw.get(), in.k_gamma.get(),
                      overlay.get(), tbl.positions.get(), tbl.path.get(), width,
                      base, first_block, overlay_blocks, kRatio, kIndexerDim,
                      kRotary, kTheta, kEps, capacity, nullptr, nullptr, yarn);
    CheckHip(hipDeviceSynchronize(), "tree pool");
    for (std::uint32_t t = 0; t < width; ++t) {
      const std::uint32_t complete = (base + t + 1) / kRatio;
      const std::uint32_t valid =
          complete > first_block ? complete - first_block : 0;
      for (std::uint32_t bx = 0; bx < valid && bx < overlay_blocks; ++bx) {
        CompareDeviceSlice(
            blocks_lin,
            static_cast<std::size_t>(first_block + bx) * kIndexerDim, overlay,
            (static_cast<std::size_t>(t) * overlay_stride + bx) * kIndexerDim,
            kIndexerDim,
            "tree pool block row " + std::to_string(t) + " bx " +
                std::to_string(bx));
      }
    }
  }

  // Indexer query plus selection masks and scores.
  const std::size_t iq_count =
      static_cast<std::size_t>(width) * kIndexerHeads * kIndexerDim;
  HipBuffer<float> iq(iq_count);
  Upload(&iq, MakeValues(iq_count, seed ^ 0x6666U, 4.0F));
  q::RopeTree(iq.get(), width, tbl.positions.get(), kIndexerHeads, kIndexerDim,
              kRotary, kTheta, nullptr, nullptr, yarn);
  CheckHip(hipDeviceSynchronize(), "tree query rope");
  const std::uint32_t complete_last = (base + spec.max_depth + 1) / kRatio;
  const std::uint32_t sparse_budget =
      std::min(31U, std::max(1U, complete_last / 3));
  HipBuffer<std::uint32_t> sparse_mask(width * kMaskWords);
  CheckSelectTree(spec, base, iq, live_blocks, blocks_lin, overlay, first_block,
                  overlay_stride, tbl, sparse_budget, &sparse_mask, nullptr);

  // AttentionTree vs Attention across dense/sparse, lists, splits, and the
  // dense_extent mask bypass. live caches hold random prefix rows below base;
  // tree rows below base are the prepared K/V.
  const auto live_k_host = MakeHalves(static_cast<std::size_t>(base) * kKvWidth,
                                      seed ^ 0x7777U, 1.0F);
  const auto live_v_host = MakeHalves(static_cast<std::size_t>(base) * kKvWidth,
                                      seed ^ 0x8888U, 1.0F);
  HipBuffer<__half> live_k(static_cast<std::size_t>(base) * kKvWidth),
      live_v(static_cast<std::size_t>(base) * kKvWidth);
  Upload(&live_k, live_k_host);
  Upload(&live_v, live_v_host);
  std::vector<__half> lin_k_host(
      static_cast<std::size_t>(base + width) * kKvWidth, __float2half(0.0F));
  std::vector<__half> lin_v_host(
      static_cast<std::size_t>(base + width) * kKvWidth, __float2half(0.0F));
  std::copy(live_k_host.begin(), live_k_host.end(), lin_k_host.begin());
  std::copy(live_v_host.begin(), live_v_host.end(), lin_v_host.begin());
  const auto tree_k_host =
      Download(prep.k, static_cast<std::size_t>(width) * kKvWidth);
  const auto tree_v_host =
      Download(prep.v, static_cast<std::size_t>(width) * kKvWidth);
  std::copy(tree_k_host.begin(), tree_k_host.end(),
            lin_k_host.begin() + static_cast<std::size_t>(base) * kKvWidth);
  std::copy(tree_v_host.begin(), tree_v_host.end(),
            lin_v_host.begin() + static_cast<std::size_t>(base) * kKvWidth);
  HipBuffer<__half> lin_k(lin_k_host.size()), lin_v(lin_v_host.size());
  Upload(&lin_k, lin_k_host);
  Upload(&lin_v, lin_v_host);

  const std::size_t out_count = static_cast<std::size_t>(width) * kQWidth;
  HipBuffer<float> out_lin(out_count), out_tree(out_count);
  constexpr std::uint32_t kMaxSplits = 8;
  const std::size_t partial_stride =
      static_cast<std::size_t>(kHeads) * (kDim + 2);
  HipBuffer<float> partials_lin(static_cast<std::size_t>(width) * kMaxSplits *
                                partial_stride);
  HipBuffer<float> partials_tree(static_cast<std::size_t>(width) * kMaxSplits *
                                 partial_stride);
  const std::uint32_t list_capacity = sparse_budget;
  HipBuffer<std::uint32_t> lists_lin(static_cast<std::size_t>(width) *
                                     list_capacity);
  HipBuffer<std::uint32_t> lists_tree(static_cast<std::size_t>(width) *
                                      list_capacity);
  HipBuffer<std::uint32_t> counts_lin(width), counts_tree(width);

  const auto check_attention = [&](const char* label, bool use_mask,
                                   bool use_lists, std::uint32_t dense_extent,
                                   std::uint32_t splits) {
    const std::uint32_t* mask_ptr = use_mask ? sparse_mask.get() : nullptr;
    float* p_lin = splits == 0 ? nullptr : partials_lin.get();
    float* p_tree = splits == 0 ? nullptr : partials_tree.get();
    if (splits != 0) {
      CheckHip(hipMemset(partials_lin.get(), 0, partials_lin.bytes()),
               "partials lin zero");
      CheckHip(hipMemset(partials_tree.get(), 0, partials_tree.bytes()),
               "partials tree zero");
    }
    std::uint32_t* l_lin = use_lists ? lists_lin.get() : nullptr;
    std::uint32_t* l_tree = use_lists ? lists_tree.get() : nullptr;
    const std::uint32_t cap = use_lists ? list_capacity : 0;
    if (use_lists) {
      CheckHip(hipMemset(lists_lin.get(), 0, lists_lin.bytes()),
               "lists lin zero");
      CheckHip(hipMemset(lists_tree.get(), 0, lists_tree.bytes()),
               "lists tree zero");
      CheckHip(hipMemset(counts_lin.get(), 0, counts_lin.bytes()),
               "counts lin zero");
      CheckHip(hipMemset(counts_tree.get(), 0, counts_tree.bytes()),
               "counts tree zero");
    }
    CheckHip(hipMemset(out_lin.get(), 0, out_lin.bytes()), "out lin zero");
    CheckHip(hipMemset(out_tree.get(), 0, out_tree.bytes()), "out tree zero");
    q::Attention(prep.q.get(), lin_k.get(), lin_v.get(), mask_ptr, kMaskWords,
                 out_lin.get(), p_lin, splits, width, pos_base.get(), kHeads,
                 kKvHeads, kDim, kRatio, nullptr, l_lin, counts_lin.get(), cap,
                 dense_extent);
    q::AttentionTree(prep.q.get(), live_k.get(), live_v.get(), prep.k.get(),
                     prep.v.get(), mask_ptr, kMaskWords, out_tree.get(), p_tree,
                     splits, width, tbl.positions.get(), tbl.path.get(),
                     tbl.ancestors.get(), base, kHeads, kKvHeads, kDim, kRatio,
                     nullptr, l_tree, counts_tree.get(), cap, dense_extent);
    CheckHip(hipDeviceSynchronize(), "tree attention");
    const std::string tag =
        std::to_string(base) + "/" + std::to_string(width) + " " + label;
    CompareDevice(out_lin, out_tree, out_count, "tree attention out " + tag);
    if (splits != 0) {
      const std::size_t pc = static_cast<std::size_t>(width) *
                             std::max(splits, 1U) * partial_stride;
      CompareDevice(partials_lin, partials_tree, pc,
                    "tree attention partials " + tag);
    }
    if (use_lists) {
      CompareDevice(lists_lin, lists_tree,
                    static_cast<std::size_t>(width) * cap,
                    "tree attention lists " + tag);
      CompareDevice(counts_lin, counts_tree, width,
                    "tree attention counts " + tag);
    }
    q::SigmoidMul(out_lin.get(), prep.gate.get(), out_count, nullptr);
    q::SigmoidMul(out_tree.get(), prep.gate.get(), out_count, nullptr);
    CheckHip(hipDeviceSynchronize(), "tree attention gate");
    CompareDevice(out_lin, out_tree, out_count, "tree attention gated " + tag);
  };

  check_attention("dense s0", false, false, 0, 0);
  check_attention("dense s8", false, false, 0, 8);
  if (width == 2 || width == 3 || width == 7 || width == 8) {
    check_attention("dense s1", false, false, 0, 1);
    check_attention("dense s3", false, false, 0, 3);
  }
  check_attention("sparse walk s0", true, false, 0, 0);
  check_attention("sparse walk s8", true, false, 0, 8);
  if (width == 2 || width == 5 || width == 8) {
    check_attention("sparse walk s1", true, false, 0, 1);
    check_attention("sparse walk s3", true, false, 0, 3);
  }
  check_attention("sparse list s0", true, true, 0, 0);
  check_attention("sparse list s8", true, true, 0, 8);
  check_attention("sparse dense_extent", true, false, base + width + 64, 0);
}

// Per-row branching tree check: materialize each row's ancestor chain as a
// linear cache and run the linear kernels with the same launch width so the
// kernel grouping matches AttachmentTree's width grouping.
void CheckBranchCase(const TreeSpec& spec, std::uint32_t base,
                     std::uint32_t seed) {
  const std::uint32_t width = spec.count;
  TreeTables tbl(spec, base);
  TreeInputs in(width, seed);
  PreparedTree prep(width);
  const qfn::YarnRope yarn{};
  CheckPrepareTree(spec, base, in, tbl, &prep, yarn);
  CheckRopeTree(spec, base, tbl, seed ^ 0x2222U, yarn);

  const std::uint32_t capacity = NextCapacity(base + width + 8);
  const auto ring_live_host = MakeValues(
      static_cast<std::size_t>(capacity) * kIndexerDim, seed ^ 0x3333U, 1.0F);
  HipBuffer<float> ring_live(capacity * kIndexerDim);
  Upload(&ring_live, ring_live_host);
  HipBuffer<float> raw_in(static_cast<std::size_t>(width) * kIndexerDim);
  Upload(&raw_in, MakeValues(static_cast<std::size_t>(width) * kIndexerDim,
                             seed ^ 0x4444U, 1.0F));
  HipBuffer<float> tree_raw(static_cast<std::size_t>(width) * kIndexerDim);
  q::StoreRowsTree(raw_in.get(), tree_raw.get(), width, kIndexerDim, nullptr);
  CheckHip(hipDeviceSynchronize(), "branch store rows");
  CompareDevice(tree_raw, raw_in, static_cast<std::size_t>(width) * kIndexerDim,
                "branch store rows bytes");
  const auto tree_raw_host =
      Download(tree_raw, static_cast<std::size_t>(width) * kIndexerDim);

  const std::uint32_t first_block = base / kRatio;
  const std::uint32_t overlay_blocks =
      (base + spec.max_depth + 1) / kRatio > first_block
          ? (base + spec.max_depth + 1) / kRatio - first_block
          : 0;
  const std::uint32_t overlay_stride = std::max(1U, overlay_blocks);
  const auto blocks_host =
      MakeHalves(kMaxBlocks * kIndexerDim, seed ^ 0x5555U, 1.0F);
  HipBuffer<__half> live_blocks(kMaxBlocks * kIndexerDim);
  Upload(&live_blocks, blocks_host);
  HipBuffer<__half> overlay(static_cast<std::size_t>(width) * overlay_stride *
                            kIndexerDim);
  if (overlay_blocks != 0) {
    q::PoolTreeBlocks(ring_live.get(), tree_raw.get(), in.k_gamma.get(),
                      overlay.get(), tbl.positions.get(), tbl.path.get(), width,
                      base, first_block, overlay_blocks, kRatio, kIndexerDim,
                      kRotary, kTheta, kEps, capacity, nullptr, nullptr, yarn);
    CheckHip(hipDeviceSynchronize(), "branch tree pool");
  }

  // Indexer queries for all rows; each row also checked against single-row
  // linear Rope above by CheckRopeTree.
  const std::size_t iq_count =
      static_cast<std::size_t>(width) * kIndexerHeads * kIndexerDim;
  HipBuffer<float> iq(iq_count);
  Upload(&iq, MakeValues(iq_count, seed ^ 0x6666U, 4.0F));
  q::RopeTree(iq.get(), width, tbl.positions.get(), kIndexerHeads, kIndexerDim,
              kRotary, kTheta, nullptr, nullptr, yarn);
  CheckHip(hipDeviceSynchronize(), "branch query rope");

  const std::uint32_t complete_max = (base + spec.max_depth + 1) / kRatio;
  const std::uint32_t sparse_budget =
      std::min(17U, std::max(1U, complete_max / 4));
  HipBuffer<std::uint32_t> tree_mask(width * kMaskWords);
  HipBuffer<float> tree_scores(width * kMaxBlocks);
  q::SelectBlocksTree(iq.get(), live_blocks.get(), overlay.get(),
                      tree_mask.get(), tree_scores.get(), tbl.positions.get(),
                      width, first_block, overlay_stride, kIndexerHeads,
                      kIndexerDim, kRatio, sparse_budget, kMaskWords,
                      kMaxBlocks, nullptr, 0);
  CheckHip(hipDeviceSynchronize(), "branch tree select");

  // Linear branch materialization per row for pool/select/attention.
  const auto tree_k_host =
      Download(prep.k, static_cast<std::size_t>(width) * kKvWidth);
  const auto tree_v_host =
      Download(prep.v, static_cast<std::size_t>(width) * kKvWidth);
  const auto live_k_host = MakeHalves(static_cast<std::size_t>(base) * kKvWidth,
                                      seed ^ 0x7777U, 1.0F);
  const auto live_v_host = MakeHalves(static_cast<std::size_t>(base) * kKvWidth,
                                      seed ^ 0x8888U, 1.0F);
  HipBuffer<__half> live_k(static_cast<std::size_t>(base) * kKvWidth);
  HipBuffer<__half> live_v(static_cast<std::size_t>(base) * kKvWidth);
  Upload(&live_k, live_k_host);
  Upload(&live_v, live_v_host);

  // Build per-row linear pooled blocks, mask, scores and KV cache.
  const std::uint32_t branch_rows = base + width + spec.max_depth + 16;
  std::vector<std::vector<__half>> branch_k(width), branch_v(width);
  HipBuffer<std::uint32_t> first_block_dev(1), pos_base(1);
  Upload(&first_block_dev, {first_block});
  Upload(&pos_base, {base});
  for (std::uint32_t t = 0; t < width; ++t) {
    // Linear raw ring: live prefix plus this row's ancestor keys.
    auto ring_branch_host = ring_live_host;
    for (std::uint32_t d = 0; d <= spec.depth[t]; ++d) {
      const std::uint32_t slot = spec.path[t][d];
      const std::uint32_t pos = base + d;
      const std::uint32_t ring_row = pos & (capacity - 1);
      std::copy(
          tree_raw_host.begin() + static_cast<std::size_t>(slot) * kIndexerDim,
          tree_raw_host.begin() +
              static_cast<std::size_t>(slot + 1) * kIndexerDim,
          ring_branch_host.begin() +
              static_cast<std::size_t>(ring_row) * kIndexerDim);
    }
    HipBuffer<float> ring_branch(capacity * kIndexerDim);
    Upload(&ring_branch, ring_branch_host);
    HipBuffer<__half> blocks_row(kMaxBlocks * kIndexerDim);
    Upload(&blocks_row, blocks_host);
    const std::uint32_t block_count =
        (base + spec.depth[t] + 1) / kRatio > first_block
            ? (base + spec.depth[t] + 1) / kRatio - first_block
            : 0;
    if (block_count != 0) {
      q::PoolIndexerBlocks(ring_branch.get(), in.k_gamma.get(),
                           blocks_row.get(), first_block_dev.get(),
                           pos_base.get(), spec.depth[t] + 1, block_count,
                           kRatio, kIndexerDim, kRotary, kTheta, kEps, capacity,
                           nullptr, nullptr, yarn);
      CheckHip(hipDeviceSynchronize(), "branch linear pool row");
      for (std::uint32_t bx = 0; bx < block_count && bx < overlay_blocks;
           ++bx) {
        CompareDeviceSlice(
            blocks_row,
            static_cast<std::size_t>(first_block + bx) * kIndexerDim, overlay,
            (static_cast<std::size_t>(t) * overlay_stride + bx) * kIndexerDim,
            kIndexerDim,
            "branch pool row " + std::to_string(t) + " bx " +
                std::to_string(bx));
      }
    }
    // Linear SelectBlocks reference for row t: use width rows with
    // start_pos = pos_t - t so row t lands at its absolute position while
    // retaining the same Mark thread count / kernel shape.
    HipBuffer<std::uint32_t> start_dev(1);
    Upload(&start_dev, {base + spec.depth[t] - t});
    HipBuffer<std::uint32_t> mask_lin_row(width * kMaskWords);
    HipBuffer<float> scores_lin_row(width * kMaxBlocks);
    CheckHip(hipMemset(scores_lin_row.get(), 0, scores_lin_row.bytes()),
             "branch scores zero");
    q::SelectBlocks(iq.get(), blocks_row.get(), mask_lin_row.get(),
                    scores_lin_row.get(), width, start_dev.get(), 0,
                    kIndexerHeads, kIndexerDim, kRatio, sparse_budget,
                    kMaskWords, kMaxBlocks, nullptr, 0);
    CheckHip(hipDeviceSynchronize(), "branch linear select row");
    CompareDeviceSlice(mask_lin_row, static_cast<std::size_t>(t) * kMaskWords,
                       tree_mask, static_cast<std::size_t>(t) * kMaskWords,
                       kMaskWords,
                       "branch select mask row " + std::to_string(t));
    CompareDeviceSlice(scores_lin_row, static_cast<std::size_t>(t) * kMaxBlocks,
                       tree_scores, static_cast<std::size_t>(t) * kMaxBlocks,
                       kMaxBlocks,
                       "branch select scores row " + std::to_string(t));

    // Materialize this branch's linear KV cache for attention.
    branch_k[t].assign(static_cast<std::size_t>(branch_rows) * kKvWidth,
                       __float2half(0.0F));
    branch_v[t].assign(static_cast<std::size_t>(branch_rows) * kKvWidth,
                       __float2half(0.0F));
    std::copy(live_k_host.begin(), live_k_host.end(), branch_k[t].begin());
    std::copy(live_v_host.begin(), live_v_host.end(), branch_v[t].begin());
    for (std::uint32_t d = 0; d <= spec.depth[t]; ++d) {
      const std::uint32_t slot = spec.path[t][d];
      const std::uint32_t pos = base + d;
      std::copy(
          tree_k_host.begin() + static_cast<std::size_t>(slot) * kKvWidth,
          tree_k_host.begin() + static_cast<std::size_t>(slot + 1) * kKvWidth,
          branch_k[t].begin() + static_cast<std::size_t>(pos) * kKvWidth);
      std::copy(
          tree_v_host.begin() + static_cast<std::size_t>(slot) * kKvWidth,
          tree_v_host.begin() + static_cast<std::size_t>(slot + 1) * kKvWidth,
          branch_v[t].begin() + static_cast<std::size_t>(pos) * kKvWidth);
    }
  }

  const std::size_t out_count = static_cast<std::size_t>(width) * kQWidth;
  const std::size_t partial_stride =
      static_cast<std::size_t>(kHeads) * (kDim + 2);
  HipBuffer<float> out_tree(out_count);
  HipBuffer<float> partials_tree(static_cast<std::size_t>(width) * 8 *
                                 partial_stride);
  HipBuffer<float> out_lin(out_count);
  HipBuffer<float> partials_lin(static_cast<std::size_t>(width) * 8 *
                                partial_stride);
  HipBuffer<__half> cache_k(static_cast<std::size_t>(branch_rows) * kKvWidth);
  HipBuffer<__half> cache_v(static_cast<std::size_t>(branch_rows) * kKvWidth);

  struct Config {
    const char* name;
    bool sparse;
    std::uint32_t splits;
  };
  const Config configs[] = {
      {"branch dense s0", false, 0},
      {"branch dense s8", false, 8},
      {"branch sparse s0", true, 0},
      {"branch sparse s8", true, 8},
  };
  for (const Config& cfg : configs) {
    CheckHip(hipMemset(out_tree.get(), 0, out_tree.bytes()),
             "branch tree out zero");
    if (cfg.splits != 0)
      CheckHip(hipMemset(partials_tree.get(), 0, partials_tree.bytes()),
               "branch tree partials zero");
    q::AttentionTree(
        prep.q.get(), live_k.get(), live_v.get(), prep.k.get(), prep.v.get(),
        cfg.sparse ? tree_mask.get() : nullptr, kMaskWords, out_tree.get(),
        cfg.splits == 0 ? nullptr : partials_tree.get(), cfg.splits, width,
        tbl.positions.get(), tbl.path.get(), tbl.ancestors.get(), base, kHeads,
        kKvHeads, kDim, kRatio, nullptr, nullptr, nullptr, 0, 0);
    CheckHip(hipDeviceSynchronize(), "branch tree attention");
    for (std::uint32_t t = 0; t < width; ++t) {
      Upload(&cache_k, branch_k[t]);
      Upload(&cache_v, branch_v[t]);
      HipBuffer<std::uint32_t> start_dev(1);
      Upload(&start_dev, {base + spec.depth[t] - t});
      CheckHip(hipMemset(out_lin.get(), 0, out_lin.bytes()),
               "branch lin out zero");
      if (cfg.splits != 0)
        CheckHip(hipMemset(partials_lin.get(), 0, partials_lin.bytes()),
                 "branch lin partials zero");
      q::Attention(prep.q.get(), cache_k.get(), cache_v.get(),
                   cfg.sparse ? tree_mask.get() : nullptr, kMaskWords,
                   out_lin.get(),
                   cfg.splits == 0 ? nullptr : partials_lin.get(), cfg.splits,
                   width, start_dev.get(), kHeads, kKvHeads, kDim, kRatio,
                   nullptr, nullptr, nullptr, 0, 0);
      CheckHip(hipDeviceSynchronize(), "branch linear attention");
      CompareDeviceSlice(out_lin, static_cast<std::size_t>(t) * kQWidth,
                         out_tree, static_cast<std::size_t>(t) * kQWidth,
                         kQWidth,
                         std::string(cfg.name) + " row " + std::to_string(t));
      if (cfg.splits != 0) {
        const std::size_t row_part =
            static_cast<std::size_t>(t) * kHeads * cfg.splits * (kDim + 2);
        const std::size_t part_count =
            static_cast<std::size_t>(kHeads) * cfg.splits * (kDim + 2);
        CompareDeviceSlice(
            partials_lin, row_part, partials_tree, row_part, part_count,
            std::string(cfg.name) + " partials row " + std::to_string(t));
      }
      // Gated row result.
      q::SigmoidMul(out_lin.get() + static_cast<std::size_t>(t) * kQWidth,
                    prep.gate.get() + static_cast<std::size_t>(t) * kQWidth,
                    kQWidth, nullptr);
      q::SigmoidMul(out_tree.get() + static_cast<std::size_t>(t) * kQWidth,
                    prep.gate.get() + static_cast<std::size_t>(t) * kQWidth,
                    kQWidth, nullptr);
      CheckHip(hipDeviceSynchronize(), "branch gate");
      CompareDeviceSlice(
          out_lin, static_cast<std::size_t>(t) * kQWidth, out_tree,
          static_cast<std::size_t>(t) * kQWidth, kQWidth,
          std::string(cfg.name) + " gated row " + std::to_string(t));
    }
  }
}

/// Explicit sibling visibility check: poison one leaf sibling's K/V slot and
/// verify every other row's dense and sparse attention output stays byte for
/// byte identical while the poisoned row changes.
void CheckSiblingExclusion() {
  const std::uint32_t base = 513;
  const std::vector<std::uint32_t> depth{0, 1, 2, 3, 3, 1, 2, 3};
  const std::vector<std::int32_t> parent{-1, 0, 1, 2, 2, 0, 5, 6};
  const TreeSpec spec = MakeTree(depth, parent);
  const std::uint32_t width = spec.count;
  TreeTables tbl(spec, base);
  TreeInputs in(width, 0x5B1B1U);
  PreparedTree prep(width);
  CheckPrepareTree(spec, base, in, tbl, &prep, qfn::YarnRope{});

  // Build a sparse mask that includes complete blocks for every row.
  const std::uint32_t first_block = base / kRatio;
  const std::uint32_t overlay_blocks =
      (base + spec.max_depth + 1) / kRatio - first_block;
  const std::uint32_t overlay_stride = std::max(1U, overlay_blocks);
  HipBuffer<__half> live_blocks(kMaxBlocks * kIndexerDim);
  HipBuffer<__half> overlay(static_cast<std::size_t>(width) * overlay_stride *
                            kIndexerDim);
  Upload(&live_blocks, MakeHalves(kMaxBlocks * kIndexerDim, 0x123U, 1.0F));
  Upload(&overlay, MakeHalves(overlay.size(), 0x456U, 1.0F));
  HipBuffer<float> iq(static_cast<std::size_t>(width) * kIndexerHeads *
                      kIndexerDim);
  Upload(&iq, MakeValues(iq.size(), 0x789U, 4.0F));
  HipBuffer<std::uint32_t> mask(width * kMaskWords);
  HipBuffer<float> scores(width * kMaxBlocks);
  q::SelectBlocksTree(iq.get(), live_blocks.get(), overlay.get(), mask.get(),
                      scores.get(), tbl.positions.get(), width, first_block,
                      overlay_stride, kIndexerHeads, kIndexerDim, kRatio, 9,
                      kMaskWords, kMaxBlocks, nullptr, 0);
  CheckHip(hipDeviceSynchronize(), "sibling select");

  const std::size_t out_count = static_cast<std::size_t>(width) * kQWidth;
  HipBuffer<__half> live_k(static_cast<std::size_t>(base) * kKvWidth);
  HipBuffer<__half> live_v(static_cast<std::size_t>(base) * kKvWidth);
  Upload(&live_k, MakeHalves(live_k.size(), 0xAAA, 1.0F));
  Upload(&live_v, MakeHalves(live_v.size(), 0xBBB, 1.0F));
  HipBuffer<float> base_out(out_count), trial_out(out_count);
  HipBuffer<__half> poisoned_k(static_cast<std::size_t>(width) * kKvWidth),
      poisoned_v(static_cast<std::size_t>(width) * kKvWidth);
  CheckHip(hipMemcpy(poisoned_k.get(), prep.k.get(), prep.k.bytes(),
                     hipMemcpyDeviceToDevice),
           "copy tree k");
  CheckHip(hipMemcpy(poisoned_v.get(), prep.v.get(), prep.v.bytes(),
                     hipMemcpyDeviceToDevice),
           "copy tree v");
  // Replace the leaf sibling row 3's K/V with large finite values. No row
  // descends from row 3, and row 4 is its sibling at the same depth.
  const std::uint32_t sibling = 3;
  std::vector<__half> poison_row(kKvWidth);
  for (auto& h : poison_row)
    h = __float2half(512.0F);
  CheckHip(
      hipMemcpy(poisoned_k.get() + static_cast<std::size_t>(sibling) * kKvWidth,
                poison_row.data(), kKvWidth * sizeof(__half),
                hipMemcpyHostToDevice),
      "poison tree k");
  CheckHip(
      hipMemcpy(poisoned_v.get() + static_cast<std::size_t>(sibling) * kKvWidth,
                poison_row.data(), kKvWidth * sizeof(__half),
                hipMemcpyHostToDevice),
      "poison tree v");
  const auto check = [&](bool sparse, std::uint32_t splits) {
    const std::uint32_t* mask_ptr = sparse ? mask.get() : nullptr;
    HipBuffer<float> p_before(static_cast<std::size_t>(width) * 8 * kHeads *
                              (kDim + 2));
    HipBuffer<float> p_after(p_before.bytes() / sizeof(float));
    q::AttentionTree(prep.q.get(), live_k.get(), live_v.get(), prep.k.get(),
                     prep.v.get(), mask_ptr, kMaskWords, base_out.get(),
                     splits == 0 ? nullptr : p_before.get(), splits, width,
                     tbl.positions.get(), tbl.path.get(), tbl.ancestors.get(),
                     base, kHeads, kKvHeads, kDim, kRatio, nullptr, nullptr,
                     nullptr, 0, 0);
    CheckHip(hipDeviceSynchronize(), "sibling baseline");
    q::AttentionTree(prep.q.get(), live_k.get(), live_v.get(), poisoned_k.get(),
                     poisoned_v.get(), mask_ptr, kMaskWords, trial_out.get(),
                     splits == 0 ? nullptr : p_after.get(), splits, width,
                     tbl.positions.get(), tbl.path.get(), tbl.ancestors.get(),
                     base, kHeads, kKvHeads, kDim, kRatio, nullptr, nullptr,
                     nullptr, 0, 0);
    CheckHip(hipDeviceSynchronize(), "sibling poisoned");
    for (std::uint32_t t = 0; t < width; ++t) {
      if (t == sibling)
        continue;
      CompareDeviceSlice(
          base_out, static_cast<std::size_t>(t) * kQWidth, trial_out,
          static_cast<std::size_t>(t) * kQWidth, kQWidth,
          std::string("sibling exclusion row ") + std::to_string(t) +
              (sparse ? " sparse" : " dense"));
    }
    // The poisoned row's own output must change (sanity check that the
    // poison was actually read by its own branch).
    bool changed = false;
    for (std::uint32_t i = 0; i < kQWidth; ++i) {
      float a = 0.0F, b = 0.0F;
      CheckHip(hipMemcpy(&a,
                         base_out.get() +
                             static_cast<std::size_t>(sibling) * kQWidth + i,
                         sizeof(float), hipMemcpyDeviceToHost),
               "sibling read baseline");
      CheckHip(hipMemcpy(&b,
                         trial_out.get() +
                             static_cast<std::size_t>(sibling) * kQWidth + i,
                         sizeof(float), hipMemcpyDeviceToHost),
               "sibling read trial");
      if (std::memcmp(&a, &b, sizeof(float)) != 0) {
        changed = true;
        break;
      }
    }
    if (!changed)
      throw std::runtime_error("sibling poison did not affect its own row");
  };
  check(false, 0);
  check(true, 0);
  check(true, 8);
}

}  // namespace

/// Int8 live-cache rows must match the F16 path within quantization error
/// across dense/sparse attention and split reduction, without touching guards.
void CheckInt8Tree() {
  const std::uint32_t base = 513;
  const std::vector<std::uint32_t> depth{0, 1, 2, 3, 3, 1, 2, 3};
  const std::vector<std::int32_t> parent{-1, 0, 1, 2, 2, 0, 5, 6};
  const TreeSpec spec = MakeTree(depth, parent);
  const std::uint32_t width = spec.count;
  TreeTables tbl(spec, base);
  TreeInputs in(width, 0x1818U);
  PreparedTree prep(width);
  CheckPrepareTree(spec, base, in, tbl, &prep, qfn::YarnRope{});

  const std::uint32_t first_block = base / kRatio;
  const std::uint32_t overlay_blocks =
      (base + spec.max_depth + 1) / kRatio - first_block;
  const std::uint32_t overlay_stride = std::max(1U, overlay_blocks);
  HipBuffer<__half> live_blocks(kMaxBlocks * kIndexerDim);
  HipBuffer<__half> overlay(static_cast<std::size_t>(width) * overlay_stride *
                            kIndexerDim);
  Upload(&live_blocks, MakeHalves(kMaxBlocks * kIndexerDim, 0x123U, 1.0F));
  Upload(&overlay, MakeHalves(overlay.size(), 0x456U, 1.0F));
  HipBuffer<float> iq(static_cast<std::size_t>(width) * kIndexerHeads *
                      kIndexerDim);
  Upload(&iq, MakeValues(iq.size(), 0x789U, 4.0F));
  HipBuffer<std::uint32_t> mask(width * kMaskWords);
  HipBuffer<float> scores(width * kMaxBlocks);
  q::SelectBlocksTree(iq.get(), live_blocks.get(), overlay.get(), mask.get(),
                      scores.get(), tbl.positions.get(), width, first_block,
                      overlay_stride, kIndexerHeads, kIndexerDim, kRatio, 9,
                      kMaskWords, kMaxBlocks, nullptr, 0);
  CheckHip(hipDeviceSynchronize(), "int8 tree select");

  const auto live_k_host =
      MakeHalves(static_cast<std::size_t>(base) * kKvWidth, 0xAAA, 1.0F);
  const auto live_v_host =
      MakeHalves(static_cast<std::size_t>(base) * kKvWidth, 0xBBB, 1.0F);
  HipBuffer<__half> live_k(static_cast<std::size_t>(base) * kKvWidth);
  HipBuffer<__half> live_v(static_cast<std::size_t>(base) * kKvWidth);
  Upload(&live_k, live_k_host);
  Upload(&live_v, live_v_host);

  const std::uint32_t i8_stride = q::KvInt8RowBytes(kKvHeads, kDim);
  const std::size_t i8_total = 16 + std::size_t{base} * i8_stride + 16;
  HipBuffer<std::uint8_t> live_k_i8(i8_total), live_v_i8(i8_total);
  CheckHip(hipMemset(live_k_i8.get(), 0xA5, live_k_i8.bytes()),
           "int8 tree k guard");
  CheckHip(hipMemset(live_v_i8.get(), 0xA5, live_v_i8.bytes()),
           "int8 tree v guard");
  const auto to_float = [](const std::vector<__half>& halves) {
    std::vector<float> floats(halves.size());
    for (std::size_t i = 0; i < halves.size(); ++i)
      floats[i] = __half2float(halves[i]);
    return floats;
  };
  const auto kf_host = to_float(live_k_host);
  const auto vf_host = to_float(live_v_host);
  HipBuffer<float> live_k_f(kf_host.size()), live_v_f(vf_host.size());
  Upload(&live_k_f, kf_host);
  Upload(&live_v_f, vf_host);
  HipBuffer<std::uint32_t> start_zero(1);
  Upload(&start_zero, {0U});
  q::StoreKvInt8(live_k_f.get(),
                 reinterpret_cast<__half*>(live_k_i8.get() + 16), base,
                 kKvHeads, kDim, start_zero.get(), nullptr);
  q::StoreKvInt8(live_v_f.get(),
                 reinterpret_cast<__half*>(live_v_i8.get() + 16), base,
                 kKvHeads, kDim, start_zero.get(), nullptr);
  CheckHip(hipDeviceSynchronize(), "int8 tree store");

  const std::size_t out_count = static_cast<std::size_t>(width) * kQWidth;
  const std::size_t partial_stride =
      static_cast<std::size_t>(kHeads) * (kDim + 2);
  HipBuffer<float> out_f16(out_count), out_i8(out_count);
  HipBuffer<float> partials_f16(static_cast<std::size_t>(width) * 8 *
                                partial_stride);
  HipBuffer<float> partials_i8(partials_f16.bytes() / sizeof(float));
  struct Config {
    const char* name;
    bool sparse;
    std::uint32_t splits;
  };
  for (const Config& cfg :
       std::initializer_list<Config>{{"dense s0", false, 0},
                                     {"dense s8", false, 8},
                                     {"sparse s0", true, 0},
                                     {"sparse s8", true, 8}}) {
    CheckHip(hipMemset(out_f16.get(), 0, out_f16.bytes()), "int8 tree out");
    CheckHip(hipMemset(out_i8.get(), 0, out_i8.bytes()), "int8 tree out8");
    if (cfg.splits != 0) {
      CheckHip(hipMemset(partials_f16.get(), 0, partials_f16.bytes()),
               "int8 tree partials");
      CheckHip(hipMemset(partials_i8.get(), 0, partials_i8.bytes()),
               "int8 tree partials8");
    }
    const std::uint32_t* mask_ptr = cfg.sparse ? mask.get() : nullptr;
    q::AttentionTree(prep.q.get(), live_k.get(), live_v.get(), prep.k.get(),
                     prep.v.get(), mask_ptr, kMaskWords, out_f16.get(),
                     cfg.splits == 0 ? nullptr : partials_f16.get(),
                     cfg.splits, width, tbl.positions.get(), tbl.path.get(),
                     tbl.ancestors.get(), base, kHeads, kKvHeads, kDim, kRatio,
                     nullptr, nullptr, nullptr, 0, 0, q::KvFormat::kF16);
    q::AttentionTree(
        prep.q.get(), reinterpret_cast<const __half*>(live_k_i8.get() + 16),
        reinterpret_cast<const __half*>(live_v_i8.get() + 16), prep.k.get(),
        prep.v.get(), mask_ptr, kMaskWords, out_i8.get(),
        cfg.splits == 0 ? nullptr : partials_i8.get(), cfg.splits, width,
        tbl.positions.get(), tbl.path.get(), tbl.ancestors.get(), base, kHeads,
        kKvHeads, kDim, kRatio, nullptr, nullptr, nullptr, 0, 0,
        q::KvFormat::kInt8);
    CheckHip(hipDeviceSynchronize(), "int8 tree attention");
    const auto a = Download(out_f16, out_count);
    const auto b = Download(out_i8, out_count);
    double worst = 0.0, magnitude = 0.0, total = 0.0;
    for (std::size_t i = 0; i < out_count; ++i) {
      worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
      magnitude = std::max(magnitude, std::abs(double(a[i])));
      total += std::abs(double(a[i]) - double(b[i]));
    }
    const double mean = total / std::max<std::size_t>(1, out_count);
    std::cout << "int8 tree " << cfg.name << ": maxdiff " << worst
              << " mean " << mean << " magnitude " << magnitude << '\n';
    if (!(worst <= 0.02 * magnitude + 5e-3) ||
        !(mean <= 0.002 * magnitude + 5e-4))
      throw std::runtime_error(std::string("int8 tree attention diverged ") +
                               cfg.name);
    if (cfg.splits != 0) {
      const auto pa = Download(partials_f16,
                               static_cast<std::size_t>(width) * cfg.splits *
                                   partial_stride);
      const auto pb = Download(partials_i8, pa.size());
      double pw = 0.0, pm = 0.0;
      for (std::size_t i = 0; i < pa.size(); ++i) {
        pw = std::max(pw, std::abs(double(pa[i]) - double(pb[i])));
        pm = std::max(pm, std::abs(double(pa[i])));
      }
      if (!(pw <= 0.02 * pm + 5e-3))
        throw std::runtime_error(
            std::string("int8 tree partials diverged ") + cfg.name);
    }
  }
  const std::array<std::uint8_t, 16> a5 = [] {
    std::array<std::uint8_t, 16> v{};
    v.fill(0xA5);
    return v;
  }();
  for (const auto* buffer : {&live_k_i8, &live_v_i8}) {
    std::array<std::uint8_t, 16> head{}, tail{};
    CheckHip(hipMemcpy(head.data(), buffer->get(), 16, hipMemcpyDeviceToHost),
             "int8 tree guard head");
    CheckHip(hipMemcpy(tail.data(), buffer->get() + i8_total - 16, 16,
                       hipMemcpyDeviceToHost),
             "int8 tree guard tail");
    if (head != a5 || tail != a5)
      throw std::runtime_error("int8 tree cache overwrote its guard");
  }
  // Packed Lloyd-Max 2-bit live-cache rows: same tree attention paths/masks.
  {
    const std::uint32_t i2_stride = q::KvInt2RowBytes(kKvHeads, kDim);
    const std::size_t i2_total = 16 + std::size_t{base} * i2_stride + 16;
    HipBuffer<std::uint8_t> live_k_i2(i2_total), live_v_i2(i2_total);
    CheckHip(hipMemset(live_k_i2.get(), 0xA5, live_k_i2.bytes()),
             "int2 tree k guard");
    CheckHip(hipMemset(live_v_i2.get(), 0xA5, live_v_i2.bytes()),
             "int2 tree v guard");
    q::StoreKvInt2(live_k_f.get(),
                   reinterpret_cast<__half*>(live_k_i2.get() + 16), base,
                   kKvHeads, kDim, start_zero.get(), nullptr);
    q::StoreKvInt2(live_v_f.get(),
                   reinterpret_cast<__half*>(live_v_i2.get() + 16), base,
                   kKvHeads, kDim, start_zero.get(), nullptr);
    HipBuffer<float> q_i2(kQWidth * width), gate_i2(kQWidth * width);
    HipBuffer<__half> k_tree_i2(std::size_t{width} * kKvWidth),
        v_tree_i2(std::size_t{width} * kKvWidth);
    if (!q::PrepareAttentionTree(
            in.packed.get(), in.stride, in.q_gamma.get(), in.k_gamma.get(),
            q_i2.get(), gate_i2.get(), k_tree_i2.get(), v_tree_i2.get(),
            width, tbl.positions.get(), kHeads, kKvHeads, kDim, kRotary, kTheta,
            kEps, nullptr, nullptr, false, {}, q::KvFormat::kInt2))
      throw std::runtime_error("PrepareAttentionTree int2 rejected geometry");
    CheckHip(hipDeviceSynchronize(), "int2 tree store/prepare");
    HipBuffer<float> out_i2(out_count);
    for (const Config& cfg :
         std::initializer_list<Config>{{"dense s0", false, 0},
                                       {"dense s8", false, 8},
                                       {"sparse s0", true, 0},
                                       {"sparse s8", true, 8}}) {
      CheckHip(hipMemset(out_f16.get(), 0, out_f16.bytes()), "int2 tree out");
      CheckHip(hipMemset(out_i2.get(), 0, out_i2.bytes()), "int2 tree out2");
      if (cfg.splits != 0) {
        CheckHip(hipMemset(partials_f16.get(), 0, partials_f16.bytes()),
                 "int2 tree partials");
        CheckHip(hipMemset(partials_i8.get(), 0, partials_i8.bytes()),
                 "int2 tree partials2");
      }
      const std::uint32_t* mask_ptr = cfg.sparse ? mask.get() : nullptr;
      q::AttentionTree(prep.q.get(), live_k.get(), live_v.get(), prep.k.get(),
                       prep.v.get(), mask_ptr, kMaskWords, out_f16.get(),
                       cfg.splits == 0 ? nullptr : partials_f16.get(),
                       cfg.splits, width, tbl.positions.get(), tbl.path.get(),
                       tbl.ancestors.get(), base, kHeads, kKvHeads, kDim,
                       kRatio, nullptr, nullptr, nullptr, 0, 0,
                       q::KvFormat::kF16);
      q::AttentionTree(
          q_i2.get(),
          reinterpret_cast<const __half*>(live_k_i2.get() + 16),
          reinterpret_cast<const __half*>(live_v_i2.get() + 16),
          k_tree_i2.get(), v_tree_i2.get(), mask_ptr, kMaskWords,
          out_i2.get(),
          cfg.splits == 0 ? nullptr : partials_i8.get(), cfg.splits, width,
          tbl.positions.get(), tbl.path.get(), tbl.ancestors.get(), base,
          kHeads, kKvHeads, kDim, kRatio, nullptr, nullptr, nullptr, 0, 0,
          q::KvFormat::kInt2);
      CheckHip(hipDeviceSynchronize(), "int2 tree attention");
      const auto a = Download(out_f16, out_count);
      const auto b = Download(out_i2, out_count);
      double worst = 0.0, magnitude = 0.0, total = 0.0;
      for (std::size_t i = 0; i < out_count; ++i) {
        worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
        magnitude = std::max(magnitude, std::abs(double(a[i])));
        total += std::abs(double(a[i]) - double(b[i]));
      }
      const double mean = total / std::max<std::size_t>(1, out_count);
      std::cout << "int2 tree " << cfg.name << ": maxdiff " << worst
                << " mean " << mean << " magnitude " << magnitude << '\n';
      if (!(worst <= 0.35 * magnitude + 0.02) ||
          !(mean <= 0.06 * magnitude + 2e-3))
        throw std::runtime_error(std::string("int2 tree attention diverged ") +
                                 cfg.name);
      if (cfg.splits != 0) {
        const auto pa = Download(partials_f16,
                                 static_cast<std::size_t>(width) * cfg.splits *
                                     partial_stride);
        const auto pb = Download(partials_i8, pa.size());
        double pw = 0.0, pm = 0.0;
        for (std::size_t i = 0; i < pa.size(); ++i) {
          pw = std::max(pw, std::abs(double(pa[i]) - double(pb[i])));
          pm = std::max(pm, std::abs(double(pa[i])));
        }
        if (!(pw <= 0.35 * pm + 0.02))
          throw std::runtime_error(
              std::string("int2 tree partials diverged ") + cfg.name);
      }
    }
    for (const auto* buffer : {&live_k_i2, &live_v_i2}) {
      std::array<std::uint8_t, 16> head{}, tail{};
      CheckHip(hipMemcpy(head.data(), buffer->get(), 16, hipMemcpyDeviceToHost),
               "int2 tree guard head");
      CheckHip(hipMemcpy(tail.data(), buffer->get() + i2_total - 16, 16,
                         hipMemcpyDeviceToHost),
               "int2 tree guard tail");
      if (head != a5 || tail != a5)
        throw std::runtime_error("int2 tree cache overwrote its guard");
    }
  }
}

int main() {
  try {
    std::uint32_t seed = 0x7EE00000U;
    // Chain-shaped trees: widths 1..8, base alignment 0..3, dense/sparse,
    // splits, lists and budgets; byte-exact against linear Forward rows.
    for (std::uint32_t base = 512; base < 516; ++base) {
      for (std::uint32_t width = 1; width <= 8; ++width) {
        CheckChainCase(base, width, seed++, qfn::YarnRope{});
      }
    }
    // YaRN path of prepare, rope, pool and selection.
    CheckChainCase(513, 4, seed++, Yarn(1.5625F));
    CheckChainCase(515, 8, seed++, Yarn(2.5F));
    CheckChainCase(512, 1, seed++, qfn::YarnRope{});

    // Tie handling with identical zero scores.
    CheckSelectionTies(513);
    CheckSelectionTies(514);

    // Branching trees: shallow fork, DFlash2-shaped fork, deep fork.
    const TreeSpec fork5 = MakeTree({0, 1, 2, 1, 2}, {-1, 0, 1, 0, 3});
    const TreeSpec fork8a =
        MakeTree({0, 1, 2, 3, 3, 1, 2, 3}, {-1, 0, 1, 2, 2, 0, 5, 6});
    const TreeSpec fork8b =
        MakeTree({0, 1, 1, 2, 3, 4, 5, 6}, {-1, 0, 0, 2, 3, 4, 5, 6});
    const TreeSpec fork7 =
        MakeTree({0, 1, 2, 3, 1, 2, 3}, {-1, 0, 1, 2, 0, 4, 5});
    for (std::uint32_t base = 512; base < 516; ++base) {
      CheckBranchCase(fork5, base, seed++);
      CheckBranchCase(fork8a, base, seed++);
      CheckBranchCase(fork8b, base, seed++);
      CheckBranchCase(fork7, base, seed++);
    }
    CheckSiblingExclusion();
    CheckInt8Tree();
    std::cout << "tree attention/QSA ops: all byte-exact checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "tree attention/QSA ops failed: " << error.what() << '\n';
    return 1;
  }
}
