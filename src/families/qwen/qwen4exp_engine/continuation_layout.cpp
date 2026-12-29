#include "src/families/qwen/qwen4exp_engine/continuation_layout.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <stdexcept>

#include "src/families/qwen/qwen4exp_engine/mtp_policy.hpp"

namespace gufo::models::qwen4exp {
namespace {
bool IsDraft(ContinuationPart part) {
  return part == ContinuationPart::kDraftKey ||
         part == ContinuationPart::kDraftValue ||
         part == ContinuationPart::kDraftPooledKeys ||
         part == ContinuationPart::kDraftRawKeys ||
         part == ContinuationPart::kDraftRing ||
         part == ContinuationPart::kDraftResidual;
}
bool IsPool(ContinuationPart part) {
  return part == ContinuationPart::kPooledKeys ||
         part == ContinuationPart::kDraftPooledKeys;
}
}  // namespace

ContinuationLayout::ContinuationLayout(const Config& c, bool mtp,
                                       std::uint32_t context,
                                       std::uint32_t kept_rows,
                                       std::size_t draft_window_bytes,
                                       std::uint32_t trunk_shards,
                                       KvFormat kv,
                                       std::uint32_t draft_ring_rows,
                                       bool index_raw_int8, bool block_int8)
    : context_(context), ratio_(c.compress_ratio), mtp_(mtp) {
  if (!context || context > c.MaxContextLength() || !ratio_ ||
      !c.full_attention_interval || !c.num_layers || !c.AttentionKvDim() ||
      !c.indexer_head_dim || !c.indexer_top_k || !c.ssm_conv_kernel ||
      !c.ssm_head_dim || !c.ssm_num_v_heads || !c.HcDim() || !c.vocab_size ||
      (mtp && !kept_rows) || !trunk_shards ||
      c.ssm_num_k_heads % trunk_shards || c.ssm_num_v_heads % trunk_shards ||
      c.num_kv_heads % trunk_shards)
    throw std::invalid_argument("invalid qwen4exp continuation geometry");
  // This rank's trunk heads, as the device model keeps them.
  const std::size_t key_dim =
      std::size_t{c.ssm_num_k_heads / trunk_shards} * c.ssm_head_dim;
  const std::size_t value_heads = c.ssm_num_v_heads / trunk_shards;
  const std::size_t conv_channels = 2 * key_dim + value_heads * c.ssm_head_dim;
  const std::size_t kv_heads = c.num_kv_heads / trunk_shards;
  const std::size_t kv_row = KvCacheRowBytes(
      static_cast<std::uint32_t>(kv_heads), c.head_dim, kv);
  const std::size_t draft_kv_row = KvCacheRowBytes(
      static_cast<std::uint32_t>(c.num_kv_heads), c.head_dim, kv);
  // Every pass pools the indexer blocks it completes, so a frontier keeps at
  // most one incomplete block of raw keys.
  raw_capacity_ = std::min(context, std::max(ratio_ - 1, 1U));
  const std::size_t raw_row =
      IndexRawRowBytes(c.indexer_head_dim, index_raw_int8);
  const std::size_t block_row =
      IndexBlockRowBytes(c.indexer_head_dim, block_int8);
  const auto add = [&](ContinuationPart part, std::size_t row,
                       std::size_t state, std::uint32_t layer = 0) {
    const auto id = static_cast<std::uint32_t>(components_.size() + 1);
    components_.push_back({{{id},
                            1,
                            row ? cache::ComponentKind::kAppendRows
                                : cache::ComponentKind::kPrivateState,
                            row,
                            row ? cache::Rows{256} : 0,
                            state},
                           part,
                           layer});
  };
  add(ContinuationPart::kTokens, sizeof(std::int32_t), 0);
  add(ContinuationPart::kLogits, 0, std::size_t{c.vocab_size} * sizeof(float));
  add(ContinuationPart::kMetadata, 0, kContinuationMetadataBytes);
  for (std::uint32_t layer = 0; layer < c.num_layers; ++layer) {
    if (c.IsLinearLayer(layer)) {
      add(ContinuationPart::kConvolution, 0,
          std::size_t{c.ssm_conv_kernel - 1} * conv_channels * sizeof(float),
          layer);
      add(ContinuationPart::kRecurrent, 0,
          value_heads * c.ssm_head_dim * c.ssm_head_dim * sizeof(float), layer);
    } else {
      add(ContinuationPart::kKey, kv_row, 0, layer);
      add(ContinuationPart::kValue, kv_row, 0, layer);
      add(ContinuationPart::kPooledKeys, block_row, 0, layer);
      add(ContinuationPart::kRawKeys, 0,
          std::size_t{raw_capacity_} * raw_row, layer);
    }
  }
  if (c.ple_layer >= 0)
    add(ContinuationPart::kPleHistory, 0,
        std::size_t{c.PleConvHistory()} * c.HcDim() * sizeof(float));
  if (mtp) {
    if (draft_ring_rows != 0) {
      add(ContinuationPart::kDraftRing, 0,
          std::size_t{2} * draft_ring_rows * draft_kv_row);
    } else {
      add(ContinuationPart::kDraftKey, draft_kv_row, 0);
      add(ContinuationPart::kDraftValue, draft_kv_row, 0);
      add(ContinuationPart::kDraftPooledKeys, block_row, 0);
      add(ContinuationPart::kDraftRawKeys, 0,
          std::size_t{raw_capacity_} * raw_row);
    }
    add(ContinuationPart::kDraftResidual, 0,
        std::size_t{c.HcDim()} * sizeof(float));
    add(ContinuationPart::kKeptHidden, 0,
        std::size_t{kept_rows} * c.HcDim() * sizeof(float));
  }
  if (draft_window_bytes)
    add(ContinuationPart::kDraftWindow, 0, draft_window_bytes);
}

std::vector<cache::ComponentPosition> ContinuationLayout::Positions(
    std::uint32_t target, std::uint32_t draft, std::uint32_t blocks,
    std::uint32_t draft_blocks) const {
  if (target > context_ || draft > target || blocks > target / ratio_ ||
      draft_blocks > draft / ratio_ ||
      target - blocks * ratio_ > raw_capacity_ ||
      draft - draft_blocks * ratio_ > raw_capacity_ ||
      (!mtp_ && (draft || draft_blocks))) {
    std::fprintf(stderr,
                 "continuation frontier check failed: target=%u draft=%u "
                 "blocks=%u draft_blocks=%u ratio=%u raw_capacity=%zu "
                 "mtp=%d context=%u\n",
                 target, draft, blocks, draft_blocks, ratio_, raw_capacity_,
                 mtp_ ? 1 : 0, context_);
    throw std::invalid_argument("invalid qwen4exp continuation frontier");
  }
  std::vector<cache::ComponentPosition> positions;
  positions.reserve(components_.size());
  for (const auto& component : components_) {
    const bool draft_part = IsDraft(component.part);
    // Private state belongs to this target checkpoint, including the lagging
    // predictor's residual and raw ring. Its execution frontier is recorded
    // by the draft row components and private metadata.
    positions.push_back(
        {component.descriptor.id,
         component.descriptor.kind == cache::ComponentKind::kPrivateState
             ? target
         : IsPool(component.part) ? (draft_part ? draft_blocks : blocks)
                                  : (draft_part ? draft : target)});
  }
  return positions;
}

std::size_t ContinuationLayout::PrivateBytes() const noexcept {
  std::size_t bytes = 0;
  for (const auto& component : components_)
    bytes += component.descriptor.state_bytes;
  return bytes;
}
std::vector<ContinuationBackingClass> ContinuationLayout::BackingPlan(
    std::size_t ram, std::uint32_t concurrency) const {
  if (!concurrency || concurrency > kMaxDecodeSessions)
    throw std::invalid_argument("invalid continuation backing concurrency");
  // Private frontiers, rows and tails share the same committed pages. Fixed
  // per-component classes can exhaust private backing while rows remain free.
  // Contiguous page groups retain one payload owner and charge all slack.
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header)
    return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks)
    return {};
  return {{page, blocks, header + blocks * per_block}};
}

std::size_t ContinuationLayout::RowBytes(std::uint32_t target,
                                         std::uint32_t draft,
                                         std::uint32_t blocks,
                                         std::uint32_t draft_blocks) const {
  const auto positions = Positions(target, draft, blocks, draft_blocks);
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < components_.size(); ++i)
    bytes += components_[i].descriptor.row_bytes * positions[i].valid_rows;
  return bytes;
}
}  // namespace gufo::models::qwen4exp
