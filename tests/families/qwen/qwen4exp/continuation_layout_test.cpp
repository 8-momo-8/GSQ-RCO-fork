#include "src/families/qwen/qwen4exp_engine/continuation_layout.hpp"

#include <algorithm>
#include <iostream>
#include <map>
#include <stdexcept>

#include "src/families/qwen/qwen4exp_engine/mtp_policy.hpp"

namespace qfn = gufo::models::qwen4exp;
namespace cache = gufo::cache;

namespace {
void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

qfn::Config ProductionGeometry() {
  qfn::Config c;
  c.num_layers = 48;
  c.full_attention_interval = 4;
  c.context_length = 262144;
  c.hidden_size = 2560;
  c.hc_count = 4;
  c.vocab_size = 248320;
  c.num_kv_heads = 2;
  c.head_dim = 256;
  c.indexer_head_dim = 128;
  c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 48;
  c.ple_layer = 1;
  c.ple_ngram_size = 3;
  c.ple_conv_kernel = 4;
  return c;
}

template<class F>
void Reject(F&& f) {
  bool rejected = false;
  try {
    f();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected, "invalid geometry or frontier accepted");
}

void Check(bool mtp) {
  const auto c = ProductionGeometry();
  const qfn::ContinuationLayout layout(c, mtp, 100000, 8);
  Require(layout.Components().size() == (mtp ? 130 : 124),
          "state inventory omitted a component");
  // Raw indexer keys: at most one incomplete four-token block per attention
  // layer (3 x 128 f32), since every pass pools the blocks it completes.
  Require(layout.PrivateBytes() == (mtp ? 119420576 : 119050400),
          "private byte claim differs from independent geometry");
  Require(layout.RawCapacity() == 3,
          "raw ring reserve exceeds one incomplete block");
  for (const auto target : {32768U, 100000U}) {
    const auto draft = mtp ? target - 1 : 0;
    const auto positions =
        layout.Positions(target, draft, target / 4, draft / 4);
    // Twelve target attention layers, thirteen with the predictor. Two
    // 512-element f16 KV rows each; one 128-element f16 pool per four tokens;
    // host token history has four bytes per target token.
    const auto expected =
        std::size_t{target} * 25348 +
        (mtp ? std::size_t{draft} * 2048 + std::size_t{draft / 4} * 256 : 0);
    Require(layout.RowBytes(target, draft, target / 4, draft / 4) == expected,
            "row byte claim used target position for the draft or pools");
    for (std::size_t i = 0; i < positions.size(); ++i) {
      const auto& component = layout.Components()[i];
      Require(component.descriptor.id.value == i + 1,
              "component IDs are not unique and stable");
      if (component.descriptor.kind == cache::ComponentKind::kPrivateState)
        Require(positions[i].valid_rows == target,
                "private state does not attest the checkpoint boundary");
      if (component.part == qfn::ContinuationPart::kDraftKey)
        Require(positions[i].valid_rows == draft,
                "predictor KV lost its independent frontier");
      if (component.part == qfn::ContinuationPart::kDraftPooledKeys)
        Require(positions[i].valid_rows == draft / 4,
                "predictor pools are counted in tokens");
    }
  }
  // Pools are complete before the budget too: an unpooled backlog is not a
  // valid frontier. A checkpoint can hold an unfinished pool and a lagging
  // predictor together.
  (void)layout.Positions(2048, mtp ? 2047 : 0, 512, mtp ? 511 : 0);
  (void)layout.Positions(1027, mtp ? 1026 : 0, 256, mtp ? 256 : 0);
  (void)layout.Positions(2051, mtp ? 2049 : 0, 512, mtp ? 512 : 0);
  Reject([&] { (void)layout.Positions(2048, mtp ? 2047 : 0, 0, 0); });
  Reject([&] { (void)layout.Positions(8, 0, 1, 0); });
  Reject([&] { (void)layout.Positions(2049, 0, 0, 0); });
  Reject([&] { (void)layout.Positions(100001, 0, 25000, 0); });
  Reject([&] { (void)layout.Positions(10, 11, 2, 2); });
  Reject([&] { (void)layout.Positions(10, 0, 3, 0); });
  Reject([&] { (void)layout.Positions(10, mtp ? 9 : 0, 2, 3); });
  if (!mtp)
    Reject([&] { (void)layout.Positions(10, 1, 2, 0); });
  const qfn::ContinuationLayout short_layout(c, mtp, 1000, 8);
  Require(short_layout.RawCapacity() == 3,
          "short contexts reserve an unreachable raw frontier");
  const qfn::ContinuationLayout tiny_layout(c, mtp, 2, 8);
  Require(tiny_layout.RawCapacity() == 2,
          "tiny contexts reserve an unreachable raw frontier");
  auto no_ple = c;
  no_ple.ple_layer = -1;
  const qfn::ContinuationLayout no_ple_layout(no_ple, mtp, 100000, 8);
  Require(layout.PrivateBytes() - no_ple_layout.PrivateBytes() == 368640,
          "PLE history inventory is incorrect");
}
void CheckExtendedContext(bool mtp) {
  const auto native = ProductionGeometry();
  Reject([&] {
    qfn::ContinuationLayout layout(native, mtp, native.context_length + 1, 8);
  });
  for (const auto context : {409600U, 655360U}) {
    auto scaled = native;
    scaled.rope_scaling = {.factor = context == 409600 ? 1.5625F : 2.5F,
                           .original_context = 262144};
    const qfn::ContinuationLayout layout(scaled, mtp, context, 8);
    Require(scaled.context_length == 262144,
            "continuation scaling rewrote the native context");
    Require(layout.Components().size() == (mtp ? 130 : 124),
            "extended context changed the state inventory");
    Require(layout.RawCapacity() == 3,
            "extended context inflated the bounded raw ring");
    for (const auto target : {262145U, context}) {
      const auto draft = mtp ? target - 1 : 0;
      // Twelve layers of 2048 KV bytes per token and 256 pooled bytes per
      // complete four-token block, plus four history bytes per token.
      const auto expected =
          std::size_t{target} * 24580 + std::size_t{target / 4} * 3072 +
          (mtp ? std::size_t{draft} * 2048 + std::size_t{draft / 4} * 256 : 0);
      Require(layout.RowBytes(target, draft, target / 4, draft / 4) == expected,
              "extended frontier lost target or predictor rows");
    }
    Reject([&] {
      qfn::ContinuationLayout too_large(scaled, mtp, context + 1, 8);
    });
    Reject([&] { (void)layout.Positions(context + 1, 0, context / 4, 0); });
  }
}
void CheckInt8Layout(bool mtp) {
  const auto c = ProductionGeometry();
  const qfn::ContinuationLayout layout(c, mtp, 100000, 8, 0, 1,
                                       qfn::KvFormat::kInt8);
  Require(layout.Components().size() == (mtp ? 130 : 124),
          "int8 layout changed the component inventory");
  Require(layout.PrivateBytes() == (mtp ? 119420576 : 119050400),
          "int8 layout changed private state bytes");
  for (const auto& component : layout.Components()) {
    if (component.part == qfn::ContinuationPart::kKey ||
        component.part == qfn::ContinuationPart::kValue ||
        component.part == qfn::ContinuationPart::kDraftKey ||
        component.part == qfn::ContinuationPart::kDraftValue)
      Require(component.descriptor.row_bytes == 528,
              "int8 K/V row is not 512 codes plus 16 scale bytes");
    if (component.part == qfn::ContinuationPart::kPooledKeys ||
        component.part == qfn::ContinuationPart::kDraftPooledKeys)
      Require(component.descriptor.row_bytes == 256,
              "int8 layout changed pooled fp16 key rows");
  }
  for (const auto target : {32768U, 100000U}) {
    const auto draft = mtp ? target - 1 : 0;
    const auto expected =
        std::size_t{target} * 12676 + std::size_t{target / 4} * 3072 +
        (mtp ? std::size_t{draft} * 1056 + std::size_t{draft / 4} * 256 : 0);
    Require(layout.RowBytes(target, draft, target / 4, draft / 4) == expected,
            "int8 continuation row byte claim mismatch");
  }
  const qfn::ContinuationLayout half(c, mtp, 100000, 8, 0, 2,
                                      qfn::KvFormat::kInt8);
  Require(half.Components().size() == layout.Components().size(),
          "int8 TP layout changed components");
  for (std::size_t i = 0; i < layout.Components().size(); ++i) {
    const auto& a = layout.Components()[i];
    const auto& b = half.Components()[i];
    const bool split = a.part == qfn::ContinuationPart::kKey ||
                       a.part == qfn::ContinuationPart::kValue;
    if (split)
      Require(b.descriptor.row_bytes == 272,
              "int8 TP rank K/V row is not 256 codes plus 16 scale bytes");
    else
      Require(b.descriptor.row_bytes == a.descriptor.row_bytes,
              "int8 TP changed a whole component");
  }
}
void CheckIndexInt8Layout(bool mtp) {
  const auto c = ProductionGeometry();
  const qfn::ContinuationLayout layout(c, mtp, 100000, 8, 0, 1,
                                       qfn::KvFormat::kF16, 0, true, true);
  Require(layout.Components().size() == (mtp ? 130 : 124),
          "index int8 layout changed the component inventory");
  Require(layout.PrivateBytes() ==
              (mtp ? std::size_t{119420576} - 14820
                   : std::size_t{119050400} - 13680),
          "index int8 private byte claim differs from independent geometry");
  for (const auto& component : layout.Components()) {
    if (component.part == qfn::ContinuationPart::kPooledKeys ||
        component.part == qfn::ContinuationPart::kDraftPooledKeys)
      Require(component.descriptor.row_bytes == 132,
              "index int8 pooled key row is not 128 codes plus a f32 scale");
    if (component.part == qfn::ContinuationPart::kRawKeys ||
        component.part == qfn::ContinuationPart::kDraftRawKeys)
      Require(component.descriptor.state_bytes ==
                  std::size_t{layout.RawCapacity()} * 132,
              "index int8 raw ring does not use 128 codes plus a f32 scale");
  }
  for (const auto target : {32768U, 100000U}) {
    const auto draft = mtp ? target - 1 : 0;
    const auto expected =
        std::size_t{target} * 24580 + std::size_t{target / 4} * 1584 +
        (mtp ? std::size_t{draft} * 2048 + std::size_t{draft / 4} * 132 : 0);
    Require(layout.RowBytes(target, draft, target / 4, draft / 4) == expected,
            "index int8 continuation row byte claim mismatch");
  }
}
void CheckInt2Layout(bool mtp) {
  const auto c = ProductionGeometry();
  const qfn::ContinuationLayout layout(c, mtp, 100000, 8, 0, 1,
                                       qfn::KvFormat::kInt2);
  Require(layout.Components().size() == (mtp ? 130 : 124),
          "int2 layout changed the component inventory");
  Require(layout.PrivateBytes() == (mtp ? 119420576 : 119050400),
          "int2 layout changed private state bytes");
  for (const auto& component : layout.Components()) {
    if (component.part == qfn::ContinuationPart::kKey ||
        component.part == qfn::ContinuationPart::kValue ||
        component.part == qfn::ContinuationPart::kDraftKey ||
        component.part == qfn::ContinuationPart::kDraftValue)
      Require(component.descriptor.row_bytes == 136,
              "int2 K/V row is not 128 packed bytes plus 8 mean/sigma bytes");
    if (component.part == qfn::ContinuationPart::kPooledKeys ||
        component.part == qfn::ContinuationPart::kDraftPooledKeys)
      Require(component.descriptor.row_bytes == 256,
              "int2 layout changed pooled fp16 key rows");
  }
  for (const auto target : {32768U, 100000U}) {
    const auto draft = mtp ? target - 1 : 0;
    const auto expected =
        std::size_t{target} * 3268 + std::size_t{target / 4} * 3072 +
        (mtp ? std::size_t{draft} * 272 + std::size_t{draft / 4} * 256 : 0);
    Require(layout.RowBytes(target, draft, target / 4, draft / 4) == expected,
            "int2 continuation row byte claim mismatch");
  }
  const qfn::ContinuationLayout half(c, mtp, 100000, 8, 0, 2,
                                      qfn::KvFormat::kInt2);
  Require(half.Components().size() == layout.Components().size(),
          "int2 TP layout changed components");
  for (std::size_t i = 0; i < layout.Components().size(); ++i) {
    const auto& a = layout.Components()[i];
    const auto& b = half.Components()[i];
    const bool split = a.part == qfn::ContinuationPart::kKey ||
                       a.part == qfn::ContinuationPart::kValue;
    if (split)
      Require(b.descriptor.row_bytes == 68,
              "int2 TP rank K/V row is not 64 packed bytes plus 4 mean/sigma bytes");
    else
      Require(b.descriptor.row_bytes == a.descriptor.row_bytes,
              "int2 TP changed a whole component");
  }
}
void CheckInt2ColdKvFootprint() {
  auto c = ProductionGeometry();
  c.num_layers = 10;
  c.full_attention_interval = 1;
  c.context_length = 1048576;
  const qfn::ContinuationLayout layout(c, false, c.context_length, 8, 0, 1,
                                       qfn::KvFormat::kInt2);
  constexpr std::uint32_t kTokens = 1048576;
  constexpr std::uint64_t kRowBytes = 136;
  Require(qfn::KvInt2DataBytes(2, 256) == 128,
          "int2 WHT payload is not 128 packed bytes");
  Require(qfn::KvInt2HeaderBytes(2, 256) == 8,
          "int2 WHT header is not 8 mean/sigma bytes");
  Require(qfn::KvInt2RowBytes(2, 256) == kRowBytes,
          "int2 WHT row stride changed");
  const auto positions = layout.Positions(kTokens, 0, kTokens / 4, 0);
  Require(positions.size() == layout.Components().size(),
          "int2 cold-KV positions do not cover the component inventory");
  std::uint64_t components = 0, bytes_per_token = 0, cold_bytes = 0;
  for (std::size_t i = 0; i < layout.Components().size(); ++i) {
    const auto& component = layout.Components()[i];
    if (component.part != qfn::ContinuationPart::kKey &&
        component.part != qfn::ContinuationPart::kValue)
      continue;
    Require(component.descriptor.kind == cache::ComponentKind::kAppendRows,
            "int2 cold-KV rows are not exact append rows");
    Require(component.descriptor.row_bytes == kRowBytes,
            "int2 cold-KV row is not 136 bytes");
    Require(component.descriptor.rows_per_chunk == 256,
            "int2 cold-KV append chunk geometry changed");
    Require(positions[i].valid_rows == kTokens,
            "int2 cold-KV frontier was pruned");
    ++components;
    bytes_per_token += component.descriptor.row_bytes;
    cold_bytes +=
        std::uint64_t{component.descriptor.row_bytes} * positions[i].valid_rows;
  }
  Require(components == 20, "ten attention layers must have twenty K/V rows");
  Require(bytes_per_token == 2720, "int2 K+V must occupy 2720 bytes/token");
  Require(cold_bytes == 2852126720ULL,
          "int2 K+V must occupy 2.65625 GiB at 1M tokens");
  Require(cold_bytes == std::uint64_t{10} * 2 * kRowBytes * kTokens,
          "int2 cold-KV footprint formula mismatch");
}

void CheckBacking(bool mtp, std::uint32_t context, std::uint32_t concurrency,
                  std::size_t ram, std::size_t checkpoints,
                  std::size_t independent_rows) {
  const auto c = ProductionGeometry();
  const qfn::ContinuationLayout layout(c, mtp, context, 8);
  std::size_t available = 0, required = 0;
  std::size_t bytes = 0;
  for (const auto& allocation : layout.BackingPlan(ram, concurrency)) {
    Require(allocation.block_bytes % 4096 == 0 && allocation.blocks != 0,
            "invalid physical backing class");
    Require(allocation.metadata_bytes >= 4096 + allocation.blocks * 1024,
            "backing plan omitted allocator headroom");
    Require(allocation.block_bytes == 65536,
            "backing pages cannot serve all components");
    available += allocation.blocks;
    bytes +=
        allocation.block_bytes * allocation.blocks + allocation.metadata_bytes;
  }
  Require(bytes <= (ram - (4ULL << 20)) / 10 * 9,
          "physical backing exceeds the startup budget");
  for (const auto& component : layout.Components()) {
    const auto& d = component.descriptor;
    const auto payload = d.kind == cache::ComponentKind::kPrivateState
                             ? d.state_bytes
                             : d.rows_per_chunk * d.row_bytes;
    const auto pages = (payload + 65535) / 65536;
    if (d.kind == cache::ComponentKind::kPrivateState)
      required += pages * checkpoints;
    else {
      const bool pooled =
          component.part == qfn::ContinuationPart::kPooledKeys ||
          component.part == qfn::ContinuationPart::kDraftPooledKeys;
      const auto rows =
          pooled ? independent_rows / c.compress_ratio : independent_rows;
      required += pages * ((rows + d.rows_per_chunk - 1) / d.rows_per_chunk +
                           checkpoints);
    }
  }
  // Independent physical demands, including shared-class collisions and a
  // partial tail per checkpoint. A row-heavy pool must not strand most of its
  // budget while private state already refuses feasible histories.
  Require(available >= required,
          "feasible capture envelope does not fit committed pages");
  Require(layout.BackingPlan(1 << 20, concurrency).empty(),
          "tiny budgets should leave cache metadata headroom");
  Reject([&] { (void)layout.BackingPlan(ram, 0); });
  Reject([&] { (void)layout.BackingPlan(ram, qfn::kMaxDecodeSessions + 1); });
}
}  // namespace

int main() {
  try {
    Check(false);
    Check(true);
    for (const auto mtp : {false, true}) {
      CheckExtendedContext(mtp);
      CheckInt8Layout(mtp);
      CheckInt2Layout(mtp);
      CheckIndexInt8Layout(mtp);
      CheckBacking(mtp, 32768, 2, 8ULL << 30, 32, 2 * 32768);
      CheckBacking(mtp, 32768, 2, 2ULL << 30, 8, 2 * 4096);
      CheckBacking(mtp, 4096, 8, 8ULL << 30, 8, 8 * 4096);
      CheckBacking(mtp, 4096, 16, 8ULL << 30, 16, 16 * 4096);
      CheckBacking(mtp, 133760, 1, 8ULL << 30, 8, 2 * 100000);
    }
    CheckInt2ColdKvFootprint();
    const auto c = ProductionGeometry();
    // Under TP=2 each rank caches its half of every trunk GDN and attention
    // block, as its device model keeps them; the MTP block stays whole.
    {
      const qfn::ContinuationLayout whole(c, true, 100000, 8);
      const qfn::ContinuationLayout half(c, true, 100000, 8, 0, 2);
      Require(half.Components().size() == whole.Components().size(),
              "a TP rank caches the same components");
      std::size_t halved = 0;
      for (std::size_t i = 0; i < whole.Components().size(); ++i) {
        const auto& a = whole.Components()[i];
        const auto& b = half.Components()[i];
        const bool split = a.part == qfn::ContinuationPart::kConvolution ||
                           a.part == qfn::ContinuationPart::kRecurrent ||
                           a.part == qfn::ContinuationPart::kKey ||
                           a.part == qfn::ContinuationPart::kValue;
        const auto divisor = split ? 2U : 1U;
        Require(
            b.part == a.part &&
                b.descriptor.row_bytes * divisor == a.descriptor.row_bytes &&
                b.descriptor.state_bytes * divisor == a.descriptor.state_bytes,
            "a TP rank caches its share of the split trunk blocks only");
        halved += split;
      }
      Require(halved == 2 * 36 + 2 * 12, "every trunk mixer block is halved");
      Reject(
          [&] { qfn::ContinuationLayout layout(c, false, 100000, 8, 0, 0); });
      Reject(
          [&] { qfn::ContinuationLayout layout(c, false, 100000, 8, 0, 3); });
    }
    Reject([&] { qfn::ContinuationLayout layout(c, false, 0, 8); });
    Reject([&] { qfn::ContinuationLayout layout(c, true, 100000, 0); });
    auto bad = c;
    bad.compress_ratio = 0;
    Reject([&] { qfn::ContinuationLayout layout(bad, false, 100000, 8); });
    std::cout << "Flash-Next continuation geometry: PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
