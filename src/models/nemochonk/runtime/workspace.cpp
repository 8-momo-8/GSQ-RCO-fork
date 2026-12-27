#include "src/models/nemochonk/runtime/workspace.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <string>

#include "src/models/nemochonk/runtime/engine.hpp"

namespace gufo::models::nemochonk {

NemoWorkspace::~NemoWorkspace() {
  for (void* pointer : allocations) {
    if (pointer != nullptr)
      (void)hipFree(pointer);
  }
  allocations.clear();
}

bool NemoWorkspace::Init(uint32_t cap, uint32_t mchunk, uint32_t max_context,
                         std::string* error) {
  if (cap == 0) {
    if (error)
      *error = "workspace capacity must be positive";
    return false;
  }
  capacity = cap;
  moe_chunk = std::max<uint32_t>(1, std::min<uint32_t>(mchunk, cap));
  moe_slots = moe_chunk * kNTopExperts;

  auto allocate = [&](void** out, std::size_t bytes) -> bool {
    *out = nullptr;
    void* pointer = nullptr;
    const hipError_t status = gufo::hip::AllocateDevice(&pointer, bytes);
    if (status != hipSuccess || pointer == nullptr) {
      if (error)
        *error = std::string("NemoChonk workspace allocation failed: ") +
                 hipGetErrorString(status);
      return false;
    }
    allocations.push_back(pointer);
    *out = pointer;
    return true;
  };
  auto alloc_f32 = [&](float** out, std::size_t count) {
    return allocate(reinterpret_cast<void**>(out), count * sizeof(float));
  };

  const std::size_t n = cap;
  const std::size_t D = kNEmbd;
  const std::size_t channels = kNGdpChannels;
  const std::size_t attn_q_size = kNAttnHeads * kNAttnHeadDim;

  bool ok = true;
  ok &= alloc_f32(&x, n * D);
  ok &= alloc_f32(&h, n * D);
  ok &= alloc_f32(&cur, n * D);
  ok &= alloc_f32(&shortcut, n * D);
  ok &= alloc_f32(&update, n * D);
  ok &= alloc_f32(&normed, n * D);
  ok &= alloc_f32(&hidden, n * D);
  ok &= alloc_f32(&temp, n * D);
  ok &= alloc_f32(&s0, n * D);
  ok &= alloc_f32(&s1, n * D);
  ok &= alloc_f32(&s2, n * D);

  ok &= alloc_f32(&qkv, n * channels);
  ok &= alloc_f32(&gdp_conv, n * kFusedGdpRows);
  ok &= alloc_f32(&gdp_q_norm, n * kNGdpHeads * kNGdpD);
  ok &= alloc_f32(&gdp_k_norm, n * kNGdpR * kNGdpHeads * kNGdpD);
  ok &= alloc_f32(&gdp_v_norm, n * kNGdpR * kNGdpHeads * kNGdpD);
  ok &= alloc_f32(&gdp_q, n * kNGdpHeads * kNGdpD);
  ok &= alloc_f32(&gdp_k, n * kNGdpHeads * kNGdpR * kNGdpD);
  ok &= alloc_f32(&gdp_v, n * kNGdpHeads * kNGdpR * kNGdpD);
  ok &= alloc_f32(&gdp_g, n * kNGdpHeads);
  ok &= alloc_f32(&gdp_beta, n * kNGdpHeads * kNGdpR);
  ok &= alloc_f32(&gdp_raw, n * kNGdpHeads * kNGdpV);
  ok &= alloc_f32(&gdp_gate, n * kNGdpHeads * kNGdpV);
  ok &= alloc_f32(&gdp_alpha, n * kNGdpHeads);
  ok &= alloc_f32(&gdp_beta_logits, n * kNGdpHeads * kNGdpR);

  ok &= alloc_f32(&attn_q, n * attn_q_size);
  ok &= alloc_f32(&attn_k, n * kNAttnHeadDim);
  ok &= alloc_f32(&attn_v, n * kNAttnHeadDim);
  ok &= alloc_f32(&attn_out, n * attn_q_size);
  ok &= alloc_f32(&indexer_norm, n * kNEmbd);
  ok &= alloc_f32(&indexer_q, n * kNIndexHeads * kNIndexDim);
  ok &= alloc_f32(&indexer_k, n * kNIndexDim);
  ok &= alloc_f32(&indexer_w, n * kNIndexHeads);
  const uint32_t indexer_context = std::max<uint32_t>(max_context, 2048u);
  const std::uint64_t budget = std::uint64_t{128} << 20;
  indexer_chunk_rows = static_cast<uint32_t>(std::max<std::uint64_t>(
      kIndexerChunkRows,
      std::min<std::uint64_t>(
          1024, budget / (std::uint64_t{indexer_context} * sizeof(float)))));
  ok &= alloc_f32(&indexer_scores,
                  (std::size_t)indexer_chunk_rows * indexer_context);
  ok &= allocate(reinterpret_cast<void**>(&indexer_topk),
                 n * kNIndexTopK * sizeof(int32_t));
  ok &= allocate(reinterpret_cast<void**>(&indexer_topk_count),
                 n * sizeof(uint32_t));
  ok &= alloc_f32(&input_embd, n * kNEmbd);
  ok &= allocate(reinterpret_cast<void**>(&input_embd_mask), n);

  ok &= alloc_f32(&ffn_up, n * 12288);
  ok &= alloc_f32(&ffn_down, n * kNEmbd);
  ok &= alloc_f32(&latent, n * kNLatent);
  ok &= alloc_f32(&latent_norm, n * kNLatent);
  ok &= alloc_f32(&shared_up, n * kExpertFF);
  ok &= alloc_f32(&shared_down, n * kNEmbd);
  ok &= alloc_f32(&latent_up, n * kNEmbd);
  ok &= alloc_f32(&moe_up, (std::size_t)moe_slots * kExpertFF);
  ok &= alloc_f32(&moe_down, (std::size_t)moe_slots * kNLatent);
  ok &= allocate(reinterpret_cast<void**>(&route_ids),
                 n * kNTopExperts * sizeof(int32_t));
  ok &= alloc_f32(&route_weights, n * kNTopExperts);
  ok &= allocate(reinterpret_cast<void**>(&moe_offsets),
                 (kNExperts + 1) * sizeof(int32_t));
  ok &= allocate(reinterpret_cast<void**>(&iq_tiles), 2048 * sizeof(int32_t));
  ok &= allocate(reinterpret_cast<void**>(&iq_ntiles), sizeof(uint32_t));
  ok &= allocate(reinterpret_cast<void**>(&latent16), n * kNLatent * 2);
  ok &= allocate(reinterpret_cast<void**>(&moe_up16),
                 (std::size_t)moe_slots * kExpertFF * 2);
  ok &= allocate(reinterpret_cast<void**>(&moe_down16),
                 (std::size_t)moe_slots * kNLatent * 2);
  ok &= allocate(reinterpret_cast<void**>(&shared_x0),
                 (std::size_t)cap * kNEmbd * 2);
  ok &= allocate(reinterpret_cast<void**>(&shared_x1),
                 (std::size_t)cap * kExpertFF * 2);
  ok &= allocate(reinterpret_cast<void**>(&moe_sorted),
                 (std::size_t)n * kNTopExperts * sizeof(int32_t));
  ok &= allocate(reinterpret_cast<void**>(&moe_active),
                 kNExperts * sizeof(int32_t));
  ok &= allocate(reinterpret_cast<void**>(&moe_active_count), sizeof(uint32_t));
  const std::size_t q8_tiles = (n + 15) / 16;
  ok &= allocate(reinterpret_cast<void**>(&moe_q8_up),
                 q8_tiles * (kNEmbd / 32) * 576);
  ok &= allocate(reinterpret_cast<void**>(&moe_q8_down),
                 q8_tiles * (kExpertFF / 32) * 576);

  ok &= alloc_f32(&mtp_e, n * D);
  ok &= alloc_f32(&mtp_h, n * D);
  ok &= alloc_f32(&mtp_concat, n * 2 * D);
  ok &= alloc_f32(&mtp_x, n * D);
  ok &= alloc_f32(&mtp_out, n * D);
  ok &= allocate(reinterpret_cast<void**>(&token_ids), n * sizeof(int32_t));
  ok &= alloc_f32(&logits, (std::size_t)kMaxOutputRows * kNVocab);
  ok &= alloc_f32(&head_screen,
                  (std::size_t)2 * kMaxOutputRows * kNVocab + kMaxOutputRows);
  ok &= alloc_f32(&head_stats, (std::size_t)kMaxOutputRows * 2 * (kNEmbd / 32));
  ok &= allocate(reinterpret_cast<void**>(&head_best),
                 (std::size_t)kMaxOutputRows * sizeof(uint64_t));
  if (!ok)
    return false;
  if (hipDeviceSynchronize() != hipSuccess) {
    if (error)
      *error = "NemoChonk workspace synchronization failed";
    return false;
  }
  return true;
}

}  // namespace gufo::models::nemochonk
