#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gufo::models::nemochonk {

inline constexpr uint32_t kIndexerChunkRows = 8;

struct NemoWorkspace {
  uint32_t capacity{0};
  uint32_t moe_chunk{0};
  uint32_t moe_slots{0};
  uint32_t indexer_chunk_rows{kIndexerChunkRows};
  static constexpr uint32_t kMaxOutputRows = 8;
  std::vector<void*> allocations;

  float* x{nullptr};
  float* h{nullptr};
  float* cur{nullptr};
  float* shortcut{nullptr};
  float* update{nullptr};
  float* normed{nullptr};
  float* hidden{nullptr};
  float* temp{nullptr};

  float* s0{nullptr};
  float* s1{nullptr};
  float* s2{nullptr};

  float* qkv{nullptr};
  float* gdp_conv{nullptr};
  float* gdp_q_norm{nullptr};
  float* gdp_k_norm{nullptr};
  float* gdp_v_norm{nullptr};
  float* gdp_q{nullptr};
  float* gdp_k{nullptr};
  float* gdp_v{nullptr};
  float* gdp_g{nullptr};
  float* gdp_beta{nullptr};
  float* gdp_raw{nullptr};
  float* gdp_gate{nullptr};
  float* gdp_alpha{nullptr};
  float* gdp_beta_logits{nullptr};

  float* attn_q{nullptr};
  float* attn_k{nullptr};
  float* attn_v{nullptr};
  float* attn_out{nullptr};
  float* indexer_norm{nullptr};
  float* indexer_q{nullptr};
  float* indexer_k{nullptr};
  float* indexer_w{nullptr};
  float* indexer_scores{nullptr};
  int32_t* indexer_topk{nullptr};
  uint32_t* indexer_topk_count{nullptr};
  float* input_embd{nullptr};
  uint8_t* input_embd_mask{nullptr};

  float* ffn_up{nullptr};
  float* ffn_down{nullptr};

  float* latent{nullptr};
  float* latent_norm{nullptr};
  float* shared_up{nullptr};
  float* shared_down{nullptr};
  float* latent_up{nullptr};

  float* moe_up{nullptr};
  float* moe_down{nullptr};
  int32_t* route_ids{nullptr};
  float* route_weights{nullptr};
  int32_t* moe_offsets{nullptr};
  int32_t* iq_tiles{nullptr};
  uint32_t* iq_ntiles{nullptr};
  uint16_t* latent16{nullptr};
  uint16_t* moe_up16{nullptr};
  uint16_t* moe_down16{nullptr};
  uint16_t* shared_x0{nullptr};
  uint16_t* shared_x1{nullptr};
  uint8_t* moe_q8_up{nullptr};
  uint8_t* moe_q8_down{nullptr};
  int32_t* moe_sorted{nullptr};
  int32_t* moe_active{nullptr};
  uint32_t* moe_active_count{nullptr};

  // MTP draft block scratch (one block).
  float* mtp_e{nullptr};
  float* mtp_h{nullptr};
  float* mtp_concat{nullptr};
  float* mtp_x{nullptr};
  float* mtp_out{nullptr};

  int32_t* token_ids{nullptr};
  float* logits{nullptr};
  // Greedy output-head screen (two bound planes per token row plus lbmax).
  float* head_screen{nullptr};
  float* head_stats{nullptr};
  uint64_t* head_best{nullptr};

  NemoWorkspace() = default;
  ~NemoWorkspace();
  NemoWorkspace(const NemoWorkspace&) = delete;
  NemoWorkspace& operator=(const NemoWorkspace&) = delete;

  bool Init(uint32_t cap, uint32_t mchunk, uint32_t max_context,
            std::string* error);
};

}  // namespace gufo::models::nemochonk
