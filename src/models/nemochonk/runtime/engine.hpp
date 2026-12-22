#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/nemochonk/runtime/kernels.hpp"
#include "src/models/nemochonk/text/tokenizer.hpp"

namespace gufo::models::nemochonk {

inline constexpr uint32_t kNEmbd = 3072;
inline constexpr uint32_t kNStreams = 3;
inline constexpr uint32_t kNVocab = 262144;
inline constexpr uint32_t kNLayer = 40;     // trunk blocks in the GGUF
inline constexpr uint32_t kNMtpLayer = 40;  // block index of the MTP head
inline constexpr uint32_t kNAttnHeads = 16;
inline constexpr uint32_t kNAttnHeadDim = 256;
inline constexpr uint32_t kNIndexHeads = 4;
inline constexpr uint32_t kNIndexDim = 128;
inline constexpr uint32_t kNIndexTopK = 2048;
inline constexpr uint32_t kNGdpHeads = 24;
inline constexpr uint32_t kNGdpD = 128;
inline constexpr uint32_t kNGdpV = 64;
inline constexpr uint32_t kNGdpR = 3;
inline constexpr uint32_t kNGdpChannels = 16896;
inline constexpr uint32_t kNExperts = 512;
inline constexpr uint32_t kNTopExperts = 10;
inline constexpr uint32_t kExpertFF = 4096;
inline constexpr uint32_t kNLatent = 768;
inline constexpr uint32_t kNExpertBytesPerUp =
    (kExpertFF * (kNLatent / 32) * 17);
inline constexpr uint32_t kNExpertBytesPerDown =
    (kNLatent * (kExpertFF / 32) * 17);
// Native safetensors layout sizes (without the GGUF interleaved block wrapper).
inline constexpr uint32_t kNExpertPackedUpBytes = kExpertFF * (kNLatent / 2);
inline constexpr uint32_t kNExpertScaleUpBytes = kExpertFF * (kNLatent / 32);
inline constexpr uint32_t kNExpertPackedDownBytes = kNLatent * (kExpertFF / 2);
inline constexpr uint32_t kNExpertScaleDownBytes = kNLatent * (kExpertFF / 32);
inline constexpr uint32_t kNGdpStateFloats = kNGdpHeads * kNGdpV * kNGdpD;
inline constexpr uint32_t kNConvStateFloats = 3 * kNGdpChannels;
inline constexpr uint32_t kMaxVerifyTokens = 8;  // t0 + up to 7 drafts
inline constexpr uint32_t kGdpSnapshotSlots = kMaxVerifyTokens - 1;
inline constexpr uint32_t kDraftHeadVocab = 131072;  // MTP draft-head rows
inline constexpr uint32_t kFusedGdpRows = 18528;      // q,k,v,gate,alpha,beta
inline constexpr uint32_t kFusedGdpGate = 16896;
inline constexpr uint32_t kFusedGdpAlpha = 18432;
inline constexpr uint32_t kFusedGdpBeta = 18456;

enum class DenseFormat : uint8_t {
  kBF16 = 0,
  kF32 = 1,
  kQ8_0 = 2,
  kQ8_0Gguf = 3,
  kQ5_K = 4,
  kQ6_K = 5,
};

struct DenseWeight {
  const uint16_t* data{nullptr};
  const uint8_t* q8_qs{nullptr};   // packed Q8_0 GGUF int8 rows [rows][q8_ldq]
  const uint8_t* q8_raw{nullptr};  // original GGUF Q8_0 blocks for prefill
  const uint8_t* q4_qs{nullptr};   // optional decode copy: packed int4 rows
  const uint16_t* q4_d{nullptr};   // optional decode copy: F16 scales
  uint8_t lowbit_bits{4};          // q4_qs/q4_d code width: 4, 5 or 6
  const uint16_t* q8_d{nullptr};   // packed Q8_0 GGUF F16 scales [rows][cols/32]
  uint32_t q8_ldq{0};
  uint32_t rows{0};
  uint32_t cols{0};
  DenseFormat format{DenseFormat::kBF16};
  // Matrix id in the NPU bfpgemm arena when this projection is offloaded;
  // -1 keeps the GPU kernel.
  int npu_id{-1};
  bool f32_bf16_exact{false};
  [[nodiscard]] bool is_f32() const noexcept {
    return format == DenseFormat::kF32;
  }
  [[nodiscard]] bool is_q8() const noexcept {
    return format == DenseFormat::kQ8_0;
  }
};

struct VecF32 {
  const float* data{nullptr};
  uint32_t size{0};
};

struct NemoLayerWeights {
  bool is_gdp{false};
  bool is_attention{false};
  bool has_ffn{false};
  bool is_moe{false};

  VecF32 attn_norm;
  VecF32 hc_attn_read, hc_attn_write, hc_attn_mix;  // 3 scalars each
  VecF32 hc_ffn_read, hc_ffn_write, hc_ffn_mix;
  VecF32 hc_moe_read;

  // GDP mixer (is_gdp)
  DenseWeight gdp_wq, gdp_wk, gdp_wv, gdp_wo, gdp_wg;
  VecF32 ssm_conv1d;  // [channels][4] F32
  DenseWeight ssm_alpha, ssm_beta;
  VecF32 ssm_a, ssm_dt_b, ssm_norm;

  // DSA attention (is_attention)
  DenseWeight attn_wq, attn_wk, attn_wv, attn_wo;
  DenseWeight indexer_q_b, indexer_k, indexer_proj;
  VecF32 indexer_q_norm_w, indexer_q_norm_b, indexer_k_norm_w, indexer_k_norm_b;

  // FFN norm and dense FFN
  VecF32 ffn_norm;
  DenseWeight ffn_up, ffn_down;

  // MoE
  DenseWeight moe_gate_inp, moe_latent_down, moe_latent_up;
  DenseWeight moe_shared_up, moe_shared_down;
  VecF32 moe_exp_probs_b;
  VecF32 moe_routed_norm, moe_pre_exp_norm;
  const uint8_t* gdp_fused_qs{nullptr};
  const uint16_t* gdp_fused_d{nullptr};
  const uint8_t* experts_up{nullptr};
  const uint8_t* experts_down{nullptr};
  uint16_t experts_up_type{39};
  uint16_t experts_down_type{39};
  uint64_t experts_up_bytes{0};
  uint64_t experts_down_bytes{0};
  // Native safetensors layout: packed nibble weights separately from E8M0
  // per-32 scale bytes, both expert-major and row-major within an expert.
  const uint8_t* experts_up_scale{nullptr};
  const uint8_t* experts_down_scale{nullptr};

  // MTP-only (block kNMtpLayer)
  DenseWeight nextn_eh_proj;
  VecF32 nextn_enorm, nextn_hnorm, nextn_shared_head_norm;
};

struct NemoOptions {
  uint32_t max_context{4096};
  uint32_t prefill_batch{8192};
  bool load_mtp{false};
  std::string mtp_path;
  bool dense_q8{true};
  bool npu{false};
  bool lowbit_dense{false};
};

class DenseNpu;
class NemoModel;
class NemoWorkspace;
namespace native_vision {
class VisionEncoder;
}

class NemoSession {
public:
  ~NemoSession();
  NemoSession(const NemoSession&) = delete;
  NemoSession& operator=(const NemoSession&) = delete;

  // Append token(s) at the current position. Output rows are indices within
  // this batch; their logits are copied into last_logits_.
  bool Evaluate(const int* tokens, uint32_t n, uint32_t pos0,
                std::span<const uint32_t> output_rows, std::string* error);
  // As Evaluate, but rows with use_embedding[t] != 0 take their input from
  // embeddings[t] instead of the token table (precomputed image embeddings).
  bool EvaluateWithEmbeddings(const int* tokens, uint32_t n, uint32_t pos0,
                              std::span<const uint32_t> output_rows,
                              std::span<const float> embeddings,
                              std::span<const uint8_t> use_embedding,
                              std::string* error);
  // Greedy decode evaluation: exact argmax rows only (no full logits).
  bool EvaluateGreedy(const int* tokens, uint32_t n, uint32_t pos0,
                      std::span<const uint32_t> output_rows,
                      std::string* error);
  // Speculative verification: evaluates n <= kMaxVerifyTokens tokens, keeps
  // logits for every row and GDP/conv snapshots after token counts 1..n-1.
  bool EvaluateVerify(const int* tokens, uint32_t n, uint32_t pos0,
                      std::string* error);
  // Greedy speculative verification: computes only the exact argmax token
  // per row through the lossless bit-plane screen, returning it in argmax.
  bool EvaluateVerifyGreedy(const int* tokens, uint32_t n, uint32_t pos0,
                            std::vector<int32_t>* argmax, std::string* error);
  [[nodiscard]] const std::vector<int32_t>& LastArgmax() const noexcept {
    return last_argmax_;
  }
  [[nodiscard]] bool HasFullLogits() const noexcept {
    return last_logits_.size() == last_rows_ * kNVocab && last_rows_ != 0;
  }
  bool MaterializeLogits(std::string* error);
  // Selects how many of the verified tokens stay committed (1..n), restoring
  // the GDP/conv snapshot when fewer than n and keeping row accepted-1 logits.
  bool CommitVerified(uint32_t accepted, uint32_t pos0, std::string* error);
  bool Reset(std::string* error);
  [[nodiscard]] uint32_t Position() const noexcept { return position_; }
  void SetPosition(uint32_t position) noexcept { position_ = position; }
  [[nodiscard]] const std::vector<float>& LastLogits() const noexcept {
    return last_logits_;
  }
  [[nodiscard]] uint32_t LogitsRows() const noexcept { return last_rows_; }
  // Target h_nextn rows of the last Evaluate/EvaluateVerify batch.
  [[nodiscard]] const std::vector<float>& LastHidden() const noexcept {
    return last_hidden_;
  }
  // MTP draft block helpers (use_mtp sessions only). CatchUp updates the MTP
  // KV cache for tokens at pos0..pos0+n-1 from their target h_nextn rows.
  // The MTP layer pairs token t with target hidden t-1, so the first token at
  // position 0 has no pair and is skipped; MTP position is target position - 1.
  bool MtpCatchUp(const int* tokens, uint32_t n, uint32_t pos0,
                  const float* target_hidden, std::string* error,
                  std::span<const float> embeddings = {},
                  std::span<const uint8_t> use_embedding = {});
  void MtpBeginDrafts() noexcept { mtp_draft_h_ = mtp_pending_h_; }
  // `pos` is the target token position of `token`; its MTP position is pos - 1.
  bool MtpDraftStep(int token, uint32_t pos, std::string* error);
  [[nodiscard]] const std::vector<float>& MtpLogits() const noexcept {
    return mtp_logits_;
  }
  [[nodiscard]] const std::vector<float>& MtpDraftHidden() const noexcept {
    return mtp_draft_h_;
  }
  [[nodiscard]] const std::vector<float>& MtpPendingHidden() const noexcept {
    return mtp_pending_h_;
  }
  void SetMtpPendingHidden(std::span<const float> hidden);

  [[nodiscard]] std::size_t SnapshotBytes() const noexcept;
  bool SaveSnapshot(std::vector<std::uint8_t>* out, std::string* error) const;
  bool LoadSnapshot(std::span<const std::uint8_t> data, std::string* error);

private:
  friend class NemoModel;
  NemoSession(std::shared_ptr<NemoModel> model, uint32_t max_context,
              bool use_mtp);

  bool EnsureMtpState(std::string* error);
  bool EvaluateImpl(const int* tokens, uint32_t n, uint32_t pos0,
                    std::span<const uint32_t> output_rows,
                    std::span<const float> embeddings,
                    std::span<const uint8_t> use_embedding, std::string* error);
  bool MtpCatchUpImpl(const int* tokens, uint32_t n, uint32_t pos0,
                      const float* h_input, std::span<const float> embeddings,
                      std::span<const uint8_t> use_embedding,
                      std::string* error);
  bool MtpDraftImpl(int token, uint32_t pos, std::string* error);
  bool MatmulDense(const DenseWeight& w, const float* x, float* out, uint32_t n,
                   const char* what, std::string* error,
                   void* stream = nullptr);
  bool MatmulDensePrepared(const DenseWeight& w, const float* x, float* out,
                           uint32_t n, const char* what, std::string* error,
                           void* stream = nullptr);
  std::uint16_t* MtpKvLayer() noexcept;
  const std::uint16_t* MtpKvLayer() const noexcept;

  std::shared_ptr<NemoModel> model_;
  uint32_t max_context_{0};
  uint32_t position_{0};
  bool use_mtp_{false};
  uint32_t last_rows_{0};
  bool output_greedy_argmax_{false};
  bool capture_snapshots_{false};
  const float* prepared_half_x_{nullptr};
  uint32_t prepared_half_n_{0};
  uint32_t prepared_half_cols_{0};
  bool prepared_half_valid_{false};
  const float* prepared_q8_x_{nullptr};
  uint32_t prepared_q8_n_{0};
  uint32_t prepared_q8_cols_{0};
  bool prepared_q8_valid_{false};
  uint32_t capture_tokens_{0};
  uint32_t gdp_snapshot_stride_{0};
  uint32_t verified_tokens_{0};

  // Persistent per-session device state.
  float* gdp_state_{nullptr};    // [GDP layers][state + conv]
  uint16_t* kv_cache_{nullptr};  // [attention layers][K|V|IK][max_context][dim]
  float* gdp_snapshots_{nullptr};  // [slots][GDP layers][state + conv]
  float* mtp_state_{nullptr};
  std::vector<float> last_logits_;
  std::vector<int32_t> last_argmax_;
  std::vector<float> last_hidden_;
  std::vector<float> mtp_pending_h_;
  std::vector<float> mtp_draft_h_;
  std::vector<float> mtp_logits_;
};

class NemoModel : public std::enable_shared_from_this<NemoModel> {
public:
  ~NemoModel();
  NemoModel(const NemoModel&) = delete;
  NemoModel& operator=(const NemoModel&) = delete;

  static std::shared_ptr<NemoModel> Load(const std::string& model_path,
                                         const NemoOptions& options,
                                         std::string* error);

  [[nodiscard]] std::unique_ptr<NemoSession> CreateSession(
      uint32_t max_context, bool use_mtp, std::string* error) const;

  [[nodiscard]] const text::Tokenizer& Tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] uint32_t NativeContext() const noexcept {
    return native_context_;
  }
  [[nodiscard]] uint32_t MaxContext() const noexcept {
    return options_.max_context;
  }
  [[nodiscard]] uint32_t PrefillBatch() const noexcept {
    return options_.prefill_batch;
  }
  [[nodiscard]] bool HasMtp() const noexcept { return options_.load_mtp; }
  void* aux_stream_{nullptr};
  void* aux_start_event_{nullptr};
  void* aux_done_event_{nullptr};
  [[nodiscard]] std::size_t ResidentBytes() const noexcept {
    return weight_bytes_;
  }
  [[nodiscard]] std::size_t VerifySnapshotBytes(bool use_mtp) const noexcept {
    if (!use_mtp)
      return 0;
    return static_cast<std::size_t>(n_gdp_layers_) *
           (kNGdpStateFloats + kNConvStateFloats) * kGdpSnapshotSlots *
           sizeof(float);
  }
  [[nodiscard]] const native_vision::VisionEncoder* Vision() const noexcept {
    return vision_.get();
  }
  [[nodiscard]] std::size_t SessionStateBytes(uint32_t max_context,
                                              bool use_mtp) const;
  [[nodiscard]] std::string ModelName() const { return model_name_; }

  [[nodiscard]] float RmsEps() const noexcept { return rms_eps_; }
  [[nodiscard]] float NormEps() const noexcept { return norm_eps_; }
  [[nodiscard]] bool HasDecayMin() const noexcept { return has_decay_min_; }
  [[nodiscard]] float DecayMin() const noexcept { return decay_min_; }

private:
  friend class NemoSession;

  NemoModel();

  bool LoadWeights(const std::string& path, std::string* error);
  bool LoadSafetensorsWeights(const std::string& path, std::string* error);
  bool EvaluateBatch(NemoSession& session, const int* tokens, uint32_t n,
                     uint32_t pos0, std::span<const uint32_t> output_rows,
                     std::string* error);

  NemoOptions options_;
  std::shared_ptr<void> weight_allocation_;  // owns the device allocation
  std::shared_ptr<void> draft_head_allocation_;
  std::shared_ptr<void> gdp_fused_allocation_;
  std::shared_ptr<void> head_plane_allocation_;
  const std::uint8_t* head_hi4_{nullptr};
  const std::uint8_t* head_lo4_{nullptr};
  const std::uint8_t* draft_head_qs_{nullptr};
  const std::uint16_t* draft_head_d_{nullptr};
  std::uint32_t draft_head_rows_{0};
  std::size_t weight_bytes_{0};
  std::unique_ptr<native_vision::VisionEncoder> vision_;
  std::unique_ptr<text::Tokenizer> tokenizer_;
  std::unique_ptr<NemoWorkspace> workspace_;
  std::unique_ptr<DenseNpu> npu_;
  mutable std::mutex eval_mutex_;

  DenseWeight token_embd_;
  DenseWeight output_;
  VecF32 output_norm_;
  VecF32 hc_head_read_;

  uint32_t native_context_{1048576};
  float rms_eps_{1e-5f};
  float norm_eps_{1e-6f};
  float expert_scale_{3.16f};
  bool has_decay_min_{false};
  float decay_min_{0.0f};
  bool experts_native_layout_{false};
  bool experts_custom_mx4i_{false};
  std::string model_name_;
  uint32_t n_gdp_layers_{0};
  uint32_t n_attention_layers_{0};
  uint32_t attn_layer_index_[kNLayer + 1]{};
  uint32_t gdp_layer_index_[kNLayer + 1]{};
  NemoLayerWeights layers_[kNLayer + 1];
};

}  // namespace gufo::models::nemochonk
