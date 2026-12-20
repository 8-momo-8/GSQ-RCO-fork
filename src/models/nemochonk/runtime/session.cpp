#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/models/nemochonk/runtime/dense_npu.hpp"
#include "src/models/nemochonk/runtime/engine.hpp"
#include "src/models/nemochonk/runtime/workspace.hpp"
#include "src/models/nemochonk/kernels/rocm/nc_kernels.hpp"
#include "src/models/nemochonk/kernels/rocm/nc_prefill.hpp"

namespace gufo::models::nemochonk {

namespace {

constexpr uint64_t kSnapshotMagic = 0x4e454d4f534e4150ull;  // "NEMOSNAP"

struct SnapshotHeader {
  uint64_t magic;
  uint32_t version;
  uint32_t max_context;
  uint32_t position;
  uint32_t n_gdp;
  uint32_t n_attn;
  uint32_t reserved;
};

constexpr uint32_t kSnapshotVersion = 1;

bool CheckKernel(int rc, const char* what, std::string* error) {
  static const bool debug = std::getenv("NEMO_DEBUG") != nullptr;
  if (debug) {
    std::fprintf(stderr, "nemo kernel: %s\n", what);
    std::fflush(stderr);
  }
  if (rc == 0)
    return true;
  if (error != nullptr)
    *error = std::string("NemoChonk kernel failed: ") + what;
  return false;
}

void* DeviceAlloc(std::size_t bytes) {
  void* pointer = nullptr;
  const hipError_t status = gufo::hip::AllocateDevice(&pointer, bytes);
  if (status != hipSuccess || pointer == nullptr)
    throw std::runtime_error(std::string("NemoChonk allocation failed: ") +
                             hipGetErrorString(status));
  return pointer;
}

constexpr uint32_t kKvDim = 256;
constexpr uint32_t kIndexDim = 128;
constexpr uint32_t kKvLayerU16 = kKvDim + kKvDim + kIndexDim;  // 640

bool HipMatmulDense(const DenseWeight& w, const float* x, float* out,
                    uint32_t n, const char* what, std::string* error,
                    void* stream = nullptr) {
  if (w.format == DenseFormat::kF32) {
    if (w.f32_bf16_exact && n >= 32) {
      return CheckKernel(nemo_matmul_f32_exact(
                             reinterpret_cast<const float*>(w.data), x, out,
                             w.rows, w.cols, n),
                         what, error);
    }
    return CheckKernel(nemo_matmul_f32(reinterpret_cast<const float*>(w.data),
                                       x, out, w.rows, w.cols, n),
                       what, error);
  }
  if (w.format == DenseFormat::kQ8_0) {
    return CheckKernel(
        nemo_matmul_q8_0(reinterpret_cast<const uint8_t*>(w.data), x, out,
                         w.rows, w.cols, n),
        what, error);
  }
  if (w.format == DenseFormat::kQ8_0Gguf) {
    if ((stream == nullptr || n == 1) && w.q4_qs != nullptr && n <= 8) {
      if (w.lowbit_bits == 5)
        return CheckKernel(
            nemo_q5s_gemv_tokens_stream(w.q4_qs, w.q4_d, x, out, w.rows,
                                        w.cols, n, stream),
            what, error);
      if (w.lowbit_bits == 6)
        return CheckKernel(
            nemo_q6s_gemv_tokens_stream(w.q4_qs, w.q4_d, x, out, w.rows,
                                        w.cols, n, stream),
            what, error);
      return CheckKernel(
          nemo_q4_gemv_tokens_stream(w.q4_qs, w.q4_d, x, out, w.rows, w.cols,
                                     n, stream),
          what, error);
    }
    if (stream != nullptr) {
      return CheckKernel(
          nemo_matmul_q8_0_gguf_packed_stream(w.q8_qs, w.q8_d, w.q8_ldq, x,
                                              out, w.rows, w.cols, n, stream),
          what, error);
    }
    return CheckKernel(
        nemo_matmul_q8_0_gguf_packed(w.q8_qs, w.q8_d, w.q8_ldq, x, out,
                                     w.rows, w.cols, n),
        what, error);
  }
  if (w.format == DenseFormat::kQ6_K) {
    return CheckKernel(nemo_matmul_q6_k(
                           reinterpret_cast<const uint8_t*>(w.data), x, out,
                           w.rows, w.cols, n),
                       what, error);
  }
  if (w.format == DenseFormat::kQ5_K)
    return false;
  return CheckKernel(nemo_matmul_bf16(w.data, x, out, w.rows, w.cols, n), what,
                     error);
}

bool LaunchGgufExperts(uint16_t type, const uint8_t* w, uint64_t expert_bytes,
                       const int32_t* ids, uint32_t slots, const float* x,
                       uint32_t x_slot, uint32_t slots_per_x, float* y,
                       uint32_t m, uint32_t k, const char* what,
                       std::string* error, bool f16_pair = false) {
  if (type == 39u) {
    if (f16_pair)
      return CheckKernel(nemo_mxfp4_gemv_experts_f16(w, expert_bytes, ids,
                                                     slots, x, x_slot,
                                                     slots_per_x, y, m, k),
                         what, error);
    return CheckKernel(nemo_mxfp4_gemv_experts(w, expert_bytes, ids, slots, x,
                                               x_slot, slots_per_x, y, m, k),
                       what, error);
  }
  return CheckKernel(nemo_iq_gemv_experts(static_cast<int>(type), w,
                                          expert_bytes, ids, slots, x, x_slot,
                                          slots_per_x, y, m, k),
                     what, error);
}

// BfpGemm's fixed dispatch overhead only pays off on prefill-sized batches;
// decode and speculative-verify rows stay on the GPU kernels.
constexpr uint32_t kNpuDenseMinTokens = 256;

}  // namespace

bool NemoSession::MatmulDense(const DenseWeight& w, const float* x, float* out,
                              uint32_t n, const char* what,
                              std::string* error, void* stream) {
  if (stream == nullptr && model_->options_.lowbit_dense && n <= 8 &&
      &w == &model_->output_ && model_->draft_head_qs_ != nullptr &&
      model_->draft_head_rows_ == w.rows) {
    return CheckKernel(nemo_q4_gemv_tokens(model_->draft_head_qs_,
                                           model_->draft_head_d_, x, out,
                                           w.rows, w.cols, n),
                       what, error);
  }
  DenseNpu* npu = model_->npu_.get();
  if (npu != nullptr && w.npu_id >= 0 && n >= kNpuDenseMinTokens &&
      !npu->failed()) {
    std::string npu_error;
    if (npu->Run(w.npu_id, x, out, n, w.cols, w.rows, &npu_error))
      return true;
    std::fprintf(stderr,
                 "nemochonk npu: %s failed (%s); falling back to the GPU\n",
                 what, npu_error.c_str());
  }
  return HipMatmulDense(w, x, out, n, what, error, stream);
}

bool NemoSession::MatmulDensePrepared(const DenseWeight& w, const float* x,
                                      float* out, uint32_t n, const char* what,
                                      std::string* error, void* stream) {
  const bool w8a8_small = w.rows < 128;
  if (stream == nullptr && n >= 96 && w.format == DenseFormat::kQ8_0Gguf &&
      w.q8_raw != nullptr && w.cols % 32 == 0 && w8a8_small) {
    // W8A8 matrix cores on the original Q8_0 weights, with the activation
    // quantized once per panel and reused by every projection of the layer.
    void* xt = model_->workspace_->moe_up16;
    const std::size_t bytes =
        ((std::size_t{n} + 15) / 16) * (w.cols / 32) * 576;
    if (bytes <= std::size_t{model_->workspace_->moe_slots} * kExpertFF * 2) {
      if (!(prepared_q8_valid_ && prepared_q8_x_ == x &&
            prepared_q8_n_ == n && prepared_q8_cols_ == w.cols)) {
        if (!CheckKernel(nemo_q8_quantize_activation(
                             x, xt, n, w.cols),
                         what, error))
          return false;
        prepared_q8_x_ = x;
        prepared_q8_n_ = n;
        prepared_q8_cols_ = w.cols;
        prepared_q8_valid_ = true;
      }
      return CheckKernel(
          nemo_w8a8_gemm(w.q8_raw, xt, out, n, w.rows, w.cols), what, error);
    }
  }
  if (stream == nullptr && n >= 32 && w.format == DenseFormat::kQ8_0Gguf &&
      w.rows >= 64 &&
      std::uint64_t{n} * w.cols <=
          std::uint64_t{model_->workspace_->moe_slots} * kExpertFF) {
    // Convert the activation panel to F16 once instead of re-reading and
    // converting F32 in every row-tile block (Crucible's half-panel reuse).
    auto* xh = reinterpret_cast<std::uint16_t*>(model_->workspace_->moe_up16);
    if (!(prepared_half_valid_ && prepared_half_x_ == x &&
          prepared_half_n_ == n && prepared_half_cols_ == w.cols)) {
      if (!CheckKernel(nemo_f32_to_f16_rows(
                           x, xh, static_cast<std::uint64_t>(n) * w.cols),
                       what, error))
        return false;
      prepared_half_x_ = x;
      prepared_half_n_ = n;
      prepared_half_cols_ = w.cols;
      prepared_half_valid_ = true;
    }
    if (w.rows % 64 == 0 && w.cols % 256 == 0) {
      return CheckKernel(
          nemo_dense_f16(8, w.q8_qs, w.q8_d, w.q8_ldq, xh, 1, out, w.rows, n,
                         w.cols, nullptr),
          what, error);
    }
    return CheckKernel(
        nemo_matmul_q8_0_gguf_packed_f16_stream(w.q8_qs, w.q8_d, w.q8_ldq, xh,
                                                out, w.rows, w.cols, n, nullptr),
        what, error);
  }
  return MatmulDense(w, x, out, n, what, error, stream);
}

std::size_t NemoModel::SessionStateBytes(uint32_t max_context,
                                         bool use_mtp) const {
  const std::uint32_t attn_layers = n_attention_layers_ + (use_mtp ? 1u : 0u);
  const std::size_t gdp_bytes = (std::size_t)n_gdp_layers_ *
                                (kNGdpStateFloats + kNConvStateFloats) *
                                sizeof(float);
  const std::size_t kv_bytes =
      (std::size_t)attn_layers * max_context * kKvLayerU16 * sizeof(uint16_t);
  const std::size_t mtp_bytes =
      use_mtp ? (std::size_t)2 * kNEmbd * sizeof(float) : 0;
  return gdp_bytes + kv_bytes + mtp_bytes;
}

std::unique_ptr<NemoSession> NemoModel::CreateSession(
    uint32_t max_context, bool use_mtp, std::string* error) const {
  try {
    return std::unique_ptr<NemoSession>(
        new NemoSession(std::const_pointer_cast<NemoModel>(shared_from_this()),
                        max_context, use_mtp));
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
    return nullptr;
  }
}

NemoSession::NemoSession(std::shared_ptr<NemoModel> model, uint32_t max_context,
                         bool use_mtp)
    : model_(std::move(model)), max_context_(max_context), use_mtp_(use_mtp) {
  if (max_context_ == 0)
    max_context_ = model_->MaxContext();
  if (hipStreamCreateWithFlags(
          reinterpret_cast<hipStream_t*>(&model_->aux_stream_),
          hipStreamNonBlocking) == hipSuccess) {
    if (hipEventCreateWithFlags(
            reinterpret_cast<hipEvent_t*>(&model_->aux_start_event_),
            hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(
            reinterpret_cast<hipEvent_t*>(&model_->aux_done_event_),
            hipEventDisableTiming) != hipSuccess) {
      (void)hipStreamDestroy(
          reinterpret_cast<hipStream_t>(model_->aux_stream_));
      model_->aux_stream_ = nullptr;
    }
  }
  const auto& m = *model_;
  const std::size_t gdp_floats =
      (std::size_t)m.n_gdp_layers_ * (kNGdpStateFloats + kNConvStateFloats);
  if (gdp_floats != 0) {
    gdp_state_ = static_cast<float*>(DeviceAlloc(gdp_floats * sizeof(float)));
    if (hipMemset(gdp_state_, 0, gdp_floats * sizeof(float)) != hipSuccess)
      throw std::runtime_error("NemoChonk GDP state initialization failed");
  }
  const std::uint32_t attn_layers =
      m.n_attention_layers_ + (use_mtp_ ? 1u : 0u);
  const std::size_t kv_elems =
      (std::size_t)attn_layers * max_context_ * kKvLayerU16;
  if (kv_elems != 0) {
    kv_cache_ =
        static_cast<uint16_t*>(DeviceAlloc(kv_elems * sizeof(uint16_t)));
    if (hipMemset(kv_cache_, 0, kv_elems * sizeof(uint16_t)) != hipSuccess)
      throw std::runtime_error("NemoChonk KV cache initialization failed");
  }
  if (use_mtp_) {
    mtp_pending_h_.assign(kNEmbd, 0.0f);
    mtp_draft_h_.assign(kNEmbd, 0.0f);
    gdp_snapshot_stride_ =
        (std::uint32_t)(m.n_gdp_layers_ *
                        (kNGdpStateFloats + kNConvStateFloats));
    if (gdp_snapshot_stride_ != 0) {
      gdp_snapshots_ =
          static_cast<float*>(DeviceAlloc((std::size_t)gdp_snapshot_stride_ *
                                          kGdpSnapshotSlots * sizeof(float)));
      if (hipMemset(gdp_snapshots_, 0,
                    (std::size_t)gdp_snapshot_stride_ * kGdpSnapshotSlots *
                        sizeof(float)) != hipSuccess)
        throw std::runtime_error(
            "NemoChonk GDP snapshots initialization failed");
    }
  }
}

NemoSession::~NemoSession() {
  if (model_ && model_->aux_stream_ != nullptr) {
    if (hipDeviceSynchronize() == hipSuccess) {
    }
    if (model_->aux_start_event_ != nullptr)
      (void)hipEventDestroy(
          reinterpret_cast<hipEvent_t>(model_->aux_start_event_));
    if (model_->aux_done_event_ != nullptr)
      (void)hipEventDestroy(
          reinterpret_cast<hipEvent_t>(model_->aux_done_event_));
    (void)hipStreamDestroy(reinterpret_cast<hipStream_t>(model_->aux_stream_));
    model_->aux_stream_ = nullptr;
    model_->aux_start_event_ = nullptr;
    model_->aux_done_event_ = nullptr;
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    // Ignore errors during teardown.
  }
  if (kv_cache_ != nullptr)
    (void)hipFree(kv_cache_);
  if (gdp_state_ != nullptr)
    (void)hipFree(gdp_state_);
  if (gdp_snapshots_ != nullptr)
    (void)hipFree(gdp_snapshots_);
  if (mtp_state_ != nullptr)
    (void)hipFree(mtp_state_);
}

bool NemoSession::Reset(std::string* error) {
  std::lock_guard lock(model_->eval_mutex_);
  const auto& m = *model_;
  const std::size_t gdp_floats =
      (std::size_t)m.n_gdp_layers_ * (kNGdpStateFloats + kNConvStateFloats);
  if (gdp_floats != 0 &&
      hipMemset(gdp_state_, 0, gdp_floats * sizeof(float)) != hipSuccess) {
    if (error)
      *error = "failed to clear NemoChonk GDP state";
    return false;
  }
  position_ = 0;
  last_rows_ = 0;
  last_logits_.clear();
  last_argmax_.clear();
  last_hidden_.clear();
  verified_tokens_ = 0;
  if (use_mtp_) {
    std::fill(mtp_pending_h_.begin(), mtp_pending_h_.end(), 0.0f);
    std::fill(mtp_draft_h_.begin(), mtp_draft_h_.end(), 0.0f);
  }
  return true;
}

bool NemoSession::Evaluate(const int* tokens, uint32_t n, uint32_t pos0,
                           std::span<const uint32_t> output_rows,
                           std::string* error) {
  std::lock_guard lock(model_->eval_mutex_);
  if (pos0 != position_) {
    if (error)
      *error = "NemoChonk token position mismatch";
    return false;
  }
  capture_snapshots_ = false;
  capture_tokens_ = 0;
  if (!EvaluateImpl(tokens, n, pos0, output_rows, {}, {}, error))
    return false;
  position_ = pos0 + n;
  return true;
}

bool NemoSession::EvaluateGreedy(const int* tokens, uint32_t n, uint32_t pos0,
                                 std::span<const uint32_t> output_rows,
                                 std::string* error) {
  std::lock_guard lock(model_->eval_mutex_);
  if (pos0 != position_) {
    if (error)
      *error = "NemoChonk token position mismatch";
    return false;
  }
  capture_snapshots_ = false;
  capture_tokens_ = 0;
  output_greedy_argmax_ = true;
  const bool ok = EvaluateImpl(tokens, n, pos0, output_rows, {}, {}, error);
  output_greedy_argmax_ = false;
  if (!ok)
    return false;
  position_ = pos0 + n;
  return true;
}

bool NemoSession::EvaluateWithEmbeddings(const int* tokens, uint32_t n,
                                         uint32_t pos0,
                                         std::span<const uint32_t> output_rows,
                                         std::span<const float> embeddings,
                                         std::span<const uint8_t> use_embedding,
                                         std::string* error) {
  std::lock_guard lock(model_->eval_mutex_);
  if (pos0 != position_) {
    if (error)
      *error = "NemoChonk token position mismatch";
    return false;
  }
  capture_snapshots_ = false;
  capture_tokens_ = 0;
  if (!EvaluateImpl(tokens, n, pos0, output_rows, embeddings, use_embedding,
                    error))
    return false;
  position_ = pos0 + n;
  return true;
}

bool NemoSession::EvaluateVerify(const int* tokens, uint32_t n, uint32_t pos0,
                                 std::string* error) {
  std::lock_guard lock(model_->eval_mutex_);
  if (!use_mtp_ || model_->layers_[kNMtpLayer].attn_wq.data == nullptr) {
    if (error)
      *error = "NemoChonk MTP weights are not loaded";
    return false;
  }
  if (pos0 != position_ || n == 0 || n > kMaxVerifyTokens) {
    if (error)
      *error = "NemoChonk verify batch is invalid";
    return false;
  }
  capture_tokens_ = std::min<uint32_t>(n > 0 ? n - 1 : 0, kGdpSnapshotSlots);
  capture_snapshots_ = capture_tokens_ > 0 && gdp_snapshots_ != nullptr;
  std::array<uint32_t, kMaxVerifyTokens> rows{};
  for (uint32_t i = 0; i < n; ++i)
    rows[i] = i;
  const bool ok =
      EvaluateImpl(tokens, n, pos0, std::span<const uint32_t>(rows.data(), n),
                   {}, {}, error);
  capture_snapshots_ = false;
  capture_tokens_ = 0;
  if (!ok)
    return false;
  position_ = pos0 + n;
  verified_tokens_ = n;
  return true;
}

bool NemoSession::EvaluateVerifyGreedy(const int* tokens, uint32_t n,
                                       uint32_t pos0,
                                       std::vector<int32_t>* argmax,
                                       std::string* error) {
  std::lock_guard lock(model_->eval_mutex_);
  if (!use_mtp_ || model_->layers_[kNMtpLayer].attn_wq.data == nullptr) {
    if (error)
      *error = "NemoChonk MTP weights are not loaded";
    return false;
  }
  if (pos0 != position_ || n == 0 || n > kMaxVerifyTokens) {
    if (error)
      *error = "NemoChonk verify batch is invalid";
    return false;
  }
  capture_tokens_ = std::min<uint32_t>(n > 0 ? n - 1 : 0, kGdpSnapshotSlots);
  capture_snapshots_ = capture_tokens_ > 0 && gdp_snapshots_ != nullptr;
  std::array<uint32_t, kMaxVerifyTokens> rows{};
  for (uint32_t i = 0; i < n; ++i)
    rows[i] = i;
  output_greedy_argmax_ = true;
  const bool ok =
      EvaluateImpl(tokens, n, pos0, std::span<const uint32_t>(rows.data(), n),
                   {}, {}, error);
  output_greedy_argmax_ = false;
  capture_snapshots_ = false;
  capture_tokens_ = 0;
  if (!ok)
    return false;
  position_ = pos0 + n;
  verified_tokens_ = n;
  if (argmax != nullptr)
    *argmax = last_argmax_;
  return true;
}

bool NemoSession::CommitVerified(uint32_t accepted, uint32_t pos0,
                                 std::string* error) {
  std::lock_guard lock(model_->eval_mutex_);
  if (verified_tokens_ == 0 || accepted == 0 || accepted > verified_tokens_ ||
      position_ != pos0 + verified_tokens_) {
    if (error)
      *error = "NemoChonk verified commit is invalid";
    return false;
  }
  if (accepted < verified_tokens_) {
    const uint32_t slot = accepted - 1;
    if (slot >= kGdpSnapshotSlots || gdp_snapshots_ == nullptr ||
        gdp_snapshot_stride_ == 0) {
      if (error)
        *error = "NemoChonk GDP snapshot is unavailable";
      return false;
    }
    const auto status = hipMemcpy(
        gdp_state_, gdp_snapshots_ + (std::size_t)slot * gdp_snapshot_stride_,
        (std::size_t)gdp_snapshot_stride_ * sizeof(float),
        hipMemcpyDeviceToDevice);
    if (status != hipSuccess) {
      if (error)
        *error = "NemoChonk GDP snapshot restore failed";
      return false;
    }
  }
  if (!last_logits_.empty() &&
      last_logits_.size() >= (std::size_t)accepted * kNVocab) {
    std::memmove(last_logits_.data(),
                 last_logits_.data() + (std::size_t)(accepted - 1) * kNVocab,
                 (std::size_t)kNVocab * sizeof(float));
    last_logits_.resize(kNVocab);
  }
  if (!last_argmax_.empty() &&
      last_argmax_.size() >= static_cast<std::size_t>(accepted)) {
    last_argmax_[0] = last_argmax_[accepted - 1];
    last_argmax_.resize(1);
  }
  last_rows_ = 1;
  if (last_hidden_.size() >= (std::size_t)accepted * kNEmbd)
    last_hidden_.resize((std::size_t)accepted * kNEmbd);
  position_ = pos0 + accepted;
  verified_tokens_ = 0;
  return true;
}

bool NemoModel::EvaluateBatch(NemoSession& session, const int* tokens,
                              uint32_t n, uint32_t pos0,
                              std::span<const uint32_t> output_rows,
                              std::string* error) {
  std::lock_guard lock(eval_mutex_);
  if (!session.EvaluateImpl(tokens, n, pos0, output_rows, {}, {}, error))
    return false;
  session.position_ = pos0 + n;
  return true;
}

bool NemoSession::EvaluateImpl(const int* tokens, uint32_t n, uint32_t pos0,
                               std::span<const uint32_t> output_rows,
                               std::span<const float> embeddings,
                               std::span<const uint8_t> use_embedding,
                               std::string* error) {
  NemoModel& m = *model_;
  NemoWorkspace& ws = *m.workspace_;
  if (n == 0) {
    last_rows_ = 0;
    last_logits_.clear();
    return true;
  }
  if (n > ws.capacity || pos0 + n > max_context_) {
    if (error)
      *error = "NemoChonk batch exceeds context or workspace capacity";
    return false;
  }
  if (output_rows.size() > ws.kMaxOutputRows) {
    // The caller can request more rows; process them in chunks.
  }
  if (hipMemcpyAsync(ws.token_ids, tokens, (std::size_t)n * sizeof(int32_t),
                     hipMemcpyHostToDevice, nullptr) != hipSuccess) {
    if (error)
      *error = "NemoChonk token upload failed";
    return false;
  }

  const bool prof = std::getenv("NEMO_PROFILE") != nullptr;
  std::array<double, 24> prof_ms{};
  auto prof_begin = [&]() {
    if (prof)
      (void)hipStreamSynchronize(nullptr);
    return std::chrono::steady_clock::now();
  };
  auto prof_end = [&](int slot, std::chrono::steady_clock::time_point begin) {
    if (!prof)
      return;
    (void)hipStreamSynchronize(nullptr);
    prof_ms[slot] += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - begin)
                         .count();
  };

  auto t_emb = prof_begin();
  if (m.token_embd_.format == DenseFormat::kQ5_K) {
    if (!CheckKernel(nemo_embed_gather_streams_q5_k(
                         reinterpret_cast<const uint8_t*>(m.token_embd_.data),
                         ws.token_ids, ws.s0, ws.s1, ws.s2, n, kNEmbd),
                     "embed gather q5_k", error))
      return false;
  } else if (m.token_embd_.is_q8()) {
    if (!CheckKernel(nemo_embed_gather_streams_q8(
                         reinterpret_cast<const uint8_t*>(m.token_embd_.data),
                         ws.token_ids, ws.s0, ws.s1, ws.s2, n, kNEmbd),
                     "embed gather q8", error))
      return false;
  } else if (!CheckKernel(
                 nemo_embed_gather_streams(m.token_embd_.data, ws.token_ids,
                                           ws.s0, ws.s1, ws.s2, n, kNEmbd),
                 "embed gather", error)) {
    return false;
  }
  prof_end(6, t_emb);
  if (!use_embedding.empty()) {
    if (use_embedding.size() != n ||
        embeddings.size() != static_cast<std::size_t>(n) * kNEmbd) {
      if (error)
        *error = "NemoChonk embedding override size mismatch";
      return false;
    }
    if (hipMemcpy(ws.input_embd, embeddings.data(),
                  embeddings.size() * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(ws.input_embd_mask, use_embedding.data(), n,
                  hipMemcpyHostToDevice) != hipSuccess) {
      if (error)
        *error = "NemoChonk embedding override upload failed";
      return false;
    }
    if (!CheckKernel(
            nemo_apply_row_overrides(ws.s0, ws.s1, ws.s2, ws.input_embd,
                                     ws.input_embd_mask, n, kNEmbd),
            "apply row overrides", error))
      return false;
  }

  const float attn_scale = 1.0f / 16.0f;
  const float index_scale = 1.0f / std::sqrt(512.0f);

  bool hc_prefetched = false;
  for (uint32_t il = 0; il < kNLayer; ++il) {
    const auto& l = m.layers_[il];
    prepared_half_valid_ = false;
    prepared_q8_valid_ = false;
    if (m.npu_)
      m.npu_->InvalidateInput();
    bool ffn_norm_ready = false;
    auto t_hc = prof_begin();
    // Read the attention input and, on MoE layers, the routing shortcut from
    // one pass over the residual streams.
    if (hc_prefetched) {
      hc_prefetched = false;
    } else if (l.is_moe) {
      if (!CheckKernel(nemo_hc_read_norm2(
                           ws.s0, ws.s1, ws.s2, l.hc_attn_read.data,
                           l.attn_norm.data, ws.normed, l.hc_moe_read.data,
                           l.moe_pre_exp_norm.data, ws.shortcut, n, kNEmbd,
                           m.rms_eps_),
                       "hc attn/moe read", error))
        return false;
    } else if (!CheckKernel(
                   nemo_hc_read_norm(ws.s0, ws.s1, ws.s2, l.hc_attn_read.data,
                                     l.attn_norm.data, ws.normed, n, kNEmbd,
                                     m.rms_eps_),
                   "hc attn read", error)) {
      return false;
    }

    prof_end(0, t_hc);
    auto t_mix = prof_begin();
    if (l.is_gdp) {
      const bool fused_gdp = l.gdp_fused_qs != nullptr && n >= 32 &&
                             !capture_snapshots_;
      if (fused_gdp) {
        const uint32_t gdp_idx = m.gdp_layer_index_[il];
        float* layer_state =
            gdp_state_ +
            (std::size_t)gdp_idx * (kNGdpStateFloats + kNConvStateFloats);
        float* rec_state = layer_state;
        float* conv_state = layer_state + kNGdpStateFloats;
        nc::Q8Matrix fw{
            reinterpret_cast<const std::int8_t*>(l.gdp_fused_qs),
            reinterpret_cast<const __half*>(l.gdp_fused_d),
            static_cast<int>(kFusedGdpRows), static_cast<int>(kNEmbd),
            static_cast<int>(l.gdp_wq.q8_ldq)};
        float* proj = ws.gdp_conv;
        float* conv = ws.qkv;
        constexpr uint32_t kLdGdpE = kNEmbd + 64;  // ActStride(3072)
        auto* xh = ws.moe_up16;
        auto t_fg = prof_begin();
        if (!CheckKernel(nemo_f32_to_f16_rows_strided(
                             ws.normed, xh, n, kNEmbd, kLdGdpE),
                         "gdp f16 input", error))
          return false;
        nc::GemmQ8GdpConv(nullptr, fw,
                            reinterpret_cast<const _Float16*>(xh), kLdGdpE,
                            proj, kFusedGdpRows, l.ssm_conv1d.data,
                            conv_state, conv, kNGdpChannels,
                            kNGdpChannels - 4608, n, nullptr);
        prof_end(17, t_fg);
        auto t_fp = prof_begin();
        nc::GdpPrep(nullptr, proj, kFusedGdpRows, kFusedGdpAlpha,
                      kFusedGdpBeta, l.ssm_a.data, l.ssm_dt_b.data,
                      ws.gdp_beta, ws.gdp_g, n);
        prof_end(18, t_fp);
        auto t_fr = prof_begin();
        nc::GdpRecur(nullptr, rec_state, conv, ws.gdp_beta, ws.gdp_g,
                       ws.gdp_raw, n, nullptr, kNGdpHeads * kNGdpV, nullptr);
        prof_end(14, t_fr);
        auto t_fo = prof_begin();
        nc::GdpGateNorm(nullptr, ws.gdp_raw,
                          proj + kFusedGdpGate, kFusedGdpRows,
                          l.ssm_norm.data, n, m.rms_eps_,
                          kNGdpHeads * kNGdpV, nullptr);
        if (!MatmulDensePrepared(l.gdp_wo, ws.gdp_raw, ws.cur, n, "gdp wo",
                                 error))
          return false;
        prof_end(22, t_fo);

      } else {
      const bool fused_decode_gdp =
          l.gdp_fused_qs != nullptr && l.gdp_fused_d != nullptr && n < 32;
      if (fused_decode_gdp) {
        auto t_fgd = prof_begin();
        if (!CheckKernel(
                nemo_matmul_q8_gdp_fused_tokens(
                    l.gdp_fused_qs, l.gdp_fused_d, l.gdp_wq.q8_ldq,
                    ws.normed, n, ws.gdp_q, ws.gdp_k, ws.gdp_v, ws.gdp_gate,
                    ws.gdp_alpha, ws.gdp_beta_logits),
                "gdp fused decode", error))
          return false;
        prof_end(15, t_fgd);
      }
      bool npu_qkv = false;
      if (!fused_decode_gdp && m.npu_ && l.gdp_wq.npu_id >= 0 &&
          l.gdp_wk.npu_id >= 0 && l.gdp_wv.npu_id >= 0 &&
          n >= kNpuDenseMinTokens && !m.npu_->failed()) {
        const int ids[3] = {l.gdp_wq.npu_id, l.gdp_wk.npu_id, l.gdp_wv.npu_id};
        float* outs[3] = {ws.gdp_q, ws.gdp_k, ws.gdp_v};
        const uint32_t rows[3] = {l.gdp_wq.rows, l.gdp_wk.rows, l.gdp_wv.rows};
        std::string npu_error;
        if (m.npu_->RunBatch(ids, outs, rows, 3, ws.normed, n, kNEmbd,
                             &npu_error)) {
          npu_qkv = true;
        } else {
          std::fprintf(stderr,
                       "nemochonk npu: gdp qkv failed (%s); falling back to "
                       "the GPU\n",
                       npu_error.c_str());
        }
      }
      auto t_qkv = prof_begin();
      if (!npu_qkv && !fused_decode_gdp) {
        if (!MatmulDensePrepared(l.gdp_wq, ws.normed, ws.gdp_q, n, "gdp wq", error))
          return false;
        if (!MatmulDensePrepared(l.gdp_wk, ws.normed, ws.gdp_k, n, "gdp wk", error))
          return false;
        if (!MatmulDensePrepared(l.gdp_wv, ws.normed, ws.gdp_v, n, "gdp wv", error))
          return false;
      }
      prof_end(15, t_qkv);
      const uint32_t gdp_idx = m.gdp_layer_index_[il];
      float* layer_state =
          gdp_state_ +
          (std::size_t)gdp_idx * (kNGdpStateFloats + kNConvStateFloats);
      float* rec_state = layer_state;
      float* conv_state = layer_state + kNGdpStateFloats;
      const std::uint32_t layer_snapshot_offset =
          gdp_idx * (kNGdpStateFloats + kNConvStateFloats);
      const std::uint32_t snapshot_capture =
          capture_snapshots_ ? std::min(capture_tokens_, n > 0 ? n - 1 : 0) : 0;
      float* snap_state = snapshot_capture == 0
                              ? nullptr
                              : gdp_snapshots_ + layer_snapshot_offset;
      float* snap_conv =
          snapshot_capture == 0
              ? nullptr
              : gdp_snapshots_ + layer_snapshot_offset + kNGdpStateFloats;
      auto t_ab = prof_begin();
      if (!fused_decode_gdp) {
        if (!MatmulDensePrepared(l.ssm_alpha, ws.normed, ws.gdp_alpha, n,
                             "gdp alpha", error))
          return false;
        if (!MatmulDensePrepared(l.ssm_beta, ws.normed, ws.gdp_beta_logits, n,
                             "gdp beta", error))
          return false;
      }
      prof_end(18, t_ab);
      auto t_prep = prof_begin();
      if (!CheckKernel(
              nemo_gdp_prep_fused(
                  ws.gdp_q, ws.gdp_k, ws.gdp_v, l.ssm_conv1d.data, conv_state,
                  ws.gdp_alpha, ws.gdp_beta_logits, l.ssm_dt_b.data,
                  l.ssm_a.data, ws.gdp_q_norm, ws.gdp_k_norm, ws.gdp_v_norm,
                  ws.gdp_g, ws.gdp_beta, n, m.decay_min_,
                  m.has_decay_min_ ? 1 : 0, snap_conv, gdp_snapshot_stride_,
                  snapshot_capture),
              "gdp prep fused", error))
        return false;
      prof_end(17, t_prep);

      auto t_rec = prof_begin();
      if (!CheckKernel(nemo_gdp_recurrence(
                           ws.gdp_q_norm, ws.gdp_k_norm, ws.gdp_v_norm,
                           ws.gdp_g, ws.gdp_beta, rec_state, ws.gdp_raw, n,
                           snap_state, gdp_snapshot_stride_, snapshot_capture),
                       "gdp recurrence", error))
        return false;
      prof_end(14, t_rec);

      auto t_wg = prof_begin();
      if (!fused_decode_gdp &&
          !MatmulDensePrepared(l.gdp_wg, ws.normed, ws.gdp_gate, n, "gdp wg",
                               error))
        return false;
      prof_end(20, t_wg);
      auto t_epi = prof_begin();
      if (!CheckKernel(
              nemo_gdp_gate_epilogue(ws.gdp_raw, ws.gdp_gate, l.ssm_norm.data,
                                     ws.update, n, m.rms_eps_),
              "gdp epilogue", error))
        return false;
      prof_end(21, t_epi);
      auto t_wo = prof_begin();
      if (!MatmulDensePrepared(l.gdp_wo, ws.update, ws.cur, n, "gdp wo", error))
        return false;
      prof_end(22, t_wo);

      }
    } else {
      // Dense DSA attention layer.
      const bool fused_decode_attn =
          n < 32 &&
          l.attn_wq.format == DenseFormat::kQ8_0Gguf &&
          l.attn_wk.format == DenseFormat::kQ8_0Gguf &&
          l.attn_wv.format == DenseFormat::kQ8_0Gguf &&
          l.indexer_k.format == DenseFormat::kQ8_0Gguf &&
          l.indexer_proj.format == DenseFormat::kQ8_0Gguf &&
          l.attn_wq.q8_qs != nullptr && l.attn_wk.q8_qs != nullptr &&
          l.attn_wv.q8_qs != nullptr && l.indexer_k.q8_qs != nullptr &&
          l.indexer_proj.q8_qs != nullptr &&
          l.attn_wq.cols == kNEmbd && l.attn_wk.cols == kNEmbd &&
          l.attn_wv.cols == kNEmbd && l.indexer_k.cols == kNEmbd &&
          l.indexer_proj.cols == kNEmbd &&
          l.attn_wk.q8_ldq == l.attn_wq.q8_ldq &&
          l.attn_wv.q8_ldq == l.attn_wq.q8_ldq &&
          l.indexer_k.q8_ldq == l.attn_wq.q8_ldq &&
          l.indexer_proj.q8_ldq == l.attn_wq.q8_ldq;
      if (fused_decode_attn) {
        if (!CheckKernel(
                nemo_matmul_q8_attn_fused_tokens(
                    l.attn_wq.q8_qs, l.attn_wq.q8_d, ws.attn_q, l.attn_wq.rows,
                    l.attn_wk.q8_qs, l.attn_wk.q8_d, ws.attn_k, l.attn_wk.rows,
                    l.attn_wv.q8_qs, l.attn_wv.q8_d, ws.attn_v, l.attn_wv.rows,
                    l.indexer_k.q8_qs, l.indexer_k.q8_d, ws.temp,
                    l.indexer_k.rows, l.indexer_proj.q8_qs,
                    l.indexer_proj.q8_d, ws.indexer_w, l.indexer_proj.rows,
                    l.attn_wq.q8_ldq, ws.normed, n),
                "attn fused decode", error))
          return false;
      } else {
        if (!MatmulDensePrepared(l.attn_wq, ws.normed, ws.attn_q, n, "attn wq", error))
          return false;
        if (!MatmulDensePrepared(l.attn_wk, ws.normed, ws.attn_k, n, "attn wk", error))
          return false;
        if (!MatmulDensePrepared(l.attn_wv, ws.normed, ws.attn_v, n, "attn wv", error))
          return false;
      }
      const uint32_t attn_idx = m.attn_layer_index_[il];
      const std::size_t layer_stride = (std::size_t)max_context_ * kKvLayerU16;
      uint16_t* layer_cache = kv_cache_ + attn_idx * layer_stride;
      uint16_t* k_cache = layer_cache;
      uint16_t* v_cache = layer_cache + (std::size_t)max_context_ * kKvDim;
      uint16_t* ik_cache =
          layer_cache + (std::size_t)max_context_ * (2 * kKvDim);
      if (!CheckKernel(nemo_kv_store_f16(ws.attn_k, ws.attn_v, k_cache, v_cache,
                                         pos0, n, kKvDim),
                       "kv store", error))
        return false;
      // Lightning indexer projections and cache.
      if (!CheckKernel(nemo_layer_norm(ws.normed, l.indexer_q_norm_w.data,
                                       l.indexer_q_norm_b.data, ws.indexer_norm,
                                       n, kNEmbd, m.norm_eps_),
                       "indexer q norm", error))
        return false;
      if (!MatmulDensePrepared(l.indexer_q_b, ws.indexer_norm, ws.indexer_q, n,
                       "indexer q", error))
        return false;
      if (!fused_decode_attn &&
          !MatmulDensePrepared(l.indexer_k, ws.normed, ws.temp, n,
                               "indexer k", error))
        return false;
      if (!CheckKernel(nemo_layer_norm(ws.temp, l.indexer_k_norm_w.data,
                                       l.indexer_k_norm_b.data, ws.indexer_k, n,
                                       kNIndexDim, m.norm_eps_),
                       "indexer k norm", error))
        return false;
      if (!CheckKernel(nemo_indexer_k_store_f16(ws.indexer_k, ik_cache, pos0, n,
                                                kNIndexDim),
                       "indexer k store", error))
        return false;
      if (!fused_decode_attn &&
          !MatmulDensePrepared(l.indexer_proj, ws.normed, ws.indexer_w, n,
                               "indexer w", error))
        return false;
      if (!CheckKernel(
              nemo_scale_inplace(ws.indexer_w, (std::uint64_t)n * kNIndexHeads,
                                 index_scale),
              "indexer scale", error))
        return false;
      if (pos0 + n <= kNIndexTopK) {
        const bool use_prefill = n == 1 || n >= 4;
        bool ok_attn = true;
        if (use_prefill && n >= 32) {
          nc::AttentionPrefill(
              nullptr, ws.attn_q, kNAttnHeadDim * kNAttnHeads,
              reinterpret_cast<const __half*>(k_cache),
              reinterpret_cast<const __half*>(v_cache), static_cast<int>(pos0),
              static_cast<int>(n), nullptr, nullptr, 0, ws.attn_out,
              nc::ActPrecision::kF16, kNAttnHeadDim * kNAttnHeads);
        } else if (use_prefill) {
          ok_attn = CheckKernel(
              nemo_attention_prefill(ws.attn_q, k_cache, v_cache, ws.attn_out,
                                     pos0, n, nullptr, nullptr, 0),
              "attention", error);
        } else {
          ok_attn = CheckKernel(
              nemo_attention_dense(ws.attn_q, k_cache, v_cache, ws.attn_out,
                                   pos0, n, kNAttnHeads, kNAttnHeadDim,
                                   attn_scale),
              "attention", error);
        }
        if (!ok_attn)
          return false;
      } else {
        auto t_idx = prof_begin();
        const uint32_t stride = pos0 + n;
        const std::uint64_t indexer_context =
            std::max<std::uint32_t>(m.MaxContext(), 2048u);
        const std::uint64_t score_capacity =
            std::uint64_t{ws.indexer_chunk_rows} * indexer_context;
        const uint32_t chunk_rows = static_cast<uint32_t>(
            std::max<std::uint64_t>(1, score_capacity / stride));
        for (uint32_t t0 = 0; t0 < n; t0 += chunk_rows) {
          const uint32_t rows = std::min<uint32_t>(chunk_rows, n - t0);
          if (n >= 32) {
            const uint32_t kv = pos0 + t0 + rows;
            nc::IndexerScoresMma(
                nullptr,
                ws.indexer_q + (std::size_t)t0 * kNIndexHeads * kNIndexDim,
                ws.indexer_w + (std::size_t)t0 * kNIndexHeads, 1.0f,
                reinterpret_cast<const __half*>(ik_cache), static_cast<int>(kv),
                static_cast<int>(pos0 + t0), static_cast<int>(rows),
                ws.indexer_scores, static_cast<int>(stride));
            nc::TopK(nullptr, ws.indexer_scores, static_cast<int>(stride),
                       static_cast<int>(pos0 + t0), static_cast<int>(rows),
                       static_cast<int>(kNIndexTopK),
                       ws.indexer_topk + (std::size_t)t0 * kNIndexTopK,
                       reinterpret_cast<int32_t*>(ws.indexer_topk_count + t0),
                       nullptr);
          } else if (
              !CheckKernel(
                  nemo_indexer_scores(
                      ws.indexer_q +
                          (std::size_t)t0 * kNIndexHeads * kNIndexDim,
                      ik_cache, ws.indexer_w + (std::size_t)t0 * kNIndexHeads,
                      ws.indexer_scores, pos0 + t0, rows, stride),
                  "indexer scores", error) ||
              !CheckKernel(nemo_indexer_topk(
                               ws.indexer_scores, pos0 + t0, rows, stride,
                               ws.indexer_topk + (std::size_t)t0 * kNIndexTopK,
                               ws.indexer_topk_count + t0, kNIndexTopK),
                           "indexer topk", error)) {
            return false;
          }
        }
        prof_end(16, t_idx);
        if (n >= 32) {
          nc::AttentionPrefill(
              nullptr, ws.attn_q, kNAttnHeadDim * kNAttnHeads,
              reinterpret_cast<const __half*>(k_cache),
              reinterpret_cast<const __half*>(v_cache), static_cast<int>(pos0),
              static_cast<int>(n), ws.indexer_topk,
              reinterpret_cast<const int32_t*>(ws.indexer_topk_count),
              kNIndexTopK, ws.attn_out, nc::ActPrecision::kF16,
              kNAttnHeadDim * kNAttnHeads);
        } else if (!CheckKernel(
                       nemo_attention_prefill(
                           ws.attn_q, k_cache, v_cache, ws.attn_out, pos0, n,
                           ws.indexer_topk, ws.indexer_topk_count, kNIndexTopK),
                       "attention prefill indexed", error)) {
          return false;
        }
      }
      if (const char* layer_env = std::getenv("NEMO_DEBUG_ATTN_LAYER")) {
        const uint32_t debug_layer =
            static_cast<uint32_t>(std::atoi(layer_env));
        const uint32_t debug_pos = static_cast<uint32_t>(
            std::atoi(std::getenv("NEMO_DEBUG_ATTN_POS") ?: "0"));
        if (il == debug_layer && pos0 <= debug_pos && debug_pos < pos0 + n &&
            pos0 + n > kNIndexTopK) {
          const uint32_t row = debug_pos - pos0;
          const std::string base = "/tmp/opencode/attn_dump_" +
                                   std::to_string(debug_layer) + "_" +
                                   std::to_string(debug_pos);
          auto dump_f32 = [&](const char* suffix, const float* ptr,
                              std::size_t count) {
            const std::string path = base + suffix;
            FILE* file = std::fopen(path.c_str(), "wb");
            if (file == nullptr)
              return;
            std::vector<float> host(count);
            (void)hipMemcpy(host.data(), ptr, count * sizeof(float),
                            hipMemcpyDeviceToHost);
            std::fwrite(host.data(), sizeof(float), count, file);
            std::fclose(file);
          };
          auto dump_u16 = [&](const char* suffix, const uint16_t* ptr,
                              std::size_t count) {
            const std::string path = base + suffix;
            FILE* file = std::fopen(path.c_str(), "wb");
            if (file == nullptr)
              return;
            std::vector<uint16_t> host(count);
            (void)hipMemcpy(host.data(), ptr, count * sizeof(uint16_t),
                            hipMemcpyDeviceToHost);
            std::fwrite(host.data(), sizeof(uint16_t), count, file);
            std::fclose(file);
          };
          dump_f32(".normed", ws.normed, (std::size_t)n * kNEmbd);
          dump_f32(".attn_q", ws.attn_q,
                   (std::size_t)n * kNAttnHeads * kNAttnHeadDim);
          dump_f32(".attn_k", ws.attn_k, (std::size_t)n * kNAttnHeadDim);
          dump_f32(".attn_v", ws.attn_v, (std::size_t)n * kNAttnHeadDim);
          dump_f32(".indexer_q", ws.indexer_q,
                   (std::size_t)n * kNIndexHeads * kNIndexDim);
          dump_f32(".indexer_k", ws.indexer_k, (std::size_t)n * kNIndexDim);
          dump_f32(".indexer_w", ws.indexer_w, (std::size_t)n * kNIndexHeads);
          dump_f32(".attn_out", ws.attn_out,
                   (std::size_t)n * kNAttnHeads * kNAttnHeadDim);
          auto dump_i32 = [&](const char* suffix, const void* ptr,
                              std::size_t count, std::size_t elem) {
            const std::string path = base + suffix;
            FILE* file = std::fopen(path.c_str(), "wb");
            if (file == nullptr)
              return;
            std::vector<uint8_t> host(count * elem);
            (void)hipMemcpy(host.data(), ptr, host.size(),
                            hipMemcpyDeviceToHost);
            std::fwrite(host.data(), 1, host.size(), file);
            std::fclose(file);
          };
          dump_i32(".topk", ws.indexer_topk, (std::size_t)n * kNIndexTopK,
                   sizeof(int32_t));
          dump_i32(".counts", ws.indexer_topk_count, n, sizeof(uint32_t));
          dump_u16(".kcache", k_cache, (std::size_t)(debug_pos + 1) * kKvDim);
          dump_u16(".vcache", v_cache, (std::size_t)(debug_pos + 1) * kKvDim);
          dump_u16(".ikcache", ik_cache,
                   (std::size_t)(debug_pos + 1) * kIndexDim);
          FILE* meta = std::fopen((base + ".meta").c_str(), "wb");
          if (meta != nullptr) {
            struct {
              uint32_t pos0, n, row, layer, source_layer;
            } header{pos0, n, row, il, 0};
            header.source_layer = (uint32_t)0;  // filled from script below
            std::fwrite(&header, sizeof(header), 1, meta);
            std::fclose(meta);
          }
          std::fprintf(stderr,
                       "dumped attention debug layer=%u pos=%u row=%u\n", il,
                       debug_pos, row);
        }
      }
      if (!MatmulDensePrepared(l.attn_wo, ws.attn_out, ws.cur, n, "attn wo", error))
        return false;
    }
    if (n >= 32 && l.has_ffn) {
      if (!CheckKernel(
              nemo_hc_write_read_norm(
                  ws.s0, ws.s1, ws.s2, l.hc_attn_mix.data,
                  l.hc_attn_write.data, ws.cur, nullptr, l.hc_ffn_read.data,
                  l.ffn_norm.data, ws.normed, nullptr, nullptr, nullptr, n,
                  kNEmbd, m.rms_eps_),
              "hc attn write/ffn read", error))
        return false;
      ffn_norm_ready = true;
    } else if (!CheckKernel(
                   nemo_hc_write(ws.s0, ws.s1, ws.s2, l.hc_attn_mix.data,
                                 l.hc_attn_write.data, ws.cur, n, kNEmbd),
                   "hc attn write", error)) {
      return false;
    }
    prof_end(l.is_gdp ? 1 : 2, t_mix);

    if (!l.has_ffn) {
      continue;
    }

    auto t_ffn = prof_begin();
    // Read FFN input from the streams after the mixer write.
    prepared_half_valid_ = false;
    prepared_q8_valid_ = false;
    if (!ffn_norm_ready &&
        !CheckKernel(nemo_hc_read_norm(ws.s0, ws.s1, ws.s2,
                                       l.hc_ffn_read.data, l.ffn_norm.data,
                                       ws.normed, n, kNEmbd, m.rms_eps_),
                     "hc ffn read", error))
      return false;

    if (l.is_moe) {
      const bool dense_shared_overlap =
          m.aux_stream_ != nullptr && n >= 32 &&
          l.moe_shared_up.format == DenseFormat::kQ8_0Gguf &&
          l.moe_shared_down.format == DenseFormat::kQ8_0Gguf &&
          l.moe_shared_up.q8_qs != nullptr &&
          l.moe_shared_down.q8_qs != nullptr &&
          std::getenv("NEMO_NO_SHARED_OVERLAP") == nullptr;
      bool overlap_shared =
          m.aux_stream_ != nullptr &&
          l.moe_shared_up.format == DenseFormat::kQ8_0Gguf &&
          l.moe_shared_down.format == DenseFormat::kQ8_0Gguf &&
          l.moe_shared_up.q8_raw != nullptr &&
          l.moe_shared_down.q8_raw != nullptr &&
          std::getenv("NEMO_NO_SHARED_OVERLAP") == nullptr;
      const bool npu_shared =
          m.npu_ != nullptr && n >= kNpuDenseMinTokens &&
          l.moe_shared_up.npu_id >= 0 && l.moe_shared_down.npu_id >= 0 &&
          m.aux_start_event_ != nullptr && !m.npu_->failed();
      bool npu_shared_ok = false;
      const uint16_t* npu_shared_out = nullptr;
      std::string npu_shared_error;
      std::thread npu_shared_thread;
      struct ThreadJoiner {
        std::thread& thread;
        ~ThreadJoiner() {
          if (thread.joinable())
            thread.join();
        }
      } npu_join{npu_shared_thread};
      if (npu_shared) {
        overlap_shared = false;
        auto* ready = reinterpret_cast<hipEvent_t>(m.aux_start_event_);
        if (hipEventRecord(ready, nullptr) != hipSuccess) {
          if (error != nullptr)
            *error = "NemoChonk NPU shared input event failed";
          return false;
        }
        DenseNpu* npu = m.npu_.get();
        const int up_id = l.moe_shared_up.npu_id;
        const int down_id = l.moe_shared_down.npu_id;
        npu_shared_thread = std::thread([&, npu, ready, up_id, down_id]() {
          npu_shared_ok = npu->RunSharedPair(
              up_id, down_id, ws.normed, n, kNEmbd, kExpertFF, kNEmbd, ready,
              &npu_shared_out, &npu_shared_error);
        });
      } else if (overlap_shared || dense_shared_overlap) {
        auto* aux = reinterpret_cast<hipStream_t>(m.aux_stream_);
        auto* ev_start = reinterpret_cast<hipEvent_t>(m.aux_start_event_);
        auto* ev_done = reinterpret_cast<hipEvent_t>(m.aux_done_event_);
        const bool w8_shared = overlap_shared && n >= 96 &&
                               l.moe_shared_up.q8_raw != nullptr &&
                               l.moe_shared_down.q8_raw != nullptr;
        if (w8_shared) {
          if (!CheckKernel(nemo_q8_quantize_activation_stream(
                               ws.normed, ws.moe_q8_up, n, kNEmbd, nullptr),
                           "moe shared quant up", error))
            return false;
        }
        if (hipEventRecord(ev_start, nullptr) != hipSuccess ||
            hipStreamWaitEvent(aux, ev_start, 0) != hipSuccess)
          return false;
        if (w8_shared) {
          if (!CheckKernel(nemo_w8a8_gemm_stream(
                               l.moe_shared_up.q8_raw, ws.moe_q8_up,
                               ws.shared_up, n, kExpertFF, kNEmbd,
                               m.aux_stream_),
                           "moe shared up w8", error) ||
              !CheckKernel(nemo_relu_quantize_q8_stream(
                               ws.shared_up, ws.moe_q8_down, n, kExpertFF,
                               16.0f, m.aux_stream_),
                           "moe shared relu quant", error) ||
              !CheckKernel(nemo_w8a8_gemm_stream(
                               l.moe_shared_down.q8_raw, ws.moe_q8_down,
                               ws.shared_down, n, kNEmbd, kExpertFF,
                               m.aux_stream_),
                           "moe shared down w8", error))
            return false;
        } else if (dense_shared_overlap) {
          if (!CheckKernel(nemo_f32_to_f16_rows_stream(
                               ws.normed, ws.shared_x0,
                               std::uint64_t{n} * kNEmbd, m.aux_stream_),
                           "moe shared up f16", error) ||
              !CheckKernel(nemo_dense_f16(8, l.moe_shared_up.q8_qs,
                                          l.moe_shared_up.q8_d,
                                          l.moe_shared_up.q8_ldq, ws.shared_x0,
                                          1, ws.shared_up, kExpertFF, n, kNEmbd,
                                          m.aux_stream_),
                           "moe shared up dense f16", error) ||
              !CheckKernel(nemo_relu_sqr_clamp_stream(
                               ws.shared_up, (std::uint64_t)n * kExpertFF,
                               16.0f, m.aux_stream_),
                           "moe shared act", error) ||
              !CheckKernel(nemo_f32_to_f16_rows_stream(
                               ws.shared_up, ws.shared_x1,
                               std::uint64_t{n} * kExpertFF, m.aux_stream_),
                           "moe shared down f16", error) ||
              !CheckKernel(nemo_dense_f16(8, l.moe_shared_down.q8_qs,
                                          l.moe_shared_down.q8_d,
                                          l.moe_shared_down.q8_ldq,
                                          ws.shared_x1, 1, ws.shared_down,
                                          kNEmbd, n, kExpertFF,
                                          m.aux_stream_),
                           "moe shared down dense f16", error))
            return false;
        } else if (
            !MatmulDense(l.moe_shared_up, ws.normed, ws.shared_up, n,
                         "moe shared up", error, m.aux_stream_) ||
            !CheckKernel(nemo_relu_sqr_clamp_stream(
                             ws.shared_up, (std::uint64_t)n * kExpertFF, 16.0f,
                             m.aux_stream_),
                         "moe shared act", error) ||
            !MatmulDense(l.moe_shared_down, ws.shared_up, ws.shared_down, n,
                         "moe shared down", error, m.aux_stream_))
          return false;
        if (hipEventRecord(ev_done, aux) != hipSuccess)
          return false;
        overlap_shared = true;
      }
      auto t_moe_gate = prof_begin();
      if (!MatmulDensePrepared(l.moe_gate_inp, ws.shortcut, ws.indexer_q, n,
                               "moe gate", error))
        return false;
      if (!CheckKernel(nemo_route(ws.indexer_q, l.moe_exp_probs_b.data,
                                  ws.route_ids, ws.route_weights, n, kNExperts,
                                  kNTopExperts, m.expert_scale_, 1),
                       "moe route", error))
        return false;
      if (!MatmulDensePrepared(l.moe_latent_down, ws.shortcut, ws.latent, n,
                               "moe latent down", error))
        return false;
      prof_end(7, t_moe_gate);
      for (uint32_t t0 = 0; t0 < n; t0 += ws.moe_chunk) {
        const uint32_t cn = std::min<uint32_t>(ws.moe_chunk, n - t0);
        const uint32_t slots = cn * kNTopExperts;
        const bool up_iq =
            !m.experts_native_layout_ && cn > 16 &&
            (l.experts_up_type == 16u || l.experts_up_type == 17u ||
             l.experts_up_type == 18u || l.experts_up_type == 39u);
        const bool down_iq =
            !m.experts_native_layout_ && cn > 16 &&
            (l.experts_down_type == 16u || l.experts_down_type == 17u ||
             l.experts_down_type == 18u || l.experts_down_type == 39u);
        if (m.experts_native_layout_) {
          auto t_prep = prof_begin();
          if (!CheckKernel(nemo_moe_prep_routes(
                               ws.route_ids + (std::size_t)t0 * kNTopExperts,
                               slots, kNExperts, ws.moe_offsets, ws.moe_sorted,
                               ws.moe_active, ws.moe_active_count),
                           "moe prep routes", error))
            return false;
          prof_end(8, t_prep);
          auto t_up = prof_begin();
          if (cn <= 16) {
            if (!CheckKernel(
                    nemo_mxfp4_gemv_experts_native(
                        l.experts_up, l.experts_up_scale,
                        kNExpertPackedUpBytes, kNExpertScaleUpBytes,
                        ws.route_ids + (std::size_t)t0 * kNTopExperts, slots,
                        ws.latent + (std::size_t)t0 * kNLatent, kNLatent,
                        kNTopExperts, ws.moe_up, kExpertFF, kNLatent),
                    "moe up gemv", error))
              return false;
          } else if (!CheckKernel(
                         nemo_mxfp4_experts_wmma(
                             l.experts_up, l.experts_up_scale,
                             kNExpertPackedUpBytes, kNExpertScaleUpBytes,
                             ws.moe_offsets, ws.moe_sorted, ws.moe_active,
                             ws.moe_active_count, slots,
                             ws.latent + (std::size_t)t0 * kNLatent, kNLatent,
                             kNTopExperts, ws.moe_up, kExpertFF, kNLatent),
                         "moe up wmma", error)) {
            return false;
          }
          prof_end(9, t_up);
        } else if (cn <= 16) {
          if (!LaunchGgufExperts(
                  l.experts_up_type, l.experts_up, l.experts_up_bytes,
                  ws.route_ids + (std::size_t)t0 * kNTopExperts, slots,
                  ws.latent + (std::size_t)t0 * kNLatent, kNLatent,
                  kNTopExperts, ws.moe_up, kExpertFF, kNLatent, "moe up",
                  error, m.experts_custom_mx4i_))
            return false;
        } else {
          auto t_prep = prof_begin();
          if (!CheckKernel(nemo_moe_prep_routes(
                               ws.route_ids + (std::size_t)t0 * kNTopExperts,
                               slots, kNExperts, ws.moe_offsets, ws.moe_sorted,
                               ws.moe_active, ws.moe_active_count),
                           "moe prep routes", error) ||
              (up_iq
                   ? !CheckKernel(nemo_iq_build_tiles(
                                      ws.moe_offsets, ws.moe_active,
                                      ws.moe_active_count, ws.iq_ntiles,
                                      ws.iq_tiles,
                                      ([&]() {
                                    uint32_t ts =
                                        slots >=
                                                (m.experts_custom_mx4i_ ? 24u
                                                                        : 64u) *
                                                    kNExperts
                                            ? 96u
                                            : 64u;
                                    if (const char* e = std::getenv("NEMO_IQ_SLOTS")) {
                                      const int v = std::atoi(e);
                                      if (v == 64 || v == 96 || v == 128) ts = (uint32_t)v;
                                    }
                                    return ts;
                                  })()),
                                  "iq build tiles", error)
                   : false))
            return false;
          prof_end(8, t_prep);
          auto t_up = prof_begin();
          if (up_iq) {
            if (!CheckKernel(nemo_f32_to_f16_rows(
                                 ws.latent + (std::size_t)t0 * kNLatent,
                                 ws.latent16, (uint64_t)cn * kNLatent),
                             "latent to f16", error) ||
                !CheckKernel(nemo_iq_experts_gemm(
                                 l.experts_up_type, l.experts_up,
                                 l.experts_up_bytes, ws.moe_offsets,
                                 ws.moe_sorted, ws.iq_tiles, ws.iq_ntiles,
                                 slots, ws.latent16, kNTopExperts, ws.moe_up16,
                                 kExpertFF, kNLatent, 1),
                             "moe iq up", error))
              return false;
          } else if (!CheckKernel(nemo_gguf_experts_wmma(
                                      l.experts_up_type, l.experts_up,
                                      l.experts_up_bytes, ws.moe_offsets,
                                      ws.moe_sorted, ws.moe_active,
                                      ws.moe_active_count, slots,
                                      ws.latent + (std::size_t)t0 * kNLatent,
                                      kNLatent, kNTopExperts, ws.moe_up,
                                      kExpertFF, kNLatent),
                                  "moe up wmma", error)) {
            return false;
          }
          prof_end(9, t_up);
        }
        auto t_act = prof_begin();
        if (up_iq) {
          // Fused into the IQ/MXFP4 up-kernel epilogue.
        } else if (!CheckKernel(
                       nemo_relu_sqr_clamp(
                           ws.moe_up, (std::uint64_t)slots * kExpertFF, 16.0f),
                       "moe act", error)) {
          return false;
        }
        prof_end(10, t_act);
        if (m.experts_native_layout_) {
          auto t_down = prof_begin();
          if (cn <= 16) {
            if (!CheckKernel(
                    nemo_mxfp4_gemv_experts_native(
                        l.experts_down, l.experts_down_scale,
                        kNExpertPackedDownBytes, kNExpertScaleDownBytes,
                        ws.route_ids + (std::size_t)t0 * kNTopExperts, slots,
                        ws.moe_up, kExpertFF, 1, ws.moe_down, kNLatent,
                        kExpertFF),
                    "moe down gemv", error))
              return false;
          } else if (!CheckKernel(
                         nemo_mxfp4_experts_wmma(
                             l.experts_down, l.experts_down_scale,
                             kNExpertPackedDownBytes, kNExpertScaleDownBytes,
                             ws.moe_offsets, ws.moe_sorted, ws.moe_active,
                             ws.moe_active_count, slots, ws.moe_up, kExpertFF,
                             1, ws.moe_down, kNLatent, kExpertFF),
                         "moe down wmma", error)) {
            return false;
          }
          prof_end(11, t_down);
        } else if (cn <= 16) {
          if (!LaunchGgufExperts(
                  l.experts_down_type, l.experts_down,
                  l.experts_down_bytes,
                  ws.route_ids + (std::size_t)t0 * kNTopExperts, slots,
                  ws.moe_up, kExpertFF, 1, ws.moe_down, kNLatent, kExpertFF,
                  "moe down", error, m.experts_custom_mx4i_))
            return false;
        } else {
          auto t_down = prof_begin();
          if (down_iq) {
            if (!up_iq &&
                !CheckKernel(nemo_f32_to_f16_rows(
                                 ws.moe_up, ws.moe_up16,
                                 (uint64_t)slots * kExpertFF),
                             "moe up to f16", error))
              return false;
            if (!CheckKernel(nemo_iq_build_tiles(
                                 ws.moe_offsets, ws.moe_active,
                                 ws.moe_active_count, ws.iq_ntiles,
                                 ws.iq_tiles,
                                 ([&]() {
                                    uint32_t ts =
                                        slots >=
                                                (m.experts_custom_mx4i_ ? 24u
                                                                        : 64u) *
                                                    kNExperts
                                            ? 96u
                                            : 64u;
                                    if (const char* e = std::getenv("NEMO_IQ_SLOTS")) {
                                      const int v = std::atoi(e);
                                      if (v == 64 || v == 96 || v == 128) ts = (uint32_t)v;
                                    }
                                    return ts;
                                  })()),
                             "iq build tiles down", error) ||
                !CheckKernel(nemo_iq_experts_gemm(
                                 l.experts_down_type, l.experts_down,
                                 l.experts_down_bytes, ws.moe_offsets,
                                 ws.moe_sorted, ws.iq_tiles, ws.iq_ntiles,
                                 slots, ws.moe_up16, 1, ws.moe_down16, kNLatent,
                                 kExpertFF, 0),
                             "moe iq down", error))
              return false;
          } else {
            if (up_iq &&
                !CheckKernel(nemo_f16_to_f32_rows(
                                 ws.moe_up16, ws.moe_up,
                                 (uint64_t)slots * kExpertFF),
                             "moe up to f32", error))
              return false;
            if (!CheckKernel(nemo_gguf_experts_wmma(
                                 l.experts_down_type, l.experts_down,
                                 l.experts_down_bytes, ws.moe_offsets,
                                 ws.moe_sorted, ws.moe_active,
                                 ws.moe_active_count, slots, ws.moe_up,
                                 kExpertFF, 1, ws.moe_down, kNLatent,
                                 kExpertFF),
                             "moe down wmma", error))
              return false;
          }
          prof_end(11, t_down);
        }
        auto t_reduce = prof_begin();
        const bool down_was_iq =
            !m.experts_native_layout_ && cn > 16 &&
            (l.experts_down_type == 16u || l.experts_down_type == 17u ||
             l.experts_down_type == 18u || l.experts_down_type == 39u);
        if (down_was_iq) {
          if (!CheckKernel(nemo_moe_reduce_f16(
                               ws.moe_down16,
                               ws.route_weights + (std::size_t)t0 * kNTopExperts,
                               ws.latent + (std::size_t)t0 * kNLatent, cn,
                               kNTopExperts, kNLatent),
                           "moe reduce f16", error))
            return false;
        } else if (!CheckKernel(nemo_moe_reduce(
                                    ws.moe_down,
                                    ws.route_weights +
                                        (std::size_t)t0 * kNTopExperts,
                                    ws.latent + (std::size_t)t0 * kNLatent, cn,
                                    kNTopExperts, kNLatent),
                                "moe reduce", error)) {
          return false;
        }
        prof_end(12, t_reduce);
      }
      auto t_shared = prof_begin();
      if (npu_shared_thread.joinable()) {
        npu_shared_thread.join();
        if (npu_shared_ok) {
          if (!CheckKernel(
                  nemo_bf16_to_f32_rows(
                      npu_shared_out, ws.shared_down,
                      std::uint64_t{n} * kNEmbd),
                  "npu shared down decode", error))
            return false;
        } else {
          std::fprintf(stderr,
                       "nemochonk npu: shared experts failed (%s); falling "
                       "back to the GPU\n",
                       npu_shared_error.c_str());
        }
      }
      if (!CheckKernel(nemo_rms_norm(ws.latent, l.moe_routed_norm.data,
                                     ws.latent_norm, n, kNLatent, m.rms_eps_),
                       "moe routed norm", error))
        return false;
      if (!npu_shared_ok && !overlap_shared) {
        if (!MatmulDensePrepared(l.moe_shared_up, ws.normed, ws.shared_up, n,
                                 "moe shared up", error))
          return false;
        if (!CheckKernel(nemo_relu_sqr_clamp(
                             ws.shared_up,
                             (std::uint64_t)n * kExpertFF, 16.0f),
                         "moe shared act", error))
          return false;
        if (!MatmulDensePrepared(l.moe_shared_down, ws.shared_up,
                                 ws.shared_down, n, "moe shared down", error))
          return false;
      }
      if (!MatmulDensePrepared(l.moe_latent_up, ws.latent_norm, ws.latent_up, n,
                           "moe latent up", error))
        return false;
      if (overlap_shared) {
        auto* ev_done = reinterpret_cast<hipEvent_t>(m.aux_done_event_);
        if (hipStreamWaitEvent(nullptr, ev_done, 0) != hipSuccess) {
          if (error)
            *error = "moe shared wait failed";
          return false;
        }
      }
      prof_end(13, t_shared);
      if (n >= 32 && il + 1 < kNLayer) {
        const auto& nl = m.layers_[il + 1];
        if (!CheckKernel(
                nemo_hc_write_read_norm(
                    ws.s0, ws.s1, ws.s2, l.hc_ffn_mix.data,
                    l.hc_ffn_write.data, ws.shared_down, ws.latent_up,
                    nl.hc_attn_read.data, nl.attn_norm.data, ws.normed,
                    nl.is_moe ? nl.hc_moe_read.data : nullptr,
                    nl.is_moe ? nl.moe_pre_exp_norm.data : nullptr,
                    ws.shortcut, n, kNEmbd, m.rms_eps_),
                "hc ffn write add/next read", error))
          return false;
        hc_prefetched = true;
      } else if (!CheckKernel(
                     nemo_hc_write_add(ws.s0, ws.s1, ws.s2, l.hc_ffn_mix.data,
                                       l.hc_ffn_write.data, ws.shared_down,
                                       ws.latent_up, n, kNEmbd),
                     "hc ffn write add", error)) {
        return false;
      }
      prof_end(3, t_ffn);
    } else {
      if (!MatmulDensePrepared(l.ffn_up, ws.normed, ws.ffn_up, n, "ffn up", error))
        return false;
      if (!CheckKernel(
              nemo_relu_sqr_clamp(ws.ffn_up, (std::uint64_t)n * 12288, 16.0f),
              "ffn act", error))
        return false;
      if (!MatmulDensePrepared(l.ffn_down, ws.ffn_up, ws.ffn_down, n,
                           "ffn down", error))
        return false;
      if (n >= 32 && il + 1 < kNLayer) {
        const auto& nl = m.layers_[il + 1];
        if (!CheckKernel(
                nemo_hc_write_read_norm(
                    ws.s0, ws.s1, ws.s2, l.hc_ffn_mix.data,
                    l.hc_ffn_write.data, ws.ffn_down, nullptr,
                    nl.hc_attn_read.data, nl.attn_norm.data, ws.normed,
                    nl.is_moe ? nl.hc_moe_read.data : nullptr,
                    nl.is_moe ? nl.moe_pre_exp_norm.data : nullptr,
                    ws.shortcut, n, kNEmbd, m.rms_eps_),
                "hc ffn write/next read", error))
          return false;
        hc_prefetched = true;
      } else if (!CheckKernel(
                     nemo_hc_write(ws.s0, ws.s1, ws.s2, l.hc_ffn_mix.data,
                                   l.hc_ffn_write.data, ws.ffn_down, n,
                                   kNEmbd),
                     "hc ffn write", error)) {
        return false;
      }
      prof_end(4, t_ffn);
    }
  }

  auto t_out = prof_begin();
  if (!CheckKernel(nemo_hc_read_norm(ws.s0, ws.s1, ws.s2, m.hc_head_read_.data,
                                     m.output_norm_.data, ws.hidden, n, kNEmbd,
                                     m.rms_eps_),
                   "output read norm", error))
    return false;
  if (use_mtp_ || output_greedy_argmax_) {
    last_hidden_.resize((std::size_t)n * kNEmbd);
    if (hipMemcpy(last_hidden_.data(), ws.hidden,
                  (std::size_t)n * kNEmbd * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      if (error)
        *error = "NemoChonk hidden state readback failed";
      return false;
    }
  }

  last_rows_ = static_cast<uint32_t>(output_rows.size());
  last_argmax_.clear();
  bool argmax_done = false;
  if (output_greedy_argmax_ &&
      output_rows.size() <= static_cast<std::size_t>(ws.kMaxOutputRows) &&
      m.head_hi4_ != nullptr && m.head_lo4_ != nullptr &&
      m.output_.format == DenseFormat::kQ8_0Gguf &&
      m.output_.q8_qs != nullptr && m.output_.q8_d != nullptr &&
      m.output_.rows == kNVocab && m.output_.cols == kNEmbd &&
      ws.head_screen != nullptr && ws.head_stats != nullptr &&
      ws.head_best != nullptr) {
    const uint32_t rows = static_cast<uint32_t>(output_rows.size());
    std::vector<int32_t> ids(rows);
    for (uint32_t i = 0; i < rows; ++i)
      ids[i] = static_cast<int32_t>(output_rows[i]);
    bool ok_argmax =
        hipMemcpy(ws.token_ids, ids.data(), rows * sizeof(int32_t),
                  hipMemcpyHostToDevice) == hipSuccess &&
        CheckKernel(
            nemo_select_rows(ws.hidden, ws.token_ids, ws.temp, rows, kNEmbd),
            "select rows", error) &&
        nemo_head_greedy_argmax(m.head_hi4_, m.head_lo4_, m.output_.q8_qs,
                                m.output_.q8_d, m.output_.q8_ldq, kNVocab,
                                kNEmbd, ws.temp, rows, ws.head_screen,
                                ws.head_stats, ws.head_best) == 0;
    if (ok_argmax) {
      std::array<uint64_t, NemoWorkspace::kMaxOutputRows> best{};
      if (hipMemcpy(best.data(), ws.head_best,
                    (std::size_t)rows * sizeof(uint64_t),
                    hipMemcpyDeviceToHost) != hipSuccess) {
        ok_argmax = false;
      } else {
        last_argmax_.resize(rows);
        for (uint32_t i = 0; i < rows; ++i) {
          if (best[i] == 0) {
            ok_argmax = false;
            break;
          }
          last_argmax_[i] =
              static_cast<int32_t>(0xffffffffu - (uint32_t)best[i]);
        }
      }
    }
    if (ok_argmax) {
      last_logits_.clear();
      argmax_done = true;
    } else {
      last_argmax_.clear();
    }
  }
  if (!argmax_done) {
    last_logits_.assign((std::size_t)output_rows.size() * kNVocab, 0.0f);
    if (output_greedy_argmax_)
      last_argmax_.assign(output_rows.size(), 0);
    for (std::size_t base = 0; base < output_rows.size();
         base += ws.kMaxOutputRows) {
      const std::size_t rows =
          std::min<std::size_t>(ws.kMaxOutputRows, output_rows.size() - base);
      std::vector<int32_t> ids(rows);
      for (std::size_t i = 0; i < rows; ++i)
        ids[i] = static_cast<int32_t>(output_rows[base + i]);
      if (hipMemcpy(ws.token_ids, ids.data(), rows * sizeof(int32_t),
                    hipMemcpyHostToDevice) != hipSuccess) {
        if (error)
          *error = "NemoChonk output row upload failed";
        return false;
      }
      if (!CheckKernel(nemo_select_rows(ws.hidden, ws.token_ids, ws.temp,
                                        (uint32_t)rows, kNEmbd),
                       "select rows", error))
        return false;
      if (!MatmulDense(m.output_, ws.temp, ws.logits, (uint32_t)rows,
                       "output head", error))
        return false;
      if (hipMemcpy(last_logits_.data() + base * kNVocab, ws.logits,
                    rows * kNVocab * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess) {
        if (error)
          *error = "NemoChonk logits readback failed";
        return false;
      }
    }
    if (output_greedy_argmax_) {
      for (std::size_t r = 0; r < output_rows.size(); ++r) {
        const float* row = last_logits_.data() + r * kNVocab;
        int32_t best_tok = -1;
        float best_val = -INFINITY;
        for (uint32_t t = 0; t < kNVocab; ++t) {
          const float v = row[t];
          if (!std::isfinite(v))
            continue;
          if (best_tok < 0 || v > best_val) {
            best_val = v;
            best_tok = static_cast<int32_t>(t);
          }
        }
        last_argmax_[r] = best_tok < 0 ? 0 : best_tok;
      }
    }
  }
  prof_end(5, t_out);
  if (prof) {
    std::fprintf(stderr,
                 "nemo profile n=%u embed=%.1f hc=%.1f gdp=%.1f attn=%.1f "
                 "moe=%.1f dense=%.1f out=%.1f | gate=%.1f prep=%.1f up=%.1f "
                 "act=%.1f down=%.1f red=%.1f shared=%.1f rec=%.1f | qkv=%.1f pack=%.1f conv=%.1f ab=%.1f prep=%.1f wg=%.1f epi=%.1f wo=%.1f hcw=%.1f ms\n",
                 n, prof_ms[6], prof_ms[0], prof_ms[1], prof_ms[2], prof_ms[3],
                 prof_ms[4], prof_ms[5], prof_ms[7], prof_ms[8], prof_ms[9],
                 prof_ms[10], prof_ms[11], prof_ms[12], prof_ms[13], prof_ms[14],
                 prof_ms[15], prof_ms[16], prof_ms[17], prof_ms[18], prof_ms[19],
                 prof_ms[20], prof_ms[21], prof_ms[22], prof_ms[23]);
  }
  return true;
}

std::uint16_t* NemoSession::MtpKvLayer() noexcept {
  const auto& m = *model_;
  return kv_cache_ +
         (std::size_t)m.n_attention_layers_ * max_context_ * kKvLayerU16;
}

const std::uint16_t* NemoSession::MtpKvLayer() const noexcept {
  const auto& m = *model_;
  return kv_cache_ +
         (std::size_t)m.n_attention_layers_ * max_context_ * kKvLayerU16;
}

void NemoSession::SetMtpPendingHidden(std::span<const float> hidden) {
  if (hidden.size() == kNEmbd)
    std::copy(hidden.begin(), hidden.end(), mtp_pending_h_.begin());
}

bool NemoSession::MtpCatchUp(const int* tokens, uint32_t n, uint32_t pos0,
                             const float* target_hidden, std::string* error,
                             std::span<const float> embeddings,
                             std::span<const uint8_t> use_embedding) {
  std::lock_guard lock(model_->eval_mutex_);
  NemoModel& m = *model_;
  if (!use_mtp_ || m.layers_[kNMtpLayer].nextn_eh_proj.data == nullptr) {
    if (error)
      *error = "NemoChonk MTP weights are not loaded";
    return false;
  }
  if (n == 0)
    return true;
  if (tokens == nullptr || target_hidden == nullptr ||
      pos0 + n > max_context_ || n > m.workspace_->capacity ||
      mtp_pending_h_.size() != kNEmbd) {
    if (error)
      *error = "NemoChonk MTP catch-up input is invalid";
    return false;
  }
  if (!embeddings.empty() || !use_embedding.empty()) {
    if (embeddings.size() != static_cast<std::size_t>(n) * kNEmbd ||
        use_embedding.size() != n) {
      if (error)
        *error = "NemoChonk MTP catch-up embedding override size mismatch";
      return false;
    }
  }
  // Token t is paired with target hidden t-1; token 0 has no pair.
  const uint32_t start = pos0 == 0 ? 1u : 0u;
  if (n > start) {
    const uint32_t count = n - start;
    std::vector<float> h_input((std::size_t)count * kNEmbd);
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t original = start + i;
      const float* source =
          original == 0 ? mtp_pending_h_.data()
                        : target_hidden + (std::size_t)(original - 1) * kNEmbd;
      std::memcpy(h_input.data() + (std::size_t)i * kNEmbd, source,
                  (std::size_t)kNEmbd * sizeof(float));
    }
    std::vector<float> sliced_embeddings;
    std::vector<uint8_t> sliced_mask;
    std::span<const float> row_embeddings;
    std::span<const uint8_t> row_mask;
    if (!embeddings.empty()) {
      sliced_embeddings.assign(embeddings.begin() + (std::size_t)start * kNEmbd,
                               embeddings.end());
      sliced_mask.assign(use_embedding.begin() + start, use_embedding.end());
      row_embeddings = sliced_embeddings;
      row_mask = sliced_mask;
    }
    const uint32_t mtp_pos0 = pos0 + start - 1;
    if (!MtpCatchUpImpl(tokens + start, count, mtp_pos0, h_input.data(),
                        row_embeddings, row_mask, error))
      return false;
  }
  std::memcpy(mtp_pending_h_.data(),
              target_hidden + (std::size_t)(n - 1) * kNEmbd,
              (std::size_t)kNEmbd * sizeof(float));
  return true;
}

bool NemoSession::MtpCatchUpImpl(const int* tokens, uint32_t n, uint32_t pos0,
                                 const float* h_input,
                                 std::span<const float> embeddings,
                                 std::span<const uint8_t> use_embedding,
                                 std::string* error) {
  NemoModel& m = *model_;
  NemoWorkspace& ws = *m.workspace_;
  const auto& l = m.layers_[kNMtpLayer];
  if (l.nextn_eh_proj.data == nullptr || l.attn_wk.data == nullptr ||
      l.attn_wv.data == nullptr || l.indexer_k.data == nullptr ||
      l.indexer_k_norm_w.data == nullptr ||
      l.indexer_k_norm_b.data == nullptr) {
    if (error)
      *error = "NemoChonk MTP catch-up weights are missing";
    return false;
  }
  if (hipMemcpy(ws.token_ids, tokens, (std::size_t)n * sizeof(int32_t),
                hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(ws.mtp_h, h_input, (std::size_t)n * kNEmbd * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess) {
    if (error)
      *error = "NemoChonk MTP catch-up upload failed";
    return false;
  }
  if (m.token_embd_.format == DenseFormat::kQ5_K) {
    if (!CheckKernel(
            nemo_embed_gather_streams_q5_k(
                reinterpret_cast<const std::uint8_t*>(m.token_embd_.data),
                ws.token_ids, ws.s0, ws.s1, ws.s2, n, kNEmbd),
            "mtp embed q5_k", error))
      return false;
  } else if (m.token_embd_.is_q8()) {
    if (!CheckKernel(
            nemo_embed_gather_streams_q8(
                reinterpret_cast<const std::uint8_t*>(m.token_embd_.data),
                ws.token_ids, ws.s0, ws.s1, ws.s2, n, kNEmbd),
            "mtp embed q8", error))
      return false;
  } else if (!CheckKernel(
                 nemo_embed_gather_streams(m.token_embd_.data, ws.token_ids,
                                           ws.s0, ws.s1, ws.s2, n, kNEmbd),
                 "mtp embed", error)) {
    return false;
  }
  if (!use_embedding.empty()) {
    if (use_embedding.size() != n ||
        embeddings.size() != static_cast<std::size_t>(n) * kNEmbd) {
      if (error)
        *error = "NemoChonk MTP embedding override size mismatch";
      return false;
    }
    if (hipMemcpy(ws.input_embd, embeddings.data(),
                  embeddings.size() * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(ws.input_embd_mask, use_embedding.data(), n,
                  hipMemcpyHostToDevice) != hipSuccess) {
      if (error)
        *error = "NemoChonk MTP embedding override upload failed";
      return false;
    }
    if (!CheckKernel(
            nemo_apply_row_overrides(ws.s0, ws.s1, ws.s2, ws.input_embd,
                                     ws.input_embd_mask, n, kNEmbd),
            "mtp apply row overrides", error))
      return false;
  }
  if (!CheckKernel(nemo_rms_norm(ws.s0, l.nextn_enorm.data, ws.mtp_e, n, kNEmbd,
                                 m.rms_eps_),
                   "mtp enorm", error) ||
      !CheckKernel(nemo_rms_norm(ws.mtp_h, l.nextn_hnorm.data, ws.normed, n,
                                 kNEmbd, m.rms_eps_),
                   "mtp hnorm", error) ||
      !CheckKernel(
          nemo_concat2_rows(ws.mtp_e, ws.normed, ws.mtp_concat, n, kNEmbd),
          "mtp concat", error) ||
      !MatmulDense(l.nextn_eh_proj, ws.mtp_concat, ws.mtp_x, n, "mtp eh_proj",
                   error) ||
      !CheckKernel(nemo_rms_norm(ws.mtp_x, l.attn_norm.data, ws.normed, n,
                                 kNEmbd, m.rms_eps_),
                   "mtp attn norm", error) ||
      !MatmulDense(l.attn_wk, ws.normed, ws.attn_k, n, "mtp wk", error) ||
      !MatmulDense(l.attn_wv, ws.normed, ws.attn_v, n, "mtp wv", error) ||
      !MatmulDense(l.indexer_k, ws.normed, ws.temp, n, "mtp indexer k",
                   error) ||
      !CheckKernel(nemo_layer_norm(ws.temp, l.indexer_k_norm_w.data,
                                   l.indexer_k_norm_b.data, ws.indexer_k, n,
                                   kNIndexDim, m.norm_eps_),
                   "mtp indexer k norm", error))
    return false;
  std::uint16_t* cache = MtpKvLayer();
  std::uint16_t* k_cache = cache;
  std::uint16_t* v_cache = cache + (std::size_t)max_context_ * kKvDim;
  std::uint16_t* ik_cache = cache + (std::size_t)max_context_ * (2 * kKvDim);
  if (!CheckKernel(nemo_kv_store_f16(ws.attn_k, ws.attn_v, k_cache, v_cache,
                                     pos0, n, kKvDim),
                   "mtp kv store", error) ||
      !CheckKernel(
          nemo_indexer_k_store_f16(ws.indexer_k, ik_cache, pos0, n, kNIndexDim),
          "mtp indexer k store", error))
    return false;
  return true;
}

bool NemoSession::MtpDraftStep(int token, uint32_t pos, std::string* error) {
  std::lock_guard lock(model_->eval_mutex_);
  if (!use_mtp_ || model_->layers_[kNMtpLayer].nextn_eh_proj.data == nullptr) {
    if (error)
      *error = "NemoChonk MTP weights are not loaded";
    return false;
  }
  if (pos == 0 || pos - 1 >= max_context_ || mtp_draft_h_.size() != kNEmbd) {
    if (error)
      *error = "NemoChonk MTP draft position is invalid";
    return false;
  }
  std::string why;
  if (!MtpDraftImpl(token, pos, &why)) {
    if (error)
      *error = std::move(why);
    return false;
  }
  return true;
}

bool NemoSession::MtpDraftImpl(int token, uint32_t pos, std::string* error) {
  NemoModel& m = *model_;
  NemoWorkspace& ws = *m.workspace_;
  const auto& l = m.layers_[kNMtpLayer];
  if (l.nextn_eh_proj.data == nullptr || l.attn_wq.data == nullptr ||
      l.attn_wk.data == nullptr || l.attn_wv.data == nullptr ||
      l.attn_wo.data == nullptr || l.moe_gate_inp.data == nullptr ||
      l.moe_latent_down.data == nullptr || l.moe_latent_up.data == nullptr ||
      l.moe_shared_up.data == nullptr || l.moe_shared_down.data == nullptr ||
      l.experts_up == nullptr || l.experts_down == nullptr ||
      l.indexer_q_b.data == nullptr || l.indexer_k.data == nullptr ||
      l.indexer_proj.data == nullptr || l.indexer_q_norm_w.data == nullptr ||
      l.indexer_q_norm_b.data == nullptr ||
      l.indexer_k_norm_w.data == nullptr ||
      l.indexer_k_norm_b.data == nullptr || m.output_.data == nullptr) {
    if (error)
      *error = "NemoChonk MTP draft weights are missing";
    return false;
  }
  const uint32_t mtp_pos = pos - 1;
  if (hipMemcpy(ws.token_ids, &token, sizeof(token), hipMemcpyHostToDevice) !=
          hipSuccess ||
      hipMemcpy(ws.mtp_h, mtp_draft_h_.data(),
                (std::size_t)kNEmbd * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess) {
    if (error)
      *error = "NemoChonk MTP draft upload failed";
    return false;
  }
  if (m.token_embd_.format == DenseFormat::kQ5_K) {
    if (!CheckKernel(
            nemo_embed_gather_streams_q5_k(
                reinterpret_cast<const std::uint8_t*>(m.token_embd_.data),
                ws.token_ids, ws.s0, ws.s1, ws.s2, 1, kNEmbd),
            "mtp draft embed q5_k", error))
      return false;
  } else if (m.token_embd_.is_q8()) {
    if (!CheckKernel(
            nemo_embed_gather_streams_q8(
                reinterpret_cast<const std::uint8_t*>(m.token_embd_.data),
                ws.token_ids, ws.s0, ws.s1, ws.s2, 1, kNEmbd),
            "mtp draft embed q8", error))
      return false;
  } else if (!CheckKernel(
                 nemo_embed_gather_streams(m.token_embd_.data, ws.token_ids,
                                           ws.s0, ws.s1, ws.s2, 1, kNEmbd),
                 "mtp draft embed", error)) {
    return false;
  }
  if (!CheckKernel(nemo_rms_norm(ws.s0, l.nextn_enorm.data, ws.mtp_e, 1, kNEmbd,
                                 m.rms_eps_),
                   "mtp draft enorm", error) ||
      !CheckKernel(nemo_rms_norm(ws.mtp_h, l.nextn_hnorm.data, ws.normed, 1,
                                 kNEmbd, m.rms_eps_),
                   "mtp draft hnorm", error) ||
      !CheckKernel(
          nemo_concat2_rows(ws.mtp_e, ws.normed, ws.mtp_concat, 1, kNEmbd),
          "mtp draft concat", error) ||
      !MatmulDense(l.nextn_eh_proj, ws.mtp_concat, ws.mtp_x, 1,
                   "mtp draft eh_proj", error) ||
      !CheckKernel(nemo_rms_norm(ws.mtp_x, l.attn_norm.data, ws.normed, 1,
                                 kNEmbd, m.rms_eps_),
                   "mtp draft attn norm", error) ||
      !MatmulDense(l.attn_wq, ws.normed, ws.attn_q, 1, "mtp draft wq", error) ||
      !MatmulDense(l.attn_wk, ws.normed, ws.attn_k, 1, "mtp draft wk", error) ||
      !MatmulDense(l.attn_wv, ws.normed, ws.attn_v, 1, "mtp draft wv", error) ||
      !CheckKernel(nemo_layer_norm(ws.normed, l.indexer_q_norm_w.data,
                                   l.indexer_q_norm_b.data, ws.indexer_norm, 1,
                                   kNEmbd, m.norm_eps_),
                   "mtp draft indexer q norm", error) ||
      !MatmulDense(l.indexer_q_b, ws.indexer_norm, ws.indexer_q, 1,
                   "mtp draft indexer q", error) ||
      !MatmulDense(l.indexer_k, ws.normed, ws.temp, 1, "mtp draft indexer k",
                   error) ||
      !CheckKernel(nemo_layer_norm(ws.temp, l.indexer_k_norm_w.data,
                                   l.indexer_k_norm_b.data, ws.indexer_k, 1,
                                   kNIndexDim, m.norm_eps_),
                   "mtp draft indexer k norm", error) ||
      !MatmulDense(l.indexer_proj, ws.normed, ws.indexer_w, 1,
                   "mtp draft indexer w", error) ||
      !CheckKernel(nemo_scale_inplace(ws.indexer_w, kNIndexHeads,
                                      1.0f / std::sqrt(512.0f)),
                   "mtp draft indexer scale", error))
    return false;
  std::uint16_t* cache = MtpKvLayer();
  std::uint16_t* k_cache = cache;
  std::uint16_t* v_cache = cache + (std::size_t)max_context_ * kKvDim;
  std::uint16_t* ik_cache = cache + (std::size_t)max_context_ * (2 * kKvDim);
  const float attn_scale = 1.0f / 16.0f;
  if (!CheckKernel(nemo_kv_store_f16(ws.attn_k, ws.attn_v, k_cache, v_cache,
                                     mtp_pos, 1, kKvDim),
                   "mtp draft kv store", error) ||
      !CheckKernel(nemo_indexer_k_store_f16(ws.indexer_k, ik_cache, mtp_pos, 1,
                                            kNIndexDim),
                   "mtp draft indexer k store", error))
    return false;
  if (mtp_pos + 1 <= kNIndexTopK) {
    if (!CheckKernel(nemo_attention_prefill(ws.attn_q, k_cache, v_cache,
                                            ws.attn_out, mtp_pos, 1, nullptr,
                                            nullptr, 0),
                     "mtp draft attention", error))
      return false;
  } else {
    if (!CheckKernel(
            nemo_indexer_scores(ws.indexer_q, ik_cache, ws.indexer_w,
                                ws.indexer_scores, mtp_pos, 1, mtp_pos + 1),
            "mtp draft indexer scores", error) ||
        !CheckKernel(nemo_indexer_topk(ws.indexer_scores, mtp_pos, 1,
                                       mtp_pos + 1, ws.indexer_topk,
                                       ws.indexer_topk_count, kNIndexTopK),
                     "mtp draft indexer topk", error) ||
        !CheckKernel(nemo_attention_prefill(
                         ws.attn_q, k_cache, v_cache, ws.attn_out, mtp_pos, 1,
                         ws.indexer_topk, ws.indexer_topk_count, kNIndexTopK),
                     "mtp draft attention indexed", error))
      return false;
  }
  if (!MatmulDense(l.attn_wo, ws.attn_out, ws.cur, 1, "mtp draft wo", error) ||
      !CheckKernel(nemo_add_inplace(ws.cur, ws.mtp_x, kNEmbd),
                   "mtp draft attn residual", error) ||
      !CheckKernel(nemo_rms_norm(ws.cur, l.ffn_norm.data, ws.normed, 1, kNEmbd,
                                 m.rms_eps_),
                   "mtp draft ffn norm", error) ||
      !CheckKernel(nemo_rms_norm(ws.mtp_x, l.moe_pre_exp_norm.data, ws.shortcut,
                                 1, kNEmbd, m.rms_eps_),
                   "mtp draft shortcut norm", error) ||
      !MatmulDense(l.moe_gate_inp, ws.shortcut, ws.indexer_q, 1,
                   "mtp draft gate", error) ||
      !CheckKernel(nemo_route(ws.indexer_q, l.moe_exp_probs_b.data,
                              ws.route_ids, ws.route_weights, 1, kNExperts,
                              kNTopExperts, m.expert_scale_, 1),
                   "mtp draft route", error) ||
      !MatmulDense(l.moe_latent_down, ws.shortcut, ws.latent, 1,
                   "mtp draft latent down", error))
    return false;
  constexpr uint32_t kSlots = kNTopExperts;
  if (m.experts_native_layout_) {
    if (!CheckKernel(
            nemo_mxfp4_gemv_experts_native(
                l.experts_up, l.experts_up_scale, kNExpertPackedUpBytes,
                kNExpertScaleUpBytes, ws.route_ids, kSlots, ws.latent, kNLatent,
                kNTopExperts, ws.moe_up, kExpertFF, kNLatent),
            "mtp draft moe up", error))
      return false;
  } else if (!LaunchGgufExperts(
                 l.experts_up_type, l.experts_up, l.experts_up_bytes,
                 ws.route_ids, kSlots, ws.latent, kNLatent, kNTopExperts,
                 ws.moe_up, kExpertFF, kNLatent, "mtp draft moe up", error,
                 m.experts_custom_mx4i_)) {
    return false;
  }
  if (!CheckKernel(nemo_relu_sqr_clamp(
                       ws.moe_up, (std::uint64_t)kSlots * kExpertFF, 16.0f),
                   "mtp draft moe act", error))
    return false;
  if (m.experts_native_layout_) {
    if (!CheckKernel(
            nemo_mxfp4_gemv_experts_native(
                l.experts_down, l.experts_down_scale, kNExpertPackedDownBytes,
                kNExpertScaleDownBytes, ws.route_ids, kSlots, ws.moe_up,
                kExpertFF, 1, ws.moe_down, kNLatent, kExpertFF),
            "mtp draft moe down", error))
      return false;
  } else if (!LaunchGgufExperts(
                 l.experts_down_type, l.experts_down, l.experts_down_bytes,
                 ws.route_ids, kSlots, ws.moe_up, kExpertFF, 1, ws.moe_down,
                 kNLatent, kExpertFF, "mtp draft moe down", error,
                 m.experts_custom_mx4i_)) {
    return false;
  }
  if (!CheckKernel(nemo_moe_reduce(ws.moe_down, ws.route_weights, ws.latent, 1,
                                   kNTopExperts, kNLatent),
                   "mtp draft moe reduce", error) ||
      !CheckKernel(nemo_rms_norm(ws.latent, l.moe_routed_norm.data,
                                 ws.latent_norm, 1, kNLatent, m.rms_eps_),
                   "mtp draft routed norm", error) ||
      !MatmulDense(l.moe_shared_up, ws.normed, ws.shared_up, 1,
                   "mtp draft shared up", error) ||
      !CheckKernel(nemo_relu_sqr_clamp(ws.shared_up, kExpertFF, 16.0f),
                   "mtp draft shared act", error) ||
      !MatmulDense(l.moe_shared_down, ws.shared_up, ws.shared_down, 1,
                   "mtp draft shared down", error) ||
      !MatmulDense(l.moe_latent_up, ws.latent_norm, ws.latent_up, 1,
                   "mtp draft latent up", error) ||
      !CheckKernel(nemo_add_inplace(ws.shared_down, ws.latent_up, kNEmbd),
                   "mtp draft moe add", error) ||
      !CheckKernel(nemo_add_inplace(ws.cur, ws.shared_down, kNEmbd),
                   "mtp draft residual add", error) ||
      !CheckKernel(nemo_rms_norm(ws.cur, l.nextn_shared_head_norm.data,
                                 ws.mtp_out, 1, kNEmbd, m.rms_eps_),
                   "mtp draft shared head norm", error))
    return false;
  if (hipMemcpy(mtp_draft_h_.data(), ws.mtp_out,
                (std::size_t)kNEmbd * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    if (error)
      *error = "NemoChonk MTP draft hidden readback failed";
    return false;
  }
  const std::uint32_t draft_rows =
      m.draft_head_rows_ != 0 ? m.draft_head_rows_ : kNVocab;
  if (m.draft_head_qs_ != nullptr) {
    if (!CheckKernel(nemo_q4_gemv(m.draft_head_qs_, m.draft_head_d_,
                                  ws.mtp_out, ws.logits, draft_rows, kNEmbd),
                     "mtp q4 output head", error))
      return false;
  } else if (!MatmulDense(m.output_, ws.mtp_out, ws.logits, 1,
                          "mtp output head", error)) {
    return false;
  }
  mtp_logits_.resize(draft_rows);
  if (hipMemcpy(mtp_logits_.data(), ws.logits,
                (std::size_t)draft_rows * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    if (error)
      *error = "NemoChonk MTP logits readback failed";
    return false;
  }
  return true;
}

bool NemoSession::MaterializeLogits(std::string* error) {
  std::lock_guard lock(model_->eval_mutex_);
  if (last_rows_ == 1 && last_logits_.size() == kNVocab)
    return true;
  if (last_hidden_.size() < kNEmbd) {
    if (error)
      *error = "NemoChonk has no saved hidden row for logits";
    return false;
  }
  NemoModel& m = *model_;
  NemoWorkspace& ws = *m.workspace_;
  const float* src = last_hidden_.data() + (last_hidden_.size() - kNEmbd);
  if (hipMemcpy(ws.temp, src, (std::size_t)kNEmbd * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess) {
    if (error)
      *error = "NemoChonk logits hidden upload failed";
    return false;
  }
  if (!MatmulDense(m.output_, ws.temp, ws.logits, 1, "output head", error))
    return false;
  last_logits_.assign(kNVocab, 0.0f);
  if (hipMemcpy(last_logits_.data(), ws.logits,
                (std::size_t)kNVocab * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    if (error)
      *error = "NemoChonk logits readback failed";
    return false;
  }
  last_rows_ = 1;
  return true;
}

std::size_t NemoSession::SnapshotBytes() const noexcept {
  const auto& m = *model_;
  const SnapshotHeader header{};
  const std::size_t gdp_floats =
      (std::size_t)m.n_gdp_layers_ * (kNGdpStateFloats + kNConvStateFloats);
  const std::uint32_t attn_layers =
      m.n_attention_layers_ + (use_mtp_ ? 1u : 0u);
  const std::size_t kv_elems =
      (std::size_t)attn_layers * max_context_ * kKvLayerU16;
  return sizeof(header) + gdp_floats * sizeof(float) +
         kv_elems * sizeof(uint16_t) +
         (use_mtp_ ? (std::size_t)kNEmbd * sizeof(float) : 0);
}

bool NemoSession::SaveSnapshot(std::vector<std::uint8_t>* out,
                               std::string* error) const {
  if (out == nullptr)
    return false;
  const auto& m = *model_;
  const std::size_t gdp_floats =
      (std::size_t)m.n_gdp_layers_ * (kNGdpStateFloats + kNConvStateFloats);
  const std::uint32_t attn_layers =
      m.n_attention_layers_ + (use_mtp_ ? 1u : 0u);
  const SnapshotHeader header{
      .magic = kSnapshotMagic,
      .version = kSnapshotVersion,
      .max_context = max_context_,
      .position = position_,
      .n_gdp = m.n_gdp_layers_,
      .n_attn = attn_layers,
      .reserved = use_mtp_ ? 1u : 0u,
  };
  const std::size_t layer_stride = (std::size_t)max_context_ * kKvLayerU16;
  const std::size_t used_per_layer = (std::size_t)position_ * kKvLayerU16;
  const std::size_t total =
      sizeof(header) + gdp_floats * sizeof(float) +
      (std::size_t)attn_layers * used_per_layer * sizeof(uint16_t) +
      (use_mtp_ ? (std::size_t)kNEmbd * sizeof(float) : 0);
  out->resize(total);
  std::uint8_t* dst = out->data();
  std::memcpy(dst, &header, sizeof(header));
  dst += sizeof(header);
  if (gdp_floats != 0) {
    if (hipMemcpy(dst, gdp_state_, gdp_floats * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      if (error)
        *error = "NemoChonk GDP snapshot copy failed";
      return false;
    }
    dst += gdp_floats * sizeof(float);
  }
  for (std::uint32_t i = 0; i < attn_layers; ++i) {
    const uint16_t* src = kv_cache_ + (std::size_t)i * layer_stride;
    if (used_per_layer != 0 &&
        hipMemcpy(dst, src, used_per_layer * sizeof(uint16_t),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      if (error)
        *error = "NemoChonk KV snapshot copy failed";
      return false;
    }
    dst += used_per_layer * sizeof(uint16_t);
  }
  if (use_mtp_) {
    std::memcpy(dst, mtp_pending_h_.data(),
                (std::size_t)kNEmbd * sizeof(float));
  }
  return true;
}

bool NemoSession::LoadSnapshot(std::span<const std::uint8_t> data,
                               std::string* error) {
  std::lock_guard lock(model_->eval_mutex_);
  if (data.size() < sizeof(SnapshotHeader)) {
    if (error)
      *error = "NemoChonk snapshot is truncated";
    return false;
  }
  SnapshotHeader header{};
  std::memcpy(&header, data.data(), sizeof(header));
  if (header.magic != kSnapshotMagic || header.version != kSnapshotVersion ||
      header.max_context != max_context_ || header.position > max_context_ ||
      header.reserved != (use_mtp_ ? 1u : 0u)) {
    if (error)
      *error = "NemoChonk snapshot header mismatch";
    return false;
  }
  const auto& m = *model_;
  if (header.n_gdp != m.n_gdp_layers_) {
    if (error)
      *error = "NemoChonk snapshot model mismatch";
    return false;
  }
  const std::size_t gdp_floats =
      (std::size_t)header.n_gdp * (kNGdpStateFloats + kNConvStateFloats);
  const std::size_t used_per_layer = (std::size_t)header.position * kKvLayerU16;
  const std::size_t expected =
      sizeof(header) + gdp_floats * sizeof(float) +
      (std::size_t)header.n_attn * used_per_layer * sizeof(uint16_t) +
      (use_mtp_ ? (std::size_t)kNEmbd * sizeof(float) : 0);
  if (data.size() < expected) {
    if (error)
      *error = "NemoChonk snapshot payload is truncated";
    return false;
  }
  const std::uint8_t* src = data.data() + sizeof(header);
  if (gdp_floats != 0) {
    if (hipMemcpy(gdp_state_, src, gdp_floats * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess) {
      if (error)
        *error = "NemoChonk GDP snapshot restore failed";
      return false;
    }
    src += gdp_floats * sizeof(float);
  }
  const std::size_t layer_stride = (std::size_t)max_context_ * kKvLayerU16;
  for (std::uint32_t i = 0; i < header.n_attn; ++i) {
    uint16_t* dst = kv_cache_ + (std::size_t)i * layer_stride;
    if (used_per_layer != 0 &&
        hipMemcpy(dst, src, used_per_layer * sizeof(uint16_t),
                  hipMemcpyHostToDevice) != hipSuccess) {
      if (error)
        *error = "NemoChonk KV snapshot restore failed";
      return false;
    }
    src += used_per_layer * sizeof(uint16_t);
  }
  if (use_mtp_) {
    std::memcpy(mtp_pending_h_.data(), src,
                (std::size_t)kNEmbd * sizeof(float));
    mtp_draft_h_ = mtp_pending_h_;
  }
  position_ = header.position;
  last_rows_ = 0;
  last_logits_.clear();
  last_hidden_.clear();
  verified_tokens_ = 0;
  return true;
}

}  // namespace gufo::models::nemochonk
