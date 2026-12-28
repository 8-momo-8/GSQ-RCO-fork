#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_two_bank.hpp"

// Executor's NPU two-bank prefill pass: eligibility and scratch allocation
// (CanForwardPair, EnsureBankBScratch) and the layer-interleaved bank loop
// (the five-argument ForwardPair overload, distinct from executor_pair.cpp's
// TP=2 ForwardPair). ForwardPairBody in executor_passes.cpp consumes the
// prepared whole projections these banks prefetch.

namespace gufo::models::qwen4exp::rocm {

/// Hi+lo residual activation encoding for prepared projections: the
/// pair path encodes activations twice (hi, then the residual) and
/// decodes both, tracking the F16 GEMM far closer than hi-only
/// block-float. Opt-in (GUFO_NPU_TB_HILO=1): it doubles NPU jobs and
/// decode traffic, which the overlap window does not fully hide.
bool TbHiLoEnabled() {
  static const bool on = [] {
    const char* v = std::getenv("GUFO_NPU_TB_HILO");
    return v != nullptr && v[0] == '1';
  }();
  return on;
}

/// Whether the pair path may consume prepared attention projections
/// (GUFO_NPU_TB_ATTN=0 keeps them on the GPU).
bool TbAttnEnabled() {
  static const bool on = [] {
    const char* v = std::getenv("GUFO_NPU_TB_ATTN");
    return v == nullptr || v[0] != '0';
  }();
  return on;
}

bool Executor::CanForwardPair(const Session& session, std::uint32_t n_tokens,
                              std::uint32_t n_logits, std::uint32_t* nA,
                              std::uint32_t* nB) const {
  // Two-bank prefill is automatic whenever the NPU is configured (see
  // NpuTwoBankEnabled); the measured planner itself rejects short or
  // unsupported chunks. GUFO_TWO_BANK=0/1 overrides the automatic choice.
  if (!NpuTwoBankEnabled()) {
    return false;
  }
  NpuGemm* npu = model_->npu();
  if (npu == nullptr || !npu->Healthy() || npu->tokens() == 0 ||
      npu->n() == 0 || model_->max_half_cols() < npu->k()) {
    return false;
  }
  // Mixed-quant (GSQ-RCO) parts stage exact F16/F32 rows; same bf8 tiles.
  const std::uint32_t group_tokens = npu->tokens();
  if (n_tokens < kNpuWholeMinRows || n_tokens > options_.max_batch) {
    return false;
  }
  if (session.owner_ != this ||
      session.position_ + n_tokens > session.max_context_) {
    return false;
  }
  const auto prefix = session.VisionLayout().PrefixLength();
  if (prefix != 0 && session.position_ < prefix) {
    return false;
  }
  // The pair path carries no layer hooks. (The BF16 residual carries
  // across ranges through res16_io; DFlash2 captures ride per-bank
  // window-plan segments, published merged at the chunk end.) MTP
  // sessions may pair: the predictor does not run during the pair
  // pass, and the next DraftCatchUp (Feed's pre-pass feed or the
  // decode catch-up) feeds it kv-only from the kept hidden rows,
  // exactly as after DFlash2 rounds; the hidden_base_ clamp there
  // covers a full chunk of lag. Without this, speculative serving
  // sessions (mtp_enabled_) could never engage two-bank prefill.
  if (hook_ || prompt_layer_hook_ || reduce_output_hook_) {
    return false;
  }
  const Config& c = config();
  if (n_logits > n_tokens || n_logits > options_.max_logit_rows) {
    return false;
  }
  // Every bank prefetches the layer after its prefix (ForwardPair starts at
  // first_last); a PLE layer at the trunk's end leaves no layer to prepare.
  const std::uint32_t first_last =
      c.ple_layer >= 0 ? static_cast<std::uint32_t>(c.ple_layer) + 1 : 1;
  if (first_last >= c.num_layers) {
    return false;
  }
  // Pick the most balanced two-bank split whose bank sizes each plan over
  // full 4096-token groups plus at most one runtime-M partial group. This
  // keeps all >=8192-token prompts on the faster overlapping path, including
  // lengths whose midpoint is not itself a valid partial group.
  const std::size_t b_cap =
      bank_b_allocated_ ? npu_b_a_.size()
                        : std::clamp<std::size_t>(
                              options_.max_batch / 2 / group_tokens + 1, 1, 4);
  const std::size_t a_cap =
      bank_b_allocated_ ? npu_pair_a_.size()
                        : std::clamp<std::size_t>(
                              options_.max_batch / 2 / group_tokens + 1, 1, 4);
  const std::uint32_t max_a = options_.max_batch;
  const std::uint32_t max_b = std::max(options_.max_batch / 2, group_tokens);
  const std::uint32_t lo = std::max(kNpuPartialMinRows, n_tokens > max_b ? n_tokens - max_b : 0u);
  const std::uint32_t hi = std::min(max_a, n_tokens - kNpuPartialMinRows);
  std::uint32_t a = 0;
  NpuGroupPlan plan_a, plan_b;
  std::uint64_t best_cost = ~std::uint64_t{0};
  for (std::uint32_t cand = lo; cand <= hi && cand <= max_a; ++cand) {
    const std::uint32_t rem = n_tokens - cand;
    if (rem > max_b || rem < kNpuPartialMinRows)
      continue;
    // Quick reject invalid partial remainders before full planning.
    const std::uint32_t ar = cand % group_tokens;
    const std::uint32_t br = rem % group_tokens;
    if ((ar != 0 && ar < kNpuPartialMinRows) ||
        (br != 0 && br < kNpuPartialMinRows))
      continue;
    NpuGroupPlan pa, pb;
    if (!PlanNpuGroups(*model_, *npu, cand, options_.max_batch, a_cap, &pa) ||
        !PlanNpuGroups(*model_, *npu, rem, max_b, b_cap, &pb))
      continue;
    const std::uint64_t cost =
        static_cast<std::uint64_t>(cand > rem ? cand - rem : rem - cand);
    if (cost < best_cost) {
      best_cost = cost;
      a = cand;
      plan_a = pa;
      plan_b = pb;
    }
  }
  if (best_cost == ~std::uint64_t{0})
    return false;
  const std::uint32_t b = n_tokens - a;
  // Every layer's whole projection must be staged on the NPU.
  for (const auto& l : model_->layers()) {
    if (l.linear) {
      if (l.npu_ssm_all.empty() || l.ssm_in.cols != npu->k() ||
          l.npu_ssm_all.size() * npu->n() != l.ssm_in.rows ||
          l.ssm_alpha_beta.empty() || l.ssm_alpha_beta.cols != l.ssm_in.cols) {
        return false;
      }
    } else if (l.npu_qkv_all.empty() || l.attn_qkv.cols != npu->k() ||
               l.npu_qkv_all.size() * npu->n() != l.attn_qkv.rows) {
      return false;
    }
  }
  if (nA != nullptr) {
    *nA = a;
  }
  if (nB != nullptr) {
    *nB = b;
  }
  return true;
}

bool Executor::EnsureBankBScratch(std::string* error_msg) const {
  if (bank_b_allocated_) {
    return true;
  }
  const std::size_t T = options_.max_batch / 2;
  if (T == 0) {
    AssignError(error_msg, "two-bank scratch requires max_batch >= 2");
    return false;
  }
  // Bank B runs on the same shared buffers as bank A except the row
  // buffers, carved here at max_batch/2 rows (the wide set's own carve is
  // the model; this one is process-lifetime, like the wide arena's takes).
  bank_b_scratch_ = s_;
  if (!CarveRowScratch(bank_b_scratch_, T, [&](std::size_t bytes) -> void* {
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) {
          return nullptr;
        }
        bank_b_allocations_.push_back(p);
        return p;
      })) {
    return false;
  }
  void* control = nullptr;
  void* tokens = nullptr;
  if (!Check(host_allocations_.Allocate(&control, sizeof(Session::Control)),
             "pinned bank B control buffer", error_msg) ||
      !Check(host_allocations_.Allocate(&tokens, T * sizeof(std::int32_t)),
             "pinned bank B token buffer", error_msg)) {
    return false;
  }
  bank_b_control_host_ = static_cast<Session::Control*>(control);
  bank_b_tokens_host_ = static_cast<std::int32_t*>(tokens);
  if (NpuGemm* npu = model_->npu(); npu != nullptr && npu->tokens() != 0) {
    std::string npu_error;
    // One extra group for bank B's partial last group (odd chunks).
    const std::uint32_t groups = std::clamp<std::uint32_t>(
        static_cast<std::uint32_t>(T) / npu->tokens() + 1, 1, 4);
    bool ok = true;
    for (std::uint32_t g = 0; g < groups && ok; ++g) {
      const auto alloc_set =
          [&](std::vector<int>& a_out, std::vector<int>& a_lo_out,
              std::vector<int>& c_out, std::vector<int>& c_lo_out) {
            const int a = npu->NewBuffer(npu->ABytes(), &npu_error);
            const int a_lo = npu->NewBuffer(npu->ABytes(), &npu_error);
            bool set_ok = a >= 0 && a_lo >= 0;
            std::vector<int> cs;
            for (std::uint32_t i = 0; i < 12 && set_ok; ++i) {
              const int id = npu->NewBuffer(npu->CBytes(), &npu_error);
              set_ok = id >= 0;
              cs.push_back(id);
            }
            std::vector<int> cs_lo;
            for (std::uint32_t i = 0; i < 12 && set_ok; ++i) {
              const int id = npu->NewBuffer(npu->CBytes(), &npu_error);
              set_ok = id >= 0;
              cs_lo.push_back(id);
            }
            if (!set_ok) {
              return false;
            }
            a_out.push_back(a);
            a_lo_out.push_back(a_lo);
            c_out.insert(c_out.end(), cs.begin(), cs.end());
            c_lo_out.insert(c_lo_out.end(), cs_lo.begin(), cs_lo.end());
            return true;
          };
      ok = alloc_set(npu_b_a_, npu_b_a_lo_, npu_b_c_, npu_b_c_lo_) &&
           alloc_set(npu_pair_a_, npu_pair_a_lo_, npu_pair_c_, npu_pair_c_lo_);
      if (!ok) {
        npu_b_a_.clear();
        npu_b_a_lo_.clear();
        npu_b_c_.clear();
        npu_b_c_lo_.clear();
        npu_pair_a_.clear();
        npu_pair_a_lo_.clear();
        npu_pair_c_.clear();
        npu_pair_c_lo_.clear();
        std::fprintf(stderr, "NPU bank buffers unavailable: %s\n",
                     npu_error.c_str());
        break;
      }
    }
    if (!ok) {
      return false;
    }
  }
  bank_b_allocated_ = true;
  return true;
}

bool Executor::ForwardPair(Session& session,
                           std::span<const std::int32_t> tokens,
                           std::uint32_t n_logits, float* logits,
                           std::span<PrefillCheckpoint* const> checkpoints,
                           std::string* error_msg) const {
  const Config& c = config();
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  std::uint32_t nA = 0, nB = 0;
  if (!CanForwardPair(session, n, n_logits, &nA, &nB)) {
    return false;
  }
  NpuGemm* npu = model_->npu();
  const auto& layers = model_->layers();
  const std::uint32_t start_pos = session.position_;
  const std::uint32_t b_start = start_pos + nA;

  auto compute = [&](std::uint32_t start, std::uint32_t count,
                     std::uint32_t prev_blocks, bool* sparse,
                     std::uint32_t* complete, std::uint32_t* pool_grid) {
    *sparse = c.compress_ratio > 0 && start + count > c.indexer_top_k;
    *complete = c.compress_ratio > 0 ? (start + count) / c.compress_ratio : 0;
    *pool_grid =
        *sparse && *complete > prev_blocks ? *complete - prev_blocks : 0;
  };
  bool a_sparse = false, b_sparse = false;
  std::uint32_t a_complete = 0, b_complete = 0, a_pool = 0, b_pool = 0;
  compute(start_pos, nA, session.blocks_, &a_sparse, &a_complete, &a_pool);
  const std::uint32_t blocks_after_a = a_sparse ? a_complete : session.blocks_;
  compute(b_start, nB, blocks_after_a, &b_sparse, &b_complete, &b_pool);

  const std::span<const std::int32_t> tokensA = tokens.first(nA);
  const std::span<const std::int32_t> tokensB = tokens.subspan(nA);

  // DFlash2 captures: clip the chunk's global window plan to each bank so
  // both banks write their segment at the global buffer rows (prefetch
  // captures the prepared layers, ForwardBody the rest), then publish the
  // merged ranges when the chunk completes.
  DflashWindowPlan pair_global_plan{};
  struct DflashPairGuard {
    const Executor* executor{nullptr};
    ~DflashPairGuard() {
      if (executor != nullptr)
        executor->dflash_pair_ = false;
    }
  } dflash_guard;
  if (dflash2()) {
    pair_global_plan = PlanDflashWindows(n, checkpoints, 0);
    const auto clip = [](const DflashWindowPlan& global, std::uint32_t lo,
                         std::uint32_t hi) {
      DflashWindowPlan segment{};
      for (std::uint32_t i = 0; i < global.count; ++i) {
        const DflashRange& r = global.ranges[i];
        const std::uint32_t first = std::max(r.first, lo);
        const std::uint32_t end = std::min(r.first + r.rows, hi);
        if (end > first)
          segment.ranges[segment.count++] = {first, end - first,
                                             r.row + (first - r.first)};
      }
      return segment;
    };
    dflash_pair_plans_[0] = clip(pair_global_plan, 0, nA);
    dflash_pair_plans_[1] = clip(pair_global_plan, nA, n);
    dflash_pair_ = true;
    dflash_guard.executor = this;
  }

  const Scratch saved_scratch = s_;
  Session::Control* const saved_control = control_host_;
  std::int32_t* const saved_tokens = tokens_host_;
  const std::size_t saved_rows = scratch_rows_;
  const std::size_t bank_b_rows = options_.max_batch / 2;
  // Per-bank pass state: the members ForwardBody treats as continuous
  // across layers (the set RunLayerHook parks around a scratch swap).
  // UseScratch resets some of them and others point into scratch buffers,
  // so switching banks must save/restore them exactly like the scratch.
  struct BankState {
    bool normed{false};
    bool res16{false};
    PreparedNpu prepared{};
    bool xn_half{false};
    std::uint32_t inject_parts{1};
    const float* inject_fused{nullptr};
    unsigned q8_slot{0};
    ReadyRows xn_ready{};
    ReadyRows mixed_ready{};
    PendingCombine pending{};
    bool moe_pending{false};
    bool defer_residual{false};
    bool res_deferred{false};
    bool shexp_half{false};
    const float* selected_logits{nullptr};
    std::uint32_t wide_rows{0};
    std::uint32_t routed_max_rows{0};
    std::uint32_t routed_n_tiles{0};
    std::uint32_t routed_wide_tiles{0};
    std::uint32_t routed_down_tiles{0};
    std::uint32_t routed_iq_tiles{0};
    std::uint32_t routed_iq_n_tiles{0};
    std::uint32_t routed_tile_rows{48};
    int routed_tile_cols{0};
    // Activation staging caches: producers (the mixer epilogue) leave
    // F16/Q8 copies of mixed in s_.x_half / s_.x_q8t and consumers
    // (alpha/beta, the shared expert) hit these instead of recomputing
    // from mixed, whose values differ. UseScratch resets them, so they
    // must follow the scratch like the other bank state.
    const float* q8t_src{nullptr};
    std::uint32_t q8t_rows{0};
    std::size_t q8t_cols{0};
    const float* half_src{nullptr};
    std::uint32_t half_rows{0};
    std::size_t half_cols{0};
    std::size_t half_stride{0};
    bool half_bf16{false};
    std::size_t expert_stride{0};
  };
  BankState banks[2];
  BankState entry_state;
  auto save_state = [&](BankState& st) {
    st.xn_half = xn_half_;
    st.inject_parts = inject_parts_;
    st.inject_fused = inject_fused_;
    st.q8_slot = q8_slot_;
    st.xn_ready = xn_q8_ready_;
    st.mixed_ready = mixed_q8_ready_;
    st.pending = pending_combine_;
    st.moe_pending = moe_pending_;
    st.defer_residual = defer_residual_;
    st.res_deferred = res_deferred_;
    st.shexp_half = shexp_half_ready_;
    st.selected_logits = selected_logits_;
    st.wide_rows = wide_rows_;
    st.routed_max_rows = routed_max_rows_;
    st.routed_n_tiles = routed_n_tiles_;
    st.routed_wide_tiles = routed_wide_tiles_;
    st.routed_down_tiles = routed_down_tiles_;
    st.routed_iq_tiles = routed_iq_tiles_;
    st.routed_iq_n_tiles = routed_iq_n_tiles_;
    st.routed_tile_rows = routed_tile_rows_;
    st.routed_tile_cols = routed_tile_cols_;
    st.q8t_src = q8t_src_;
    st.q8t_rows = q8t_rows_;
    st.q8t_cols = q8t_cols_;
    st.half_src = half_src_;
    st.half_rows = half_rows_;
    st.half_cols = half_cols_;
    st.half_stride = half_stride_;
    st.half_bf16 = half_bf16_;
    st.expert_stride = expert_stride_;
  };
  auto load_state = [&](const BankState& st) {
    xn_half_ = st.xn_half;
    inject_parts_ = st.inject_parts;
    inject_fused_ = st.inject_fused;
    q8_slot_ = st.q8_slot;
    xn_q8_ready_ = st.xn_ready;
    mixed_q8_ready_ = st.mixed_ready;
    pending_combine_ = st.pending;
    moe_pending_ = st.moe_pending;
    defer_residual_ = st.defer_residual;
    res_deferred_ = st.res_deferred;
    shexp_half_ready_ = st.shexp_half;
    selected_logits_ = st.selected_logits;
    wide_rows_ = st.wide_rows;
    routed_max_rows_ = st.routed_max_rows;
    routed_n_tiles_ = st.routed_n_tiles;
    routed_wide_tiles_ = st.routed_wide_tiles;
    routed_down_tiles_ = st.routed_down_tiles;
    routed_iq_tiles_ = st.routed_iq_tiles;
    routed_iq_n_tiles_ = st.routed_iq_n_tiles;
    routed_tile_rows_ = st.routed_tile_rows;
    routed_tile_cols_ = st.routed_tile_cols;
    q8t_src_ = st.q8t_src;
    q8t_rows_ = st.q8t_rows;
    q8t_cols_ = st.q8t_cols;
    half_src_ = st.half_src;
    half_rows_ = st.half_rows;
    half_cols_ = st.half_cols;
    half_stride_ = st.half_stride;
    half_bf16_ = st.half_bf16;
    expert_stride_ = st.expert_stride;
  };
  save_state(entry_state);
  struct RestoreBank {
    const Executor* executor;
    Scratch scratch;
    Session::Control* control;
    std::int32_t* tokens;
    std::size_t rows;
    const BankState* entry;
    ~RestoreBank() {
      executor->UseScratch(scratch);
      executor->scratch_rows_ = rows;
      executor->control_host_ = control;
      executor->tokens_host_ = tokens;
      executor->xn_half_ = entry->xn_half;
      executor->inject_parts_ = entry->inject_parts;
      executor->inject_fused_ = entry->inject_fused;
      executor->q8_slot_ = entry->q8_slot;
      executor->xn_q8_ready_ = entry->xn_ready;
      executor->mixed_q8_ready_ = entry->mixed_ready;
      executor->pending_combine_ = entry->pending;
      executor->moe_pending_ = entry->moe_pending;
      executor->defer_residual_ = entry->defer_residual;
      executor->res_deferred_ = entry->res_deferred;
      executor->shexp_half_ready_ = entry->shexp_half;
      executor->selected_logits_ = entry->selected_logits;
      executor->wide_rows_ = entry->wide_rows;
      executor->routed_max_rows_ = entry->routed_max_rows;
      executor->routed_n_tiles_ = entry->routed_n_tiles;
      executor->routed_wide_tiles_ = entry->routed_wide_tiles;
      executor->routed_down_tiles_ = entry->routed_down_tiles;
      executor->routed_iq_tiles_ = entry->routed_iq_tiles;
      executor->routed_iq_n_tiles_ = entry->routed_iq_n_tiles;
      executor->routed_tile_rows_ = entry->routed_tile_rows;
      executor->routed_tile_cols_ = entry->routed_tile_cols;
      executor->q8t_src_ = entry->q8t_src;
      executor->q8t_rows_ = entry->q8t_rows;
      executor->q8t_cols_ = entry->q8t_cols;
      executor->half_src_ = entry->half_src;
      executor->half_rows_ = entry->half_rows;
      executor->half_cols_ = entry->half_cols;
      executor->half_stride_ = entry->half_stride;
      executor->half_bf16_ = entry->half_bf16;
      executor->expert_stride_ = entry->expert_stride;
    }
  } restore{this,         saved_scratch, saved_control,
            saved_tokens, saved_rows,    &entry_state};

  std::copy(tokensB.begin(), tokensB.end(), bank_b_tokens_host_);
  // Every field the kernels read (including gdn_keep/gdn_chain) comes from
  // the pass' control block; only the bank's position and pooled blocks
  // differ. A partial write would upload uninitialised fields.
  *bank_b_control_host_ = *saved_control;
  bank_b_control_host_->position = b_start;
  bank_b_control_host_->blocks = blocks_after_a;

  const std::uint32_t first_last =
      c.ple_layer >= 0 ? static_cast<std::uint32_t>(c.ple_layer) + 1 : 1;

  int cur_bank = -1;
  auto set_bank = [&](int bank) {
    if (bank == cur_bank) {
      return;
    }
    if (cur_bank >= 0) {
      save_state(banks[cur_bank]);
    }
    UseScratch(bank == 0 ? saved_scratch : bank_b_scratch_);
    scratch_rows_ = bank == 0 ? saved_rows : bank_b_rows;
    control_host_ = bank == 0 ? saved_control : bank_b_control_host_;
    tokens_host_ = bank == 0 ? saved_tokens : bank_b_tokens_host_;
    load_state(banks[bank]);
    cur_bank = bank;
  };

  auto run = [&](int bank, std::uint32_t start, std::uint32_t count,
                 bool sparse, std::uint32_t pool, std::uint32_t first,
                 std::uint32_t last, std::uint32_t out_logits,
                 bool download) -> bool {
    set_bank(bank);
    // The PLE staging rows are single-buffered: fetch this bank's rows
    // (PleFetch waits for the previous bank's reads) before its prefix.
    if (c.ple_layer >= 0 && first == 0 &&
        !PleFetch(session, bank == 0 ? tokensA : tokensB, false, error_msg)) {
      return false;
    }
    const PreparedNpu* prep = first >= first_last && banks[bank].prepared.valid
                                  ? &banks[bank].prepared
                                  : nullptr;
    const bool ok = ForwardBody(session, count, out_logits, download, false,
                                sparse, start, pool, first, last, error_msg,
                                checkpoints, false, nullptr,
                                &banks[bank].normed, &banks[bank].res16, prep,
                                bank == 0 ? 0 : nA);
    // The prefix range consumes the single-buffered PLE staging rows; the
    // next bank's PleFetch rewrites them (as in gufo-npu-ref's ForwardPair).
    if (ok && first == 0 &&
        !Check(hipStreamSynchronize(stream_), "two-bank range", error_msg)) {
      return false;
    }
    return ok;
  };

  auto prefetch = [&](int bank, std::uint32_t il) -> bool {
    set_bank(bank);
    BankState& st = banks[bank];
    st.prepared = {};
    const DeviceLayer& l = layers[il];
    const bool linear = l.linear;
    // An attention projection the pass will not consume must not be
    // submitted: the next prefetch reuses its private A/C buffers while the
    // run is still outstanding. ForwardBody then takes the ordinary mixer
    // and projection for this layer.
    if (!linear && !TbAttnEnabled()) {
      return true;
    }
    const DeviceTensor& w = linear ? l.ssm_in : l.attn_qkv;
    const std::uint32_t rows = bank == 0 ? nA : nB;
    const std::uint32_t group_tokens = npu->tokens();
    if (group_tokens == 0) {
      return false;
    }
    const std::vector<int>& a_ids = bank == 0 ? npu_pair_a_ : npu_b_a_;
    const std::vector<int>& c_ids = bank == 0 ? npu_pair_c_ : npu_b_c_;
    NpuGroupPlan plan;
    if (!PlanNpuGroups(*model_, *npu, rows, scratch_rows_, a_ids.size(),
                       &plan) ||
        plan.groups * 12 > c_ids.size()) {
      return false;
    }
    const std::uint32_t groups = plan.groups;
    const bool half_only = WideProjections(rows) &&
                           rows <= options_.max_batch && linear &&
                           !(options_.dflash2_mixed && DflashLayer(il)) &&
                           DenseF16Route(l.ssm_in, rows) &&
                           l.ssm_alpha_beta.type == GgmlType::kF16 &&
                           l.ssm_alpha_beta.cols == l.ssm_in.cols;
    mix_next_ = linear ? &l.ssm_in : &l.attn_qkv;
    const bool mixed_ok = HcMix(l.hc_attn, s_.res, st.normed, s_.mixed,
                                s_.inject, rows, error_msg, half_only);
    mix_next_ = nullptr;
    if (!mixed_ok) {
      return false;
    }
    if (dflash2() && dflash_pair_) {
      CaptureDflash(il, s_.res, s_.mixed, rows, true, checkpoints,
                    &dflash_pair_plans_[bank], bank == 0 ? 0 : nA);
    }
    PrepareHalfInput(s_.mixed, rows, w.cols);
    const std::size_t half_stride = HalfStride(w.cols);
    ZeroNpuPadding(s_.x_half, plan, group_tokens, rows, w.cols, stream_,
                   half_stride);
    const std::uint32_t slices =
        linear ? l.npu_ssm_all.size() : l.npu_qkv_all.size();
    const int* weight_ids =
        linear ? l.npu_ssm_all.data() : l.npu_qkv_all.data();
    const __half* x_half = static_cast<const __half*>(s_.x_half);
    const std::vector<int>& a_lo_ids = bank == 0 ? npu_pair_a_lo_ : npu_b_a_lo_;
    const std::vector<int>& c_lo_ids = bank == 0 ? npu_pair_c_lo_ : npu_b_c_lo_;
    const bool hilo = TbHiLoEnabled() && c_lo_ids.size() >= c_ids.size();
    for (std::uint32_t g = 0; g < groups; ++g) {
      const __half* src = x_half + std::size_t{g} * group_tokens * half_stride;
      const std::uint32_t run = plan.Run(g, group_tokens);
      NpuEncodeActivations(src, half_stride, run, npu->k(), 0, npu->k(),
                           npu->Device(a_ids[g]), stream_);
      if (!npu->Submit(stream_, a_ids[g], weight_ids,
                       c_ids.data() + std::size_t{g} * 12,
                       static_cast<int>(slices), plan.Program(g))) {
        AssignError(error_msg, "NPU whole projection submit failed");
        return false;
      }
      if (hilo) {
        NpuEncodeActivations(src, half_stride, run, npu->k(), 0, npu->k(),
                             npu->Device(a_lo_ids[g]), stream_, true);
        if (!npu->Submit(stream_, a_lo_ids[g], weight_ids,
                         c_lo_ids.data() + std::size_t{g} * 12,
                         static_cast<int>(slices), plan.Program(g))) {
          AssignError(error_msg, "NPU whole projection submit failed");
          return false;
        }
      }
    }
    st.prepared = {true,          linear,
                   groups,        static_cast<std::uint32_t>(slices),
                   c_ids.data(),  hilo ? c_lo_ids.data() : nullptr,
                   npu->Ticket(), plan.full,
                   plan.last_rows};
    return true;
  };

  // Prefixes (embedding, PLE, first layers) run plainly per bank. Bank A's
  // PLE layer must not start the next chunk's prefetch: its n-gram history
  // still lacks bank B's tokens, so that read would target the wrong rows
  // and always be discarded as stale. Bank B's PLE layer starts it after its
  // PleFetch has advanced the history over the whole chunk.
  const std::span<const std::int32_t> next_hint = prefetch_next_;
  prefetch_next_ = {};
  if (!run(0, start_pos, nA, a_sparse, a_pool, 0, first_last, 0, false)) {
    return false;
  }
  prefetch_next_ = next_hint;
  if (!run(1, b_start, nB, b_sparse, b_pool, 0, first_last, 0, false)) {
    return false;
  }
  if (!prefetch(0, first_last) || !prefetch(1, first_last)) {
    return false;
  }
  static bool pair_log_done = false;
  if (!pair_log_done) {
    std::fprintf(stderr, "NPU: two-bank engaged (n=%u banks=%u+%u)\n", n, nA,
                 nB);
    pair_log_done = true;
  }
  for (std::uint32_t il = first_last; il < c.num_layers; ++il) {
    const bool last = il + 1 == c.num_layers;
    if (!run(0, start_pos, nA, a_sparse, a_pool, il, il + 1, 0, false)) {
      return false;
    }
    if (!last && !prefetch(0, il + 1)) {
      return false;
    }
    // Only bank B's final layer publishes logits. Downloading at every
    // layer made Forward()'s host copy race the last asynchronous D2H and
    // usually read the previous layer's intermediate logits instead.
    if (!run(1, b_start, nB, b_sparse, b_pool, il, il + 1, last ? n_logits : 0,
             last && logits != nullptr)) {
      return false;
    }
    if (!last && !prefetch(1, il + 1)) {
      return false;
    }
  }
  if (dflash2()) {
    DflashFeatures merged;
    merged.data = dflash_wide_;
    merged.ranges = pair_global_plan.ranges;
    merged.count = pair_global_plan.count;
    dflash_last_[1] = merged;
  }
  // This path runs outside Run(), whose synchronize=true joins every queued
  // pass. It must join here too, not only for the logits: the caller reads
  // the checkpoints' asynchronously downloaded rows, and the next Forward
  // reuses the pinned token and control staging this pass still reads.
  if (!Check(hipStreamSynchronize(stream_), "two-bank pass", error_msg)) {
    return false;
  }
  return true;
}

/// Device table of staged C-buffer pointers for a prepared whole
/// projection (ported from gufo-npu-ref): entry [g * table_slices + s] is
/// group g's slice-s staged buffer. The table is rewritten per call on
/// the stream; nullptr on any failure (caller falls back to decoding).
const std::uint8_t* const* MakeNpuWholeStreamTable(
    NpuGemm* npu, const int* c_ids, std::uint32_t groups, std::uint32_t slices,
    std::uint32_t table_slices, hipStream_t stream) {
  if (npu == nullptr || c_ids == nullptr || groups == 0 || slices == 0 ||
      table_slices == 0 || table_slices > slices) {
    return nullptr;
  }
  constexpr std::size_t kMaxTableEntries = 4096;
  const std::size_t count = std::size_t{groups} * table_slices;
  if (count > kMaxTableEntries) {
    return nullptr;
  }
  // Both sides are pinned and per thread: a pageable source makes HIP stage
  // (and often serialise) the copy into the stream once per layer.
  static thread_local void* dev = nullptr;
  static thread_local void* pinned = nullptr;
  constexpr std::size_t kEntryBytes = sizeof(std::uint8_t*);
  if ((dev == nullptr &&
       hipMalloc(&dev, kMaxTableEntries * kEntryBytes) != hipSuccess) ||
      (pinned == nullptr &&
       hipHostMalloc(&pinned, kMaxTableEntries * kEntryBytes) != hipSuccess)) {
    return nullptr;
  }
  auto* host = static_cast<std::uint8_t**>(pinned);
  for (std::uint32_t g = 0; g < groups; ++g) {
    for (std::uint32_t s = 0; s < table_slices; ++s) {
      host[std::size_t{g} * table_slices + s] = static_cast<std::uint8_t*>(
          npu->Staged(stream, c_ids[std::size_t{g} * slices + s]));
    }
  }
  if (hipMemcpyAsync(dev, host, count * kEntryBytes, hipMemcpyHostToDevice,
                     stream) != hipSuccess) {
    return nullptr;
  }
  return static_cast<const std::uint8_t* const*>(dev);
}

}  // namespace gufo::models::qwen4exp::rocm
