#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <utility>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

// Executor's passes: running and capturing a forward pass, rollback,
// snapshots and the MTP verification passes.

namespace {
// GUFO_STAGE_TIMES=1 serializes the decode pass and reports where its time
// goes. Diagnostics only: it disables graph capture and cross-stream overlap,
// so its totals are larger than a production pass while the split between
// regions still shows what to optimize.
bool StageTimesEnabled() {
  static const bool on = [] {
    const char* value = std::getenv("GUFO_STAGE_TIMES");
    return value != nullptr && std::atoi(value) != 0;
  }();
  return on;
}
}  // namespace

bool Executor::Run(Session& session, std::uint64_t key, bool graph,
                   const std::function<bool()>& pass, std::string* error_msg,
                   bool synchronize, bool warm) const {
  if (!allow_decode_graphs_)
    graph = false;
  if (StageTimesEnabled())
    graph = false;
  // Every pass (and so every capture) ends with its weight prefetches joined.
  const auto body = [&] {
    struct Join {
      const Executor* executor;
      bool prefetch;
      ~Join() {
        executor->JoinPrefetch();
        executor->decode_prefetch_ = prefetch;
      }
    } join{this, decode_prefetch_};
    // On Halo the extra weight stream slows both eager MTP passes and
    // graph replay. Keep the shared expert overlap and next-step prefetch.
    if (!prefill_phase && halo_mtp_ && session.mtp_enabled_ &&
        default_stages_ && !session.lora_ && config().hidden_size == 2048)
      decode_prefetch_ = false;
    return pass();
  };
  // A batch shape runs eagerly once before it is captured: the first pass
  // grows the GEMM tier's arena, which capture forbids.
  if (graph && session.warmed_.contains(key)) {
    hipGraphExec_t exec = nullptr;
    bool enqueued = false;
    if (const auto it = session.graphs_.find(key);
        it != session.graphs_.end()) {
      exec = it->second;
    } else {
      // A warmed target shape may need its first graph or a replacement
      // after rollback storage was released. Queue this pass first, then
      // record identical commands while the GPU executes it. Short prefix
      // and draft graphs keep their existing route. No second pass is launched.
      if (synchronize && (key & (std::uint64_t{1} << 40)) == 0) {
        auto dispatch = DispatchState();
        const auto before = SavedDispatch();
        if (!body())
          return false;
        // Producer readiness and alternating scratch addresses must match
        // the executed pass when the graph records its kernel arguments.
        dispatch = before;
        enqueued = true;
      }
      hipGraph_t captured = nullptr;
      // Frozen peer sessions can copy snapshots on independent nonblocking
      // streams while the scheduler records this session's decode graph.
      // They must not touch these streams: an operation on a stream joined
      // to the capture fails the capture as "unjoined work" and leaves both
      // streams capturing, failing every later pass.
      if (!Check(
              hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal),
              "graph capture", error_msg)) {
        return false;
      }
      // Overlapped launches verify that their side stream joined this
      // capture (see Moe). An exception must end the HIP capture too, not
      // merely clear our flag, or subsequent requests inherit a live capture.
      struct CaptureScope {
        const Executor* executor;
        hipStream_t origin;
        bool active{true};
        ~CaptureScope() {
          executor->capturing_ = false;
          if (active) {
            hipGraph_t abandoned = nullptr;
            (void)hipStreamEndCapture(origin, &abandoned);
            if (abandoned != nullptr)
              (void)hipGraphDestroy(abandoned);
          }
        }
      } capture_scope{this, stream_};
      capturing_ = true;
      const bool ok = body();
      capturing_ = false;
      const auto capture_status =
          hipStreamEndCapture(capture_scope.origin, &captured);
      capture_scope.active = false;
      if (!Check(capture_status, "graph capture end", error_msg) || !ok) {
        if (captured != nullptr) {
          (void)hipGraphDestroy(captured);
        }
        return false;
      }
      const bool instantiated =
          Check(gufo::hip::InstantiateGraph(&exec, captured),
                "graph instantiate", error_msg);
      (void)hipGraphDestroy(captured);
      if (!instantiated) {
        return false;
      }
      session.graphs_.emplace(key, exec);
    }
    if (!enqueued &&
        !Check(hipGraphLaunch(exec, stream_), "graph launch", error_msg)) {
      return false;
    }
  } else {
    if (!body()) {
      return false;
    }
    if (warm)
      session.warmed_.insert(key);
  }
  if (synchronize && std::exchange(step_prefetch_, false))
    PrefetchStep();
  return !synchronize || Drained("forward", error_msg);
}

// Both the target and the predictor stage their uploads in the same pinned
// buffers. A cancelled or throwing pass can still be reading those inputs or
// writing the mapped frontier. Successful passes already drain the stream.
struct Executor::PinnedInputGuard {
  const Executor* executor;
  hipStream_t stream;
  bool completed{false};
  ~PinnedInputGuard() {
    if (!completed) {
      if (executor->ple_pending_)
        (void)executor->WaitPle(nullptr);
      (void)hipStreamSynchronize(stream);
      // The next forward must not reuse this pass's deferred scratch.
      executor->defer_residual_ = false;
      executor->res_deferred_ = false;
      executor->moe_pending_ = false;
      executor->moe_vec_pending_ = false;
      executor->DropReadyQ8();
    }
  }
};

bool Executor::Forward(Session& session, std::span<const std::int32_t> tokens,
                       std::uint32_t n_logits, float* logits, ForwardMode mode,
                       std::string* error_msg,
                       std::span<PrefillCheckpoint* const> checkpoints,
                       std::span<const std::int32_t> next,
                       std::uint32_t screen_top,
                       std::span<const std::int32_t> screen_exact) const {
  // s_.logits holds this pass's rows from here on (ScreenedPass).
  screened_rows_ = 0;
  screened_inputs_ = nullptr;
  // Only this call's PLE layer, or its first layer hook, may start the
  // prefetch of `next`.
  struct NextHint {
    std::span<const std::int32_t>& hint;
    bool& deferred;
    ~NextHint() {
      hint = {};
      deferred = false;
    }
  } next_hint{prefetch_next_, prefetch_deferred_};
  if (mode == ForwardMode::kPrefill) {
    prefetch_next_ = next;
  }
  const bool speculative =
      mode == ForwardMode::kVerify || mode == ForwardMode::kVerifyShared;
  PrefillPhase phase(mode == ForwardMode::kPrefill);
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  DropReadyQ8();
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  for (std::size_t i = 0; i < checkpoints.size(); ++i) {
    const auto* checkpoint = checkpoints[i];
    if (checkpoints.size() > kMaxPassCheckpoints || checkpoint == nullptr ||
        mode != ForwardMode::kPrefill || checkpoint->source != &session ||
        checkpoint->tokens > n ||
        (i != 0 && checkpoint->tokens <= checkpoints[i - 1]->tokens) ||
        checkpoint->state->position_ !=
            session.position_ + checkpoint->tokens) {
      AssignError(error_msg, "prefill checkpoint does not match this pass");
      return false;
    }
  }
  if (n == 0 || n > pass_rows() || (speculative && n > options_.max_verify)) {
    AssignError(error_msg, "token batch is empty or exceeds the batch limit");
    return false;
  }
  // Under TP=2 a prompt pass runs as two overlapped batches.
  const std::uint32_t lead =
      mode == ForwardMode::kPrefill && checkpoints.empty()
          ? PairLead(session.position_, n)
          : 0;
  if (lead == 0 && pair_.scratch.res != nullptr && n > narrow_batch_) {
    AssignError(error_msg, "a TP pass exceeds one batch and cannot be paired");
    return false;
  }
  // A wide pass runs on the wide scratch set; ReleaseWidePasses() leaves it
  // mapped until the pass is done.
  struct WidePassScope {
    const Executor* executor;
    bool wide;
    ~WidePassScope() {
      if (wide) {
        executor->UseScratch(executor->narrow_s_);
        executor->scratch_rows_ = executor->narrow_batch_;
        executor->wide_pass_running_ = false;
      }
    }
  } wide_scope{this, lead == 0 && n > narrow_batch_};
  if (wide_scope.wide) {
    wide_pass_running_ = true;
    const std::size_t set = scratch_arena_->mapped_set();
    scratch_rows_ = wide_set_rows_[set];
    UseScratch(wide_sets_[set]);
  }
  if (n_logits > n - lead || n_logits > options_.max_logit_rows) {
    AssignError(error_msg, "requested logit rows exceed the batch or limit");
    return false;
  }
  if (session.owner_ != this || session.position_ + n > session.max_context_) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  if (!EnsureKv(session, session.position_ + n,
                session.mtp_enabled_ ? session.mtp_.position + n : 0,
                error_msg))
    return false;
  for (auto t : tokens) {
    if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size) {
      AssignError(error_msg, "token out of range");
      return false;
    }
  }
  const std::uint32_t start_pos = session.position_;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (session.mtp_enabled_ && prefill_phase &&
      session.mtp_.position != start_pos) {
    AssignError(error_msg,
                "MTP must consume the preceding frontier before prefill");
    return false;
  }
  if (speculative && !EnsureRollback(session, n - 1, error_msg))
    return false;
  // Two-bank prefill (see ForwardPair) stages PLE rows per bank, so decide it
  // before the whole-chunk n-gram read below: that read would be discarded by
  // the banks' own reads, and its hash history is not the banks' history.
  // Lazy NPU open on the first qualifying prefill chunk: opening the
  // device at load depresses later GPU decode clocks in-process.
  // NPU compute starts at n >= 8192 (see PlanNpuWhole / CanForwardPair): do
  // not open or stage the NPU for a shorter prompt that stays on the GPU.
  if (mode == ForwardMode::kPrefill && !speculative &&
      n >= kNpuWholeMinRows && model_->EnsureNpuStaged()) {
    (void)EnsureNpuBuffers();
  }
  bool paired = false;
  if (mode == ForwardMode::kPrefill && !speculative) {
    std::string pair_error;
    paired = CanForwardPair(session, n, n_logits, nullptr, nullptr) &&
             EnsureBankBScratch(&pair_error);
  }
  PinnedInputGuard pinned_inputs{this, stream_};
  // Start the disk rows before protecting checkpoint rows, which can commit
  // device pages: layer 0 alone cannot hide the whole read.
  if (session.continuation_hooks_) {
    const auto end =
        session.position_ + static_cast<std::uint32_t>(tokens.size());
    session.continuation_hooks_->BeforeWrite(
        false, session.position_, end, session.blocks_,
        c.compress_ratio > 0 ? end / c.compress_ratio : session.blocks_);
  }
  const auto ngram = session.ngram_;
  if (c.ple_layer >= 0 && !paired) {
    if (ngram_ == nullptr) {
      AssignError(error_msg, "n-gram table is not open");
      return false;
    }
    if (!PleFetch(session, tokens, speculative, error_msg)) {
      return false;
    }
  }
  try {
    session.PreserveSnapshots(session.position_, session.mtp_.position);
  } catch (...) {
    // The forward never ran; leave the n-gram window where it was.
    (void)WaitPle(nullptr);
    session.ngram_ = ngram;
    throw;
  }
  ++session.mutation_epoch_;
  session.spec_base_ = start_pos;
  session.spec_tokens_ = speculative ? n : 0;
  // Everything the launched work reads from the host sits in pinned
  // buffers the graph nodes point at: tokens, the control block (positions
  // the kernels read on the device) and the n-gram rows.
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  // A decode pass rebuilds a pending rollback's recurrent state itself;
  // every decode-sized pass passes the word, so captured graphs read it.
  const bool lazy_gdn = lazy_rollback_ && n <= kVecBatch;
  if ((!lazy_gdn || prefill_phase || !checkpoints.empty()) &&
      !MaterializeGdn(session, error_msg))
    return false;
  if (lazy_gdn && session.rollback_table_ == nullptr &&
      !UploadRollbackTable(session, error_msg))
    return false;
  control_host_->position = start_pos;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = session.mtp_.position;
  control_host_->mtp_blocks = session.mtp_.blocks;
  control_host_->hidden_row = -1;
  control_host_->gdn_keep = session.gdn_pending_.exchange(0);
  if (lead != 0) {
    control_host_->gdn_chain = {};
    pinned_inputs.completed =
        ForwardPair(session, tokens, lead, n_logits, logits, error_msg);
    return pinned_inputs.completed;
  }
  // A decode pass leaves its recurrent state as update rows for the next one
  // (GdnChainWords) and stores it only when the chain is full, or when it
  // rebuilt a wide verification's rollback.
  const bool chain = lazy_gdn && !prefill_phase && checkpoints.empty();
  if (chain && session.ring_allocation_ == nullptr &&
      !AllocateGdnRing(session, error_msg))
    return false;
  const bool flush = chain && (session.chain_rows_ + n > kGdnChainRows ||
                               control_host_->gdn_keep != 0);
  control_host_->gdn_chain = {chain ? session.gdn_conv_pending_ : 0,
                              session.chain_start_,
                              chain ? session.chain_rows_ : 0, flush};
  if (chain)
    session.gdn_conv_pending_ = 0;
  struct GdnKeepScope {
    const std::uint32_t*& word;
    const GdnChainWords*& chain;
    ~GdnKeepScope() {
      word = nullptr;
      chain = nullptr;
    }
  } gdn_keep_scope{gdn_keep_, gdn_chain_};
  gdn_keep_ = lazy_gdn ? &session.control_->gdn_keep : nullptr;
  gdn_chain_ = chain ? &session.control_->gdn_chain : nullptr;
  gdn_table_ = session.rollback_table_;
  gdn_layers_ = session.linear_.data();
  // Sparse selection only changes the result once a query can see more
  // than the token budget; every layer of this model shares one ratio.
  const bool sparse = c.compress_ratio > 0 && start_pos + n > c.indexer_top_k;
  const std::uint32_t complete =
      c.compress_ratio > 0 ? (start_pos + n) / c.compress_ratio : 0;
  // Every pass pools the blocks it completes, before the budget too, so the
  // raw ring never holds more than one incomplete block between passes.
  const std::uint32_t pool_grid =
      complete > session.blocks_ ? complete - session.blocks_ : 0;
  // Decode-sized batches replay as graphs; a pooling backlog (a session
  // restored from a snapshot written before eager pooling) needs the wider
  // eager grid. A target under a
  // request adapter plan runs eagerly, unless the plan only steers and its
  // terms fold into the combines (FusesSteering): those graphs carry key
  // bit 37 and bake the plan's terms.
  const hip::DeviceLoraPlan* const plan = session.lora_.get();
  const bool fused_steer = FusesSteering(plan) && plan->SteeringOnly();
  const std::uint32_t graph_pool_grid = n / std::max(c.compress_ratio, 1u) + 1;
  const bool graph = (plan == nullptr || fused_steer) && !prefill_phase &&
                     n <= kVecBatch && pool_grid <= graph_pool_grid &&
                     session.position_ >= session.VisionLayout().PrefixLength();
  // A decode-sized head whose rows only feed a top-k selection scores the
  // head's screen (TargetHead): key bit 38. The width reaches the device in
  // the control block, so one graph serves every width.
  const bool screen = screen_top != 0 && screen_top <= kMaxScreenTop &&
                      screen_scratch_ != nullptr && !prefill_phase &&
                      checkpoints.empty() && plan == nullptr && n_logits != 0 &&
                      n_logits <= kScreenRows && !prompt_layer_hook_ &&
                      !reduce_output_hook_;
  if (screen && session.screen_inputs_ == nullptr &&
      !Check(hip::AllocateDevice(
                 &session.screen_inputs_,
                 qwen4exp_mmq_q8_1_bytes(static_cast<int>(kScreenRows),
                                         static_cast<int>(c.hidden_size))),
             "screened head inputs", error_msg))
    return false;
  control_host_->screen_top = screen ? screen_top : 0;
  if (screen && (!screen_exact.empty() || screen_mask_set_)) {
    // Stream-ordered before the pass, whose graph reads the device bits.
    const std::size_t words = (std::size_t{c.vocab_size} + 31) / 32;
    std::fill_n(screen_mask_host_, words, 0u);
    for (const auto token : screen_exact) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
        AssignError(error_msg, "token out of range");
        return false;
      }
      screen_mask_host_[token / 32] |= 1u << (token % 32);
    }
    if (!Check(hipMemcpyAsync(screen_mask_, screen_mask_host_,
                              words * sizeof(unsigned), hipMemcpyHostToDevice,
                              stream_),
               "screen mask upload", error_msg))
      return false;
    screen_mask_set_ = !screen_exact.empty();
  }
  // Bit 39 distinguishes the session's mapped Q6_K output address from
  // ordinary verification, which must preserve the host frontier.
  const bool shared = mode == ForwardMode::kVerifyShared &&
                      session.mapped_frontier_ && !plan && !defer_rows_ &&
                      !logits && n_logits == n && n >= 2 && n <= kVecBatch &&
                      n <= max_speculative();
  const std::uint64_t key =
      static_cast<std::uint64_t>(n) |
      (static_cast<std::uint64_t>(n_logits) << 16) |
      (static_cast<std::uint64_t>(speculative) << 32) |
      (static_cast<std::uint64_t>(sparse) << 33) |
      (std::uint64_t{logits != nullptr} << 34) | (std::uint64_t{chain} << 36) |
      (std::uint64_t{fused_steer} << 37) | (std::uint64_t{screen} << 38) |
      (std::uint64_t{shared} << 39);
  if (fused_steer &&
      session.steer_graph_identity_ != plan->SteeringGraphIdentity()) {
    for (auto it = session.graphs_.begin(); it != session.graphs_.end();) {
      if ((it->first & (std::uint64_t{1} << 37)) != 0) {
        (void)hipGraphExecDestroy(it->second);
        it = session.graphs_.erase(it);
      } else {
        ++it;
      }
    }
    session.steer_graph_identity_ = plan->SteeringGraphIdentity();
  }
  // PLE first consumes the disk rows at its injection layer. Queue the
  // preceding layers before waiting, including on captured graph replay.
  // Both pieces use the same stream and arithmetic as the unsplit graph.
  const std::uint32_t first_layer =
      graph && c.ple_layer > 0 ? static_cast<std::uint32_t>(c.ple_layer) : 0;
  // The trunk layers apply the plan's updates. LoraAt skips the draft block
  // (Layer::kMtp), so MTP's catch-up at the end of this pass takes none.
  const PassLora pass_lora{*this, plan, true};
  // Two-bank prefill: split the chunk into token banks and advance them
  // layer by layer so each bank's whole NPU projection overlaps the other
  // bank's GPU layer (see ForwardPair). Eligibility and bank B's buffers were
  // settled above, before the PLE read.
  if (paired) {
    if (!ForwardPair(session, tokens, n_logits, logits, checkpoints,
                     error_msg)) {
      return false;
    }
  } else {
    if (first_layer > 0) {
      const auto prefix = [&] {
        return ForwardBody(session, n, 0, false, speculative, sparse, start_pos,
                           graph_pool_grid, 0, first_layer, error_msg);
      };
      // A single layer before PLE is cheaper to enqueue directly on Halo.
      // Keep the split and pool grid: the long suffix still replays and
      // must see the same scratch layout after the prefix.
      const bool direct_prefix = halo_mtp_ && default_stages_ && !plan &&
                                 session.mtp_enabled_ && speculative &&
                                 first_layer == 1 && c.hidden_size == 2048;
      constexpr std::uint64_t kPrefixKey = std::uint64_t{1} << 35;
      if (!Run(session, key | kPrefixKey, !direct_prefix, prefix, error_msg,
               false, !direct_prefix)) {
        return false;
      }
    }
    const auto body = [&] {
      return ForwardBody(session, n, n_logits, logits != nullptr, speculative,
                         sparse, start_pos, graph ? graph_pool_grid : pool_grid,
                         first_layer, c.num_layers, error_msg, checkpoints, graph,
                         shared ? session.mapped_frontier_ : nullptr) &&
             (plan == nullptr || n_logits == 0 ||
              ReadLoraStatus(s_.logits, n_logits, error_msg));
    };
    // The prefix is already queued. Wait once before the suffix so recording
    // its graph can reuse these pinned rows while the eager pass executes.
    if (graph && ple_pending_ && !WaitPle(error_msg)) {
      return false;
    }
    {
      std::optional<hip::DeviceLoraPlan::Submission> submission;
      if (plan != nullptr)
        submission.emplace(*plan, stream_);
      step_prefetch_ = graph && decode_prefetch_ && !speculative && n == 1;
      struct ScreenScope {
        const Executor* executor;
        ~ScreenScope() {
          executor->screen_inputs_ = nullptr;
          executor->screen_top_word_ = nullptr;
        }
      } screen_scope{this};
      screen_inputs_ = screen ? session.screen_inputs_ : nullptr;
      screen_top_word_ = screen ? &session.control_->screen_top : nullptr;
      if (!Run(session, key, graph, body, error_msg, true,
               plan == nullptr || fused_steer)) {
        return false;
      }
    }
  }
  if (screen) {
    session.screen_pass_ = ++screen_passes_;
    screened_rows_ = n_logits;
    screened_inputs_ = session.screen_inputs_;
  }
  if (shared)
    selected_logits_ = session.mapped_frontier_;
  if (chain) {
    if (flush) {
      session.chain_start_ =
          (session.chain_start_ + session.chain_rows_) % kGdnChainSlots;
      session.chain_rows_ = 0;
    }
    session.chain_rows_ += n;
  }
  session.chain_spec_ = chain && speculative;
  if (plan != nullptr &&
      (std::find(tokens_host_, tokens_host_ + n_logits, -1) !=
           tokens_host_ + n_logits ||
       std::ranges::any_of(checkpoints, [](const PrefillCheckpoint* cp) {
         return std::ranges::any_of(cp->logits,
                                    [](float v) { return !std::isfinite(v); });
       }))) {
    AssignError(error_msg, "adapted target produced nonfinite logits");
    return false;
  }
  if (n_logits > 0 && logits != nullptr) {
    std::copy_n(logits_host_, static_cast<std::size_t>(n_logits) * c.vocab_size,
                logits);
  }

  session.position_ += n;
  if (c.compress_ratio > 0) {
    session.blocks_ = complete;
  }
  if (session.mtp_enabled_ && prefill_phase && n > 1) {
    // Every successor except the last one is already known. Consume it while
    // the trunk residual is still in shared scratch. MtpBody reads that
    // residual into xn before reusing res for the predictor output.
    PrefillPhase draft_phase(false);
    if (!MtpForward(session, tokens.subspan(1), 0, {.kv_only = true}, error_msg,
                    s_.res))
      return false;
  }
  pinned_inputs.completed = true;
  return true;
}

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
    bool half_bf16{false};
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
    st.half_bf16 = half_bf16_;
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
    half_bf16_ = st.half_bf16;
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
      executor->half_bf16_ = entry->half_bf16;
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
    ZeroNpuPadding(s_.x_half, plan, group_tokens, rows, w.cols, stream_);
    const std::uint32_t slices =
        linear ? l.npu_ssm_all.size() : l.npu_qkv_all.size();
    const int* weight_ids =
        linear ? l.npu_ssm_all.data() : l.npu_qkv_all.data();
    const __half* x_half = static_cast<const __half*>(s_.x_half);
    const std::vector<int>& a_lo_ids = bank == 0 ? npu_pair_a_lo_ : npu_b_a_lo_;
    const std::vector<int>& c_lo_ids = bank == 0 ? npu_pair_c_lo_ : npu_b_c_lo_;
    const bool hilo = TbHiLoEnabled() && c_lo_ids.size() >= c_ids.size();
    for (std::uint32_t g = 0; g < groups; ++g) {
      const __half* src = x_half + std::size_t{g} * group_tokens * w.cols;
      const std::uint32_t run = plan.Run(g, group_tokens);
      NpuEncodeActivations(src, w.cols, run, npu->k(), 0, npu->k(),
                           npu->Device(a_ids[g]), stream_);
      if (!npu->Submit(stream_, a_ids[g], weight_ids,
                       c_ids.data() + std::size_t{g} * 12,
                       static_cast<int>(slices), plan.Program(g))) {
        AssignError(error_msg, "NPU whole projection submit failed");
        return false;
      }
      if (hilo) {
        NpuEncodeActivations(src, w.cols, run, npu->k(), 0, npu->k(),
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

std::vector<std::uint32_t> Executor::LayerHookBoundaries(
    std::size_t groups) const {
  const Config& c = config();
  // The pass reads its PLE rows at that layer; until then the table read's
  // pinned buffers belong to it.
  const std::uint32_t first =
      c.ple_layer >= 0 ? static_cast<std::uint32_t>(c.ple_layer) : 0;
  std::vector<std::uint32_t> after;
  for (std::size_t k = 1; k < groups; ++k) {
    const auto layer =
        static_cast<std::uint32_t>(k * c.num_layers / groups) - 1;
    if (layer >= first && layer + 1 < c.num_layers &&
        (after.empty() || after.back() != layer))
      after.push_back(layer);
  }
  return after;
}

bool Executor::RunLayerHook(Session& session, std::string* error_msg) const {
  // The host may read pinned buffers this pass still copies from (the PLE
  // rows), and `between` rewrites them: finish the queued layers first.
  if (!Check(hipStreamSynchronize(stream_), "layer hook sync", error_msg))
    return false;
  // Everything that carries one layer's output into the next: the scratch
  // views and the producer bookkeeping.
  const Scratch base = s_;
  const auto xn_half = xn_half_;
  const auto inject_parts = inject_parts_;
  const auto inject_fused = inject_fused_;
  const auto q8_slot = q8_slot_;
  const auto xn_ready = xn_q8_ready_;
  const auto mixed_ready = mixed_q8_ready_;
  const auto pending = pending_combine_;
  const auto moe_pending = moe_pending_;
  const auto defer = defer_residual_;
  const auto deferred = res_deferred_;
  const auto shexp_half = shexp_half_ready_;
  const auto selected = selected_logits_;
  const auto wide_rows = wide_rows_;
  const auto prefetch_next = prefetch_next_;
  // A decode's Forward clears both on return.
  const bool prefetch_deferred = prefetch_deferred_;
  const auto routed_max_rows = routed_max_rows_;
  const auto routed_n_tiles = routed_n_tiles_;
  const auto routed_wide_tiles = routed_wide_tiles_;
  const auto routed_down_tiles = routed_down_tiles_;
  const auto routed_iq_tiles = routed_iq_tiles_;
  const auto routed_iq_n_tiles = routed_iq_n_tiles_;
  const auto routed_tile_rows = routed_tile_rows_;
  const auto routed_tile_cols = routed_tile_cols_;
  const bool phase = prefill_phase;
  // Decode rows, MTP verification and batched chains included, stay below
  // kHookParkedRows of the shared scratch. Park those rows of the buffers
  // this pass still reads: the residual stream, the inject parts, the wide
  // combine's norm in xn_half/xn_q8t (otherwise xn), and a deferred residual
  // update in block_out/hc_defer_w.
  const Config& c = config();
  constexpr std::size_t kParked = kHookParkedRows;
  struct Parked {
    void* buffer;
    std::size_t bytes;
  };
  std::vector<Parked> parked{
      {s_.res, kParked * c.HcDim() * sizeof(float)},
      {s_.inject,
       kParked * c.hc_count * HcInjectParts(c.hidden_size) * sizeof(float)}};
  if (xn_half) {
    parked.push_back({s_.xn_half, kParked * c.HcDim() * sizeof(__half)});
    parked.push_back({s_.xn_q8t, Q8TiledBytes(kParked, c.HcDim())});
  } else {
    parked.push_back({s_.xn, kParked * c.HcDim() * sizeof(float)});
  }
  if (deferred) {
    parked.push_back({s_.block_out, kParked * c.hidden_size * sizeof(float)});
    parked.push_back({s_.hc_defer_w, kParked * c.hc_count * sizeof(float)});
  }
  if (hook_park_ == nullptr) {
    const std::size_t most =
        kParked * (c.HcDim() * (sizeof(float) + sizeof(__half)) +
                   c.hc_count * HcInjectParts(c.hidden_size) * sizeof(float) +
                   c.hidden_size * sizeof(float) + c.hc_count * sizeof(float)) +
        Q8TiledBytes(kParked, c.HcDim());
    if (!Check(hipMalloc(&hook_park_, most), "layer hook park", error_msg))
      return false;
  }
  auto* at = static_cast<std::uint8_t*>(hook_park_);
  for (const auto& p : parked) {
    if (!Check(hipMemcpyAsync(at, p.buffer, p.bytes, hipMemcpyDeviceToDevice,
                              stream_),
               "layer hook park", error_msg))
      return false;
    at += p.bytes;
  }
  // A pass ends with no deferred work; hand `between` that state. Moving the
  // hook out also keeps a decode inside it from yielding again.
  inject_fused_ = nullptr;
  xn_q8_ready_ = {};
  mixed_q8_ready_ = {};
  pending_combine_ = {};
  defer_residual_ = false;
  res_deferred_ = false;
  shexp_half_ready_ = false;
  auto hook = std::move(hook_);
  hook_ = {};
  {
    // Decode entry points other than Forward rely on the decode phase
    // outside any pass; prefill routes would also grow arenas a graph
    // capture forbids.
    PrefillPhase decode_phase(false);
    hook();
  }
  hook_ = std::move(hook);
  prefill_phase = phase;
  UseScratch(base);
  at = static_cast<std::uint8_t*>(hook_park_);
  for (const auto& p : parked) {
    if (!Check(hipMemcpyAsync(p.buffer, at, p.bytes, hipMemcpyDeviceToDevice,
                              stream_),
               "layer hook unpark", error_msg))
      return false;
    at += p.bytes;
  }
  xn_half_ = xn_half;
  inject_parts_ = inject_parts;
  inject_fused_ = inject_fused;
  q8_slot_ = q8_slot;
  xn_q8_ready_ = xn_ready;
  mixed_q8_ready_ = mixed_ready;
  pending_combine_ = pending;
  moe_pending_ = moe_pending;
  defer_residual_ = defer;
  res_deferred_ = deferred;
  shexp_half_ready_ = shexp_half;
  selected_logits_ = selected;
  wide_rows_ = wide_rows;
  prefetch_next_ = prefetch_next;
  routed_max_rows_ = routed_max_rows;
  routed_n_tiles_ = routed_n_tiles;
  routed_wide_tiles_ = routed_wide_tiles;
  routed_down_tiles_ = routed_down_tiles;
  routed_iq_tiles_ = routed_iq_tiles;
  routed_iq_n_tiles_ = routed_iq_n_tiles;
  routed_tile_rows_ = routed_tile_rows;
  routed_tile_cols_ = routed_tile_cols;
  UseYarn(session);
  prefetch_deferred_ = false;
  if (prefetch_deferred) {
    PrefetchPle(session, prefetch_next_);
    prefetch_next_ = {};
  }
  return true;
}

std::size_t Executor::DflashFeatureValues() const noexcept {
  return std::size_t{d2::kFeatures} * config().hidden_size;
}

Executor::DflashWindowPlan Executor::PlanDflashWindows(
    std::uint32_t n, std::span<PrefillCheckpoint* const> checkpoints,
    std::uint32_t token_offset) {
  // windows ending at each in-range checkpoint and at the pass end, merged
  std::array<std::pair<std::uint32_t, std::uint32_t>, kMaxPassCheckpoints + 1>
      w{};
  std::size_t nw = 0;
  for (const auto* c : checkpoints) {
    if (nw >= kMaxPassCheckpoints || c->tokens < token_offset)
      continue;
    const std::uint32_t rel = c->tokens - token_offset;
    if (rel > n || (rel == 0 && token_offset != 0))
      continue;
    w[nw++] = {rel > kDflashPrefillRows ? rel - kDflashPrefillRows : 0U, rel};
  }
  w[nw++] = {n > kDflashPrefillRows ? n - kDflashPrefillRows : 0U, n};
  std::sort(w.begin(), w.begin() + nw);
  DflashWindowPlan plan;
  std::uint32_t row = 0;
  for (std::size_t i = 0; i < nw; ++i) {
    auto [lo, hi] = w[i];
    if (plan.count && lo < plan.ranges[plan.count - 1].first +
                               plan.ranges[plan.count - 1].rows -
                               token_offset) {
      auto& last = plan.ranges[plan.count - 1];
      const auto end = std::max(last.first + last.rows - token_offset, hi);
      row += end - (last.first + last.rows - token_offset);
      last.rows = end + token_offset - last.first;
      continue;
    }
    plan.ranges[plan.count++] = {lo + token_offset, hi - lo, row};
    row += hi - lo;
  }
  plan.rows = row;
  return plan;
}

void Executor::CaptureDflash(std::uint32_t il, const float* res,
                             const float* mixed, std::uint32_t n, bool wide,
                             std::span<PrefillCheckpoint* const> checkpoints,
                             const DflashWindowPlan* plan,
                             std::uint32_t first_offset) const {
  const auto& layers = options_.dflash2_layers;
  const auto it = std::find(layers.begin(), layers.end(), il);
  if (it == layers.end() || n == 0)
    return;
  DflashFeatures f;
  if (!wide) {
    f = LastDflashFeatures(false);
    f.ranges[0].rows = std::min(n, kWideRows);
  } else {
    f.data = dflash_wide_;
    const DflashWindowPlan computed =
        plan != nullptr ? *plan : PlanDflashWindows(n, checkpoints, 0);
    f.ranges = computed.ranges;
    f.count = computed.count;
  }
  const int hidden = static_cast<int>(config().hidden_size);
  const std::size_t ld = DflashFeatureValues();
  const int slot = static_cast<int>(it - layers.begin());
  for (std::uint32_t i = 0; i < f.count; ++i) {
    const int first = static_cast<int>(wide ? f.ranges[i].first - first_offset
                                            : f.ranges[i].first);
    const int rows = static_cast<int>(f.ranges[i].rows);
    _Float16* out = (wide ? dflash_wide_ : dflash_small_) +
                    std::size_t{f.ranges[i].row} * ld;
    if (options_.dflash2_mixed)
      d2::MixedFeature(stream_, hidden, mixed, first, rows, out,
                       static_cast<int>(ld), slot);
    else {
      EnsureRes32(n);
      d2::HcMean(stream_, hidden, res, first, rows, out, static_cast<int>(ld),
                 slot);
    }
  }
  dflash_last_[wide ? 1 : 0] = f;
}

namespace {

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

}  // namespace

bool Executor::TargetHead(std::uint32_t rows, bool packed, std::string* error,
                          float* logits) const {
  if (logits == nullptr)
    logits = packed ? batch_logits_ : s_.logits;
  const auto& head = model_->output();
  if (screen_inputs_ != nullptr && !packed) {
    // The screened head (Forward's screen_top) of the vector route Dense
    // takes: the same quantized rows, kept for FullHeadRow.
    Q8Input q;
    if (rows > kScreenRows || MatrixRows(rows) ||
        !Quantize(s_.mixed, rows, head.cols, &q, error))
      return false;
    if (q.data == nullptr) {
      AssignError(error, "screened head outside the vector route");
      return false;
    }
    if (!Check(
            hipMemcpyAsync(screen_inputs_, q.data,
                           qwen4exp_mmq_q8_1_bytes(static_cast<int>(rows),
                                                   static_cast<int>(head.cols)),
                           hipMemcpyDeviceToDevice, stream_),
            "screened head inputs", error))
      return false;
    if (qwen4exp_mmq_q8_0p_screen_head_preq(
            head.data, q.data, logits, screen_scratch_,
            static_cast<int>(head.rows), static_cast<int>(rows),
            static_cast<int>(head.cols), 1, screen_top_word_, screen_mask_,
            stream_) != 0) {
      AssignError(error, "screened head failed");
      return false;
    }
    return true;
  }
  if (!(packed ? DenseBatch(head, s_.mixed, logits, rows, error)
               : Dense(head, s_.mixed, logits, rows, error)))
    return false;
  // Even wide verification must use the arithmetic of one decode row.
  if (pass_lora_)
    pass_lora_->Add(OutputLoraSite(config().num_layers), s_.mixed, logits, rows,
                    hip::LowRankRegime::SmallRows, stream_);
  return true;
}

bool Executor::ForwardBody(Session& session, std::uint32_t n,
                           std::uint32_t n_logits, bool download_logits,
                           bool speculative, bool sparse,
                           std::uint32_t start_pos, std::uint32_t pool_grid,
                           std::uint32_t first_layer, std::uint32_t end_layer,
                           std::string* error_msg,
                           std::span<PrefillCheckpoint* const> checkpoints,
                           bool embeddings_ready, float* shared_logits,
                           bool* normed_io, bool* res16_io,
                           const PreparedNpu* prepared,
                           std::uint32_t token_offset) const {
  UseYarn(session);
  const Config& c = config();
  // The control block uploads on every range: two-bank prefill swaps in
  // the other bank's control staging between ranges of one chunk.
  if (!Check(hipMemcpyAsync(session.control_, control_host_,
                            sizeof(Session::Control), hipMemcpyHostToDevice,
                            stream_),
             "control upload", error_msg)) {
    return false;
  }
  if (first_layer == 0) {
    if (!Check(hipMemcpyAsync(s_.tokens, tokens_host_, n * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               "token upload", error_msg)) {
      return false;
    }
    EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
                s_.tokens, s_.res, n, c.hidden_size, c.hc_count, stream_);
    session.vision_input_.Inject(s_.res, start_pos, n, c.hidden_size,
                                 c.hc_count, stream_);
  }
  const auto& layers = model_->layers();
  // Two-bank ranges receive the whole chunk's checkpoints with
  // token_offset; keep the in-range subset (a boundary checkpoint belongs
  // to the previous bank) and relativize token counts at each use.
  std::array<PrefillCheckpoint*, kMaxPassCheckpoints + 1> bank_cps{};
  std::size_t bank_cp_count = 0;
  for (auto* cp : checkpoints) {
    if (cp->tokens < token_offset) {
      continue;
    }
    const std::uint32_t rel = cp->tokens - token_offset;
    if (rel > n || (rel == 0 && token_offset != 0)) {
      continue;
    }
    bank_cps[bank_cp_count++] = cp;
  }
  const std::span<PrefillCheckpoint* const> bank_checkpoints(bank_cps.data(),
                                                             bank_cp_count);
  PassCheckpoints pass_rows;
  for (const auto* checkpoint : bank_checkpoints)
    pass_rows.tokens[pass_rows.count++] = checkpoint->tokens - token_offset;
  // xn holds the next mixer's grouped norm of res. Two-bank ranges carry
  // it across calls through normed_io; a fresh pass starts unnormed.
  bool normed = normed_io != nullptr && *normed_io;
  // The BF16 residual lives only inside this call (decoders may run between
  // layer groups); an early return drops it with the pass. Two-bank ranges
  // carry it across calls through res16_io instead of expanding to F32 at
  // every range boundary.
  struct Res16Scope {
    const Executor* executor;
    bool* carry;
    ~Res16Scope() {
      executor->res16_ok_ = false;
      if (carry == nullptr || !*carry) {
        executor->res16_live_ = false;
      }
    }
  } res16_scope{this, res16_io};
  const bool res16_pass = options_.bf16_prefill_residual && s_.res16 &&
                          prefill_phase && WideProjections(n) && wide_mixer_ &&
                          !prompt_layer_hook_ && !reduce_output_hook_;
  // A bank whose chain is not live must not inherit the other bank's
  // res16_live_: its first unnormed mixer would expand the wrong bank's
  // BF16 residual over this bank's embedded residual.
  if (res16_io != nullptr) {
    res16_live_ = res16_pass && *res16_io;
  }
  // GUFO_STAGE_TIMES: three region clocks over a pass's layer loop. GSQ-RCO:
  // prefill passes report too, one line per pass, so a prompt's time can be
  // split the same way a decode step's is. Region 2 is split further: the FFN
  // combine and mixer (2), the MoE (3) and the next layer's combine (4).
  const bool stage_times = StageTimesEnabled();
  double stage_ms[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  std::chrono::steady_clock::time_point stage_mark;
  const auto begin_stage = [&] {
    if (!stage_times)
      return;
    (void)hipStreamSynchronize(stream_);
    stage_mark = std::chrono::steady_clock::now();
  };
  const auto end_stage = [&](int region) {
    if (!stage_times)
      return;
    (void)hipStreamSynchronize(stream_);
    stage_ms[region] += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - stage_mark)
                            .count();
  };
  for (std::uint32_t il = first_layer; il < end_layer; ++il) {
    if (!session.CheckCancellation(error_msg))
      return false;
    // The last layer's row windows and the head read F32 rows.
    if (il + 1 == c.num_layers || c.IsPleLayer(il))
      EnsureRes32(n);
    res16_ok_ = res16_pass && il + 1 < c.num_layers;
    const DeviceLayer* view = &layers[il];
    if (prompt_layer_hook_ && prefill_phase &&
        !PromptLayer(il, n, &view, error_msg))
      return false;
    const DeviceLayer& l = *view;
    if (c.IsPleLayer(il) &&
        !Ple(l, session, n, s_.res, speculative, error_msg, embeddings_ready,
             bank_checkpoints, false, token_offset)) {
      return false;
    }
    // Two-bank prepared projection: a prefetch already ran this layer's
    // mixer and submitted the whole projection on the NPU (see
    // ForwardPair). Wait for it, decode the staged rows, and run the mixer
    // with projections ready below. Any failure marks the NPU failed and
    // falls through to the regular mixer + projection.
    bool use_prepared = false;
    if (il == first_layer && prepared != nullptr && prepared->valid &&
        (prepared->linear || TbAttnEnabled())) {
      NpuGemm* pnpu = model_->npu();
      const bool shape_ok =
          pnpu != nullptr && pnpu->Healthy() && pnpu->tokens() != 0 &&
          pnpu->n() != 0 && prepared->c_ids != nullptr &&
          prepared->groups != 0 && prepared->slices != 0 &&
          prepared->full_groups * pnpu->tokens() + prepared->last_rows == n &&
          prepared->groups ==
              prepared->full_groups + (prepared->last_rows != 0 ? 1 : 0) &&
          prepared->slices * pnpu->n() ==
              (prepared->linear ? l.ssm_in.rows : l.attn_qkv.rows) &&
          ((prepared->linear && l.linear && !l.ssm_in.empty()) ||
           (!prepared->linear && !l.linear && !l.attn_qkv.empty()));
      if (shape_ok && pnpu->Wait(stream_, prepared->ticket)) {
        const std::uint32_t group_tokens = pnpu->tokens();
        const auto group_rows = [&](std::uint32_t g) {
          return g < prepared->full_groups ? group_tokens : prepared->last_rows;
        };
        const std::uint32_t stride =
            prepared->linear ? l.ssm_in.rows : l.attn_qkv.rows;
        float* dst = prepared->linear ? s_.qkvz : s_.qg;
        bool streamed = false;
        const bool tb_streams_off = [] {
          const char* v = std::getenv("GUFO_NPU_TB_STREAMS");
          return v != nullptr && v[0] == '0';
        }();
        const bool tb_attn_streams_off = [] {
          const char* v = std::getenv("GUFO_NPU_TB_ATTN_STREAMS");
          return v != nullptr && v[0] == '0';
        }();
        // Hi+lo decodes both streams; the streams conv reads hi only.
        if (prepared->linear && !tb_streams_off && bank_checkpoints.empty() &&
            prepared->c_lo_ids == nullptr) {
          // Convolve straight from the staged streams: only the last
          // kernel-1 raw QKV rows are decoded (the GDN history shift
          // reads them), plus the Z rows its norm epilogue reads.
          const std::uint32_t channels = l.heads.SsmConvChannels();
          const std::uint32_t qkv_slices = channels / pnpu->n();
          if (channels % pnpu->n() == 0 && qkv_slices <= prepared->slices) {
            const std::uint8_t* const* table = MakeNpuWholeStreamTable(
                pnpu, prepared->c_ids, prepared->groups, prepared->slices,
                prepared->slices, stream_);
            if (table != nullptr) {
              // Convolved rows land in conv_scratch (the GDN recurrence
              // reads them there, as in slice mode); the raw tail decode
              // below fills qkvz's last kernel-1 rows for the history shift.
              SsmConv4Streams(table, prepared->slices, group_tokens,
                              l.ssm_conv1d.f32(),
                              session.linear_[il].conv_state, s_.conv_scratch,
                              n, channels, stream_);
              const std::uint32_t tail = std::min(n, c.ssm_conv_kernel - 1);
              NpuDecodeStreamRows(table, prepared->slices, group_tokens,
                                  s_.qkvz + std::size_t{n - tail} * stride,
                                  n - tail, tail, channels, stride, 0, stream_);
              const bool z_streams_on = [] {
                const char* v = std::getenv("GUFO_NPU_TB_Z_STREAMS");
                return v == nullptr || v[0] != '0';
              }();
              const bool z_streamed = z_streams_on && default_stages_ &&
                                      !speculative && l.heads.ssm_dim == 128 &&
                                      l.heads.SsmConvChannels() == channels;
              if (z_streamed) {
                prepared_z_streams_ = table;
                prepared_z_stream_stride_ = prepared->slices;
                prepared_z_stream_tokens_ = pnpu->tokens();
                prepared_z_stream_col0_ = channels;
              } else {
                for (std::uint32_t g = 0; g < prepared->groups; ++g) {
                  for (std::uint32_t i = qkv_slices; i < prepared->slices;
                       ++i) {
                    // col0 already carries the absolute column (i*npu->n());
                    // adding channels here would shift z a full slice-group
                    // late and corrupt the following rows.
                    NpuDecodeOutput(
                        pnpu->Staged(
                            stream_,
                            prepared
                                ->c_ids[std::size_t{g} * prepared->slices + i]),
                        dst + std::size_t{g} * group_tokens * stride,
                        group_rows(g), pnpu->n(), stride, i * pnpu->n(), false,
                        stream_);
                  }
                }
              }
              streamed = true;
            }
          }
        }
        bool attn_streamed = false;
        if (!prepared->linear && !tb_streams_off && !tb_attn_streams_off &&
            bank_checkpoints.empty() && prepared->c_lo_ids == nullptr &&
            default_stages_ && pnpu->n() == 1024 &&
            prepared->slices * pnpu->n() == l.attn_qkv.rows) {
          const std::uint8_t* const* table = MakeNpuWholeStreamTable(
              pnpu, prepared->c_ids, prepared->groups, prepared->slices,
              prepared->slices, stream_);
          if (table != nullptr) {
            prepared_attn_streams_ = table;
            prepared_attn_stream_stride_ = prepared->slices;
            prepared_attn_stream_tokens_ = pnpu->tokens();
            attn_streamed = true;
          }
        }
        if (!streamed && !attn_streamed) {
          for (std::uint32_t g = 0; g < prepared->groups; ++g) {
            for (std::uint32_t i = 0; i < prepared->slices; ++i) {
              NpuDecodeOutput(
                  pnpu->Staged(
                      stream_,
                      prepared->c_ids[std::size_t{g} * prepared->slices + i]),
                  dst + std::size_t{g} * group_tokens * stride, group_rows(g),
                  pnpu->n(), stride, i * pnpu->n(), false, stream_);
            }
          }
          if (prepared->c_lo_ids != nullptr) {
            for (std::uint32_t g = 0; g < prepared->groups; ++g) {
              for (std::uint32_t i = 0; i < prepared->slices; ++i) {
                NpuDecodeOutput(
                    pnpu->Staged(
                        stream_,
                        prepared
                            ->c_lo_ids[std::size_t{g} * prepared->slices + i]),
                    dst + std::size_t{g} * group_tokens * stride, group_rows(g),
                    pnpu->n(), stride, i * pnpu->n(), true, stream_);
              }
            }
          }
        }
        use_prepared = true;
        proj_convolved_ = streamed;
        // projections_ready skips the projection block that computes
        // alpha/beta; the prepared path owns it (as the batch path does).
        if (prepared->linear && !l.ssm_alpha_beta.empty() &&
            !Dense(l.ssm_alpha_beta, s_.mixed, s_.alpha_beta, n, error_msg)) {
          return false;
        }
      } else if (pnpu != nullptr) {
        pnpu->MarkFailed();
      }
    }
    if (!use_prepared) {
      // Both stacked SSM projections consume the same F16 input. Avoid
      // writing unused F32/Q8 copies when the wide mixer can supply that
      // input directly. A layer whose mixed read is a drafter feature
      // keeps its F32 copy.
      const bool half_only =
          WideProjections(n) && n <= options_.max_batch && l.linear &&
          !(options_.dflash2_mixed && DflashLayer(il)) &&
          DenseF16Route(l.ssm_in, n) &&
          l.ssm_alpha_beta.type == GgmlType::kF16 &&
          l.ssm_alpha_beta.cols == l.ssm_in.cols && !HasMixerInputLora(l);
      mix_next_ = l.linear ? &l.ssm_in : &l.attn_qkv;
      begin_stage();
      const bool mixed_ok = HcMix(l.hc_attn, s_.res, normed, s_.mixed,
                                  s_.inject, n, error_msg, half_only);
      end_stage(0);
      mix_next_ = nullptr;
      if (!mixed_ok)
        return false;
      // The mixer settled the residual (a decode pass's last combine runs
      // in it) and wrote this layer's mixed read: the drafter's features.
      if (dflash2())
        CaptureDflash(il, s_.res, s_.mixed, n, prefill_phase, bank_checkpoints,
                      dflash_pair_
                          ? &dflash_pair_plans_[token_offset == 0 ? 0 : 1]
                          : nullptr,
                      token_offset);
    }
    // The last target layer's query outputs have no later cache consumer.
    // Preserve all K/V/indexer rows and the final query's original tile.
    // MTP tail-catch-up at the end of Forward() reads every row's last-layer
    // residual (hidden_source over tokens.subspan(1)), so its sessions keep
    // the full attention row set.
    const bool last_attention = prefill_phase && !session.mtp_enabled_ &&
                                il + 1 == c.num_layers && n_logits == 1 &&
                                bank_checkpoints.empty();
    begin_stage();
    if (l.linear) {
      GdnCheckpoint capture;
      for (const auto* checkpoint : bank_checkpoints) {
        capture.state[capture.count] = checkpoint->state->linear_[il].state;
        capture.history[capture.count] =
            checkpoint->state->linear_[il].conv_state;
        capture.tokens[capture.count++] = checkpoint->tokens - token_offset;
      }
      if (!LinearAttention(l, session.linear_[il], s_.mixed, s_.block_out, n,
                           speculative, error_msg, use_prepared, true,
                           capture)) {
        prepared_z_streams_ = nullptr;
        return false;
      }
      prepared_z_streams_ = nullptr;
      // GSQ-RCO: region 5 is the linear-attention layers' share of region 1.
      end_stage(5);
    } else if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                          &session.control_->position,
                          &session.control_->blocks, start_pos, pool_grid,
                          session.max_context_, sparse, error_msg,
                          last_attention, use_prepared, true, pass_rows)) {
      prepared_attn_streams_ = nullptr;
      return false;
    }
    prepared_attn_streams_ = nullptr;
    if (!l.linear)
      end_stage(1);

    const float* next_norm = NextNorm(il);
    const float* next_inject =
        next_norm != nullptr ? InjectWeights(layers[il + 1].hc_attn) : nullptr;
    // Cache updates precede the FFN. Without MTP, only requested head rows
    // and each checkpoint's frontier row consume the final layer's residual;
    // MTP's end-of-pass catch-up consumes all rows, so its sessions keep the
    // full final-layer FFN. Keep aligned tiles and at least 96 rows to retain
    // the wide arithmetic.
    const auto needed = std::max(96U, n_logits);
    const auto skipped = prefill_phase && !session.mtp_enabled_ &&
                                 il + 1 == c.num_layers && n > needed
                             ? (n - needed) / 128 * 128
                             : 0U;
    // Each row window's FFN combine reads the mixer write: give every one
    // the write's steering term.
    const hip::SteeringTerm mixer_steer = steer_;
    const auto finish = [&](std::uint32_t rows) {
      begin_stage();
      steer_ = mixer_steer;
      // A decode pass's MoE epilogue runs in the next layer's fused mixer
      // when the combine below joins it.
      const bool defer_epilogue = !prefill_phase && next_norm != nullptr &&
                                  il + 1 < end_layer &&
                                  FusedMixer(layers[il + 1].hc_attn, rows);
      if (!FfnOutput(l, rows, defer_epilogue, error_msg))
        return false;
      // The next layer's attention mixer follows the MoE epilogue.
      if (il + 1 < end_layer)
        Prefetch(rows, &layers[il + 1].hc_attn.down, kPrefetchMixerBytes);
      // The next layer's mixer follows in this pass (without a PLE step:
      // next_norm is null before a PLE layer).
      Combine(s_.res, next_norm, rows, next_inject,
              il + 1 < end_layer ? &layers[il + 1].hc_attn : nullptr);
      end_stage(4);
      return true;
    };
    if (skipped != 0) {
      // Row windows to finish: one ending at each checkpoint frontier (at
      // least 96 rows from a 128-row tile start) and the requested tail.
      std::vector<std::pair<std::uint32_t, std::uint32_t>> windows;
      for (const auto* checkpoint : bank_checkpoints) {
        const auto end = checkpoint->tokens - token_offset;
        if (end > skipped)
          break;
        windows.emplace_back(end > 96 ? (end - 96) / 128 * 128 : 0U, end);
      }
      windows.emplace_back(skipped, n);
      std::vector<std::pair<std::uint32_t, std::uint32_t>> merged;
      for (const auto& window : windows) {
        if (!merged.empty() && window.first <= merged.back().second)
          merged.back().second = std::max(merged.back().second, window.second);
        else
          merged.push_back(window);
      }
      struct RestoreScratch {
        const Executor* executor;
        Scratch scratch;
        ~RestoreScratch() { executor->UseScratch(scratch); }
      } restore{this, s_};
      const Scratch base = s_;
      for (const auto& [first, end] : merged) {
        if (first == 0) {
          UseScratch(base);
        } else {
          auto rows = RowScratch(base, first);
          rows.inject =
              base.inject + std::size_t{first} * c.hc_count * inject_parts_;
          UseScratch(rows);
        }
        if (!finish(end - first))
          return false;
      }
    } else if (!finish(n)) {
      return false;
    }
    normed = next_norm != nullptr;
    // A pass whose n-gram rows were not prefetched (a prompt's first) waits
    // for the table read at the PLE layer: yield right after it as well.
    if (hook_ && prefill_phase && il + 1 < c.num_layers &&
        (std::ranges::binary_search(hook_layers_, il) ||
         (ple_cold_ && c.IsPleLayer(il)))) {
      EnsureRes32(n);
      if (!RunLayerHook(session, error_msg))
        return false;
    }
  }
  if (stage_times)
    std::fprintf(stderr,
                 "STAGE rows=%u mix=%.3f attn=%.3f ffmix=%.3f moe=%.3f "
                 "ffcomb=%.3f attnlin=%.3f ms\n",
                 n, stage_ms[0], stage_ms[1], stage_ms[2], stage_ms[3],
                 stage_ms[4], stage_ms[5]);
  res16_ok_ = false;
  if (res16_io != nullptr && end_layer < c.num_layers && res16_live_) {
    *res16_io = true;  // the chain stays in s_.res16 for the next range
  } else {
    EnsureRes32(n);
    if (res16_io != nullptr) {
      *res16_io = false;
    }
  }
  if (normed_io != nullptr)
    *normed_io = normed;
  if (end_layer < c.num_layers) {
    return true;
  }
  // The checkpoints' last rows and the requested tail share one head pass:
  // the head is bound by its 400 MB of weights, and each row's logits do
  // not depend on the batch (HcMix's narrow rows, the 1-8 row Q6_K head).
  // Tail rows go first, so the logits download reads the same rows. A
  // two-bank range batches only its in-range checkpoints, at their relative
  // rows.
  const std::size_t head_rows = bank_checkpoints.size() + n_logits;
  const bool batched_heads = !bank_checkpoints.empty() && n_logits > 0 &&
                             head_rows <= kVecBatch &&
                             head_rows <= HeadRowCapacity() && head_rows <= n;
  for (auto* checkpoint : bank_checkpoints) {
    const std::uint32_t rel_tokens = checkpoint->tokens - token_offset;
    if (batched_heads) {
      if (checkpoint->hidden_rows != 0 &&
          !Check(hipMemcpyAsync(checkpoint->state->mtp_.target_hidden,
                                s_.res + std::size_t{rel_tokens -
                                                     checkpoint->hidden_rows} *
                                             c.HcDim(),
                                std::size_t{checkpoint->hidden_rows} *
                                    c.HcDim() * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 "checkpoint hidden rows", error_msg))
        return false;
      continue;
    }
    if (checkpoint->hidden_rows != 0 &&
        !Check(hipMemcpyAsync(
                   checkpoint->state->mtp_.target_hidden,
                   s_.res + std::size_t{rel_tokens - checkpoint->hidden_rows} *
                                c.HcDim(),
                   std::size_t{checkpoint->hidden_rows} * c.HcDim() *
                       sizeof(float),
                   hipMemcpyDeviceToDevice, stream_),
               "checkpoint hidden rows", error_msg))
      return false;
    PrefillPhase head_phase(false);
    if (!HcMix(model_->hc_head(),
               s_.res + std::size_t{rel_tokens - 1} * c.HcDim(), false,
               s_.mixed, nullptr, 1, error_msg) ||
        !TargetHead(1, false, error_msg) ||
        !Check(hipMemcpyAsync(checkpoint->logits.data(), s_.logits,
                              std::size_t{c.vocab_size} * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "checkpoint logits", error_msg))
      return false;
  }
  // Prefill catches up immediately from shared scratch. Only the short tail
  // needed across calls belongs to this session.
  const auto kept =
      std::min(!bank_checkpoints.empty() &&
                       bank_checkpoints.back()->tokens - token_offset < n
                   ? n - (bank_checkpoints.back()->tokens - token_offset)
                   : n,
               options_.max_speculative);
  if (session.mtp_enabled_ &&
      !Check(hipMemcpyAsync(
                 session.mtp_.target_hidden,
                 s_.res + static_cast<std::size_t>(n - kept) * c.HcDim(),
                 static_cast<std::size_t>(kept) * c.HcDim() * sizeof(float),
                 hipMemcpyDeviceToDevice, stream_),
             "hidden keep", error_msg)) {
    return false;
  }
  if (n_logits > 0) {
    // GSQ-RCO: GUFO_STAGE_TIMES also reports the head's normalization and
    // projection, which run outside the layer loop and so are not in STAGE.
    const bool head_timed = StageTimesEnabled() && !prefill_phase;
    std::chrono::steady_clock::time_point head_mark;
    if (head_timed) {
      (void)hipStreamSynchronize(stream_);
      head_mark = std::chrono::steady_clock::now();
    }
    PrefillPhase head_phase(false);
    // Only the requested tail needs the head's normalization.
    const std::size_t skip = static_cast<std::size_t>(n - n_logits);
    const DeviceMixer& head = model_->hc_head();
    const float* head_in = s_.res + skip * c.HcDim();
    if (batched_heads) {
      // The pass's projection scratch is free once its last layer ran.
      head_in = s_.qkvz;
      if (!Check(
              hipMemcpyAsync(s_.qkvz, s_.res + skip * c.HcDim(),
                             std::size_t{n_logits} * c.HcDim() * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_),
              "head rows", error_msg))
        return false;
      for (std::size_t i = 0; i < bank_checkpoints.size(); ++i) {
        if (!Check(hipMemcpyAsync(
                       s_.qkvz + (n_logits + i) * c.HcDim(),
                       s_.res + std::size_t{bank_checkpoints[i]->tokens -
                                            token_offset - 1} *
                                    c.HcDim(),
                       c.HcDim() * sizeof(float), hipMemcpyDeviceToDevice,
                       stream_),
                   "checkpoint head row", error_msg))
          return false;
      }
    }
    const auto rows =
        static_cast<std::uint32_t>(batched_heads ? head_rows : n_logits);
    if (!HcMix(head, head_in, false, s_.mixed, nullptr, rows, error_msg) ||
        !TargetHead(rows, false, error_msg, shared_logits)) {
      return false;
    }
    if (head_timed) {
      (void)hipStreamSynchronize(stream_);
      const double head_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - head_mark)
                                 .count();
      std::fprintf(stderr, "HEAD %.3f ms\n", head_ms);
    }
    for (std::size_t i = 0; batched_heads && i < bank_checkpoints.size(); ++i) {
      if (!Check(hipMemcpyAsync(bank_checkpoints[i]->logits.data(),
                                s_.logits + (n_logits + i) * c.vocab_size,
                                std::size_t{c.vocab_size} * sizeof(float),
                                hipMemcpyDeviceToHost, stream_),
                 "checkpoint logits", error_msg))
        return false;
    }
    if (download_logits &&
        !Check(hipMemcpyAsync(logits_host_, s_.logits,
                              static_cast<std::size_t>(n_logits) *
                                  c.vocab_size * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "logits download", error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::MixerInput(const DeviceLayer& l, std::uint32_t il,
                          std::uint32_t rows, bool normed,
                          std::string* error_msg) const {
  // Both stacked SSM projections consume the same F16 input. Avoid writing
  // unused F32/Q8 copies when the wide mixer can supply that input directly.
  // A layer whose mixed read is a drafter feature keeps its F32 copy.
  const bool half_only =
      WideProjections(rows) && rows <= options_.max_batch && l.linear &&
      !(options_.dflash2_mixed && DflashLayer(il)) &&
      DenseF16Route(l.ssm_in, rows) &&
      l.ssm_alpha_beta.type == GgmlType::kF16 &&
      l.ssm_alpha_beta.cols == l.ssm_in.cols && !HasMixerInputLora(l);
  mix_next_ = l.linear ? &l.ssm_in : &l.attn_qkv;
  const bool ok = HcMix(l.hc_attn, s_.res, normed, s_.mixed, s_.inject, rows,
                        error_msg, half_only);
  mix_next_ = nullptr;
  return ok;
}

bool Executor::FfnOutput(const DeviceLayer& l, std::uint32_t rows,
                         bool defer_epilogue, std::string* error_msg) const {
  defer_residual_ = stages_->MoeDefersEpilogue(StageCtx(&l, rows, error_msg));
  // The wide FFN reads the mix only through its F16 rows (router, routed
  // experts) and the shared expert's tiled Q8 rows, or its F16 rows
  // too when its projections are BF16 ones uploaded as F16 (Q8_K_XL):
  // then the mixer writes F16 rows alone. Custom MoeFfn stages and
  // shared gate and up updates can read the F32 rows directly.
  const bool shexp_half =
      l.shexp_gate.f16_projection && l.shexp_up.f16_projection &&
      l.shexp_down.f16_projection && DenseF16Route(l.shexp_gate, rows) &&
      DenseF16Route(l.shexp_up, rows) && DenseF16Route(l.shexp_down, rows);
  const bool no_f32 = default_stages_ && prefill_phase && defer_residual_ &&
                      rows <= options_.max_batch &&
                      l.router.type == GgmlType::kF16 &&
                      ((l.shexp_gate.type == GgmlType::kQ8_0 &&
                        l.shexp_up.type == GgmlType::kQ8_0) ||
                       shexp_half) &&
                      !HasSharedInputLora(l) && !FusedMoeF32(l, rows);
  Combine(s_.res, l.hc_ffn.norm.f32(), rows, InjectWeights(l.hc_ffn),
          &l.hc_ffn);
  mix_next_ = &l.router;
  const bool mixed_ok = HcMix(l.hc_ffn, s_.res, true, s_.mixed, s_.inject, rows,
                              error_msg, no_f32 && shexp_half, no_f32);
  mix_next_ = nullptr;
  moe_defer_ok_ = defer_epilogue;
  const bool ok = mixed_ok && Moe(l, s_.mixed, s_.block_out, rows, error_msg);
  moe_defer_ok_ = false;
  if (!ok)
    moe_vec_pending_ = false;
  return ok;
}

const float* Executor::NextNorm(std::uint32_t il) const {
  return il + 1 < config().num_layers && !config().IsPleLayer(il + 1)
             ? model_->layers()[il + 1].hc_attn.norm.f32()
             : nullptr;
}

bool Executor::ReadLoraStatus(const float* logits, std::uint32_t rows,
                              std::string* error_msg) const {
  // The pass's token rows are free after the embedding. Flag each row with a
  // nonfinite logit there and read the flags with the pass's completion.
  auto* flags = reinterpret_cast<std::uint32_t*>(s_.tokens);
  if (!Check(hipMemsetAsync(flags, 0, rows * sizeof(*flags), stream_),
             "adapter status reset", error_msg))
    return false;
  pass_lora_->check_logits(logits, flags, rows, config().vocab_size, stream_);
  return Check(hipMemcpyAsync(tokens_host_, flags, rows * sizeof(*flags),
                              hipMemcpyDeviceToHost, stream_),
               "adapter status download", error_msg);
}

bool Executor::MaterializeGdn(const Session& session, std::string* error_msg,
                              bool chain) const {
  return MaterializeGdnOn(session, error_msg, chain, stream_);
}

bool Executor::MaterializeGdnBeside(const Session& session,
                                    std::string* error_msg) const {
  return MaterializeGdnOn(session, error_msg, true, beside_stream_);
}

bool Executor::MaterializeGdnOn(const Session& session, std::string* error_msg,
                                bool chain, hipStream_t stream) const {
  const Config& c = config();
  const MixerHeads& heads = model_->trunk_heads();
  if (chain && (session.chain_rows_ != 0 || session.gdn_conv_pending_ != 0)) {
    const std::uint32_t conv = session.gdn_conv_pending_;
    const std::size_t conv_elems =
        conv != 0 ? static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
                        heads.SsmConvChannels()
                  : 0;
    GdnChainLayers layers;
    for (const auto& l : session.linear_) {
      if (l.state == nullptr)
        continue;
      if (layers.count == GdnChainLayers::kMax) {
        AssignError(error_msg, "too many recurrent layers to chain");
        return false;
      }
      layers.state[layers.count] = l.state;
      layers.ring[layers.count] = l.ring;
      if (conv != 0) {
        layers.conv[layers.count] = l.conv_state;
        layers.conv_src[layers.count] = l.conv_snapshots.rows[conv - 1];
      }
      ++layers.count;
    }
    const bool fused =
        conv_elems <= UINT32_MAX &&
        ApplyGdnChains(layers, session.chain_start_, session.chain_rows_,
                       heads.ssm_k, heads.ssm_v, stream,
                       static_cast<std::uint32_t>(conv_elems));
    if (!fused)
      ApplyGdnChains(layers, session.chain_start_, session.chain_rows_,
                     heads.ssm_k, heads.ssm_v, stream);
    session.chain_start_ =
        (session.chain_start_ + session.chain_rows_) % kGdnChainSlots;
    session.chain_rows_ = 0;
    if (conv != 0) {
      session.gdn_conv_pending_ = 0;
      if (!fused) {
        for (const auto& l : session.linear_) {
          if (l.state != nullptr &&
              !Check(
                  hipMemcpyAsync(l.conv_state, l.conv_snapshots.rows[conv - 1],
                                 conv_elems * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream),
                  "conv rollback", error_msg))
            return false;
        }
      }
    }
    if (!Check(hipGetLastError(), "recurrent chain", error_msg) ||
        !Check(hipStreamSynchronize(stream), "recurrent chain", error_msg))
      return false;
  }
  const std::uint32_t keep = session.gdn_pending_.exchange(0);
  if (keep == 0)
    return true;
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.ssm_conv_kernel - 1) * heads.SsmConvChannels();
  GdnRestoreLayers batch;
  bool fits = conv_elems <= UINT32_MAX;
  for (const auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    if (batch.count == GdnRestoreLayers::kMax) {
      fits = false;
      break;
    }
    batch.state[batch.count] = l.state;
    batch.rows[batch.count] = l.state_snapshots;
    batch.conv[batch.count] = l.conv_state;
    batch.conv_src[batch.count++] = l.conv_snapshots.rows[keep - 1];
  }
  const bool batched =
      fits && RestoreGdnLayers(batch, keep, heads.ssm_k, heads.ssm_v,
                               static_cast<std::uint32_t>(conv_elems), stream);
  for (std::size_t il = 0; il < session.linear_.size() && !batched; ++il) {
    const auto& l = session.linear_[il];
    if (l.state == nullptr)
      continue;
    RestoreGdnState(l.state, l.state_snapshots, keep, heads.ssm_k, heads.ssm_v,
                    stream);
    if (!Check(hipGetLastError(), "state rollback", error_msg) ||
        !Check(hipMemcpyAsync(l.conv_state, l.conv_snapshots.rows[keep - 1],
                              conv_elems * sizeof(float),
                              hipMemcpyDeviceToDevice, stream),
               "conv rollback", error_msg))
      return false;
  }
  return Check(hipGetLastError(), "state rollback", error_msg) &&
         Check(hipStreamSynchronize(stream), "state rollback", error_msg);
}

bool Executor::Rollback(Session& session, std::uint32_t keep,
                        std::string* error_msg, float* logits) const {
  const Config& c = config();
  const std::uint32_t n = session.spec_tokens_;
  if (n == 0 || keep == 0 || keep > n) {
    AssignError(error_msg, "rollback outside the pending speculative batch");
    return false;
  }
  // A chained verification's state rows stay pending: the chain drops the
  // rejected ones below.
  if (!MaterializeGdn(session, error_msg, false))
    return false;
  const bool chained = std::exchange(session.chain_spec_, false);
  if (session.continuation_hooks_ && keep < n) {
    const auto end = session.spec_base_ + keep;
    session.continuation_hooks_->BeforeWrite(
        false, end, session.position_,
        std::min(session.blocks_, end / c.compress_ratio), session.blocks_);
  }
  session.spec_tokens_ = 0;
  const bool direct =
      logits != nullptr && logits == session.pinned_frontier_ && !defer_rows_;
  const auto download = [&](float* destination) {
    const auto offset = static_cast<std::size_t>(keep - 1) * c.vocab_size;
    return Check(hipMemcpyAsync(destination, VerificationLogits() + offset,
                                c.vocab_size * sizeof(float),
                                hipMemcpyDeviceToHost, stream_),
                 "frontier download", error_msg);
  };
  if (logits != nullptr && !direct) {
    float* staging = StagingRow(logits, error_msg);
    if (staging == nullptr || !download(staging))
      return false;
  }
  if (keep == n && logits == nullptr) {
    return true;
  }
  if (keep < n) {
    const MixerHeads& heads = model_->trunk_heads();
    const std::size_t conv_elems =
        static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
        heads.SsmConvChannels();
    const std::size_t state_elems =
        GdnRollbackRowFloats(0, heads.ssm_k, heads.ssm_v, heads.ssm_dim);
    // A wide verification (ForwardWide) ran consecutive segments of at most
    // eight rows. Cut back within the segment holding the last kept row;
    // keeping a whole segment restores the next one's starting state.
    constexpr std::uint32_t kSegment =
        static_cast<std::uint32_t>(sizeof(RollbackRows::rows) /
                                   sizeof(float*)) +
        1;
    const std::uint32_t segment = (keep - 1) / kSegment;
    const std::uint32_t local = keep - segment * kSegment;
    const bool whole = local == std::min(kSegment, n - segment * kSegment);
    if (segment != 0 || whole) {
      if (n <= kSegment || wide_segments_.size() < (n - 1) / kSegment) {
        AssignError(error_msg, "rollback outside the wide verification");
        return false;
      }
    }
    const WideSegment* start = whole ? &wide_segments_[segment] : nullptr;
    const WideSegment* rows =
        !whole && segment != 0 ? &wide_segments_[segment - 1] : nullptr;
    const std::size_t slot = local - 1;
    // Within the first segment, the next decode pass rebuilds the state and
    // history from these rows itself (GdnPending); other readers apply the
    // rollback first (MaterializeGdn).
    bool batched = false;
    if (chained) {
      if (start != nullptr || rows != nullptr ||
          session.chain_rows_ < n - keep) {
        AssignError(error_msg, "chained rollback outside its pass");
        return false;
      }
      session.chain_rows_ -= n - keep;
      session.gdn_conv_pending_ = keep;
      batched = true;
    }
    if (!batched && start == nullptr && rows == nullptr && lazy_rollback_ &&
        session.rollback_table_ != nullptr && local < kSegment) {
      session.gdn_pending_ = local;
      batched = true;
    }
    // One launch restores every layer's state and history when it can.
    if (start == nullptr && !batched) {
      GdnRestoreLayers batch;
      bool fits = true;
      for (std::size_t il = 0; il < session.linear_.size() && fits; ++il) {
        auto& l = session.linear_[il];
        if (l.state == nullptr)
          continue;
        if (batch.count == GdnRestoreLayers::kMax) {
          fits = false;
          break;
        }
        const auto& conv_rows = rows ? rows->conv[il] : l.conv_snapshots;
        batch.state[batch.count] = l.state;
        batch.rows[batch.count] = rows ? rows->state[il] : l.state_snapshots;
        batch.conv[batch.count] = l.conv_state;
        batch.conv_src[batch.count++] = conv_rows.rows[slot];
      }
      batched =
          fits && conv_elems <= UINT32_MAX &&
          RestoreGdnLayers(batch, local, heads.ssm_k, heads.ssm_v,
                           static_cast<std::uint32_t>(conv_elems), stream_);
      if (batched && !Check(hipGetLastError(), "state rollback", error_msg))
        return false;
    }
    for (std::size_t il = 0; il < session.linear_.size() && !batched; ++il) {
      auto& l = session.linear_[il];
      if (l.state == nullptr) {
        continue;
      }
      if (start != nullptr) {
        if (!Check(hipMemcpyAsync(l.state, start->state_start[il],
                                  state_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "state rollback", error_msg) ||
            !Check(hipMemcpyAsync(l.conv_state, start->conv_start[il],
                                  conv_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "conv rollback", error_msg))
          return false;
        continue;
      }
      const auto& state_rows = rows ? rows->state[il] : l.state_snapshots;
      const auto& conv_rows = rows ? rows->conv[il] : l.conv_snapshots;
      RestoreGdnState(l.state, state_rows, local, heads.ssm_k, heads.ssm_v,
                      stream_);
      if (!Check(hipGetLastError(), "state rollback", error_msg) ||
          !Check(hipMemcpyAsync(l.conv_state, conv_rows.rows[slot],
                                conv_elems * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 "conv rollback", error_msg)) {
        return false;
      }
    }
    if (session.ple_history_ != nullptr) {
      const std::size_t hist =
          static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim();
      const float* source = start  ? start->ple_start
                            : rows ? rows->ple.rows[slot]
                                   : session.ple_snapshots_.rows[slot];
      if (!Check(
              hipMemcpyAsync(session.ple_history_, source, hist * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_),
              "PLE rollback", error_msg)) {
        return false;
      }
      session.ngram_ = session.ngram_snapshots_[keep - 1];
    }
    session.position_ = session.spec_base_ + keep;
    // Pooled block keys past the kept prefix are stale; they are rebuilt
    // from the raw keys when needed.
    session.blocks_ =
        c.compress_ratio == 0
            ? 0
            : std::min(session.blocks_, session.position_ / c.compress_ratio);
  }
  // A deferred frontier row is copied by FlushDeferredRows.
  if (defer_rows_)
    return true;
  // A session-owned transfer cannot outlive an early rollback failure.
  // Start it only once the remaining operation is the stream drain.
  if (direct && !download(logits))
    return false;
  if (!Check(hipStreamSynchronize(stream_), "rollback", error_msg)) {
    return false;
  }
  if (logits != nullptr && !direct) {
    std::copy_n(logits_host_, c.vocab_size, logits);
  }
  return true;
}

constexpr std::array<char, 8> kSnapshotMagic{'Q', 'F', 'N', 'S',
                                             'N', 'A', 'P', '6'};

/// Fixed header ahead of the section bytes. It carries every geometry
/// value the section sizes derive from, so a payload of another artifact
/// or executor configuration is rejected before anything is copied.
struct SnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t num_layers;
  std::uint32_t full_attention_interval;
  std::uint32_t conv_elems;
  std::uint32_t state_elems;
  std::uint32_t kv_row;
  std::uint32_t indexer_head_dim;
  std::uint32_t compress_ratio;
  std::uint32_t hc_dim;
  std::uint32_t ple_elems;
  std::uint32_t has_mtp;
  std::uint32_t position;
  std::uint32_t blocks;
  std::uint32_t mtp_position;
  std::uint32_t mtp_blocks;
  std::uint32_t mtp_residual_valid;
  std::uint32_t hidden_rows;
  std::uint32_t image_count;
  // Rotated K depends on the rope scaling at every position.
  float rope_factor;
  std::uint32_t rope_original_context;
  float rope_beta_fast;
  float rope_beta_slow;
  std::array<std::int32_t, Config::kMaxPleNgram - 1> ngram_prev;
  std::uint64_t payload_bytes;
};
static_assert(std::is_trivially_copyable_v<SnapshotHeader>);
// The four rope fields must not push payload_bytes off its 8-byte alignment.
static_assert(offsetof(SnapshotHeader, payload_bytes) == 104);

namespace {

SnapshotHeader MakeSnapshotHeader(const Config& c, const MixerHeads& heads,
                                  bool has_mtp, const Session& session) {
  SnapshotHeader h{};
  h.magic = kSnapshotMagic;
  h.num_layers = c.num_layers;
  h.full_attention_interval = c.full_attention_interval;
  h.conv_elems = (c.ssm_conv_kernel - 1) * heads.SsmConvChannels();
  h.state_elems = heads.ssm_v * heads.ssm_dim * heads.ssm_dim;
  h.kv_row = heads.AttentionKvDim();
  h.indexer_head_dim = c.indexer_head_dim;
  h.compress_ratio = c.compress_ratio;
  h.hc_dim = c.HcDim();
  h.ple_elems = c.ple_layer >= 0 ? c.PleConvHistory() * c.HcDim() : 0;
  h.has_mtp = has_mtp ? 1 : 0;
  h.position = session.position();
  h.image_count = std::ranges::count_if(
      session.VisionLayout().images,
      [&](const auto& image) { return image.offset < h.position; });
  // Disabled scaling has one disk-cache identity ("absolute-v1" from
  // RopePositionPolicy) regardless of whatever original_context/beta the
  // config happens to carry, so the header must normalize to the same
  // defaults rather than echo them raw (else two "off" configs that differ
  // only in those unused fields would collide on identity but disagree on
  // SameGeometry, and neither could restore the other's snapshot).
  const RopeScaling rope = NormalizedRopeScaling(c.rope_scaling);
  h.rope_factor = rope.factor;
  h.rope_original_context = rope.original_context;
  h.rope_beta_fast = rope.beta_fast;
  h.rope_beta_slow = rope.beta_slow;
  return h;
}

/// Whether `h` describes this executor's geometry (positions aside).
bool SameGeometry(const SnapshotHeader& h, const SnapshotHeader& mine) {
  return h.magic == mine.magic && h.num_layers == mine.num_layers &&
         h.full_attention_interval == mine.full_attention_interval &&
         h.conv_elems == mine.conv_elems && h.state_elems == mine.state_elems &&
         h.kv_row == mine.kv_row &&
         h.indexer_head_dim == mine.indexer_head_dim &&
         h.compress_ratio == mine.compress_ratio && h.hc_dim == mine.hc_dim &&
         h.ple_elems == mine.ple_elems && h.has_mtp == mine.has_mtp &&
         h.rope_factor == mine.rope_factor &&
         h.rope_original_context == mine.rope_original_context &&
         h.rope_beta_fast == mine.rope_beta_fast &&
         h.rope_beta_slow == mine.rope_beta_slow;
}

}  // namespace

template<typename Visit>
std::uint64_t Executor::WalkSnapshot(const SnapshotHeader& h,
                                     const Session* session, Visit&& visit) {
  std::uint64_t offset = sizeof(SnapshotHeader);
  const auto region = [&](void* device, std::uint64_t bytes, const char* what,
                          std::uint64_t row_bytes = 0, bool draft = false,
                          bool pooled = false) {
    if (bytes != 0 &&
        !visit(device, offset, bytes, what, row_bytes, draft, pooled)) {
      return false;
    }
    offset += bytes;
    return true;
  };
  const auto linear = [&](std::uint32_t il) -> const Session::LinearState* {
    return session != nullptr ? &session->linear_[il] : nullptr;
  };
  const auto attention =
      [&](std::uint32_t il) -> const Session::AttentionState* {
    return session != nullptr ? &session->attention_[il] : nullptr;
  };
  for (std::uint32_t il = 0; il < h.num_layers; ++il) {
    if (((il + 1) % h.full_attention_interval) != 0) {
      const auto* l = linear(il);
      if (!region(l != nullptr ? l->conv_state : nullptr,
                  std::uint64_t{h.conv_elems} * sizeof(float), "conv state") ||
          !region(l != nullptr ? l->state : nullptr,
                  std::uint64_t{h.state_elems} * sizeof(float),
                  "recurrent state")) {
        return 0;
      }
    }
  }
  if (!region(session != nullptr ? session->ple_history_ : nullptr,
              std::uint64_t{h.ple_elems} * sizeof(float), "PLE history")) {
    return 0;
  }
  const std::uint64_t kv_bytes =
      std::uint64_t{h.position} * h.kv_row * sizeof(__half);
  const std::uint64_t index_row_bytes =
      std::uint64_t{h.indexer_head_dim} * sizeof(float);
  const std::uint32_t index_begin = h.blocks * h.compress_ratio;
  const std::uint32_t index_rows = h.position - index_begin;
  const std::uint64_t block_bytes =
      std::uint64_t{h.blocks} * h.indexer_head_dim * sizeof(__half);
  for (std::uint32_t il = 0; il < h.num_layers; ++il) {
    if (((il + 1) % h.full_attention_interval) == 0) {
      const auto* at = attention(il);
      if (!region(at != nullptr ? at->k_cache : nullptr, kv_bytes, "K cache",
                  std::uint64_t{h.kv_row} * sizeof(__half)) ||
          !region(at != nullptr ? at->v_cache : nullptr, kv_bytes, "V cache",
                  std::uint64_t{h.kv_row} * sizeof(__half))) {
        return 0;
      }
      // Serialize only unpooled rows, in chronological order. The physical
      // ring may wrap, and a destination session may have another capacity.
      if (session == nullptr) {
        if (!region(nullptr, index_rows * index_row_bytes, "indexer keys"))
          return 0;
      } else {
        const auto first = index_begin & (session->index_capacity_ - 1);
        const auto tail =
            std::min(index_rows, session->index_capacity_ - first);
        if (!region(at->index_k + std::size_t{first} * h.indexer_head_dim,
                    tail * index_row_bytes, "indexer tail") ||
            !region(at->index_k, (index_rows - tail) * index_row_bytes,
                    "indexer wrap"))
          return 0;
      }
      if (!region(at != nullptr ? at->block_k : nullptr, block_bytes,
                  "pooled block keys",
                  std::uint64_t{h.indexer_head_dim} * sizeof(__half), false,
                  true))
        return 0;
    }
  }
  if (h.has_mtp != 0) {
    const auto* mtp = session != nullptr ? &session->mtp_ : nullptr;
    const std::uint32_t begin = h.mtp_blocks * h.compress_ratio;
    const std::uint32_t rows = h.mtp_position - begin;
    if (session == nullptr) {
      if (!region(nullptr, rows * index_row_bytes, "draft indexer keys"))
        return 0;
    } else {
      const auto first = begin & (session->index_capacity_ - 1);
      const auto tail = std::min(rows, session->index_capacity_ - first);
      if (!region(mtp->index_k + std::size_t{first} * h.indexer_head_dim,
                  tail * index_row_bytes, "draft indexer tail") ||
          !region(mtp->index_k, (rows - tail) * index_row_bytes,
                  "draft indexer wrap"))
        return 0;
    }
    if (!region(
            mtp ? mtp->block_k : nullptr,
            std::uint64_t{h.mtp_blocks} * h.indexer_head_dim * sizeof(__half),
            "draft pooled keys",
            std::uint64_t{h.indexer_head_dim} * sizeof(__half), true, true))
      return 0;
    const std::uint64_t mtp_kv_bytes =
        std::uint64_t{h.mtp_position} * h.kv_row * sizeof(__half);
    if (!region(mtp != nullptr ? mtp->k_cache : nullptr, mtp_kv_bytes,
                "draft K cache", std::uint64_t{h.kv_row} * sizeof(__half),
                true) ||
        !region(mtp != nullptr ? mtp->v_cache : nullptr, mtp_kv_bytes,
                "draft V cache", std::uint64_t{h.kv_row} * sizeof(__half),
                true) ||
        !region(
            mtp != nullptr ? mtp->h : nullptr,
            h.mtp_residual_valid ? std::uint64_t{h.hc_dim} * sizeof(float) : 0,
            "draft residual") ||
        !region(mtp != nullptr ? mtp->target_hidden : nullptr,
                std::uint64_t{h.hidden_rows} * h.hc_dim * sizeof(float),
                "kept trunk rows")) {
      return 0;
    }
  }
  return offset +
         std::uint64_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
}

std::uint64_t Executor::SnapshotBytes(const Session& session,
                                      std::uint32_t hidden_rows) const {
  SnapshotHeader h = MakeSnapshotHeader(config(), model_->trunk_heads(),
                                        session.mtp_enabled_, session);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  return WalkSnapshot(h, nullptr,
                      [](void*, std::uint64_t, std::uint64_t, const char*,
                         std::uint64_t, bool, bool) { return true; });
}

bool Executor::SaveSnapshot(const Session& session, std::uint32_t hidden_rows,
                            std::span<std::uint8_t> payload,
                            std::string* error_msg,
                            std::shared_ptr<SnapshotState>* deferred,
                            std::shared_ptr<void> storage) const {
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (!MaterializeGdn(session, error_msg))
    return false;
  if (session.spec_tokens_ != 0) {
    AssignError(error_msg,
                "snapshot with a pending speculative batch; roll back first");
    return false;
  }
  if (hidden_rows > session.position_ ||
      hidden_rows > options_.max_speculative) {
    AssignError(error_msg, "kept trunk rows exceed the position or batch");
    return false;
  }
  SnapshotHeader h = MakeSnapshotHeader(config(), model_->trunk_heads(),
                                        session.mtp_enabled_, session);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  h.ngram_prev = session.ngram_.prev;
  h.payload_bytes = SnapshotBytes(session, hidden_rows);
  if (payload.size() != h.payload_bytes) {
    AssignError(error_msg, "snapshot buffer size does not match the payload");
    return false;
  }
  std::shared_ptr<SnapshotState> pending;
  const auto transfer = GetSnapshotAllocator()->Transfer();
  if (deferred) {
    if (!storage) {
      AssignError(error_msg, "borrowed snapshot needs owned payload storage");
      return false;
    }
    if (!session.snapshots_)
      session.snapshots_ =
          std::make_shared<SnapshotRegistry>(GetSnapshotAllocator());
    pending = std::make_shared<SnapshotState>();
    pending->registry_ = session.snapshots_;
    if (!session.snapshot_lineage_)
      session.snapshot_lineage_ = std::make_shared<SnapshotLineage>();
    pending->lineage_ = session.snapshot_lineage_;
    pending->storage_ = std::move(storage);
    pending->payload_ = payload.data();
    std::uint64_t mutable_prefix = sizeof(SnapshotHeader);
    (void)WalkSnapshot(h, nullptr,
                       [&](void*, std::uint64_t offset, std::uint64_t bytes,
                           const char*, std::uint64_t row_bytes, bool, bool) {
                         if (row_bytes != 0)
                           return false;
                         mutable_prefix = offset + bytes;
                         return true;
                       });
    std::uint64_t extra_bytes = 0;
    (void)WalkSnapshot(h, nullptr,
                       [&](void*, std::uint64_t offset, std::uint64_t bytes,
                           const char*, std::uint64_t row_bytes, bool, bool) {
                         if (row_bytes == 0 && offset >= mutable_prefix)
                           extra_bytes += bytes;
                         return true;
                       });
    pending->mutable_offset_ = sizeof(SnapshotHeader);
    pending->mutable_bytes_ = mutable_prefix - sizeof(SnapshotHeader);
    try {
      pending->mutable_storage_ =
          session.snapshots_->allocator->AllocateSpare(pending->mutable_bytes_);
      pending->mutable_device_ =
          static_cast<std::uint8_t*>(pending->mutable_storage_.get());
      if (extra_bytes != 0) {
        pending->extra_storage_ =
            session.snapshots_->allocator->Allocate(extra_bytes);
        pending->extra_bytes_ = extra_bytes;
      }
    } catch (const SnapshotDeviceExhausted&) {
      // No device room to freeze this capture: copy it to its host payload.
      pending.reset();
    }
  }
  if (!pending)
    PopulateSnapshotPrefix(payload.data(), payload.size());
  std::memcpy(payload.data(), &h, sizeof(h));
  const auto grid_bytes =
      std::size_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(payload.data() + payload.size() - grid_bytes,
                session.VisionLayout().images.data(), grid_bytes);
  }
  std::uint64_t extra_used = 0;
  const bool saved =
      WalkSnapshot(
          h, &session,
          [&](void* device, std::uint64_t offset, std::uint64_t bytes,
              const char*, std::uint64_t row_bytes, bool draft, bool pooled) {
            if (!session.CheckCancellation(error_msg))
              return false;
            if (pending && row_bytes != 0) {
              pending->regions_.push_back({device,
                                           payload.data() + offset,
                                           bytes,
                                           bytes,
                                           bytes,
                                           row_bytes,
                                           draft,
                                           pooled,
                                           {}});
            } else {
              auto* destination = payload.data() + offset;
              auto kind = hipMemcpyDeviceToHost;
              if (pending && offset >= pending->mutable_offset_ &&
                  offset + bytes <=
                      pending->mutable_offset_ + pending->mutable_bytes_) {
                destination = pending->mutable_device_ + offset -
                              pending->mutable_offset_;
                kind = hipMemcpyDeviceToDevice;
              } else if (pending && pending->extra_storage_) {
                if (extra_used + bytes > pending->extra_bytes_)
                  throw std::logic_error("snapshot extra regions overflow");
                destination =
                    static_cast<std::uint8_t*>(pending->extra_storage_.get()) +
                    extra_used;
                kind = hipMemcpyDeviceToDevice;
                pending->extras_.push_back({offset, bytes, destination});
                extra_used += bytes;
              }
              if (pending)
                transfer->Enqueue(destination, device, bytes, kind);
              else
                transfer->Copy(destination, device, bytes);
            }
            return true;
          }) != 0;
  transfer->Finish();
  if (saved && pending) {
    std::lock_guard lock(session.snapshots_->mutex);
    std::erase_if(session.snapshots_->pending,
                  [](const auto& entry) { return entry.expired(); });
    session.snapshots_->pending.push_back(pending);
    session.snapshot_position_ =
        std::max(session.snapshot_position_, session.position_);
    session.snapshot_mtp_position_ =
        std::max(session.snapshot_mtp_position_, session.mtp_.position);
    *deferred = std::move(pending);
  }
  return saved;
}

std::uint64_t Executor::PrefillCheckpointBytes(const Session& session,
                                               std::uint32_t position) const {
  const auto& c = config();
  auto h = MakeSnapshotHeader(c, model_->trunk_heads(), session.mtp_enabled_,
                              session);
  h.position = position;
  h.blocks =
      c.compress_ratio > 0 ? position / c.compress_ratio : session.blocks_;
  if (session.mtp_enabled_) {
    h.mtp_position = position - 1;
    h.mtp_blocks = c.compress_ratio > 0 ? h.mtp_position / c.compress_ratio
                                        : session.mtp_.blocks;
    h.hidden_rows =
        std::min(position - session.position_, options_.max_speculative);
  }
  return WalkSnapshot(h, nullptr,
                      [](void*, std::uint64_t, std::uint64_t, const char*,
                         std::uint64_t, bool, bool) { return true; });
}

bool Executor::RestoreSnapshot(Session& session,
                               std::span<const std::uint8_t> payload,
                               SnapshotInfo* info, std::string* error_msg,
                               std::uint32_t next_drafts,
                               const SnapshotState* deferred) const {
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (!MaterializeGdn(session, error_msg))
    return false;
  if (payload.size() < sizeof(SnapshotHeader)) {
    AssignError(error_msg, "snapshot payload is truncated");
    return false;
  }
  SnapshotHeader h{};
  std::memcpy(&h, payload.data(), sizeof(h));
  const SnapshotHeader mine = MakeSnapshotHeader(
      config(), model_->trunk_heads(), session.mtp_enabled_, session);
  if (!SameGeometry(h, mine)) {
    AssignError(error_msg, "snapshot was taken with another model geometry");
    return false;
  }
  const std::uint32_t max_blocks =
      h.compress_ratio == 0 ? 0 : h.position / h.compress_ratio;
  if (h.image_count > h.position || h.position == 0 ||
      h.position > session.max_context_ || h.blocks != max_blocks ||
      h.mtp_position > h.position ||
      // Every pass pools the blocks it completes (payload version 21).
      h.mtp_blocks != h.mtp_position / h.compress_ratio ||
      h.mtp_position - h.mtp_blocks * h.compress_ratio >
          session.index_capacity_ ||
      h.hidden_rows > h.position || h.hidden_rows > options_.max_speculative ||
      h.mtp_residual_valid > 1 ||
      (h.mtp_residual_valid != 0 && h.mtp_position == 0) ||
      (h.has_mtp == 0 && (h.mtp_position != 0 || h.hidden_rows != 0 ||
                          h.mtp_residual_valid != 0))) {
    AssignError(error_msg, "snapshot positions do not fit this session");
    return false;
  }
  if (!EnsureKv(session, h.position, h.mtp_position, error_msg))
    return false;
  // The payload overwrites these rows: never in a page a checkpoint shares.
  if (!UnshareKv(session, false, 0, h.position, 0, 0, h.blocks, 0, error_msg) ||
      !UnshareKv(session, true, 0, h.mtp_position, 0, 0, h.mtp_blocks, 0,
                 error_msg))
    return false;
  if (h.position - h.blocks * h.compress_ratio > session.index_capacity_) {
    AssignError(error_msg, "unpooled indexer rows exceed the ring capacity");
    return false;
  }
  if (h.payload_bytes != payload.size() ||
      WalkSnapshot(h, nullptr,
                   [](void*, std::uint64_t, std::uint64_t, const char*,
                      std::uint64_t, bool, bool) { return true; }) !=
          payload.size()) {
    AssignError(error_msg, "snapshot payload size does not match its header");
    return false;
  }
  qwen::vision::RopeLayout layout;
  layout.images.resize(h.image_count);
  const auto grid_bytes =
      layout.images.size() * sizeof(qwen::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(layout.images.data(),
                payload.data() + payload.size() - grid_bytes, grid_bytes);
  }
  try {
    layout.Validate(session.max_context_);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return false;
  }
  if (!layout.images.empty() &&
      layout.Prefix(h.position) != session.VisionLayout().Prefix(h.position)) {
    AssignError(error_msg,
                "image snapshot layout does not match its prompt attachment");
    return false;
  }
  if (layout.images.empty())
    session.ConfigureVision(nullptr, nullptr, stream_);
  // The session's queued work targets buffers the copies overwrite.
  if (!Check(hipStreamSynchronize(stream_), "restore drain", error_msg)) {
    return false;
  }
  const bool borrowed = deferred && deferred->registry_ == session.snapshots_;
  std::unique_lock<std::mutex> snapshot_lock;
  std::unique_lock<std::mutex> source_lock;
  if (session.snapshots_)
    snapshot_lock =
        std::unique_lock(session.snapshots_->mutex, std::defer_lock);
  if (deferred && !borrowed)
    source_lock = std::unique_lock(deferred->registry_->mutex, std::defer_lock);
  if (snapshot_lock.mutex() && source_lock.mutex())
    std::lock(snapshot_lock, source_lock);
  else if (snapshot_lock.mutex())
    snapshot_lock.lock();
  else if (source_lock.mutex())
    source_lock.lock();
  if (session.snapshots_ && session.snapshots_->failure)
    std::rethrow_exception(session.snapshots_->failure);
  if (deferred && deferred->registry_->failure)
    std::rethrow_exception(deferred->registry_->failure);
  // A same-session restore retains the still-live prefix. Only detached rows
  // are uploaded. Save other checkpoints' overwritten suffixes first.
  std::uint32_t trunk_keep = 0;
  std::uint32_t draft_keep = 0;
  std::uint32_t trunk_blocks = 0;
  std::uint32_t draft_blocks = 0;
  if (borrowed) {
    trunk_keep = h.position;
    draft_keep = h.mtp_position;
    trunk_blocks = h.blocks;
    draft_blocks = h.mtp_blocks;
    for (const auto& region : deferred->regions_) {
      const auto rows =
          static_cast<std::uint32_t>(region.live_bytes / region.row_bytes);
      if (region.pooled) {
        if (region.draft)
          draft_blocks = std::min(draft_blocks, rows);
        else
          trunk_blocks = std::min(trunk_blocks, rows);
      } else {
        if (region.draft)
          draft_keep = std::min(draft_keep, rows);
        else
          trunk_keep = std::min(trunk_keep, rows);
      }
    }
  } else if (deferred) {
    const auto common = SnapshotLineage::Common(
        session.snapshot_lineage_, deferred->lineage_,
        {std::min(session.position_, h.position),
         std::min(session.mtp_.position, h.mtp_position),
         std::min(session.blocks_, h.blocks),
         std::min(session.mtp_.blocks, h.mtp_blocks)});
    trunk_keep = common[0];
    draft_keep = common[1];
    trunk_blocks = common[2];
    draft_blocks = common[3];
  }
  trunk_blocks = h.compress_ratio
                     ? std::min(trunk_blocks, trunk_keep / h.compress_ratio)
                     : 0;
  draft_blocks = h.compress_ratio
                     ? std::min(draft_blocks, draft_keep / h.compress_ratio)
                     : 0;
  auto restored_lineage =
      deferred ? std::make_shared<SnapshotLineage>(
                     deferred->lineage_,
                     SnapshotLineage::Rows{h.position, h.mtp_position, h.blocks,
                                           h.mtp_blocks})
               : nullptr;
  if (session.snapshots_) {
    session.snapshots_->Preserve(trunk_keep, draft_keep, trunk_blocks,
                                 draft_blocks);
  }
  // If restoration fails after a partial write, no provenance may survive.
  session.snapshot_lineage_.reset();
  // Every live state region is overwritten below. Retain only scratch that
  // the restored operation can use; this never allocates new rollback rows.
  // Explicit reset and failed restoration still release all scratch.
  const auto remaining = session.max_context_ - h.position;
  session.TrimRollback(std::min({next_drafts, options_.max_speculative - 1,
                                 remaining ? remaining - 1 : 0}));
  // A borrowed restore may reuse its source slot. Keep recorded graphs, but
  // let unrecorded shapes run eagerly once in the restored request before
  // recording them, just as they would in a fresh execution slot.
  std::erase_if(session.warmed_,
                [&](const auto key) { return !session.graphs_.contains(key); });
  std::unique_ptr<gufo::hip::SnapshotTransfer> fork_transfer;
  const auto upload = [&](void* device, const std::uint8_t* source,
                          std::uint64_t bytes, const char* what,
                          hipMemcpyKind kind = hipMemcpyHostToDevice) {
    if (!session.CheckCancellation(error_msg))
      return false;
    if (deferred) {
      if (!fork_transfer)
        fork_transfer = GetSnapshotAllocator()->Transfer();
      fork_transfer->Enqueue(device, source, bytes, kind);
      return true;
    }
    return Check(hipMemcpy(device, source, bytes, hipMemcpyHostToDevice), what,
                 error_msg);
  };

  if (WalkSnapshot(
          h, &session,
          [&](void* device, std::uint64_t offset, std::uint64_t bytes,
              const char* what, std::uint64_t row_bytes, bool draft,
              bool pooled) {
            const auto original_offset = offset;
            const auto original_bytes = bytes;
            if (deferred && row_bytes != 0) {
              auto rows = draft ? draft_keep : trunk_keep;
              if (pooled)
                rows = draft ? draft_blocks : trunk_blocks;
              const auto skip =
                  std::min(bytes, std::uint64_t{rows} * row_bytes);
              device = static_cast<std::uint8_t*>(device) + skip;
              offset += skip;
              bytes -= skip;
            }
            if (deferred && !borrowed && row_bytes != 0) {
              // Fork directly from the source's still-live prefix.
              // Its detached tail is already present in the payload.
              // Hold both registries until the copy completes so a
              // reset or destruction cannot invalidate either side.
              for (const auto& region : deferred->regions_) {
                if (region.host != payload.data() + original_offset)
                  continue;
                const auto skip = offset - original_offset;
                const auto copied =
                    region.live_bytes > skip
                        ? std::min(bytes, region.live_bytes - skip)
                        : 0;
                if (copied != 0) {
                  if (!session.CheckCancellation(error_msg))
                    return false;
                  if (!fork_transfer)
                    fork_transfer = GetSnapshotAllocator()->Transfer();
                  fork_transfer->Enqueue(
                      device,
                      static_cast<const std::uint8_t*>(region.device) + skip,
                      copied, hipMemcpyDeviceToDevice);
                }
                device = static_cast<std::uint8_t*>(device) + copied;
                offset += copied;
                bytes -= copied;
                break;
              }
            }
            if (bytes == 0)
              return true;
            if (deferred && row_bytes != 0) {
              for (const auto& region : deferred->regions_) {
                if (region.host != payload.data() + original_offset ||
                    region.saved.empty())
                  continue;
                const auto skip = offset - original_offset;
                for (const auto& saved : region.saved) {
                  const auto begin = std::max(skip, saved.offset);
                  const auto end =
                      std::min(original_bytes, saved.offset + saved.bytes);
                  if (begin < end) {
                    if (!session.CheckCancellation(error_msg))
                      return false;
                    if (!fork_transfer)
                      fork_transfer = GetSnapshotAllocator()->Transfer();
                    fork_transfer->Enqueue(
                        static_cast<std::uint8_t*>(device) + begin - skip,
                        saved.chunk->device + begin - saved.offset, end - begin,
                        hipMemcpyDeviceToDevice);
                  }
                }
                return true;
              }
            }
            const auto* source = payload.data() + offset;
            auto kind = hipMemcpyHostToDevice;
            if (deferred && deferred->mutable_storage_ &&
                offset >= deferred->mutable_offset_ &&
                offset + bytes <=
                    deferred->mutable_offset_ + deferred->mutable_bytes_) {
              source = deferred->mutable_device_ + offset -
                       deferred->mutable_offset_;
              kind = hipMemcpyDeviceToDevice;
            } else if (deferred && deferred->extra_storage_ && row_bytes == 0) {
              // The destination may split a ring region differently from the
              // source, so copy every overlapping frozen piece.
              auto* target = static_cast<std::uint8_t*>(device);
              for (const auto& extra : deferred->extras_) {
                const auto begin = std::max(offset, extra.offset);
                const auto end =
                    std::min(offset + bytes, extra.offset + extra.bytes);
                if (begin < end &&
                    !upload(target + (begin - offset),
                            extra.device + (begin - extra.offset), end - begin,
                            what, hipMemcpyDeviceToDevice))
                  return false;
              }
              return true;
            }
            return upload(device, source, bytes, what, kind);
          }) == 0) {
    if (fork_transfer)
      fork_transfer->Finish();
    if (snapshot_lock.owns_lock())
      snapshot_lock.unlock();
    session.Reset();
    return false;
  }
  if (fork_transfer)
    fork_transfer->Finish();
  session.RestoreVisionLayout(layout, stream_);
  session.position_ = h.position;
  session.blocks_ = h.blocks;
  session.mtp_.position = h.mtp_position;
  session.mtp_.blocks = h.mtp_blocks;
  session.mtp_.residual_valid = h.mtp_residual_valid != 0;
  session.snapshot_lineage_ = std::move(restored_lineage);
  if (borrowed)
    for (auto& region : deferred->regions_)
      region.live_bytes = region.bytes;
  session.snapshot_position_ = borrowed ? h.position : trunk_keep;
  session.snapshot_mtp_position_ = borrowed ? h.mtp_position : draft_keep;
  session.spec_base_ = h.position;
  session.spec_tokens_ = 0;
  session.ngram_.prev = h.ngram_prev;
  if (info != nullptr) {
    info->position = h.position;
    info->hidden_rows = h.hidden_rows;
  }
  return true;
}

bool Executor::UnscreenRows(std::string* error) const {
  if (screened_rows_ == 0)
    return true;
  // One launch over every row: each row of the vector route is the same at
  // any width.
  const auto& head = model_->output();
  if (qwen4exp_mmq_q8_0p_dense_vec_preq(
          head.data, screened_inputs_, s_.logits, static_cast<int>(head.rows),
          static_cast<int>(screened_rows_), static_cast<int>(head.cols),
          stream_) != 0) {
    AssignError(error, "Q8_0 GEMV failed");
    return false;
  }
  screened_rows_ = 0;
  screened_inputs_ = nullptr;
  return true;
}

bool Executor::FullHeadRow(const Session& session, std::uint64_t pass,
                           std::uint32_t row, std::span<float> logits,
                           std::string* error_msg) const {
  const auto& head = model_->output();
  if (pass == 0 || session.screen_pass_ != pass || row >= kScreenRows ||
      session.screen_inputs_ == nullptr || screen_row_ == nullptr ||
      logits.size() != head.rows) {
    AssignError(error_msg, "screened logits are no longer recoverable");
    return false;
  }
  // The session's pass has completed. Cache captures read parked sessions
  // beside other sessions' passes, which may be recording a graph on the
  // execution stream: run beside it, one row at a time.
  const std::lock_guard lock(screen_row_mutex_);
  const std::size_t stride =
      qwen4exp_mmq_q8_1_bytes(1, static_cast<int>(head.cols));
  if (qwen4exp_mmq_q8_0p_dense_vec_preq(
          head.data,
          static_cast<const std::uint8_t*>(session.screen_inputs_) +
              row * stride,
          screen_row_, static_cast<int>(head.rows), 1,
          static_cast<int>(head.cols), beside_stream_) != 0) {
    AssignError(error_msg, "Q8_0 GEMV failed");
    return false;
  }
  const bool copied =
      Check(hipMemcpyAsync(logits.data(), screen_row_, logits.size_bytes(),
                           hipMemcpyDeviceToHost, beside_stream_),
            "full head row download", error_msg);
  const bool done =
      Check(hipStreamSynchronize(beside_stream_), "full head row", error_msg);
  return copied && done;
}

bool Executor::ReadVerificationRows(std::uint32_t row, std::span<float> logits,
                                    std::string* error_msg) const {
  const auto vocab = config().vocab_size;
  // A drafterless session's grammar verification has up to max_verify rows.
  const auto rows = std::max(options_.max_verify, wide_rows_);
  if (row >= rows || logits.empty() || logits.size() % vocab != 0 ||
      logits.size() / vocab > rows - row) {
    AssignError(error_msg, "invalid verification row");
    return false;
  }
  if (!UnscreenRows(error_msg))
    return false;
  return Check(hipMemcpyAsync(logits.data(), VerificationLogits() + row * vocab,
                              logits.size_bytes(), hipMemcpyDeviceToHost,
                              stream_),
               "constrained verification row download", error_msg) &&
         Drained("constrained verification", error_msg);
}

bool Executor::GreedyMtpPredictions(std::span<ArgmaxCandidate> predictions,
                                    const sampling::SamplerState& sampler,
                                    std::span<const std::int32_t> drafts,
                                    std::string* error_msg,
                                    bool next_anchor) const {
  const auto rows = predictions.size();
  if (next_anchor &&
      (rows > 3 || !sampler.config().can_use_unmodified_argmax())) {
    AssignError(error_msg, "invalid greedy frontier selection");
    return false;
  }
  if (rows > 7 && rows < wide_rows_ && drafts.size() == rows &&
      selected_logits_ != nullptr) {
    // A wide copy verification: rows of at most seven at a time, each with
    // the penalty history of the drafts before it.
    const float* logits = selected_logits_;
    auto tentative = sampler.WithoutConstraint();
    bool ok = true;
    for (std::size_t first = 0; ok && first < rows; first += 7) {
      const auto count = std::min<std::size_t>(7, rows - first);
      selected_logits_ = logits + first * config().vocab_size;
      ok = GreedyMtpPredictions(predictions.subspan(first, count), tentative,
                                drafts.subspan(first, count), error_msg);
      for (std::size_t i = first; ok && i < first + count; ++i)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[i]));
    }
    selected_logits_ = logits;
    return ok;
  }
  if (rows == 0 || rows > options_.max_logit_rows || rows > 7 ||
      drafts.size() + next_anchor != rows || s_.mtp_ids == nullptr) {
    AssignError(error_msg, "invalid greedy MTP verification request");
    return false;
  }
  // Proposal selection has finished. Its two ID buffers and argmax scratch
  // can be reused until the next draft head overwrites them.
  const auto vocab = config().vocab_size;
  // Keep the host upload alive until the final stream synchronization. This
  // workspace is shared, never part of a session or its persistent snapshot.
  std::vector<sampling::TokenPenalty> penalties;
  if (sampler.config().penalties_enabled()) {
    penalties.reserve(rows * (sampler.penalties().size() + rows));
    // Drafts may violate the target grammar. Only their conditional penalty
    // history is needed here; FinishDecode checks each winner's grammar.
    auto tentative = sampler.WithoutConstraint();
    GreedyPenaltyRows batch{};
    for (std::size_t row = 0; row < rows; ++row) {
      const auto counts = tentative.penalties();
      penalties.insert(penalties.end(), counts.begin(), counts.end());
      batch.offsets[row + 1] = static_cast<std::uint32_t>(penalties.size());
      if (row + 1 < rows)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[row]));
    }
    if (penalties.size() > verification_penalty_capacity_) {
      const auto capacity =
          std::max(penalties.size(), 2 * verification_penalty_capacity_);
      sampling::TokenPenalty* allocated = nullptr;
      if (!Check(hip::AllocateDevice(&allocated, capacity * sizeof(*allocated)),
                 "verification penalty allocation", error_msg))
        return false;
      (void)hipFree(verification_penalties_);
      verification_penalties_ = allocated;
      verification_penalty_capacity_ = capacity;
    }
    batch.penalties = verification_penalties_;
    if (!penalties.empty() &&
        !Check(hipMemcpyAsync(verification_penalties_, penalties.data(),
                              penalties.size() * sizeof(penalties.front()),
                              hipMemcpyHostToDevice, stream_),
               "verification penalty upload", error_msg))
      return false;
    const auto& config = sampler.config();
    PenalizedArgmax(
        VerificationLogits(), batch, config.repeat_penalty,
        config.frequency_penalty, config.presence_penalty,
        reinterpret_cast<PenaltyArgmaxCandidate*>(s_.mtp_scratch_ids),
        s_.mtp_argmax, rows, vocab, stream_);
  } else {
    gufo::hip::LaunchBatchedGPUArgmax(
        VerificationLogits(), s_.mtp_ids, rows, vocab,
        {reinterpret_cast<float*>(s_.mtp_scratch_ids),
         MtpCandidateWorkspaceSize(vocab)},
        stream_);
    // On unified memory the gather can publish the winners directly. The
    // stream drain makes the shared result visible before its next reuse.
    const bool direct = greedy_mapped_ != nullptr && !capturing_;
    GatherArgmaxCandidates(VerificationLogits(), s_.mtp_ids,
                           direct ? greedy_mapped_ : s_.mtp_argmax,
                           static_cast<std::uint32_t>(rows), vocab, stream_);
    if (direct) {
      if (!Drained("greedy MTP verification", error_msg))
        return false;
      std::copy_n(greedy_host_, rows, predictions.data());
      return true;
    }
  }
  const bool copied = Check(
      hipMemcpyAsync(predictions.data(), s_.mtp_argmax,
                     predictions.size_bytes(), hipMemcpyDeviceToHost, stream_),
      "greedy MTP predictions download", error_msg);
  // Drain even after a failed download before releasing the upload source.
  const bool completed = Drained("greedy MTP verification", error_msg);
  return copied && completed;
}

bool Executor::CanCompactWideVerification(const sampling::SamplerState& sampler,
                                          std::size_t rows) {
  return CanCompactMtpVerification(sampler) &&
         sampler.penalties().size() + rows + 8 <= kCompactPenaltyLimit;
}

bool Executor::CanCompactMtpVerification(
    const sampling::SamplerState& sampler) {
  const auto& config = sampler.config();
  return config.uses_random_sampling() && config.top_k > 0 &&
         std::size_t(config.top_k) <= kMtpCandidates &&
         config.min_keep <= kMtpCandidates &&
         sampler.penalties().size() + 8 <= kCompactPenaltyLimit &&
         !sampler.ForcedToken();
}

bool Executor::SampledMtpCandidates(
    std::span<std::span<const sampling::LogitCandidate>> output,
    const sampling::SamplerState& sampler, std::span<const std::int32_t> drafts,
    std::string* error_msg) const {
  const auto rows = output.size();
  if (rows > 7 && rows < wide_rows_ && drafts.size() == rows &&
      selected_logits_ != nullptr &&
      CanCompactWideVerification(sampler, rows)) {
    // A wide copy verification: rows of at most seven at a time, each with
    // the penalty history of the drafts before it, kept beyond the next
    // piece's download.
    const float* logits = selected_logits_;
    auto tentative = sampler.WithoutConstraint();
    wide_candidates_.resize(std::max(wide_candidates_.size(), rows));
    bool ok = true;
    for (std::size_t first = 0; ok && first < rows; first += 7) {
      const auto count = std::min<std::size_t>(7, rows - first);
      std::array<std::span<const sampling::LogitCandidate>, 7> piece{};
      selected_logits_ = logits + first * config().vocab_size;
      ok = SampledMtpCandidates(std::span(piece).first(count), tentative,
                                drafts.subspan(first, count), error_msg);
      for (std::size_t i = 0; ok && i < count; ++i) {
        auto& kept = wide_candidates_[first + i];
        kept.assign(piece[i].begin(), piece[i].end());
        output[first + i] = kept;
        tentative.Accept(static_cast<sampling::TokenId>(drafts[first + i]));
      }
    }
    selected_logits_ = logits;
    return ok;
  }
  if (rows == 0 || rows > 7 || rows >= options_.max_speculative ||
      rows != drafts.size() || verification_ids_ == nullptr ||
      !CanCompactMtpVerification(sampler)) {
    AssignError(error_msg, "invalid compact MTP verification request");
    return false;
  }
  auto& penalties = verification_penalty_host_;
  penalties.clear();
  GreedyPenaltyRows batch{};
  std::uint32_t mask_stride = 0;
  std::uint32_t mask_active = 0;
  if (sampler.HasConstraint() && verification_allowed_masks_ != nullptr &&
      verification_allowed_masks_host_ != nullptr) {
    mask_stride = (config().vocab_size + 31U) / 32U;
    auto tentative = sampler;
    bool constraint_alive = true;
    std::uint32_t active_rows = 0;
    for (std::size_t row = 0; row < rows; ++row) {
      const auto counts = tentative.penalties();
      penalties.insert(penalties.end(), counts.begin(), counts.end());
      batch.offsets[row + 1] = penalties.size();
      if (constraint_alive && !tentative.ForcedToken()) {
        if (const auto bm = tentative.CachedConstraintBitmask();
            bm && bm->restricts) {
          auto* dst = verification_allowed_masks_host_ + row * mask_stride;
          const auto copy_words =
              std::min<std::size_t>(bm->words.size(), mask_stride);
          std::memcpy(dst, bm->words.data(),
                      copy_words * sizeof(std::uint32_t));
          if (copy_words < mask_stride) {
            std::memset(dst + copy_words, 0,
                        (mask_stride - copy_words) * sizeof(std::uint32_t));
          }
          mask_active |= (std::uint32_t{1} << row);
          active_rows = static_cast<std::uint32_t>(row + 1);
        }
      }
      if (row + 1 < rows) {
        const auto draft = static_cast<sampling::TokenId>(drafts[row]);
        if (constraint_alive) {
          if (tentative.AllowsToken(draft)) {
            tentative.Accept(draft);
          } else {
            constraint_alive = false;
            tentative = tentative.WithoutConstraint();
            tentative.Accept(draft);
          }
        } else {
          tentative.Accept(draft);
        }
      }
    }
    if (mask_active != 0 &&
        !Check(
            hipMemcpyAsync(
                verification_allowed_masks_, verification_allowed_masks_host_,
                std::size_t{active_rows} * mask_stride * sizeof(std::uint32_t),
                hipMemcpyHostToDevice, stream_),
            "verification constraint bitmask", error_msg))
      return false;
  } else {
    auto tentative = sampler.WithoutConstraint();
    for (std::size_t row = 0; row < rows; ++row) {
      const auto counts = tentative.penalties();
      penalties.insert(penalties.end(), counts.begin(), counts.end());
      batch.offsets[row + 1] = penalties.size();
      if (row + 1 < rows)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[row]));
    }
  }
  batch.penalties = verification_penalties_;
  if (!penalties.empty() &&
      !Check(hipMemcpyAsync(verification_penalties_, penalties.data(),
                            penalties.size() * sizeof(penalties[0]),
                            hipMemcpyHostToDevice, stream_),
             "compact verification penalties", error_msg))
    return false;
  VerificationCandidates(VerificationLogits(), batch, verification_ids_,
                         verification_scratch_ids_, verification_candidates_,
                         rows, config().vocab_size, stream_,
                         mask_active ? verification_allowed_masks_ : nullptr,
                         mask_stride, mask_active);
  const auto count = rows * kMtpCandidates + penalties.size();
  const bool copied = Check(
      hipMemcpyAsync(verification_candidates_host_, verification_candidates_,
                     count * sizeof(sampling::LogitCandidate),
                     hipMemcpyDeviceToHost, stream_),
      "compact verification candidates", error_msg);
  const bool completed = Drained("compact verification", error_msg);
  if (!copied || !completed)
    return false;
  for (std::size_t row = 0; row < rows; ++row)
    output[row] = {
        verification_candidates_host_ + row * kMtpCandidates +
            batch.offsets[row],
        kMtpCandidates + batch.offsets[row + 1] - batch.offsets[row]};
  return true;
}

bool Executor::MtpForward(Session& session,
                          std::span<const std::int32_t> tokens,
                          std::int32_t hidden_row, MtpOutput output,
                          std::string* error_msg,
                          const float* hidden_source) const {
  DropReadyQ8();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (session.owner_ != this ||
      std::any_of(tokens.begin(), tokens.end(), [&](auto t) {
        return t < 0 || static_cast<std::uint32_t>(t) >= config().vocab_size;
      })) {
    AssignError(error_msg, "invalid MTP session or token");
    return false;
  }
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!session.mtp_enabled_) {
    AssignError(error_msg, "no MTP block loaded");
    return false;
  }

  if (n == 0 || n > scratch_rows_ || (hidden_row < 0 && n != 1) ||
      (hidden_row >= 0 &&
       static_cast<std::uint32_t>(hidden_row) + n >
           (hidden_source
                ? scratch_rows_
                : std::max(options_.max_speculative, max_copy_rows())))) {
    AssignError(error_msg, "MTP batch outside the kept hidden rows");
    return false;
  }
  if (output.trace != nullptr &&
      !output.trace->Valid(config().hidden_size, config().HcDim())) {
    AssignError(error_msg, "invalid MTP trace destinations");
    return false;
  }
  if ((hidden_row < 0 && !session.mtp_.residual_valid) ||
      (output.kv_only &&
       (hidden_row < 0 || output.token != nullptr ||
        output.candidates != nullptr || output.trace != nullptr))) {
    AssignError(error_msg, "MTP residual requires a full known-hidden forward");
    return false;
  }
  const std::uint32_t pos = session.mtp_.position;
  if (pos + n > session.max_context_) {
    AssignError(error_msg, "MTP context is full");
    return false;
  }
  if (!EnsureKv(session, session.position_, pos + n, error_msg))
    return false;
  if (session.continuation_hooks_)
    session.continuation_hooks_->BeforeWrite(
        true, pos, pos + n, session.mtp_.blocks,
        config().compress_ratio > 0 ? (pos + n) / config().compress_ratio
                                    : session.mtp_.blocks);
  session.PreserveSnapshots(session.position_, session.mtp_.position);
  ++session.mutation_epoch_;
  session.mtp_.residual_valid = false;
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  control_host_->position = session.position_;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = pos;
  control_host_->hidden_row = hidden_row;
  control_host_->gdn_keep = 0;
  control_host_->mtp_blocks = session.mtp_.blocks;
  const auto& c = config();
  const bool sparse = pos + n > c.indexer_top_k;
  const auto complete = (pos + n) / c.compress_ratio;
  const auto pool = complete - session.mtp_.blocks;
  const auto graph_pool = n / c.compress_ratio + 1;
  const bool graph = output.trace == nullptr && hidden_source == nullptr &&
                     n <= kVecBatch && pool <= graph_pool &&
                     pos + 1 >= session.VisionLayout().PrefixLength();
  // Captured graphs bake in the head; key on the one this draft reads and on
  // the draft table's extension groups (at most 16, bits 48-63).
  const bool subset = UseDraftSubset(session, output.draft_subset) &&
                      (output.token != nullptr || output.candidates != nullptr);
  const std::uint32_t extension = subset ? session.mtp_.draft_extension : 0;
  const std::uint64_t key =
      static_cast<std::uint64_t>(n) |
      (static_cast<std::uint64_t>(hidden_row < 0) << 32) |
      (std::uint64_t{1} << 40) |
      (std::uint64_t{output.token != nullptr} << 41) |
      (std::uint64_t{output.candidates != nullptr} << 43) |
      (std::uint64_t{sparse} << 44) | (std::uint64_t{output.kv_only} << 45) |
      (std::uint64_t{subset} << 46) | (std::uint64_t{extension} << 48);
  // One predictor layer per token. On Halo, recording a separate graph
  // for every catch-up width, head and extension costs more than issuing
  // these short passes directly, even with repeated recursive drafts.
  const bool direct_token = halo_mtp_ && default_stages_ && !session.lora_ &&
                            c.hidden_size == 2048 && output.token &&
                            !output.candidates;
  // Only eager, single-row drafts may bind a token-specific address. Never
  // capture a hit, or reuse a row across session changes or resets.
  float* embedding = s_.mtp_eproj;
  std::int32_t* tag = nullptr;
  bool reuse = false;
  if (direct_token && mtp_embeddings_ && n == 1 && !prefill_phase &&
      !pass_lora_ && !hidden_source && !output.trace) {
    if (!session.projection_epoch_ ||
        session.projection_epoch_ != projection_epoch_) {
      mtp_embedding_ids_.fill(-1);
      session.projection_epoch_ = ++projection_epoch_;
    }
    const auto slot = tokens.front() % mtp_embedding_ids_.size();
    embedding = mtp_embeddings_ + slot * c.hidden_size;
    tag = &mtp_embedding_ids_[slot];
    reuse = *tag == tokens.front();
    if (!reuse)
      *tag = -1;  // A failed pass may already have overwritten this slot.
  }
  const auto body = [&] {
    return MtpBody(session, n, pos, output.token != nullptr,
                   output.candidates != nullptr, error_msg,
                   graph ? graph_pool : pool, hidden_source, output.trace,
                   output.kv_only, subset, embedding, reuse);
  };
  PinnedInputGuard pinned_inputs{this, stream_};
  if (!Run(session, key, graph && !direct_token, body, error_msg, true,
           !direct_token))
    return false;
  pinned_inputs.completed = true;
  if (tag && !reuse)
    *tag = tokens.front();
  if (output.token != nullptr) {
    *output.token = mtp_token_host_[0];
    if (output.confidence != nullptr)
      *output.confidence = std::bit_cast<float>(mtp_token_host_[1]);
  }
  if (output.candidates != nullptr) {
    *output.candidates = *mtp_candidates_host_;
  }
  session.mtp_.position = pos + n;
  session.mtp_.residual_valid = !output.kv_only;
  session.mtp_.blocks = complete;
  return true;
}

bool Executor::MtpBody(Session& session, std::uint32_t n, std::uint32_t pos,
                       bool token, bool candidates, std::string* error_msg,
                       std::uint32_t pool_grid, const float* hidden_source,
                       MtpTrace* trace, bool kv_only, bool draft_subset,
                       float* embedding, bool reuse_embedding) const {
  UseYarn(session);
  const Config& c = config();
  const DeviceLayer& l = model_->mtp();
  const std::uint32_t hc_dim = c.HcDim();
  const std::size_t final_row = static_cast<std::size_t>(n - 1) * hc_dim;
  const auto copy_trace = [&](const float* source,
                              std::span<float> destination) {
    return destination.empty() ||
           Check(hipMemcpyAsync(destination.data(), source,
                                destination.size_bytes(), hipMemcpyDeviceToHost,
                                stream_),
                 "MTP trace download", error_msg);
  };
  if (!Check(hipMemcpyAsync(session.control_, control_host_,
                            sizeof(Session::Control), hipMemcpyHostToDevice,
                            stream_),
             "control upload", error_msg) ||
      !Check(hipMemcpyAsync(s_.tokens, tokens_host_, n * sizeof(std::int32_t),
                            hipMemcpyHostToDevice, stream_),
             "token upload", error_msg)) {
    return false;
  }
  if (!reuse_embedding) {
    // MTP embeds shifted token IDs. Visual information arrives in the trunk
    // hidden stream; image embeddings belong only to the target input.
    EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
                s_.tokens, s_.mtp_embd, n, c.hidden_size, 1, stream_);
    RmsNormRows(s_.mtp_embd, l.nextn_enorm.f32(), s_.mtp_embd, n, c.hidden_size,
                1, c.rms_eps, stream_);
  }
  // The hidden input: kept trunk rows from `hidden_row`, or the block's
  // own carried residual.
  // Unlike the HC mixers, this norm spans the complete HC * H row. A graph
  // must read the device index on every replay, not freeze the capture index.
  if (halo_mtp_ && hc_dim == kMtpHiddenNormDim && !hidden_source &&
      n <= kVecBatch) {
    MtpHiddenNorm(session.mtp_.target_hidden, session.mtp_.h,
                  &session.control_->hidden_row, l.nextn_hnorm.f32(), s_.mtp_h,
                  n, c.rms_eps, stream_);
  } else {
    const float* hidden = s_.mtp_h;
    if (hidden_source && control_host_->hidden_row >= 0) {
      // Eager catch-up can normalize the trunk rows directly.
      hidden = hidden_source +
               static_cast<std::size_t>(control_host_->hidden_row) * hc_dim;
    } else {
      MtpHidden(hidden_source ? hidden_source : session.mtp_.target_hidden,
                session.mtp_.h, &session.control_->hidden_row, s_.mtp_h, n,
                hc_dim, stream_);
    }
    RmsNormRows(hidden, l.nextn_hnorm.f32(), s_.mtp_h, n, hc_dim, 1, c.rms_eps,
                stream_);
  }
  if (trace && !copy_trace(s_.mtp_h + final_row, trace->normalized_hidden))
    return false;
  // These projections determine persistent draft KV. Use the same row-wise
  // activation quantization and reduction for prompt chunks and decode;
  // changing between F16 GEMM and Q8 GEMV changes sampled replay after reuse.
  if ((!reuse_embedding && !DenseBatch(l.nextn_fc_embedding, s_.mtp_embd,
                                       embedding, n, error_msg)) ||
      !DenseBatch(l.nextn_fc_hidden, s_.mtp_h, s_.mtp_res, n * c.hc_count,
                  error_msg)) {
    return false;
  }
  MtpAddEmbedding(embedding, s_.mtp_res, n, c.hidden_size, c.hc_count, stream_);
  if (trace && !copy_trace(s_.mtp_res + final_row, trace->fused))
    return false;
  Session::AttentionState attn;
  attn.rope = session.vision_input_.rope();
  attn.k_cache = session.mtp_.k_cache;
  attn.v_cache = session.mtp_.v_cache;
  attn.index_k = session.mtp_.index_k;
  attn.block_k = session.mtp_.block_k;
  // The draft block's attention runs at its own position.
  // Catch-up exports KV for every row but only carries its final residual.
  // Preserve that row's original query tile; earlier attention results
  // never contribute to the carried state.
  const bool last_only =
      !token && !candidates && n > 32 && control_host_->hidden_row >= 0;
  // Keep the final 128-column tile (and its predecessor for short tails).
  // At least 96 rows retain the wide mixer/projection arithmetic. Attention
  // still writes every KV/indexer row before the scratch view is narrowed.
  // Short catch-up also carries only its final row. Keep two rows so the
  // router and projections retain their multi-row arithmetic; the single
  // row route has a different floating-point reduction.
  const auto skipped =
      control_host_->hidden_row >= 0 && n > 2 && n <= kVecBatch
          ? n - 2
          : (last_only && n >= 224 ? (n - 96) / 128 * 128 : 0U);
  const bool cache_only = kv_only && !l.attn_qkv.empty();
  if (!HcMixBatch(l.hc_attn, s_.mtp_res, false, s_.mixed,
                  cache_only ? nullptr : s_.inject, n, error_msg)) {
    return false;
  }
  if (cache_only) {
    // Known trunk rows replace the predictor residual on the next forward.
    // Only K/V and pooled indexer keys survive this catch-up. Slice the
    // packed Q/gate/K/V weight without copying or changing its arithmetic.
    const MixerHeads& heads = l.heads;
    auto kv = l.attn_qkv;
    const TensorRef layout{.type = kv.type, .cols = kv.cols};
    kv.data = static_cast<std::uint8_t*>(kv.data) +
              std::size_t{2} * heads.AttentionQDim() * layout.RowBytes();
    kv.rows = 2 * heads.AttentionKvDim();
    // The 12.25-bit copy holds the packed rows from Q: the slice takes its
    // F16 rows.
    kv.c12 = nullptr;
    kv.c12_side = nullptr;
    if (!DenseBatch(kv, s_.mixed, s_.qg, n, error_msg) ||
        !PrepareAttention(s_.qg, kv.rows, nullptr, l.attn_k_norm.f32(), nullptr,
                          nullptr, attn.k_cache, attn.v_cache, n, 0,
                          heads.attn_kv, heads.attn_dim, c.rotary_dim,
                          &session.control_->mtp_position, c.rope_theta,
                          c.rms_eps, stream_, attn.rope, false, yarn_)) {
      AssignError(error_msg, "MTP cache projection failed");
      return false;
    }
    const auto capacity =
        IndexerCapacity(c, options_.max_batch, session.max_context_);
    if (!DenseBatch(l.indexer_k, s_.mixed, s_.ik, n, error_msg))
      return false;
    StoreRows(s_.ik, attn.index_k, n, c.indexer_head_dim,
              &session.control_->mtp_position, capacity, stream_);
    PoolIndexerBlocks(
        attn.index_k, l.indexer_k_norm.f32(), attn.block_k,
        &session.control_->mtp_blocks, &session.control_->mtp_position, n,
        pool_grid, c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
        c.rope_theta, c.rms_eps, capacity, stream_, attn.rope, yarn_);
    return true;
  }
  if (!l.attn_qkv.empty()) {
    if (!DenseBatch(l.attn_qkv, s_.mixed, s_.qg, n, error_msg))
      return false;
  } else if (!DenseBatch(l.attn_q, s_.mixed, s_.qg, n, error_msg) ||
             !DenseBatch(l.attn_k, s_.mixed, s_.k, n, error_msg) ||
             !DenseBatch(l.attn_v, s_.mixed, s_.v, n, error_msg)) {
    return false;
  }
  if (!Attention(l, attn, s_.mixed, s_.block_out, n,
                 &session.control_->mtp_position, &session.control_->mtp_blocks,
                 pos, pool_grid, session.max_context_,
                 pos + n > c.indexer_top_k, error_msg, last_only, true,
                 skipped == 0)) {
    return false;
  }
  struct RestoreScratch {
    const Executor* executor;
    Scratch scratch;
    bool changed;
    ~RestoreScratch() {
      if (changed)
        executor->UseScratch(scratch);
    }
  } restore{this, s_, skipped != 0};
  const auto tail_rows = n - skipped;
  const auto tail_last = static_cast<std::size_t>(tail_rows - 1) * hc_dim;
  if (skipped != 0) {
    auto tail = RowScratch(s_, skipped);
    // Keep the producer's inject stride: it may use vectorized partials or
    // a single quantized projection rather than RowScratch's scalar layout.
    tail.inject = s_.inject + static_cast<std::size_t>(skipped) * c.hc_count *
                                  inject_parts_;
    UseScratch(tail);
    if (!Dense(l.attn_out, s_.ctx, s_.block_out, tail_rows, error_msg))
      return false;
  }
  // A trace reads the residual before the mixer.
  Combine(s_.mtp_res, l.hc_ffn.norm.f32(), tail_rows, nullptr,
          trace == nullptr ? &l.hc_ffn : nullptr);
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->attention))
    return false;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!HcMix(l.hc_ffn, s_.mtp_res, true, s_.mixed, s_.inject, tail_rows,
             error_msg) ||
      (trace && !copy_trace(s_.mixed + static_cast<std::size_t>(tail_rows - 1) *
                                           c.hidden_size,
                            trace->ffn_input))) {
    return false;
  }
  // Only the last row feeds the predictor. Keep both rows for the router
  // and shared expert; the Q5_K routed projection rounds identically on
  // one row. Other formats still use the two-row padding below.
  const bool final_experts =
      halo_mtp_ && default_stages_ && token && !hidden_source && !trace &&
      n <= kVecBatch && tail_rows == 2 && c.hidden_size == 2048 &&
      c.num_experts_used == 8 && l.ffn_gate_exps.rows == 512 &&
      l.ffn_gate_exps.type == GgmlType::kQ5_K &&
      l.ffn_down_exps.type == GgmlType::kQ5_K && FusedDownInput(l);
  if (!final_experts && skipped != 0 && tail_rows == 2 &&
      !Check(hipMemcpyAsync(s_.mixed, s_.mixed + c.hidden_size,
                            c.hidden_size * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             "MTP tail padding", error_msg)) {
    return false;
  }
  // The discarded padding row shares the final row's routed experts, so
  // preserving multi-row arithmetic does not reread another expert set.
  if (!Moe(l, s_.mixed, s_.block_out, tail_rows, error_msg,
           last_only || final_experts)) {
    return false;
  }
  Combine(s_.mtp_res, nullptr, tail_rows);
  if (trace &&
      !copy_trace(s_.block_out +
                      static_cast<std::size_t>(tail_rows - 1) * c.hidden_size,
                  trace->ffn_output))
    return false;
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->hidden))
    return false;
  if (trace && !trace->head.empty()) {
    if (!HcMix(l.nextn_head, s_.mtp_res + tail_last, false, s_.mixed, nullptr,
               1, error_msg) ||
        !copy_trace(s_.mixed, trace->head))
      return false;
  }
  const float* last = s_.mtp_res + tail_last;
  if (!Check(hipMemcpyAsync(session.mtp_.h, last, hc_dim * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             "MTP hidden carry", error_msg)) {
    return false;
  }
  return (!token && !candidates) ||
         MtpHead(l.nextn_head, last, token, candidates,
                 draft_subset ? &session : nullptr, error_msg);
}

}  // namespace gufo::models::qwen4exp::rocm
