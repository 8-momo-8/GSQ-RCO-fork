#include "src/models/nemochonk/runner.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <gufo/ext/cache.hpp>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/prompt_lookup.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/sha256.hpp>
#include <gufo/ext/text.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/nemochonk/runtime/engine.hpp"
#include "src/models/nemochonk/runtime/mtp_sampling.hpp"
#include "src/models/nemochonk/text/tool_dialect.hpp"
#include "src/models/nemochonk/vision/encoder.hpp"
#include "src/models/nemochonk/vision/image.hpp"

namespace gufo::models::nemochonk {
namespace {

using ext::TextDecodeSelection;
using ext::TextDecodeStep;
using ext::TextRunnerToken;

class SettledSignal final : public cache::CompletionSignal {
public:
  explicit SettledSignal(bool ok) : ok_(ok) {}
  [[nodiscard]] bool Ready() const noexcept override { return true; }
  [[nodiscard]] cache::TransferResult Wait() noexcept override {
    return ok_ ? cache::TransferResult::kSucceeded
               : cache::TransferResult::kFailed;
  }

private:
  bool ok_;
};

cache::Completion Done(bool ok) {
  return cache::Completion(std::make_unique<SettledSignal>(ok));
}

class NullStream final : public cache::Stream {
public:
  [[nodiscard]] cache::TransferResult Synchronize() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};

struct NativeSlot final : cache::Slot {
  std::unique_ptr<NemoSession> owned_session;
  std::size_t position{0};
  NemoSession* session{nullptr};
  bool restore_ok{true};
  std::shared_ptr<const ext::TextPromptContext> prompt_context;

  [[nodiscard]] bool IsValid() const noexcept override { return true; }
};

constexpr ext::TextRunnerToken kImageToken = 10;
constexpr ext::TextRunnerToken kImageBreakToken = 12;
constexpr ext::TextRunnerToken kImageEndToken = 13;

struct NemoCopyBackoff {
  int skip{0};
  int penalty{0};
  [[nodiscard]] bool Copy() {
    if (skip > 0) {
      --skip;
      return false;
    }
    return true;
  }
  void Observe(int proposed, int accepted) {
    if (2 * accepted < proposed) {
      penalty = std::clamp(penalty ? 2 * penalty : 4, 4, 64);
      skip = penalty;
    } else {
      penalty = 0;
    }
  }
};

struct NemoImageEntry {
  std::unique_ptr<native_vision::PreparedImage> prepared;
  std::size_t first_token{0};
  std::size_t n_tokens{0};
  std::string digest;
  mutable std::mutex encode_mutex;
  mutable std::vector<float> rows;
};

struct NemoPromptContext final : ext::TextPromptContext {
  std::vector<std::unique_ptr<NemoImageEntry>> images;
};

class NativeAdapter final : public cache::Adapter {
public:
  static constexpr cache::ComponentId kStateId{1};

  NativeAdapter(std::shared_ptr<NemoModel> model, std::size_t state_bytes,
                std::string identity, std::uint32_t max_context, bool use_mtp)
      : model_(std::move(model)),
        state_bytes_(state_bytes),
        identity_(std::move(identity)),
        max_context_(max_context),
        use_mtp_(use_mtp) {
    component_ = cache::ComponentDescriptor{
        .id = kStateId,
        .layout_version = 1,
        .kind = cache::ComponentKind::kPrivateState,
        .row_bytes = 0,
        .rows_per_chunk = 0,
        .state_bytes = state_bytes_,
        .window_rows = 0,
    };
    descriptors_.push_back(component_);
  }

  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = false};
  }

  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override {
    return descriptors_;
  }

  [[nodiscard]] cache::Identity CompatibilityIdentity() const override {
    return cache::Identity(identity_.begin(), identity_.end());
  }

  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override {
    auto slot = std::make_unique<NativeSlot>();
    std::string error;
    slot->owned_session = model_->CreateSession(max_context_, use_mtp_, &error);
    if (!slot->owned_session)
      throw std::runtime_error("failed to create NemoChonk cache session: " +
                               error);
    slot->session = slot->owned_session.get();
    return slot;
  }

  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    const auto& native = dynamic_cast<const NativeSlot&>(slot);
    return {{.id = kStateId, .valid_rows = native.position}};
  }

  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override {
    if (first >= end)
      return {};
    std::vector<cache::Rows> boundaries;
    for (cache::Rows at = first + model_->PrefillBatch(); at < end;
         at += model_->PrefillBatch()) {
      boundaries.push_back(at);
    }
    boundaries.push_back(end);
    return boundaries;
  }

  void BeginRestore(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override {
    auto& native = dynamic_cast<NativeSlot&>(slot);
    native.position = positions.empty() ? 0 : positions.front().valid_rows;
    native.restore_ok = false;
    native.prompt_context.reset();
  }

  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot& slot,
                                                 cache::ComponentId id,
                                                 std::span<std::byte> dst,
                                                 cache::Stream&) override {
    const auto& native = dynamic_cast<const NativeSlot&>(slot);
    if (id != kStateId || native.session == nullptr ||
        dst.size() < state_bytes_) {
      return Done(false);
    }
    std::vector<std::uint8_t> bytes;
    std::string error;
    if (!native.session->SaveSnapshot(&bytes, &error) ||
        bytes.size() > dst.size()) {
      return Done(false);
    }
    std::memcpy(dst.data(), bytes.data(), bytes.size());
    return Done(true);
  }

  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot&,
                                              cache::ComponentId, cache::Rows,
                                              cache::Rows, std::span<std::byte>,
                                              cache::Stream&) override {
    return Done(false);
  }

  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows, cache::Rows,
                                             std::span<const std::byte>,
                                             cache::Stream&) override {
    return Done(false);
  }

  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot& slot,
                                              cache::ComponentId id,
                                              std::span<const std::byte> src,
                                              cache::Stream&) override {
    auto& native = dynamic_cast<NativeSlot&>(slot);
    if (id != kStateId || native.session == nullptr || src.size() < 8) {
      return Done(false);
    }
    std::string error;
    if (!native.session->LoadSnapshot(
            std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(src.data()), src.size()),
            &error)) {
      return Done(false);
    }
    native.position = native.session->Position();
    native.restore_ok = true;
    return Done(true);
  }

  [[nodiscard]] bool Validate(
      cache::Slot& slot, std::span<const cache::ComponentPosition>) override {
    return dynamic_cast<NativeSlot&>(slot).restore_ok;
  }

  [[nodiscard]] bool Invalidate(cache::Slot& slot) noexcept override {
    auto& native = dynamic_cast<NativeSlot&>(slot);
    native.position = 0;
    native.restore_ok = true;
    native.prompt_context.reset();
    if (native.session != nullptr) {
      std::string error;
      (void)native.session->Reset(&error);
    }
    return true;
  }

private:
  std::shared_ptr<NemoModel> model_;
  std::size_t state_bytes_{0};
  std::string identity_;
  std::uint32_t max_context_{0};
  bool use_mtp_{false};
  cache::ComponentDescriptor component_{};
  std::vector<cache::ComponentDescriptor> descriptors_;
};

struct NemoChonkState final : ext::TextRunnerState {
  std::shared_ptr<NemoModel> model;
  NemoSession* session{nullptr};
  NativeSlot* slot{nullptr};
  std::vector<std::int32_t> history;
  bool history_ok{false};
  speculative::PromptLookup<std::int32_t> lookup;
  NemoCopyBackoff copy_backoff;
  bool greedy_eval{false};

  NemoChonkState(std::shared_ptr<NemoModel> model_in, NativeSlot* slot_in,
                 std::uint32_t, bool)
      : model(std::move(model_in)), session(slot_in->session), slot(slot_in) {
    if (session == nullptr)
      throw std::runtime_error("NemoChonk cache slot has no session");
    slot->position = session->Position();
    slot->restore_ok = true;
  }

  void Invalidate() noexcept override {
    if (session) {
      std::string error;
      (void)session->Reset(&error);
      slot->position = 0;
    }
    history.clear();
    history_ok = false;
    lookup.Clear();
    copy_backoff = {};
    greedy_eval = false;
    if (slot != nullptr) {
      slot->restore_ok = true;
      slot->prompt_context.reset();
    }
  }
};

NemoChonkState& RequireState(ext::TextRunnerState& state) {
  auto* result = dynamic_cast<NemoChonkState*>(&state);
  if (result == nullptr)
    throw std::invalid_argument("state does not belong to NemoChonk runner");
  return *result;
}

const NemoChonkState& RequireState(const ext::TextRunnerState& state) {
  const auto* result = dynamic_cast<const NemoChonkState*>(&state);
  if (result == nullptr)
    throw std::invalid_argument("state does not belong to NemoChonk runner");
  return *result;
}

const std::vector<float>& EnsureImageRows(const NemoModel& model,
                                          const NemoImageEntry& entry) {
  std::lock_guard lock(entry.encode_mutex);
  if (!entry.rows.empty())
    return entry.rows;
  if (entry.prepared == nullptr || model.Vision() == nullptr)
    throw std::invalid_argument("NemoChonk vision encoder is not loaded");
  std::string error;
  std::vector<float> rows;
  if (!model.Vision()->Encode(*entry.prepared, &rows, &error))
    throw std::runtime_error("NemoChonk vision encoding failed: " + error);
  if (rows.size() != entry.n_tokens * kNEmbd)
    throw std::runtime_error("NemoChonk vision returned wrong row count");
  entry.rows = std::move(rows);
  return entry.rows;
}

std::string JsonString(std::string_view input) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(input.size() + 2);
  out.push_back('"');
  for (const unsigned char c : input) {
    switch (c) {
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          out += "\\u00";
          out.push_back(kHex[c >> 4]);
          out.push_back(kHex[c & 0x0f]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

std::string PythonJsonSpacing(std::string_view value) {
  std::string output;
  output.reserve(value.size() + value.size() / 8);
  bool in_string = false, escaped = false;
  for (const char character : value) {
    output.push_back(character);
    if (in_string) {
      if (escaped)
        escaped = false;
      else if (character == '\\')
        escaped = true;
      else if (character == '"')
        in_string = false;
      continue;
    }
    if (character == '"')
      in_string = true;
    else if (character == ':' || character == ',')
      output.push_back(' ');
  }
  return output;
}

class NemoChonkRunner final : public ext::TextModelRunner {
public:
  NemoChonkRunner(std::shared_ptr<NemoModel> model, std::uint32_t max_context,
                  bool use_mtp, std::uint32_t max_draft_tokens,
                  std::string identity)
      : model_(std::move(model)),
        max_context_(max_context),
        use_mtp_(use_mtp && model_->HasMtp()),
        max_draft_tokens_(max_draft_tokens),
        identity_(std::move(identity)) {
    state_bytes_ = model_->SessionStateBytes(max_context_, use_mtp_) + 64;
    static constexpr const char* kLookupBoundaryNames[] = {"<s>",
                                                           "</s>",
                                                           "[INST]",
                                                           "[/INST]",
                                                           "[AVAILABLE_TOOLS]",
                                                           "[/AVAILABLE_TOOLS]",
                                                           "[TOOL_RESULTS]",
                                                           "[/TOOL_RESULTS]",
                                                           "[TOOL_CALLS]",
                                                           "[ARGS]",
                                                           "[CALL_ID]",
                                                           "[THINK]",
                                                           "[/THINK]",
                                                           "[MODEL_SETTINGS]",
                                                           "[/MODEL_SETTINGS]",
                                                           "[SYSTEM_PROMPT]",
                                                           "[/SYSTEM_PROMPT]",
                                                           "[IMG]",
                                                           "[IMG_BREAK]",
                                                           "[IMG_END]",
                                                           "[PREFIX]",
                                                           "[MIDDLE]",
                                                           "[SUFFIX]",
                                                           "[TOOL_CONTENT]"};
    for (const char* name : kLookupBoundaryNames) {
      if (const auto id = model_->Tokenizer().FindSpecial(name))
        lookup_boundaries_.push_back(static_cast<TextRunnerToken>(*id));
    }
  }

  [[nodiscard]] ext::TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "nemochonk",
        .state_abi = "nemochonk-native-v1",
        .max_context = max_context_,
        .capabilities =
            {
                .supports_vision = model_->Vision() != nullptr,
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = use_mtp_,
                .batched_multi_token_decode = false,
                .prefix_reuse = true,
                .constrained_multi_token_decode = false,
            },
        .sampling_defaults =
            sampling::TextSamplingDefaults{
                .thinking_unspecified = {.temperature = 1.0F,
                                         .top_p = 1.0F,
                                         .min_p = 0.005F},
                .thinking_enabled = {.temperature = 1.0F,
                                     .top_p = 1.0F,
                                     .min_p = 0.005F},
                .thinking_disabled = {.temperature = 1.0F,
                                      .top_p = 1.0F,
                                      .min_p = 0.005F},
            },
        .scheduling =
            {
                .pass_tokens = model_->PrefillBatch(),
                .max_layer_groups = 1,
                .max_yield_decode_width = 1,
            },
    };
  }

  [[nodiscard]] ext::TextRunnerResourceClaim ResourceClaim() const override {
    ext::TextRunnerResourceClaim claim;
    claim.resident_weights_bytes = model_->ResidentBytes();
    if (model_->Vision() != nullptr)
      claim.resident_weights_bytes = claim.resident_weights_bytes.value_or(0) +
                                     model_->Vision()->DeviceBytes();
    claim.per_request_state_bytes =
        state_bytes_ + model_->VerifySnapshotBytes(use_mtp_);
    claim.temporary_scratch_bytes =
        model_->Vision() != nullptr ? (std::size_t{2} << 30) : 0;
    claim.retained_snapshot_capacity_bytes = std::size_t{1} << 30;
    claim.requires_device_runtime_lock = true;
    return claim;
  }

  [[nodiscard]] std::vector<ext::TextExecutionPlan> SupportedPlans()
      const override {
    return {{.kind = ext::TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    const auto& tok = model_->Tokenizer();
    return std::make_shared<const sampling::ConstraintVocabulary>(
        VocabularySize(), [&tok](std::uint32_t id) {
          const auto bytes = tok.TokenBytes(id);
          const bool stop = tok.IsStop(id);
          return sampling::ConstraintVocabulary::Piece{
              stop ? std::string{} : std::string(bytes), stop};
        });
  }

  [[nodiscard]] ext::ReasoningTags ReasoningBudgetTags() const override {
    return {"[THINK]", "[/THINK]", {"[/THINK]"}};
  }

  [[nodiscard]] std::string ToolDialectId() const override {
    return std::string(kNemoToolDialectId);
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(model_->Tokenizer().VocabSize());
  }

  [[nodiscard]] std::vector<ext::TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return TokenizeImpl(text, false);
  }

  [[nodiscard]] std::vector<ext::TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    return TokenizeImpl(text, false);
  }

  [[nodiscard]] std::optional<std::vector<ext::TextRunnerToken>>
  RenderAndTokenize(const ext::ChatRequest& request) const override {
    auto prepared = PreparePrompt(request);
    if (!prepared)
      return std::nullopt;
    return std::move(prepared->tokens);
  }

  [[nodiscard]] std::optional<ext::TextPreparedPrompt> PreparePrompt(
      const ext::ChatRequest& request) const override {
    auto context = std::make_shared<NemoPromptContext>();
    std::vector<ext::TextRunnerToken> tokens;
    TokenSink sink{*model_, tokens, *context};
    RenderChat(request, sink);
    if (context->images.empty())
      return ext::TextPreparedPrompt{std::move(tokens), {}};
    std::string identity;
    for (const auto& entry : context->images) {
      context->cache_prefixes.push_back(
          {.token_count = entry->first_token,
           .identity =
               std::vector<std::uint8_t>(identity.begin(), identity.end())});
      if (identity.empty())
        identity = "nemochonk-pixtral-v1";
      identity += "|" + std::to_string(entry->first_token) + ":" +
                  std::to_string(entry->n_tokens) + ":" + entry->digest;
    }
    context->cache_identity.assign(identity.begin(), identity.end());
    return ext::TextPreparedPrompt{std::move(tokens), std::move(context)};
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ext::ChatRequest& request) const override {
    TextSink sink;
    RenderChat(request, sink);
    return std::move(sink.text);
  }

  void SetPromptContext(
      ext::TextRunnerState& state,
      std::shared_ptr<const ext::TextPromptContext> context) const override {
    auto& native = RequireState(state);
    if (native.slot == nullptr)
      throw std::logic_error("NemoChonk state has no slot");
    if (context != nullptr &&
        dynamic_cast<const NemoPromptContext*>(context.get()) == nullptr)
      throw std::invalid_argument("invalid NemoChonk prompt context");
    native.slot->prompt_context = std::move(context);
  }

  [[nodiscard]] std::string Decode(
      std::span<const ext::TextRunnerToken> tokens) const override {
    std::string out;
    for (const auto token : tokens) {
      if (token > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("NemoChonk token ID out of range");
      out.append(
          model_->Tokenizer().TokenBytes(static_cast<std::uint32_t>(token)));
    }
    return out;
  }

  [[nodiscard]] std::unique_ptr<ext::ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t) const override {
    auto resources = std::make_unique<ext::ComponentCacheResources>();
    resources->adapter = std::make_unique<NativeAdapter>(
        model_, state_bytes_, identity_, max_context_, use_mtp_);
    resources->stream = [] { return std::make_unique<NullStream>(); };
    resources->allocate = [&ledger](const cache::PayloadRequest& request)
        -> cache::ComponentCaptureBuffer {
      auto reservation = ledger.Reserve(request.category, request.bytes);
      auto data = std::make_shared<std::vector<std::byte>>(request.bytes);
      cache::ComponentCaptureBuffer result;
      result.bytes = std::span<std::byte>(*data);
      result.allocation = data.get();
      auto reservation_ptr =
          std::make_shared<cache::ResourceReservation>(std::move(reservation));
      result.finish = [data, reservation_ptr]() mutable {
        cache::ResourceCharge charge = reservation_ptr->Convert();
        return cache::Payload::Committed(
            std::move(charge), std::static_pointer_cast<const void>(data));
      };
      return result;
    };
    resources->staging = [](std::size_t size) {
      auto data = std::make_shared<std::vector<std::uint8_t>>(size);
      return cache::StagingAllocation{data, *data};
    };
    return resources;
  }

  [[nodiscard]] std::unique_ptr<ext::TextRunnerState> BindComponentState(
      cache::Adapter&, cache::Slot& slot) const override {
    auto* native = dynamic_cast<NativeSlot*>(&slot);
    if (native == nullptr)
      throw std::invalid_argument("slot does not belong to NemoChonk runner");
    return std::make_unique<NemoChonkState>(model_, native, max_context_,
                                            use_mtp_);
  }

  void ReconcileComponentState(ext::TextRunnerState& state,
                               std::size_t position) const override {
    auto& native = RequireState(state);
    if (!native.session)
      throw std::logic_error("NemoChonk state has no session");
    if (position == 0 && native.session->Position() != 0) {
      std::string error;
      (void)native.session->Reset(&error);
    }
    if (native.session->Position() != position) {
      throw std::logic_error("NemoChonk component state position differs");
    }
    if (!native.history_ok ||
        native.history.size() != static_cast<std::size_t>(position)) {
      native.history_ok = false;
      native.history.clear();
      native.lookup.Clear();
      native.copy_backoff = {};
    }
    if (native.slot != nullptr)
      native.slot->position = position;
  }

  [[nodiscard]] ext::TextPrefillStep Prefill(
      ext::TextRunnerState& state, std::span<const ext::TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& native = RequireState(state);
    if (!native.session)
      throw std::logic_error("NemoChonk state is not bound");
    if (offset > prompt.size())
      throw std::invalid_argument("NemoChonk prefill offset past prompt");
    if (offset != native.session->Position())
      throw std::logic_error("NemoChonk prefill does not continue the row");
    if (offset == 0 && native.session->Position() == 0) {
      std::string error;
      (void)native.session->Reset(&error);
    }
    if (offset == prompt.size()) {
      native.history.assign(prompt.begin(), prompt.end());
      native.history_ok = true;
      native.lookup.Clear();
      native.lookup.BeginRequest();
      native.copy_backoff = {};
      return {.consumed_tokens = 0, .decode_ready = true};
    }
    const std::size_t budget = std::max<std::size_t>(max_input_tokens, 1);
    std::size_t count = std::min(
        {prompt.size() - offset, budget, (std::size_t)model_->PrefillBatch()});
    if (count == 0)
      count = 1;
    const bool last = offset + count == prompt.size();
    std::vector<int> ids(count);
    for (std::size_t i = 0; i < count; ++i) {
      const auto token = prompt[offset + i];
      if (token > static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("NemoChonk token ID exceeds engine range");
      ids[i] = static_cast<int>(token);
    }
    std::vector<std::uint32_t> rows;
    if (last)
      rows.push_back(static_cast<std::uint32_t>(count - 1));
    std::vector<float> chunk_embeddings;
    std::vector<std::uint8_t> chunk_mask;
    if (native.slot != nullptr) {
      const auto* context = dynamic_cast<const NemoPromptContext*>(
          native.slot->prompt_context.get());
      if (context != nullptr) {
        for (const auto& image : context->images) {
          const std::size_t image_begin = image->first_token;
          const std::size_t image_end = image_begin + image->n_tokens;
          const std::size_t lo = std::max(offset, image_begin);
          const std::size_t hi = std::min(offset + count, image_end);
          if (lo >= hi)
            continue;
          const auto& image_rows = EnsureImageRows(*model_, *image);
          if (chunk_embeddings.empty()) {
            chunk_embeddings.assign(count * kNEmbd, 0.0f);
            chunk_mask.assign(count, 0);
          }
          const std::size_t local = lo - offset;
          const std::size_t rows_to_copy = hi - lo;
          std::memcpy(chunk_embeddings.data() + local * kNEmbd,
                      image_rows.data() + (lo - image_begin) * kNEmbd,
                      rows_to_copy * kNEmbd * sizeof(float));
          std::fill(chunk_mask.begin() + local,
                    chunk_mask.begin() + local + rows_to_copy, 1);
        }
      }
    }
    std::string error;
    const bool overridden = !chunk_mask.empty();
    if (overridden) {
      if (!native.session->EvaluateWithEmbeddings(
              ids.data(), static_cast<std::uint32_t>(count),
              static_cast<std::uint32_t>(offset), rows, chunk_embeddings,
              chunk_mask, &error)) {
        throw std::runtime_error("NemoChonk prefill failed: " + error);
      }
    } else if (!native.session->Evaluate(
                   ids.data(), static_cast<std::uint32_t>(count),
                   static_cast<std::uint32_t>(offset), rows, &error)) {
      throw std::runtime_error("NemoChonk prefill failed: " + error);
    }
    if (use_mtp_) {
      if (!native.session->MtpCatchUp(
              ids.data(), static_cast<std::uint32_t>(count),
              static_cast<std::uint32_t>(offset),
              native.session->LastHidden().data(), &error,
              overridden ? std::span<const float>(chunk_embeddings)
                         : std::span<const float>(),
              overridden ? std::span<const std::uint8_t>(chunk_mask)
                         : std::span<const std::uint8_t>())) {
        throw std::runtime_error("NemoChonk MTP prefill catch-up failed: " +
                                 error);
      }
    }
    if (native.slot != nullptr)
      native.slot->position = offset + count;
    if (last) {
      native.history.assign(prompt.begin(), prompt.end());
      native.history_ok = true;
      native.lookup.Clear();
      native.lookup.BeginRequest();
      native.copy_backoff = {};
    }
    return {.consumed_tokens = count, .decode_ready = last};
  }

  [[nodiscard]] ext::TextDecodeSelection SelectNext(
      ext::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    auto& native = RequireState(state);
    if (!native.session)
      throw std::logic_error("NemoChonk state is not bound");
    if (native.session->Position() >= max_context_) {
      return {.stop = true, .piece = {}};
    }
    const bool fast_greedy =
        sampler.CanUseGreedyArgmax() && !sampler.config().logprobs.has_value();
    if (!fast_greedy && !native.session->HasFullLogits()) {
      std::string error;
      if (!native.session->MaterializeLogits(&error))
        throw std::runtime_error("NemoChonk logits materialization failed: " +
                                 error);
    }
    const auto& logits = native.session->LastLogits();
    if (native.session->LogitsRows() != 1 ||
        (!fast_greedy && logits.size() != kNVocab))
      throw std::runtime_error("NemoChonk has no logits for selection");
    native.greedy_eval = fast_greedy;
    if (const auto forced = sampler.ForcedToken()) {
      native.greedy_eval = false;
      const auto token = static_cast<ext::TextRunnerToken>(*forced);
      return {
          .token = token,
          .piece = Decode(std::span<const ext::TextRunnerToken>(&token, 1))};
    }
    ext::TextRunnerToken token;
    if (!native.session->HasFullLogits()) {
      const auto& argmax = native.session->LastArgmax();
      if (argmax.size() != 1)
        throw std::runtime_error("NemoChonk has no argmax for selection");
      token = static_cast<ext::TextRunnerToken>(sampler.SampleGreedyArgmax(
          static_cast<sampling::TokenId>(argmax[0])));
    } else {
      token = static_cast<ext::TextRunnerToken>(
          sampler.Sample(std::span<const float>(logits.data(), kNVocab)));
    }
    if (state.stop_at_eos() &&
        model_->Tokenizer().IsStop(static_cast<std::uint32_t>(token))) {
      return {.stop = true, .token = token};
    }
    return {.token = token,
            .piece = Decode(std::span<const ext::TextRunnerToken>(&token, 1))};
  }

  void Advance(ext::TextRunnerState& state,
               ext::TextRunnerToken token) const override {
    auto& native = RequireState(state);
    if (!native.session)
      throw std::logic_error("NemoChonk state is not bound");
    if (token >
        static_cast<ext::TextRunnerToken>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("NemoChonk token ID exceeds engine range");
    const int id = static_cast<int>(token);
    const std::uint32_t row = 0;
    const std::uint32_t pos = native.session->Position();
    std::string error;
    const bool ok =
        native.greedy_eval
            ? native.session->EvaluateGreedy(
                  &id, 1, pos, std::span<const std::uint32_t>(&row, 1), &error)
            : native.session->Evaluate(
                  &id, 1, pos, std::span<const std::uint32_t>(&row, 1), &error);
    native.greedy_eval = false;
    if (!ok)
      throw std::runtime_error("NemoChonk decode failed: " + error);
    if (use_mtp_) {
      if (!native.session->MtpCatchUp(
              &id, 1, pos, native.session->LastHidden().data(), &error)) {
        throw std::runtime_error("NemoChonk MTP catch-up failed: " + error);
      }
    }
    if (native.history_ok)
      native.history.push_back(id);
    if (native.slot != nullptr)
      native.slot->position = native.session->Position();
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      ext::TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& native = RequireState(state);
    if (!native.session)
      throw std::logic_error("NemoChonk state is not bound");
    if (max_tokens == 0)
      return {};
    if (!use_mtp_ || max_tokens <= 1 || sampler.HasConstraint() ||
        sampler.ForcedToken().has_value() ||
        native.session->Position() >= max_context_) {
      return SingleTokenDecodeStep(native, max_tokens, sampler);
    }
    const bool want_logprobs = sampler.config().logprobs.has_value();
    const bool fast_greedy = sampler.CanUseGreedyArgmax() && !want_logprobs;
    if (!fast_greedy && !native.session->HasFullLogits()) {
      std::string error;
      if (!native.session->MaterializeLogits(&error))
        throw std::runtime_error("NemoChonk logits materialization failed: " +
                                 error);
    }
    if (native.session->LogitsRows() != 1 ||
        (!fast_greedy && native.session->LastLogits().size() != kNVocab) ||
        (native.session->HasFullLogits() &&
         native.session->LastLogits().size() != kNVocab))
      throw std::runtime_error("NemoChonk has no logits for decode");
    const auto& tokenizer = model_->Tokenizer();
    const std::uint32_t position = native.session->Position();
    if (max_context_ <= position + 1 || max_tokens <= 1)
      return SingleTokenDecodeStep(native, max_tokens, sampler);
    std::vector<float> anchor_logits;
    if (want_logprobs)
      anchor_logits.assign(native.session->LastLogits().begin(),
                           native.session->LastLogits().end());
    sampling::SamplerState working = sampler;
    TextRunnerToken anchor_token;
    if (!native.session->HasFullLogits()) {
      const auto& argmax = native.session->LastArgmax();
      if (argmax.size() != 1)
        throw std::runtime_error("NemoChonk has no argmax for decode");
      anchor_token = static_cast<TextRunnerToken>(working.SampleGreedyArgmax(
          static_cast<sampling::TokenId>(argmax[0])));
    } else {
      anchor_token =
          static_cast<TextRunnerToken>(working.Sample(std::span<const float>(
              native.session->LastLogits().data(), kNVocab)));
    }
    if (state.stop_at_eos() &&
        tokenizer.IsStop(static_cast<std::uint32_t>(anchor_token))) {
      sampler.CopyDrawStateFrom(working);
      TextDecodeStep step;
      step.stop = true;
      return step;
    }
    working.Accept(anchor_token);
    using Lookup = speculative::PromptLookup<std::int32_t>;
    const bool history_valid =
        native.history_ok &&
        native.history.size() == static_cast<std::size_t>(position);
    if (history_valid) {
      native.history.push_back(static_cast<std::int32_t>(anchor_token));
    } else {
      native.history_ok = false;
      native.history.clear();
      native.lookup.Clear();
    }
    std::uint32_t max_drafts = std::min<std::uint32_t>(
        {static_cast<std::uint32_t>(max_tokens - 1), kMaxVerifyTokens - 1,
         max_context_ - position - 1});
    std::vector<NemoMtpProposal> proposals;
    proposals.reserve(max_drafts);
    bool copy_used = false;
    std::size_t copy_start = 0;
    std::size_t copy_proposed = 0;
    if (history_valid && max_drafts > 0 && native.lookup.Step(position)) {
      const bool sampled = sampler.config().uses_random_sampling();
      native.lookup.Extend(native.history, sampled);
      const std::size_t minimum =
          sampled ? Lookup::kSampledMinMatch : Lookup::kMinMatch;
      const auto is_boundary = [&](std::int32_t token) {
        return std::find(lookup_boundaries_.begin(), lookup_boundaries_.end(),
                         static_cast<TextRunnerToken>(token)) !=
               lookup_boundaries_.end();
      };
      const auto match = native.lookup.Find(
          native.history, {}, minimum, [&](std::size_t start) {
            if (start >= native.lookup.IndexedTokens())
              return false;
            const std::size_t count = std::min<std::size_t>(
                max_drafts, native.lookup.IndexedTokens() - start);
            return std::none_of(
                native.history.begin() + static_cast<std::ptrdiff_t>(start),
                native.history.begin() +
                    static_cast<std::ptrdiff_t>(start + count),
                [&](std::int32_t token) { return is_boundary(token); });
          });
      if (match.length != 0 && native.copy_backoff.Copy()) {
        const std::size_t history_size = native.history.size();
        for (std::size_t n = 0; n < max_drafts; ++n) {
          const std::size_t source = match.start + n;
          const std::int32_t token =
              source < history_size ? native.history[source]
                                    : proposals[source - history_size].token;
          if (tokenizer.IsStop(static_cast<std::uint32_t>(token)) ||
              is_boundary(token))
            break;
          NemoMtpProposal proposal;
          proposal.size = 1;
          proposal.ids[0] = static_cast<sampling::TokenId>(token);
          proposal.probabilities[0] = 1.0F;
          proposal.token = proposal.ids[0];
          proposal.probability = 1.0F;
          proposals.push_back(proposal);
        }
        if (!proposals.empty()) {
          copy_used = true;
          copy_start = match.start;
          copy_proposed = proposals.size();
        }
      }
    }
    std::uint32_t drafts = static_cast<std::uint32_t>(proposals.size());
    if (!copy_used) {
      drafts = std::min<std::uint32_t>(max_draft_tokens_, max_drafts);
      sampling::SamplerState draft_sampler = working.WithoutConstraint();
      std::uint64_t draft_rng =
          working.rng_state() ^ 0x9e3779b97f4a7c15ull ^
          (static_cast<std::uint64_t>(position) * 0x100000001b3ull);
      native.session->MtpBeginDrafts();
      for (std::uint32_t i = 0; i < drafts; ++i) {
        const int input =
            static_cast<int>(i == 0 ? anchor_token : proposals.back().token);
        std::string draft_error;
        if (!native.session->MtpDraftStep(input, position + i, &draft_error))
          throw std::runtime_error("NemoChonk MTP draft failed: " +
                                   draft_error);
        NemoMtpCandidateLogits candidates;
        candidates.size =
            SelectTopLogits(native.session->MtpLogits(), &candidates);
        auto proposal =
            SampleNemoMtpProposal(candidates, draft_sampler, &draft_rng);
        draft_sampler.Accept(proposal.token);
        proposals.push_back(proposal);
      }
    }
    std::string error;
    const bool mtp_stats = std::getenv("NEMO_MTP_STATS") != nullptr;
    const auto mtp_t0 = std::chrono::steady_clock::now();
    const auto mtp_t1 = std::chrono::steady_clock::now();
    std::array<int, kMaxVerifyTokens> chain{};
    chain[0] = static_cast<int>(anchor_token);
    for (std::uint32_t i = 0; i < drafts; ++i)
      chain[i + 1] = static_cast<int>(proposals[i].token);
    const std::uint32_t length = drafts + 1;
    std::vector<int32_t> verify_argmax;
    if (fast_greedy) {
      if (!native.session->EvaluateVerifyGreedy(chain.data(), length, position,
                                                &verify_argmax, &error))
        throw std::runtime_error("NemoChonk MTP verification failed: " + error);
    } else {
      if (!native.session->EvaluateVerify(chain.data(), length, position,
                                          &error))
        throw std::runtime_error("NemoChonk MTP verification failed: " + error);
    }
    const auto mtp_t2 = std::chrono::steady_clock::now();
    const auto& logits = native.session->LastLogits();
    std::vector<float> verify_logits;
    if (want_logprobs)
      verify_logits.assign(logits.begin(), logits.end());
    std::uint32_t accepted_drafts = 0;
    std::optional<sampling::TokenId> residual;
    bool stop = false;
    if (fast_greedy) {
      for (std::uint32_t i = 0; i < drafts; ++i) {
        const sampling::TokenId target =
            static_cast<sampling::TokenId>(verify_argmax[i]);
        // Match VerifyNemoMtpProposal's RNG draw and acceptance comparison.
        const double draw = working.Uniform() * proposals[i].probability;
        const double target_prob = proposals[i].token == target ? 1.0 : 0.0;
        if (!(draw < target_prob)) {
          residual = target;
          break;
        }
        if (state.stop_at_eos() &&
            tokenizer.IsStop(static_cast<std::uint32_t>(target))) {
          stop = true;
          break;
        }
        ++accepted_drafts;
        working.Accept(proposals[i].token);
      }
    } else {
      for (std::uint32_t i = 0; i < drafts; ++i) {
        const float* row = logits.data() + (std::size_t)i * kNVocab;
        const auto verified = VerifyNemoMtpProposal(
            std::span<const float>(row, kNVocab), proposals[i], working);
        if (!verified.accepted) {
          residual = verified.token;
          break;
        }
        if (state.stop_at_eos() &&
            tokenizer.IsStop(static_cast<std::uint32_t>(verified.token))) {
          stop = true;
          break;
        }
        ++accepted_drafts;
        working.Accept(proposals[i].token);
      }
    }
    const std::uint32_t keep = 1 + accepted_drafts;
    if (!native.session->CommitVerified(keep, position, &error))
      throw std::runtime_error("NemoChonk MTP commit failed: " + error);
    if (!native.session->MtpCatchUp(chain.data(), keep, position,
                                    native.session->LastHidden().data(),
                                    &error))
      throw std::runtime_error("NemoChonk MTP catch-up failed: " + error);
    if (native.history_ok) {
      for (std::uint32_t i = 0; i < accepted_drafts; ++i)
        native.history.push_back(static_cast<std::int32_t>(proposals[i].token));
    }
    if (copy_used) {
      native.lookup.Observe(copy_start, copy_proposed, accepted_drafts);
      native.copy_backoff.Observe(static_cast<int>(copy_proposed),
                                  static_cast<int>(accepted_drafts));
    }
    if (mtp_stats) {
      const auto mtp_t3 = std::chrono::steady_clock::now();
      auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::fprintf(stderr,
                   "nemo mtp drafts=%u accepted=%u draft=%.2f verify=%.2f "
                   "catchup=%.2f ms\n",
                   drafts, accepted_drafts, ms(mtp_t0, mtp_t1),
                   ms(mtp_t1, mtp_t2), ms(mtp_t2, mtp_t3));
    }
    if (residual && !stop)
      working.DeferSample(*residual);
    sampler.CopyDrawStateFrom(working);
    if (native.slot != nullptr)
      native.slot->position = native.session->Position();
    TextDecodeStep step;
    step.draft_rounds = 1;
    step.draft_tokens = drafts;
    step.draft_accepted_tokens = accepted_drafts;
    if (copy_used) {
      step.lookup_tokens = copy_proposed;
      step.lookup_accepted_tokens = accepted_drafts;
    }
    step.stop = stop;
    step.selections.reserve(keep);
    for (std::uint32_t i = 0; i < keep; ++i) {
      const auto token = static_cast<TextRunnerToken>(chain[i]);
      TextDecodeSelection selection;
      selection.token = token;
      selection.piece = Decode(std::span<const TextRunnerToken>(&token, 1));
      if (want_logprobs) {
        const float* row =
            i == 0 ? anchor_logits.data()
                   : verify_logits.data() + (std::size_t)(i - 1) * kNVocab;
        selection.logprobs = sampling::CollectLogprobs(
            std::span<const float>(row, kNVocab),
            static_cast<sampling::TokenId>(token), sampler.config().logprobs);
      }
      step.selections.push_back(std::move(selection));
    }
    return step;
  }

private:
  static std::size_t SelectTopLogits(std::span<const float> logits,
                                     NemoMtpCandidateLogits* out) {
    const std::size_t k =
        std::min<std::size_t>(kNemoMtpCandidates, logits.size());
    std::vector<std::uint32_t> indices(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i)
      indices[i] = static_cast<std::uint32_t>(i);
    std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
                      [&](std::uint32_t a, std::uint32_t b) {
                        if (logits[a] != logits[b])
                          return logits[a] > logits[b];
                        return a < b;
                      });
    out->size = k;
    for (std::size_t i = 0; i < k; ++i) {
      out->ids[i] = indices[i];
      out->logits[i] = logits[indices[i]];
    }
    return k;
  }

  TextDecodeStep SingleTokenDecodeStep(NemoChonkState& native,
                                       std::size_t max_tokens,
                                       sampling::SamplerState& sampler) const {
    (void)max_tokens;
    if (native.session->Position() >= max_context_) {
      TextDecodeStep step;
      step.stop = true;
      return step;
    }
    const bool fast_greedy =
        sampler.CanUseGreedyArgmax() && !sampler.config().logprobs.has_value();
    if (!native.session->HasFullLogits() && !fast_greedy) {
      std::string error;
      if (!native.session->MaterializeLogits(&error))
        throw std::runtime_error("NemoChonk logits materialization failed: " +
                                 error);
    }
    const auto& logits = native.session->LastLogits();
    if (native.session->LogitsRows() != 1 ||
        (!native.session->HasFullLogits() && !fast_greedy) ||
        (native.session->HasFullLogits() && logits.size() != kNVocab))
      throw std::runtime_error("NemoChonk has no logits for selection");
    const auto& tokenizer = model_->Tokenizer();
    TextDecodeStep step;
    TextDecodeSelection selection;
    if (const auto forced = sampler.ForcedToken()) {
      selection.token = static_cast<TextRunnerToken>(*forced);
    } else {
      TextRunnerToken token;
      if (!native.session->HasFullLogits()) {
        const auto& argmax = native.session->LastArgmax();
        if (argmax.size() != 1)
          throw std::runtime_error("NemoChonk has no argmax for selection");
        token = static_cast<TextRunnerToken>(sampler.SampleGreedyArgmax(
            static_cast<sampling::TokenId>(argmax[0])));
      } else {
        token = static_cast<TextRunnerToken>(
            sampler.Sample(std::span<const float>(logits.data(), kNVocab)));
      }
      if (native.stop_at_eos() &&
          tokenizer.IsStop(static_cast<std::uint32_t>(token))) {
        step.stop = true;
        return step;
      }
      selection.token = token;
    }
    selection.piece =
        Decode(std::span<const TextRunnerToken>(&selection.token, 1));
    if (sampler.config().logprobs)
      selection.logprobs = sampling::CollectLogprobs(
          std::span<const float>(logits.data(), kNVocab),
          static_cast<sampling::TokenId>(selection.token),
          sampler.config().logprobs);
    const int id = static_cast<int>(selection.token);
    const std::uint32_t pos = native.session->Position();
    const std::uint32_t row = 0;
    std::string error;
    const bool ok =
        fast_greedy
            ? native.session->EvaluateGreedy(
                  &id, 1, pos, std::span<const std::uint32_t>(&row, 1), &error)
            : native.session->Evaluate(
                  &id, 1, pos, std::span<const std::uint32_t>(&row, 1), &error);
    if (!ok)
      throw std::runtime_error("NemoChonk decode failed: " + error);
    if (use_mtp_) {
      if (!native.session->MtpCatchUp(
              &id, 1, pos, native.session->LastHidden().data(), &error))
        throw std::runtime_error("NemoChonk MTP catch-up failed: " + error);
    }
    if (native.history_ok)
      native.history.push_back(id);
    if (native.slot != nullptr)
      native.slot->position = native.session->Position();
    step.selections.push_back(std::move(selection));
    return step;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const ext::TextRunnerState& state) const override {
    const auto& native = RequireState(state);
    return native.session ? native.session->Position() : 0;
  }

private:
  struct TextSink {
    std::string text;
    void Literal(std::string_view value) { text.append(value); }
    void Special(std::string_view marker) { text.append(marker); }
    void Image(const std::vector<std::uint8_t>&) { text += "[IMG]"; }
  };

  struct TokenSink {
    const NemoModel& model;
    std::vector<ext::TextRunnerToken>& tokens;
    NemoPromptContext& context;

    void Literal(std::string_view value) const {
      const auto ids = model.Tokenizer().Encode(value, false);
      for (const auto id : ids)
        tokens.push_back(static_cast<ext::TextRunnerToken>(id));
    }
    void Special(std::string_view marker) const {
      const auto id = model.Tokenizer().FindSpecial(marker);
      if (!id)
        throw std::logic_error("NemoChonk tokenizer lacks special token " +
                               std::string(marker));
      tokens.push_back(static_cast<ext::TextRunnerToken>(*id));
    }
    void Image(const std::vector<std::uint8_t>& bytes) const {
      if (model.Vision() == nullptr)
        throw std::invalid_argument(
            "NemoChonk image input requires the model's vision encoder");
      auto entry = std::make_unique<NemoImageEntry>();
      try {
        entry->prepared = std::make_unique<native_vision::PreparedImage>(
            native_vision::DecodeAndPrepareImage(bytes));
      } catch (const std::exception& failure) {
        throw std::invalid_argument(
            std::string("NemoChonk image decode failed: ") + failure.what());
      }
      entry->digest = crypto::Sha256Hex(bytes);
      entry->first_token = tokens.size();
      entry->n_tokens = entry->prepared->ImageChunkTokens();
      for (int row = 0; row < entry->prepared->tok_h; ++row) {
        tokens.insert(tokens.end(), entry->prepared->tok_w, kImageToken);
        tokens.push_back(row + 1 < entry->prepared->tok_h ? kImageBreakToken
                                                          : kImageEndToken);
      }
      context.images.push_back(std::move(entry));
    }
  };

  std::vector<ext::TextRunnerToken> TokenizeImpl(std::string_view text,
                                                 bool /*add_special*/) const {
    const auto tokens = model_->Tokenizer().Encode(text, true);
    return std::vector<ext::TextRunnerToken>(tokens.begin(), tokens.end());
  }

  std::string TokenText(std::uint32_t token) const {
    return std::string(model_->Tokenizer().TokenBytes(token));
  }

  template<typename Sink>
  void EmitMessageParts(const ext::ChatMessage& message, Sink& sink) const {
    if (!message.parts.empty()) {
      std::size_t thought_begin = 0, content_begin = 0;
      for (const auto& part : message.parts) {
        const auto& source = part.thought ? message.thought : message.content;
        std::size_t& begin = part.thought ? thought_begin : content_begin;
        const std::size_t end = std::min(part.end, source.size());
        if (part.thought) {
          sink.Special("[THINK]");
          sink.Literal(std::string_view(source).substr(begin, end - begin));
          sink.Special("[/THINK]");
        } else {
          sink.Literal(std::string_view(source).substr(begin, end - begin));
        }
        begin = end;
      }
      if (thought_begin < message.thought.size()) {
        sink.Special("[THINK]");
        sink.Literal(std::string_view(message.thought).substr(thought_begin));
        sink.Special("[/THINK]");
      }
      if (content_begin < message.content.size())
        sink.Literal(std::string_view(message.content).substr(content_begin));
      return;
    }
    const bool had_thought = !message.thought.empty();
    if (had_thought) {
      sink.Special("[THINK]");
      sink.Literal(message.thought);
      sink.Special("[/THINK]");
    }
    std::string_view content = message.content;
    if (!had_thought && message.role == ext::ChatRole::kAssistant) {
      while (!content.empty() && content.back() == ' ')
        content.remove_suffix(1);
    }
    if (!content.empty())
      sink.Literal(content);
  }

  template<typename Sink>
  void EmitUserContent(const ext::ChatMessage& message, Sink& sink) const {
    if (message.images.empty()) {
      sink.Literal(message.content);
      return;
    }
    std::vector<std::size_t> order(message.images.size());
    for (std::size_t i = 0; i < order.size(); ++i)
      order[i] = i;
    std::stable_sort(
        order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
          return message.images[a].offset < message.images[b].offset;
        });
    std::size_t cursor = 0;
    for (const std::size_t index : order) {
      const auto& image = message.images[index];
      const std::size_t end = std::min(image.offset, message.content.size());
      if (end < cursor)
        continue;
      if (end > cursor)
        sink.Literal(
            std::string_view(message.content).substr(cursor, end - cursor));
      sink.Image(*image.bytes);
      cursor = end;
    }
    if (cursor < message.content.size())
      sink.Literal(std::string_view(message.content).substr(cursor));
  }

  std::string ToolArguments(const ext::ChatMessage::ToolCall& call) const {
    if (call.arguments.empty())
      return "{}";
    std::string out = "{";
    for (std::size_t i = 0; i < call.arguments.size(); ++i) {
      if (i != 0)
        out += ", ";
      out += JsonString(call.arguments[i].name);
      out += ": ";
      if (call.arguments[i].is_string)
        out += JsonString(call.arguments[i].value);
      else
        out += call.arguments[i].value;
    }
    out += "}";
    return out;
  }

  std::string Effort(const ext::ChatRequest& request) const {
    if (request.reasoning.effort.has_value()) {
      switch (*request.reasoning.effort) {
        case ReasoningEffort::kMinimal:
        case ReasoningEffort::kLow:
          return "low";
        case ReasoningEffort::kHigh:
        case ReasoningEffort::kXHigh:
        case ReasoningEffort::kMedium:
          return "high";
        case ReasoningEffort::kMax:
          return "max";
      }
    }
    if (request.reasoning.enabled.has_value() && !*request.reasoning.enabled)
      return "low";
    return "high";
  }

  template<typename Sink>
  void RenderChat(const ext::ChatRequest& request, Sink& sink) const {
    const auto& tok = model_->Tokenizer();
    if (tok.FindSpecial("<s>"))
      sink.Special("<s>");
    std::size_t first = 0;
    if (!request.messages.empty() &&
        (request.messages.front().role == ext::ChatRole::kSystem ||
         request.messages.front().role == ext::ChatRole::kDeveloper)) {
      sink.Special("[SYSTEM_PROMPT]");
      EmitMessageParts(request.messages.front(), sink);
      sink.Special("[/SYSTEM_PROMPT]");
      first = 1;
    }
    if (!request.tools.empty() &&
        request.tool_choice != ext::ChatRequest::ToolChoice::kNone) {
      sink.Special("[AVAILABLE_TOOLS]");
      std::string tools_json = "[";
      for (std::size_t i = 0; i < request.tools.size(); ++i) {
        if (i != 0)
          tools_json += ", ";
        const auto& tool = request.tools[i];
        tools_json += "{\"type\": \"function\", \"function\": {\"name\": ";
        tools_json += JsonString(tool.name);
        tools_json += ", \"description\": ";
        tools_json += JsonString(tool.description);
        tools_json += ", \"parameters\": ";
        tools_json +=
            PythonJsonSpacing(tool.parameters_json.empty()
                                  ? std::string_view("{}")
                                  : std::string_view(tool.parameters_json));
        tools_json += "}}";
      }
      tools_json += "]";
      sink.Literal(tools_json);
      sink.Special("[/AVAILABLE_TOOLS]");
    }
    sink.Special("[MODEL_SETTINGS]");
    sink.Literal("{\"reasoning_effort\": \"" + Effort(request) + "\"}");
    sink.Special("[/MODEL_SETTINGS]");
    for (std::size_t i = first; i < request.messages.size(); ++i) {
      const auto& message = request.messages[i];
      if (message.role == ext::ChatRole::kUser) {
        sink.Special("[INST]");
        EmitUserContent(message, sink);
        sink.Special("[/INST]");
      } else if (message.role == ext::ChatRole::kAssistant) {
        EmitMessageParts(message, sink);
        for (const auto& call : message.tool_calls) {
          sink.Special("[TOOL_CALLS]");
          sink.Literal(call.name);
          sink.Special("[ARGS]");
          sink.Literal(ToolArguments(call));
        }
        if (tok.FindSpecial("</s>"))
          sink.Special("</s>");
      } else if (message.role == ext::ChatRole::kTool) {
        sink.Special("[TOOL_RESULTS]");
        sink.Literal(message.content);
        sink.Special("[/TOOL_RESULTS]");
      } else {
        EmitMessageParts(message, sink);
      }
    }
  }

  std::shared_ptr<NemoModel> model_;
  std::uint32_t max_context_;
  bool use_mtp_;
  std::uint32_t max_draft_tokens_;
  std::string identity_;
  std::vector<TextRunnerToken> lookup_boundaries_;
  std::size_t state_bytes_{0};
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateNemoChonkRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const auto set_error = [&](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
  };
  const bool use_mtp =
      options.speculative.backend == ext::TextSpeculativeBackend::kMtp;
  if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled &&
      !use_mtp) {
    set_error("NemoChonk supports only MTP speculative decoding");
    return nullptr;
  }
  const bool* npu = ext::FindOption<bool>(options.provider_options, "--npu");
  const bool use_npu = npu != nullptr && *npu;
  const bool* lowbit =
      ext::FindOption<bool>(options.provider_options, "--nemo-lowbit-dense");
  const bool use_lowbit = lowbit != nullptr && *lowbit;
  NemoOptions model_options;
  model_options.max_context = options.max_context;
  model_options.prefill_batch = 8192;
  model_options.load_mtp = use_mtp;
  if (use_mtp)
    model_options.mtp_path = options.speculative.draft_model_path;
  model_options.npu = use_npu;
  model_options.lowbit_dense = use_lowbit;
  std::string why;
  auto model = NemoModel::Load(options.model_path, model_options, &why);
  if (!model) {
    set_error(why);
    return nullptr;
  }
  const auto max_context = model->MaxContext();
  std::string identity = "nemochonk-v1|";
  try {
    identity += std::filesystem::weakly_canonical(options.model_path).string();
  } catch (...) {
    identity += options.model_path;
  }
  identity += "|context=" + std::to_string(max_context);
  identity += "|mtp=" + std::to_string(use_mtp ? 1 : 0);
  if (!model_options.mtp_path.empty())
    identity += "|mtp_path=" + model_options.mtp_path;
  identity += "|npu=" + std::to_string(use_npu ? 1 : 0);
  identity += "|lowbit=" + std::to_string(use_lowbit ? 1 : 0);
  const std::uint32_t max_draft_tokens = std::clamp<std::uint32_t>(
      options.speculative.max_draft_tokens, 1, kMaxVerifyTokens - 1);
  return std::make_shared<NemoChonkRunner>(std::move(model), max_context,
                                           use_mtp, max_draft_tokens,
                                           std::move(identity));
}

}  // namespace gufo::models::nemochonk
