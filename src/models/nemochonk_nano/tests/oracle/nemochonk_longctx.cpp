// NemoChonk Nano long-context memory, factual retention and forgetting checks.
//
//   nemochonk_nano_longctx --model GGUF [--mtp MTP] --mem [--mem-ctx 1048576]
//   nemochonk_nano_longctx --model GGUF [--mtp MTP] --facts
//                          [--lengths 4096,16384] [--max-new 32]
//
// --mem prints the packed session state bytes per token (trunk and MTP),
// the projected 1M-context footprint and the engine's declared session bytes.
//
// --facts builds long distractor contexts with four distinct facts at depth
// fractions 5%, 32%, 62% and 92% and tests exact recall; a second prompt
// states an early code, later corrects it, and asks for both current and
// earlier codes (update + forgetting check).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_engine.hpp"
#include "src/models/nemochonk_nano/nemochonk_state_layout.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_chat_template.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"

namespace {

using namespace gufo::models::nemochonk;
namespace nt = nemochonk::text;

std::vector<std::int64_t> ParseLengths(const std::string& s) {
  std::vector<std::int64_t> out;
  std::string_view v(s);
  while (!v.empty()) {
    const auto at = v.find(',');
    std::string_view one = v.substr(0, at);
    out.push_back(std::strtoll(std::string(one).c_str(), nullptr, 10));
    if (at == std::string_view::npos)
      break;
    v.remove_prefix(at + 1);
  }
  return out;
}

std::string FillerText(int64_t sentences) {
  static const char* kPlaces[] = {"north", "south", "east", "west",
                                  "central", "harbor", "valley", "ridge"};
  std::string s;
  s.reserve(static_cast<std::size_t>(sentences) * 96);
  std::uint64_t x = 0x9E3779B97F4A7C15ull;
  const auto next = [&]() {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return x;
  };
  for (int64_t i = 0; i < sentences; ++i) {
    const auto a = next(), b = next(), c = next();
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "Archive note %lld: the %s district warehouse %llu recorded "
                  "shipment batch %llu with audit reference %llu under "
                  "routine storage rules.\n",
                  static_cast<long long>(i),
                  kPlaces[a % 8],
                  static_cast<unsigned long long>(b % 9000 + 1000),
                  static_cast<unsigned long long>(c % 90000 + 10000),
                  static_cast<unsigned long long>((a >> 17) % 900000 + 100000));
    s += buf;
  }
  return s;
}

bool RenderMessages(const nt::Tokenizer& tok,
                    const std::vector<nt::Message>& messages,
                    std::vector<std::int32_t>* ids, std::string* error) {
  nt::RenderOptions opts;
  opts.reasoning_effort = "low";
  nt::Rendered rendered;
  if (!nt::RenderChat(messages, {}, opts, &rendered, error))
    return false;
  nt::PromptTokens pt;
  if (!nt::Tokenize(tok, rendered, {}, &pt, error))
    return false;
  ids->assign(pt.ids.begin(), pt.ids.end());
  return true;
}

bool Render(const nt::Tokenizer& tok, const std::string& text,
            std::vector<std::int32_t>* ids, std::string* error) {
  return RenderMessages(tok, {nt::Message::Text("user", text)}, ids, error);
}

/// Builds a user message of about `target_tokens` with the supplied fact
/// texts inserted at fractional depths; returns actual rendered token count.
std::vector<std::int32_t> BuildPrompt(const nt::Tokenizer& tok,
                                      int64_t target_tokens,
                                      const std::vector<std::pair<double, std::string>>& facts,
                                      const std::string& question,
                                      std::string* error) {
  auto sorted = facts;
  std::sort(sorted.begin(), sorted.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  // Start with an estimate of 24 tokens per sentence, then binary search the
  // sentence count so the rendered prompt lands near target_tokens.
  int64_t sentences = std::max<int64_t>(1, target_tokens / 24);
  std::vector<std::int32_t> ids;
  for (int iter = 0; iter < 12; ++iter) {
    std::string body;
    body.reserve(static_cast<std::size_t>(target_tokens) * 5);
    const int64_t parts = static_cast<int64_t>(facts.size()) + 1;
    int64_t last = 0;
    for (int64_t p = 0; p < parts; ++p) {
      const int64_t end =
          p + 1 == parts ? sentences : (sentences * (p + 1)) / parts;
      if (!sorted.empty() && p < static_cast<int64_t>(sorted.size())) {
        // Interleave filler around each fact at its depth.
        const int64_t fact_at =
            static_cast<int64_t>(sorted[static_cast<std::size_t>(p)].first *
                                 static_cast<double>(sentences));
        const int64_t cut = std::max(last, std::min(fact_at, end));
        body += FillerText(cut - last);
        body += sorted[static_cast<std::size_t>(p)].second;
        body += "\n";
        last = cut;
        body += FillerText(end - last);
        last = end;
      } else {
        body += FillerText(end - last);
        last = end;
      }
    }
    body += "\nQuestion: " + question + "\n";
    if (!Render(tok, body, &ids, error))
      return {};
    const int64_t have = static_cast<int64_t>(ids.size());
    if (std::llabs(have - target_tokens) <= std::max<int64_t>(32, target_tokens / 200))
      break;
    const double scale = static_cast<double>(target_tokens - have) /
                         std::max<double>(1.0, 24.0 * 1.0);
    sentences = std::max<int64_t>(1, sentences + static_cast<int64_t>(scale));
  }
  return ids;
}

/// Builds a multi-turn long conversation: four long user turns with the facts
/// and filler, brief assistant acknowledgements between them, then the
/// question as a final user turn. This exercises the chat template's
/// multi-turn framing rather than a single monolithic prompt.
std::vector<std::int32_t> BuildConversation(
    const nt::Tokenizer& tok, int64_t target_tokens,
    const std::vector<std::pair<double, std::string>>& facts,
    const std::string& question, std::string* error) {
  auto sorted = facts;
  std::sort(sorted.begin(), sorted.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  int64_t sentences = std::max<int64_t>(1, target_tokens / 24);
  std::vector<std::int32_t> ids;
  for (int iter = 0; iter < 12; ++iter) {
    std::string body;
    body.reserve(static_cast<std::size_t>(target_tokens) * 5);
    const int64_t parts = static_cast<int64_t>(facts.size()) + 1;
    int64_t last = 0;
    for (int64_t p = 0; p < parts; ++p) {
      const int64_t end =
          p + 1 == parts ? sentences : (sentences * (p + 1)) / parts;
      if (!sorted.empty() && p < static_cast<int64_t>(sorted.size())) {
        const int64_t fact_at =
            static_cast<int64_t>(sorted[static_cast<std::size_t>(p)].first *
                                 static_cast<double>(sentences));
        const int64_t cut = std::max(last, std::min(fact_at, end));
        body += FillerText(cut - last);
        body += sorted[static_cast<std::size_t>(p)].second;
        body += "\n";
        last = cut;
        body += FillerText(end - last);
        last = end;
      } else {
        body += FillerText(end - last);
        last = end;
      }
    }
    constexpr int kTurns = 4;
    std::vector<nt::Message> messages;
    std::size_t start = 0;
    for (int t = 0; t < kTurns; ++t) {
      std::size_t end = body.size();
      if (t + 1 < kTurns) {
        const std::size_t want =
            body.size() * static_cast<std::size_t>(t + 1) / kTurns;
        end = body.find('\n', want);
        end = end == std::string::npos ? body.size() : end + 1;
      }
      messages.push_back(
          nt::Message::Text("user", body.substr(start, end - start)));
      messages.push_back(nt::Message::Text("assistant", "Noted."));
      start = end;
    }
    messages.push_back(nt::Message::Text("user", question));
    if (!RenderMessages(tok, messages, &ids, error))
      return {};
    const int64_t have = static_cast<int64_t>(ids.size());
    if (std::llabs(have - target_tokens) <=
        std::max<int64_t>(32, target_tokens / 200))
      break;
    const double scale = static_cast<double>(target_tokens - have) / 24.0;
    sentences = std::max<int64_t>(1, sentences + static_cast<int64_t>(scale));
  }
  return ids;
}

/// The assistant-visible answer after the final [THINK] block. A response
/// that never closed thinking has no answer yet (a truncated thinking trace
/// must not satisfy the recall checks).
std::string AnswerPart(const std::string& text) {
  const auto close = text.rfind("[/THINK]");
  if (close != std::string::npos)
    return text.substr(close + 8);
  if (text.find("[THINK]") != std::string::npos)
    return {};
  return text;
}

std::vector<std::int32_t> Generate(Engine& e, Session& s,
                                   const std::vector<std::int32_t>& prompt,
                                   int max_new, const nt::Tokenizer& tok) {
  e.Prefill(s, prompt, true);
  e.Synchronize("longctx prefill");
  std::vector<std::int32_t> out;
  const float* cur = s.logits();
  for (int j = 0; j < max_new; ++j) {
    std::int32_t id = 0;
    e.ArgmaxHost(cur, 1, &id);
    if (id == static_cast<std::int32_t>(tok.eos_id()))
      break;
    out.push_back(id);
    if (j + 1 == max_new)
      break;
    const std::int32_t t = id;
    e.Decode(s, std::span<const std::int32_t>(&t, 1), nullptr);
    cur = s.logits();
  }
  return out;
}

bool Contains(const std::string& text, std::string_view needle) {
  return text.find(needle) != std::string::npos;
}

std::string DecodeIds(const nt::Tokenizer& tok,
                      const std::vector<std::int32_t>& ids) {
  std::vector<nt::TokenId> u(ids.begin(), ids.end());
  return tok.Decode(u);
}

int RunMem(const std::string& model, const std::string& mtp,
           std::size_t mem_ctx) {
  std::string err;
  auto engine = Engine::Load(model, mem_ctx, &err, mtp);
  if (!engine) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  const Config& c = engine->config();
  const bool has_mtp = engine->has_mtp();
  StateLayout trunk(c, false);
  StateLayout all(c, has_mtp);
  std::uint32_t mqa = 0;
  for (const auto& b : c.blocks)
    if (b.mixer == Mixer::kMqa)
      ++mqa;
  const std::size_t trunk_row = trunk.RowBytesPerToken();
  const std::size_t mtp_row =
      all.RowBytesPerToken() - trunk.RowBytesPerToken();
  const std::size_t per_token = all.RowBytesPerToken();
  std::printf("mqa_blocks=%u mtp=%d\n", mqa, has_mtp ? 1 : 0);
  std::printf("row_bytes_per_token trunk=%zu mtp=%zu total=%zu\n", trunk_row,
              mtp_row, per_token);
  std::printf("private_bytes_trunk=%zu private_bytes_all=%zu\n",
              trunk.PrivateBytes(), all.PrivateBytes());
  for (std::size_t ctx : {std::size_t{1} << 20}) {
    const double gb = static_cast<double>(per_token) * ctx / 1e9;
    const double gib = static_cast<double>(per_token) * ctx / 1073741824.0;
    std::printf("context %zu entries: rows %.3f GB (%.3f GiB)\n", ctx, gb,
                gib);
  }
  std::printf("engine session_bytes=%zu demand_mapped_bytes=%zu\n",
              engine->session_bytes(), engine->demand_mapped_bytes());
  auto s = engine->NewSession();
  std::printf("new_session allocated_bytes=%zu position=%zu\n",
              s->allocated_bytes(), s->position());
  return 0;
}

int RunFacts(const std::string& model, const std::string& mtp,
             const std::vector<std::int64_t>& lengths, int max_new,
             bool conversation) {
  std::string err;
  auto tok = nt::Tokenizer::CreateFromGguf(model, &err);
  if (!tok) {
    std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
    return 1;
  }
  const std::int64_t max_len =
      lengths.empty() ? 4096 : *std::max_element(lengths.begin(), lengths.end());
  auto engine = Engine::Load(model,
                             static_cast<std::size_t>(max_len + max_new + 256),
                             &err, mtp);
  if (!engine) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  int failures = 0;
  for (const int64_t len : lengths) {
    const std::vector<std::pair<double, std::string>> recall_facts = {
        {0.05, "Memorandum: Vault North has access code 7391.\n"},
        {0.32, "Memorandum: Vault South has access code 4826.\n"},
        {0.62, "Memorandum: Vault East has access code 9157.\n"},
        {0.92, "Memorandum: Vault West has access code 3604.\n"}};
    const std::string q1 =
        "Report the access codes for Vault North, Vault South, Vault East and "
        "Vault West, in that order, separated by spaces.";
    auto prompt1 =
        conversation
            ? BuildConversation(*tok, len, recall_facts, q1, &err)
            : BuildPrompt(*tok, len, recall_facts, q1, &err);
    if (prompt1.empty()) {
      std::fprintf(stderr, "prompt: %s\n", err.c_str());
      return 1;
    }
    auto s = engine->NewSession();
    const auto t0 = std::chrono::steady_clock::now();
    const auto ids1 = Generate(*engine, *s, prompt1, max_new, *tok);
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    const std::string txt1 = DecodeIds(*tok, ids1);
    const std::string ans1 = AnswerPart(txt1);
    const int got1 = Contains(ans1, "7391") + Contains(ans1, "4826") +
                     Contains(ans1, "9157") + Contains(ans1, "3604");
    std::printf(
        "%s ctx=%lld prompt_tokens=%zu gen=%zu got=%d/4 %.2fs output=%s\n",
        conversation ? "convfacts" : "facts", static_cast<long long>(len),
        prompt1.size(), ids1.size(), got1, sec, txt1.c_str());
    failures += got1 < 4;

    const std::vector<std::pair<double, std::string>> update_facts = {
        {0.08, "Note: the office door code is 7391.\n"},
        {0.78, "Correction: the office door code is now 4826.\n"}};
    const std::string q2 =
        "What is the current office door code, and what was the earlier code "
        "before the correction? Reply exactly as: current=<code> "
        "earlier=<code>.";
    auto prompt2 =
        conversation
            ? BuildConversation(*tok, len, update_facts, q2, &err)
            : BuildPrompt(*tok, len, update_facts, q2, &err);
    auto s2 = engine->NewSession();
    const auto t1 = std::chrono::steady_clock::now();
    const auto ids2 = Generate(*engine, *s2, prompt2, max_new, *tok);
    const double sec2 =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t1)
            .count();
    const std::string txt2 = DecodeIds(*tok, ids2);
    const std::string ans2 = AnswerPart(txt2);
    const bool ok2 = Contains(ans2, "4826") && Contains(ans2, "7391");
    std::printf(
        "%s ctx=%lld prompt_tokens=%zu gen=%zu keep_both=%s %.2fs "
        "output=%s\n",
        conversation ? "convupdate" : "update", static_cast<long long>(len),
        prompt2.size(), ids2.size(), ok2 ? "yes" : "NO", sec2, txt2.c_str());
    failures += !ok2;
  }
  std::printf("longctx facts/forgetting failures=%d\n", failures);
  return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, mtp, lengths_arg = "4096,16384";
  bool mem = false, facts = false, conversation = false;
  std::size_t mem_ctx = std::size_t{1} << 20;
  int max_new = 32;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model")
      model = next();
    else if (a == "--mtp")
      mtp = next();
    else if (a == "--mem")
      mem = true;
    else if (a == "--facts")
      facts = true;
    else if (a == "--conversation")
      conversation = true;
    else if (a == "--lengths")
      lengths_arg = next();
    else if (a == "--mem-ctx")
      mem_ctx = std::strtoull(next().c_str(), nullptr, 10);
    else if (a == "--max-new")
      max_new = std::atoi(next().c_str());
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (model.empty()) {
    std::fprintf(stderr, "--model is required\n");
    return 2;
  }
  try {
    int rc = 0;
    if (mem)
      rc = std::max(rc, RunMem(model, mtp, mem_ctx));
    if (facts || conversation)
      rc = std::max(rc, RunFacts(model, mtp, ParseLengths(lengths_arg),
                                 max_new, conversation));
    return rc;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
