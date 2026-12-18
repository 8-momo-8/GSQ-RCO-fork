#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "src/models/nemochonk/runtime/engine.hpp"

namespace {

using gufo::models::nemochonk::kNVocab;
using gufo::models::nemochonk::NemoModel;
using gufo::models::nemochonk::NemoOptions;
using gufo::models::nemochonk::NemoSession;

std::pair<int, float> TopToken(std::span<const float> logits) {
  int best = 0;
  float value = logits[0];
  for (std::size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > value) {
      value = logits[i];
      best = static_cast<int>(i);
    }
  }
  return {best, value};
}

bool EvalOne(NemoSession& session, int token, std::string* error) {
  const std::uint32_t row = 0;
  return session.Evaluate(&token, 1, session.Position(),
                          std::span<const std::uint32_t>(&row, 1), error);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: nemochonk_mtp_test <model-dir> [prompt] [tokens]\n";
    return 2;
  }
  const std::string path = argv[1];
  const std::string prompt =
      argc > 2 ? argv[2] : "What is 2+2? Answer with one number.";
  const int steps = argc > 3 ? std::atoi(argv[3]) : 24;
  NemoOptions options;
  options.max_context = 4096;
  options.load_mtp = true;
  options.dense_q8 = std::getenv("NEMO_BF16") == nullptr;
  std::string error;
  auto model = NemoModel::Load(path, options, &error);
  if (!model) {
    std::cerr << "load failed: " << error << "\n";
    return 1;
  }
  std::cout << "loaded " << model->ResidentBytes() << " bytes\n";
  auto base = model->CreateSession(options.max_context, false, &error);
  auto mtp = model->CreateSession(options.max_context, true, &error);
  if (!base || !mtp) {
    std::cerr << "session failed: " << error << "\n";
    return 1;
  }
  const auto encoded = model->Tokenizer().Encode(prompt, true);
  std::vector<int> ids(encoded.begin(), encoded.end());
  if (ids.empty()) {
    std::cerr << "empty prompt\n";
    return 1;
  }
  const std::uint32_t last = static_cast<std::uint32_t>(ids.size() - 1);
  if (!base->Evaluate(ids.data(), static_cast<std::uint32_t>(ids.size()), 0,
                      std::span<const std::uint32_t>(&last, 1), &error) ||
      !mtp->Evaluate(ids.data(), static_cast<std::uint32_t>(ids.size()), 0,
                     std::span<const std::uint32_t>(&last, 1), &error)) {
    std::cerr << "prefill failed: " << error << "\n";
    return 1;
  }
  if (!mtp->MtpCatchUp(ids.data(), static_cast<std::uint32_t>(ids.size()), 0,
                       mtp->LastHidden().data(), &error)) {
    std::cerr << "mtp catch-up failed: " << error << "\n";
    return 1;
  }

  // Baseline greedy sequence and target logits at each position.
  std::vector<int> base_tokens;
  std::vector<std::vector<float>> base_logits;
  for (int step = 0; step <= steps; ++step) {
    if (base->LogitsRows() != 1 || base->LastLogits().size() != kNVocab) {
      std::cerr << "bad baseline logits at step " << step << "\n";
      return 1;
    }
    base_logits.emplace_back(base->LastLogits().begin(),
                             base->LastLogits().end());
    if (step == steps)
      break;
    const int token = TopToken(base_logits.back()).first;
    base_tokens.push_back(token);
    if (!EvalOne(*base, token, &error)) {
      std::cerr << "baseline decode failed: " << error << "\n";
      return 1;
    }
  }

  auto max_diff = [](std::span<const float> a, std::span<const float> b) {
    float worst = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i)
      worst = std::max(worst, std::fabs(a[i] - b[i]));
    return worst;
  };
  const std::vector<float> initial_logits(mtp->LastLogits().begin(),
                                          mtp->LastLogits().end());
  std::cout << "initial logits max diff="
            << max_diff(initial_logits, base_logits[0]) << "\n";

  if (const char* dump_path = std::getenv("NEMO_MTP_LOGITS_OUT")) {
    const int anchor = TopToken(initial_logits).first;
    mtp->MtpBeginDrafts();
    if (!mtp->MtpDraftStep(anchor, static_cast<std::uint32_t>(ids.size()),
                           &error)) {
      std::cerr << "mtp dump draft failed: " << error << "\n";
      return 1;
    }
    if (FILE* file = std::fopen(dump_path, "wb")) {
      std::fwrite(mtp->MtpLogits().data(), sizeof(float),
                  mtp->MtpLogits().size(), file);
      std::fclose(file);
    }
    std::cout << "anchor=" << anchor
              << " draft_top=" << TopToken(mtp->MtpLogits()).first << "\n";
  }
  // Keep a snapshot at the prompt frontier for rollback tests.
  std::vector<std::uint8_t> prompt_snapshot;
  if (!mtp->SaveSnapshot(&prompt_snapshot, &error)) {
    std::cerr << "save snapshot failed: " << error << "\n";
    return 1;
  }

  // Greedy speculative rollouts using the MTP draft and target verification.
  int generated = 0;
  int total_drafts = 0;
  int total_accepted = 0;
  int rounds = 0;
  while (generated < steps) {
    if (mtp->Position() != ids.size() + generated) {
      std::cerr << "position mismatch at generated=" << generated << "\n";
      return 1;
    }
    const std::vector<float> current(mtp->LastLogits().begin(),
                                     mtp->LastLogits().end());
    const int anchor = TopToken(current).first;
    if (anchor != base_tokens[generated]) {
      std::cerr << "anchor mismatch at " << generated << ": " << anchor
                << " vs " << base_tokens[generated] << "\n";
      return 1;
    }
    const int drafts = std::min(3, steps - generated - 1);
    const std::uint32_t position = mtp->Position();
    mtp->MtpBeginDrafts();
    std::array<int, 4> chain{};
    chain[0] = anchor;
    for (int i = 0; i < drafts; ++i) {
      const int input = chain[i];
      if (!mtp->MtpDraftStep(input, position + i, &error)) {
        std::cerr << "mtp draft failed: " << error << "\n";
        return 1;
      }
      chain[i + 1] = TopToken(mtp->MtpLogits()).first;
    }
    if (!mtp->EvaluateVerify(chain.data(), drafts + 1, position, &error)) {
      std::cerr << "verify failed: " << error << "\n";
      return 1;
    }
    float verify_diff = 0.0f;
    int accepted = 0;
    for (int i = 0; i < drafts; ++i) {
      const std::span<const float> row(
          mtp->LastLogits().data() + static_cast<std::size_t>(i) * kNVocab,
          kNVocab);
      // Row i corresponds to the prefix through chain[i]. As long as all
      // earlier drafts were accepted, that is the baseline prefix.
      verify_diff =
          std::max(verify_diff, max_diff(row, base_logits[generated + 1 + i]));
      const int top = TopToken(row).first;
      if (top != base_tokens[generated + 1 + i]) {
        std::cerr << "verify top mismatch at row " << i << "\n";
        return 1;
      }
      if (chain[i + 1] != top)
        break;
      ++accepted;
    }
    total_drafts += drafts;
    total_accepted += accepted;
    ++rounds;
    const std::uint32_t keep = 1 + static_cast<std::uint32_t>(accepted);
    if (!mtp->CommitVerified(keep, position, &error)) {
      std::cerr << "commit failed: " << error << "\n";
      return 1;
    }
    if (!mtp->MtpCatchUp(chain.data(), keep, position, mtp->LastHidden().data(),
                         &error)) {
      std::cerr << "mtp catch-up after verify failed: " << error << "\n";
      return 1;
    }
    for (std::uint32_t i = 0; i < keep; ++i) {
      if (generated + static_cast<int>(i) >= steps)
        break;
      if (chain[i] != base_tokens[generated + i]) {
        std::cerr << "emitted token mismatch\n";
        return 1;
      }
    }
    generated += static_cast<int>(keep);
    const std::vector<float> next(mtp->LastLogits().begin(),
                                  mtp->LastLogits().end());
    if (generated <= steps) {
      const float diff = max_diff(next, base_logits[generated]);
      if (diff > 0.5f) {
        std::cerr << "post-commit logits drift=" << diff << "\n";
        return 1;
      }
    }
    std::cout << "round " << rounds << " drafts=" << drafts
              << " accepted=" << accepted << " verify_max_diff=" << verify_diff
              << " generated=" << generated << "\n";
  }
  std::cout << "accepted " << total_accepted << "/" << total_drafts
            << " drafts over " << rounds << " rounds\n";

  // Rollback tests: verify each accepted prefix restores the exact target
  // state (GDP/conv snapshots) and matches the sequential baseline.
  for (std::uint32_t keep = 1; keep <= 3; ++keep) {
    if (!mtp->LoadSnapshot(prompt_snapshot, &error)) {
      std::cerr << "load snapshot failed: " << error << "\n";
      return 1;
    }
    const std::uint32_t position = mtp->Position();
    std::array<int, 4> chain{};
    for (int i = 0; i < 4; ++i)
      chain[i] = base_tokens[i];
    if (!mtp->EvaluateVerify(chain.data(), 4, position, &error)) {
      std::cerr << "rollback verify failed: " << error << "\n";
      return 1;
    }
    if (!mtp->CommitVerified(keep, position, &error)) {
      std::cerr << "rollback commit failed: " << error << "\n";
      return 1;
    }
    if (!mtp->MtpCatchUp(chain.data(), keep, position, mtp->LastHidden().data(),
                         &error)) {
      std::cerr << "rollback catch-up failed: " << error << "\n";
      return 1;
    }
    const std::vector<float> logits(mtp->LastLogits().begin(),
                                    mtp->LastLogits().end());
    const float diff = max_diff(logits, base_logits[keep]);
    const int top = TopToken(logits).first;
    std::cout << "rollback keep=" << keep << " diff=" << diff << " top=" << top
              << " expected=" << base_tokens[keep] << "\n";
    if (top != base_tokens[keep] || diff > 0.5f) {
      std::cerr << "rollback state mismatch\n";
      return 1;
    }
  }
  return 0;
}
