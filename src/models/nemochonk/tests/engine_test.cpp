#include "src/models/nemochonk/runtime/engine.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr
        << "usage: nemochonk_native_test <model.gguf> [prompt] [max_tokens]\n";
    return 2;
  }
  const std::string path = argv[1];
  const std::string prompt = argc > 2 ? argv[2] : "Hello";
  const int max_tokens = argc > 3 ? std::atoi(argv[3]) : 8;
  std::vector<int> raw_tokens;
  if (const char* raw = std::getenv("NEMO_TOKEN_IDS")) {
    const std::string text(raw);
    std::size_t start = 0;
    while (start <= text.size()) {
      const std::size_t comma = text.find(',', start);
      const std::string part =
          text.substr(start, comma == std::string::npos ? std::string::npos
                                                        : comma - start);
      if (!part.empty())
        raw_tokens.push_back(std::atoi(part.c_str()));
      if (comma == std::string::npos)
        break;
      start = comma + 1;
    }
  }
  gufo::models::nemochonk::NemoOptions options;
  options.max_context = 4096;
  options.dense_q8 = std::getenv("NEMO_BF16") == nullptr;
  options.npu = std::getenv("NEMO_NPU") != nullptr;
  std::string error;
  auto model = gufo::models::nemochonk::NemoModel::Load(path, options, &error);
  if (!model) {
    std::cerr << "load failed: " << error << "\n";
    return 1;
  }
  std::cout << "loaded " << model->ModelName()
            << " weights=" << model->ResidentBytes() << " bytes\n";
  auto session = model->CreateSession(options.max_context, false, &error);
  if (!session) {
    std::cerr << "session failed: " << error << "\n";
    return 1;
  }
  const auto tokens = model->Tokenizer().Encode(prompt, true);
  std::vector<int> ids;
  if (!raw_tokens.empty()) {
    ids = raw_tokens;
  } else {
    ids.assign(tokens.begin(), tokens.end());
  }
  std::cout << "prompt tokens:";
  for (auto t : ids)
    std::cout << ' ' << t;
  std::cout << "\n";
  if (ids.empty()) {
    std::cerr << "empty prompt\n";
    return 1;
  }
  const std::uint32_t last = static_cast<std::uint32_t>(ids.size() - 1);
  const bool incremental = std::getenv("NEMO_INCREMENTAL") != nullptr;
  if (incremental) {
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const int id = ids[i];
      const std::uint32_t row = 0;
      if (!session->Evaluate(&id, 1, static_cast<std::uint32_t>(i),
                             std::span<const std::uint32_t>(&row, 1), &error)) {
        std::cerr << "eval failed at " << i << ": " << error << "\n";
        return 1;
      }
    }
  } else {
    for (std::size_t offset = 0; offset < ids.size(); offset += 512) {
      const std::size_t count = std::min<std::size_t>(512, ids.size() - offset);
      const bool final = offset + count == ids.size();
      const std::uint32_t row = static_cast<std::uint32_t>(count - 1);
      const std::span<const std::uint32_t> rows =
          final ? std::span<const std::uint32_t>(&row, 1)
                : std::span<const std::uint32_t>();
      if (!session->Evaluate(
              ids.data() + offset, static_cast<std::uint32_t>(count),
              static_cast<std::uint32_t>(offset), rows, &error)) {
        std::cerr << "eval failed at " << offset << ": " << error << "\n";
        return 1;
      }
    }
  }
  const auto& logits = session->LastLogits();
  if (const char* out = std::getenv("NEMO_LOGITS_OUT")) {
    if (FILE* file = std::fopen(out, "wb")) {
      std::fwrite(logits.data(), sizeof(float), logits.size(), file);
      std::fclose(file);
    }
  }
  int generated = 0;
  while (generated < max_tokens) {
    const auto& row = logits.size() >= 262144
                          ? std::span<const float>(logits.data(), 262144)
                          : std::span<const float>(logits);
    int best = 0;
    float best_value = row[0];
    for (int i = 1; i < static_cast<int>(row.size()); ++i) {
      if (row[i] > best_value) {
        best_value = row[i];
        best = i;
      }
    }
    const std::string piece =
        model->Tokenizer().Decode(std::span<const std::uint32_t>(
            reinterpret_cast<const std::uint32_t*>(&best), 1));
    std::cout << "token " << best << " logit=" << best_value << " piece='"
              << piece << "'\n";
    ++generated;
    if (best == 2)
      break;
    const std::uint32_t row0 = 0;
    const int tok = best;
    if (!session->Evaluate(&tok, 1, session->Position(),
                           std::span<const std::uint32_t>(&row0, 1), &error)) {
      std::cerr << "decode failed: " << error << "\n";
      return 1;
    }
  }
  return 0;
}
