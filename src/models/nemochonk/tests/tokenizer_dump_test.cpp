#include <cstdint>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/nemochonk/text/tokenizer.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: nemochonk_tokenizer_dump <model.gguf|dir> [text...]\n";
    return 2;
  }
  std::string error;
  std::unique_ptr<gufo::models::nemochonk::text::Tokenizer> tokenizer;
  const std::filesystem::path model_path(argv[1]);
  if (std::filesystem::is_directory(model_path) &&
      std::filesystem::is_regular_file(model_path / "tekken.json")) {
    tokenizer = gufo::models::nemochonk::text::Tokenizer::CreateFromTekkenJson(
        (model_path / "tekken.json").string(), &error);
  } else {
    auto reader = gufo::core::GgufReader::OpenFile(
        argv[1], &error, {.allow_unsized_tensors = true});
    if (!reader) {
      std::cerr << "open failed: " << error << "\n";
      return 1;
    }
    tokenizer = gufo::models::nemochonk::text::Tokenizer::CreateFromGguf(
        *reader, &error);
  }
  if (!tokenizer) {
    std::cerr << "tokenizer failed: " << error << "\n";
    return 1;
  }
  std::cout << "vocab=" << tokenizer->VocabSize() << " bos="
            << (tokenizer->FindSpecial("<s>") ? *tokenizer->FindSpecial("<s>")
                                              : 0xFFFFFFFFu)
            << " eos=" << tokenizer->eos_id() << "\n";
  for (int i = 2; i < argc; ++i) {
    const auto tokens = tokenizer->Encode(argv[i], true);
    std::cout << "text: " << argv[i] << "\nids:";
    for (const auto token : tokens) {
      std::cout << ' ' << token;
    }
    std::cout << "\nroundtrip: " << tokenizer->Decode(tokens) << "\n";
  }
  return 0;
}
