#include "src/models/nemochonk/probe.hpp"

#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <string>

namespace gufo::models::nemochonk {
namespace {

bool ProbeMistralSafetensorsDirectory(const std::filesystem::path& root) {
  std::error_code error;
  const auto regular = [&](const char* name) {
    return std::filesystem::is_regular_file(root / name, error);
  };
  if (!regular("params.json") ||
      !regular("consolidated.safetensors.index.json") ||
      !regular("tekken.json"))
    return false;
  std::ifstream input(root / "params.json", std::ios::binary);
  if (!input)
    return false;
  const std::string text((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
  if (text.size() > 1u << 20)
    return false;
  try {
    const json::Value params = json::parse(text);
    if (!params.is_object())
      return false;
    const std::string pattern = params.member_str("hybrid_layer_pattern");
    return !pattern.empty() && params.member_size("dim") == 3072 &&
           params.member_size("n_heads") == 16 &&
           params.member_size("head_dim") == 256 &&
           params.member_size("vocab_size") == 262144;
  } catch (...) {
    return false;
  }
}

}  // namespace

bool ProbeNemoChonkNativeGguf(const core::GgufReader& reader) {
  if (reader.GetMetadataString("general.architecture").value_or("") !=
      "nemochonk")
    return false;
  // Upstream nemochonk-nano serves the standard Q8_0-dense + MXFP4-expert
  // Unsloth files; this extension takes the mixed-precision builds with IQ
  // experts or K-quant embeddings/heads (and BF16 dense checkpoints).
  for (const auto& tensor : reader.GetTensors()) {
    switch (tensor.type) {
      case core::GgmlType::kIQ2_XXS:
      case core::GgmlType::kIQ2_XS:
      case core::GgmlType::kIQ3_XXS:
      case core::GgmlType::kQ5_K:
      case core::GgmlType::kQ6_K:
      case core::GgmlType::kBF16:
        return true;
      default:
        break;
    }
  }
  return false;
}

std::optional<sampling::TextSamplingDefaults> NemoChonkSamplingDefaults() {
  sampling::TextSamplingValues values;
  // Mistral's recommended sampling for Mistral 5 Nano.
  values.temperature = 1.0F;
  values.top_p = 1.0F;
  values.min_p = 0.005F;
  return sampling::TextSamplingDefaults{
      .thinking_unspecified = values,
      .thinking_enabled = values,
      .thinking_disabled = values,
  };
}

std::optional<sampling::TextSamplingDefaults> NemoChonkSamplingDefaults(
    const core::GgufReader&) {
  return NemoChonkSamplingDefaults();
}

bool ProbeNemoChonkNative(std::string_view model_root) {
  try {
    std::filesystem::path p(model_root);
    if (!std::filesystem::exists(p)) {
      return false;
    }
    if (std::filesystem::is_regular_file(p)) {
      std::string err;
      auto reader = core::GgufReader::OpenFile(p.string(), &err,
                                               {.allow_unsized_tensors = true});
      return reader && ProbeNemoChonkNativeGguf(*reader);
    }
    if (std::filesystem::is_directory(p)) {
      if (ProbeMistralSafetensorsDirectory(p))
        return true;
      for (const auto& entry : std::filesystem::directory_iterator(p)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".gguf") {
          continue;
        }
        std::string err;
        auto reader = core::GgufReader::OpenFile(
            entry.path().string(), &err, {.allow_unsized_tensors = true});
        if (reader && ProbeNemoChonkNativeGguf(*reader)) {
          return true;
        }
      }
    }
    return false;
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::nemochonk
