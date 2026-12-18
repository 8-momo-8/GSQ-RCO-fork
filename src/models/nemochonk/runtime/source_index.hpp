#pragma once

#include <cstdint>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace gufo::models::nemochonk {

struct SourceTensor {
  const std::uint8_t* data{nullptr};
  safetensors::Dtype dtype{safetensors::Dtype::kU8};
  std::vector<std::uint64_t> shape;
  std::uint64_t bytes{0};
};

struct SourceIndex {
  std::vector<std::unique_ptr<platform::ReadOnlyMappedFile>> mappings;
  std::vector<core::GgufMappedRegion> regions;
  std::unordered_map<std::string, SourceTensor> tensors;

  const SourceTensor* Find(const std::string& name) const {
    const auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
  }
};

bool LoadSourceIndex(const std::filesystem::path& dir, SourceIndex* index,
                     std::string* error);

}  // namespace gufo::models::nemochonk
