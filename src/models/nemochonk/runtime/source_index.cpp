#include "src/models/nemochonk/runtime/source_index.hpp"

#include <algorithm>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <unordered_set>

namespace gufo::models::nemochonk {
namespace {

using platform::ReadOnlyMappedFile;

bool ReadTextFile(const std::filesystem::path& path, std::string* out,
                  std::string* error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    if (error != nullptr)
      *error = "cannot open " + path.string();
    return false;
  }
  out->assign(std::istreambuf_iterator<char>(input),
              std::istreambuf_iterator<char>());
  if (input.bad()) {
    if (error != nullptr)
      *error = "cannot read " + path.string();
    return false;
  }
  return true;
}

}  // namespace

bool LoadSourceIndex(const std::filesystem::path& dir, SourceIndex* index,
                     std::string* error) {
  const auto fail = [&](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
    return false;
  };
  const auto index_path = dir / "consolidated.safetensors.index.json";
  std::string index_text;
  if (!ReadTextFile(index_path, &index_text, error))
    return false;
  json::Value root;
  try {
    root = json::parse(index_text);
  } catch (const std::exception& failure) {
    return fail("cannot parse " + index_path.string() + ": " + failure.what());
  }
  const auto* weight_map = root.find("weight_map");
  if (weight_map == nullptr || !weight_map->is_object())
    return fail(index_path.string() + " has no weight_map object");
  std::vector<std::string> shard_names;
  std::unordered_set<std::string> seen_shards;
  for (const auto& [name, value] : weight_map->members()) {
    (void)name;
    if (!value.is_string())
      return fail("weight_map entry is not a string");
    const std::string shard = value.str();
    if (seen_shards.insert(shard).second)
      shard_names.push_back(shard);
  }
  std::sort(shard_names.begin(), shard_names.end());
  for (std::size_t i = 0; i < shard_names.size(); ++i) {
    const auto path = dir / shard_names[i];
    std::string open_error;
    ReadOnlyMappedFile mapped = ReadOnlyMappedFile::Open(path, &open_error);
    if (!mapped.valid())
      return fail(open_error.empty() ? "cannot map " + path.string()
                                     : open_error);
    auto owned = std::make_unique<ReadOnlyMappedFile>(std::move(mapped));
    safetensors::Header header;
    try {
      header = safetensors::Parse(std::span(
          reinterpret_cast<const std::byte*>(owned->data()), owned->size()));
    } catch (const std::exception& failure) {
      return fail(path.string() + ": " + failure.what());
    }
    for (const auto& entry : header.tensors) {
      if (entry.name.ends_with(".qscale_weight"))
        continue;
      const std::uint64_t element_bits = safetensors::Bits(entry.dtype);
      if (element_bits == 0 || element_bits % 8 != 0)
        return fail("unsupported dtype for " + entry.name);
      std::uint64_t elements = 1;
      for (const std::uint64_t d : entry.shape)
        elements *= d;
      const std::uint64_t expected_bytes = elements * (element_bits / 8);
      if (expected_bytes != entry.end - entry.begin)
        return fail("tensor " + entry.name + " has inconsistent byte size");
      SourceTensor tensor;
      tensor.data = owned->data() + header.payload_offset + entry.begin;
      tensor.dtype = entry.dtype;
      tensor.shape = entry.shape;
      tensor.bytes = expected_bytes;
      if (!index->tensors.emplace(entry.name, std::move(tensor)).second)
        return fail("duplicate tensor " + entry.name);
    }
    index->regions.push_back(core::GgufMappedRegion{
        .data = owned->data(),
        .size = owned->size(),
        .file_descriptor = owned->PlatformHandle(),
        .source_path = path,
    });
    index->mappings.push_back(std::move(owned));
  }
  return true;
}

}  // namespace gufo::models::nemochonk
