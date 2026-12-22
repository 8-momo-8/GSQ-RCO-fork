#include "src/models/nemochonk/probe.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::vector<std::uint8_t> Gguf(const std::string& architecture) {
  std::vector<std::uint8_t> bytes;
  const auto pod = [&]<class T>(T value) {
    const auto offset = bytes.size();
    bytes.resize(offset + sizeof(value));
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
  };
  const auto text = [&](const std::string& value) {
    pod(std::uint64_t{value.size()});
    bytes.insert(bytes.end(), value.begin(), value.end());
  };
  pod(std::uint32_t{0x46554747});
  pod(std::uint32_t{3});
  pod(std::uint64_t{1});
  pod(std::uint64_t{2});
  text("general.architecture");
  pod(std::uint32_t{8});
  text(architecture);
  text("nemochonk.block_count");
  pod(std::uint32_t{4});
  pod(std::uint32_t{41});
  text("blk.0.ffn_down_exps.weight");
  pod(std::uint32_t{1});
  pod(std::uint64_t{256});
  pod(static_cast<std::uint32_t>(gufo::core::GgmlType::kBF16));
  pod(std::uint64_t{0});
  bytes.resize((bytes.size() + 31) / 32 * 32 + 2048);
  return bytes;
}

}  // namespace

int main() {
  try {
    const auto nemochonk = Gguf("nemochonk");
    std::string error;
    auto reader = gufo::core::GgufReader::OpenMemory(nemochonk.data(),
                                                     nemochonk.size(), &error);
    Require(reader != nullptr, error.c_str());
    Require(gufo::models::nemochonk::ProbeNemoChonkNativeGguf(*reader),
            "nemochonk architecture must be claimed");

    const auto other = Gguf("qwen4exp");
    reader =
        gufo::core::GgufReader::OpenMemory(other.data(), other.size(), &error);
    Require(reader != nullptr, error.c_str());
    Require(!gufo::models::nemochonk::ProbeNemoChonkNativeGguf(*reader),
            "other architectures must not be claimed");
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "NemoChonk probe checks passed.\n";
  return 0;
}
