#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "src/models/nemochonk/runtime/source_index.hpp"
#include "src/models/nemochonk/vision/image.hpp"

namespace gufo::models::nemochonk::native_vision {

class VisionEncoder {
public:
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  static std::unique_ptr<VisionEncoder> Load(const SourceIndex& source,
                                             std::string* error);

  /// Encodes one prepared image into projected text rows:
  /// [merged tokens][3072] with one [IMG_BREAK] row between merged rows.
  bool Encode(const PreparedImage& image, std::vector<float>* rows,
              std::string* error) const;

  [[nodiscard]] std::size_t DeviceBytes() const noexcept {
    return weight_bytes_;
  }

private:
  VisionEncoder() = default;

  struct Layer {
    const std::uint16_t* wq{nullptr};
    const std::uint16_t* wk{nullptr};
    const std::uint16_t* wv{nullptr};
    const std::uint16_t* wo{nullptr};
    const std::uint16_t* w1{nullptr};
    const std::uint16_t* w2{nullptr};
    const std::uint16_t* w3{nullptr};
    const float* attn_norm{nullptr};
    const float* ffn_norm{nullptr};
  };

  void* weight_device_{nullptr};
  std::size_t weight_bytes_{0};
  const float* ln_pre_{nullptr};
  const float* pre_norm_{nullptr};
  const std::uint16_t* patch_conv_{nullptr};
  const std::uint16_t* patch_merger_{nullptr};
  const std::uint16_t* adapter_in_{nullptr};
  const std::uint16_t* adapter_out_{nullptr};
  std::array<Layer, 30> layers_{};
  std::vector<float> img_break_host_;
  mutable std::mutex encode_mutex_;
};

}  // namespace gufo::models::nemochonk::native_vision
