#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gufo::models::nemochonk::native_vision {

inline constexpr int kPatchSize = 14;
inline constexpr int kSpatialMerge = 2;
inline constexpr int kAlign = kPatchSize * kSpatialMerge;
inline constexpr int kMaxImageSide = 1540;

struct PreparedImage {
  int width{0};   // resized width, multiple of kAlign
  int height{0};  // resized height, multiple of kAlign
  int grid_w{0};  // raw patch grid width = width / 14
  int grid_h{0};  // raw patch grid height = height / 14
  int tok_w{0};   // merged token grid width = width / 28
  int tok_h{0};   // merged token grid height = height / 28
  // Normalized pixels, row-major [y][x][rgb].
  std::vector<float> pixels;

  [[nodiscard]] std::size_t ImageChunkTokens() const noexcept {
    // One [IMG_BREAK] embedding between consecutive merged token rows.
    return static_cast<std::size_t>(tok_w) * tok_h +
           static_cast<std::size_t>(tok_h > 0 ? tok_h - 1 : 0);
  }
};

PreparedImage DecodeAndPrepareImage(std::span<const std::uint8_t> bytes);

}  // namespace gufo::models::nemochonk::native_vision
