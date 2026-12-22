#include "src/models/nemochonk/vision/image.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <gufo/ext/image.hpp>
#include <stdexcept>
#include <vector>

namespace gufo::models::nemochonk::native_vision {
namespace {

constexpr double kMean[3] = {0.48145466, 0.4578275, 0.40821073};
constexpr double kStd[3] = {0.26862954, 0.26130258, 0.27577711};

struct Taps {
  std::array<int, 4> idx{};
  std::array<float, 4> w{};
};

std::vector<Taps> MakeTaps(int n_dst, int n_src) {
  constexpr float kA = -0.75f;
  const double scale = static_cast<double>(n_src) / n_dst;
  std::vector<Taps> result(n_dst);
  for (int i = 0; i < n_dst; ++i) {
    float f = static_cast<float>((i + 0.5) * scale - 0.5);
    const int i0 = static_cast<int>(std::floor(f));
    f -= i0;
    auto& t = result[i];
    t.w[0] = ((kA * (f + 1) - 5 * kA) * (f + 1) + 8 * kA) * (f + 1) - 4 * kA;
    t.w[1] = ((kA + 2) * f - (kA + 3)) * f * f + 1;
    t.w[2] = ((kA + 2) * (1 - f) - (kA + 3)) * (1 - f) * (1 - f) + 1;
    t.w[3] = 1.0f - t.w[0] - t.w[1] - t.w[2];
    for (int k = 0; k < 4; ++k)
      t.idx[k] = std::min(std::max(i0 - 1 + k, 0), n_src - 1);
  }
  return result;
}

void CompositeOnWhite(const core::RgbaImage& image, std::vector<uint8_t>* rgb) {
  rgb->resize(static_cast<std::size_t>(image.width) * image.height * 3);
  const std::size_t pixels =
      static_cast<std::size_t>(image.width) * image.height;
  for (std::size_t i = 0; i < pixels; ++i) {
    const std::uint8_t* src = image.rgba.data() + i * 4;
    const std::uint32_t alpha = src[3];
    const std::uint32_t inverse = 255 - alpha;
    for (int c = 0; c < 3; ++c) {
      const std::uint32_t value =
          static_cast<std::uint32_t>(src[c]) * alpha + 255u * inverse;
      (*rgb)[i * 3 + c] = static_cast<std::uint8_t>(
          std::min<std::uint32_t>(255, (value + 127) / 255));
    }
  }
}

void ResizeBicubicRgb(const std::vector<uint8_t>& src, int sw, int sh, int dw,
                      int dh, std::vector<float>* dst) {
  const auto tx = MakeTaps(dw, sw);
  const auto ty = MakeTaps(dh, sh);
  std::vector<float> tmp(static_cast<std::size_t>(sh) * dw * 3);
  for (int y = 0; y < sh; ++y) {
    for (int x = 0; x < dw; ++x) {
      for (int c = 0; c < 3; ++c) {
        float v = 0.0f;
        for (int k = 0; k < 4; ++k) {
          const int sx = tx[x].idx[k];
          v += tx[x].w[k] *
               static_cast<float>(
                   src[(static_cast<std::size_t>(y) * sw + sx) * 3 + c]);
        }
        tmp[(static_cast<std::size_t>(y) * dw + x) * 3 + c] = v;
      }
    }
  }
  dst->resize(static_cast<std::size_t>(dw) * dh * 3);
  for (int y = 0; y < dh; ++y) {
    for (int x = 0; x < dw; ++x) {
      for (int c = 0; c < 3; ++c) {
        float v = 0.0f;
        for (int k = 0; k < 4; ++k) {
          const int sy = ty[y].idx[k];
          v +=
              ty[y].w[k] * tmp[(static_cast<std::size_t>(sy) * dw + x) * 3 + c];
        }
        const double normalized =
            (static_cast<double>(v) / 255.0 - kMean[c]) / kStd[c];
        (*dst)[(static_cast<std::size_t>(y) * dw + x) * 3 + c] =
            static_cast<float>(normalized);
      }
    }
  }
}

}  // namespace

PreparedImage DecodeAndPrepareImage(std::span<const std::uint8_t> bytes) {
  if (bytes.empty())
    throw std::invalid_argument("empty image");
  const core::RgbaImage image = core::DecodeImageRgba(bytes);
  if (image.width == 0 || image.height == 0)
    throw std::invalid_argument("image has zero size");
  std::vector<std::uint8_t> rgb;
  CompositeOnWhite(image, &rgb);
  const int width = static_cast<int>(image.width);
  const int height = static_cast<int>(image.height);

  const double ratio = std::max(static_cast<double>(height) / kMaxImageSide,
                                static_cast<double>(width) / kMaxImageSide);
  int scaled_w = width;
  int scaled_h = height;
  if (ratio > 1.0) {
    scaled_w = std::max(1, static_cast<int>(std::nearbyint(width / ratio)));
    scaled_h = std::max(1, static_cast<int>(std::nearbyint(height / ratio)));
  }
  const int tok_w = (scaled_w - 1) / kAlign + 1;
  const int tok_h = (scaled_h - 1) / kAlign + 1;
  const int target_w = tok_w * kAlign;
  const int target_h = tok_h * kAlign;

  PreparedImage result;
  result.width = target_w;
  result.height = target_h;
  result.grid_w = target_w / kPatchSize;
  result.grid_h = target_h / kPatchSize;
  result.tok_w = target_w / kAlign;
  result.tok_h = target_h / kAlign;
  ResizeBicubicRgb(rgb, width, height, target_w, target_h, &result.pixels);
  return result;
}

}  // namespace gufo::models::nemochonk::native_vision
