#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/models/nemochonk/runtime/dense_npu.hpp"
#include "src/models/nemochonk/runtime/engine.hpp"
#include "src/models/nemochonk/runtime/source_index.hpp"
#include "src/models/nemochonk/runtime/workspace.hpp"
#include "src/models/nemochonk/vision/encoder.hpp"

namespace gufo::models::nemochonk {
namespace {

constexpr std::uint32_t kQ8BlockValues = 32;
constexpr std::uint32_t kQ8BlockBytes = 36;  // f32 scale + 32 int8 values

float Bf16ToF32(std::uint16_t bits) {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
  float v;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

std::uint16_t F32ToF16Bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xffu) - 127 + 15;
  std::uint32_t mant = bits & 0x7fffffu;
  if (exp <= 0) {
    if (exp < -10)
      return static_cast<std::uint16_t>(sign);
    mant |= 0x800000u;
    const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
    const std::uint32_t half_mant = mant >> shift;
    const std::uint32_t rem = mant & ((1u << shift) - 1u);
    const std::uint32_t halfway = 1u << (shift - 1u);
    std::uint32_t rounded = half_mant;
    if (rem > halfway || (rem == halfway && (half_mant & 1u)))
      ++rounded;
    return static_cast<std::uint16_t>(sign | rounded);
  }
  if (exp >= 31)
    return static_cast<std::uint16_t>(sign | 0x7c00u);
  const std::uint32_t rem = mant & 0x1fffu;
  std::uint32_t half_mant = mant >> 13;
  if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
    ++half_mant;
    if (half_mant == 0x400u) {
      half_mant = 0;
      ++exp;
      if (exp >= 31)
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
  }
  return static_cast<std::uint16_t>(
      sign | (static_cast<std::uint32_t>(exp) << 10) | half_mant);
}

float F16ToF32(std::uint16_t bits) {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
  const std::uint32_t exp = (bits >> 10) & 0x1fu;
  std::uint32_t mant = bits & 0x3ffu;
  std::uint32_t out;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      int e = -1;
      do {
        e++;
        mant <<= 1;
      } while ((mant & 0x400u) == 0);
      out = sign | (static_cast<std::uint32_t>(127 - 15 - e) << 23) |
            (mant & 0x3ffu) << 13;
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | mant << 13;
  } else {
    out = sign | (exp + 127 - 15) << 23 | mant << 13;
  }
  float v;
  std::memcpy(&v, &out, sizeof(v));
  return v;
}

float Sigmoid(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

std::string ShapeString(const std::vector<std::uint64_t>& dims) {
  std::string out = "[";
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (i != 0)
      out += ", ";
    out += std::to_string(dims[i]);
  }
  out += "]";
  return out;
}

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

void QuantizeQ8Row(const std::uint8_t* source_bf16, std::uint32_t cols,
                   std::uint8_t* destination) {
  const std::uint32_t blocks = cols / kQ8BlockValues;
  // Row split layout: [cols int8 codes][blocks f32 scales].
  auto* codes = reinterpret_cast<std::int8_t*>(destination);
  auto* scales = reinterpret_cast<float*>(destination + cols);
  for (std::uint32_t b = 0; b < blocks; ++b) {
    const std::uint8_t* source = source_bf16 + (std::size_t)b * 64;
    float values[32];
    float amax = 0.0f;
    for (std::uint32_t i = 0; i < 32; ++i) {
      std::uint16_t bits;
      std::memcpy(&bits, source + i * 2, sizeof(bits));
      const float v = Bf16ToF32(bits);
      values[i] = v;
      amax = std::max(amax, std::fabs(v));
    }
    const float scale = amax / 127.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    scales[b] = scale;
    for (std::uint32_t i = 0; i < 32; ++i) {
      int q = static_cast<int>(std::lrintf(values[i] * inv));
      q = std::clamp(q, -127, 127);
      codes[(std::size_t)b * 32 + i] = static_cast<std::int8_t>(q);
    }
  }
}

void QuantizeQ8PackedRow(const std::uint8_t* source_bf16, std::uint32_t cols,
                         std::uint32_t ldq, std::uint8_t* codes,
                         std::uint16_t* scales) {
  const std::uint32_t blocks = cols / kQ8BlockValues;
  for (std::uint32_t b = 0; b < blocks; ++b) {
    const std::uint8_t* source = source_bf16 + (std::size_t)b * 64;
    float values[32];
    float amax = 0.0f;
    for (std::uint32_t i = 0; i < 32; ++i) {
      std::uint16_t bits;
      std::memcpy(&bits, source + i * 2, sizeof(bits));
      const float v = Bf16ToF32(bits);
      values[i] = v;
      amax = std::max(amax, std::fabs(v));
    }
    const float raw_scale = amax / 127.0f;
    const std::uint16_t scale_bits = F32ToF16Bits(raw_scale);
    const float scale = F16ToF32(scale_bits);
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    scales[b] = scale_bits;
    std::int8_t* dst = reinterpret_cast<std::int8_t*>(codes) + b * 32;
    for (std::uint32_t i = 0; i < 32; ++i) {
      int q = static_cast<int>(std::lrintf(values[i] * inv));
      q = std::clamp(q, -127, 127);
      dst[i] = static_cast<std::int8_t>(q);
    }
  }
  if (ldq > cols)
    std::memset(codes + cols, 0, ldq - cols);
}

struct RawUpload {
  const void* source{nullptr};
  std::size_t bytes{0};
  std::size_t offset{0};
  const char* name{nullptr};
};

struct ConvertedUpload {
  std::vector<std::uint8_t> bytes;
  std::size_t offset{0};
};

enum class VecTransform { kIdentity, kSigmoid, kTwoSigmoid, kNegExp };

struct RowOrder {
  std::uint32_t heads{0};
  std::uint32_t steps{0};
  std::uint32_t dim{0};
  bool active{false};

  [[nodiscard]] std::uint32_t SourceRow(std::uint32_t row) const {
    if (!active)
      return row;
    const std::uint32_t step = row / (heads * dim);
    const std::uint32_t rem = row % (heads * dim);
    const std::uint32_t head = rem / dim;
    const std::uint32_t d = rem % dim;
    return head * (steps * dim) + step * dim + d;
  }
};

struct BlockInfo {
  std::uint32_t source_layer{0};
  char mixer{'M'};
  bool dense_ffn{false};
  bool moe_ffn{false};
};

bool ParsePattern(const std::string& pattern, std::vector<BlockInfo>* blocks,
                  std::string* error) {
  blocks->clear();
  std::uint32_t pos = 0;
  while (pos < pattern.size()) {
    if (pattern[pos] != 'M' && pattern[pos] != '*') {
      if (error)
        *error = "invalid hybrid_layer_pattern at " + std::to_string(pos);
      return false;
    }
    BlockInfo info;
    info.source_layer = pos;
    info.mixer = pattern[pos++];
    if (pos < pattern.size() && (pattern[pos] == '-' || pattern[pos] == 'E')) {
      if (pattern[pos] == '-')
        info.dense_ffn = true;
      else
        info.moe_ffn = true;
      ++pos;
    }
    blocks->push_back(info);
  }
  if (blocks->size() != kNLayer) {
    if (error)
      *error = "hybrid_layer_pattern has " + std::to_string(blocks->size()) +
               " blocks, expected " + std::to_string(kNLayer);
    return false;
  }
  return true;
}

struct Builder {
  const SourceIndex& source;
  bool dense_q8{true};
  bool lowbit_dense{false};
  bool custom_mx4i{false};
  std::vector<std::string> lowbit_skip;
  int lowbit_bits{4};
  std::vector<std::pair<std::string, int>> lowbit_bits_map;
  std::string* error{nullptr};
  DenseNpu* npu{nullptr};
  bool ok{true};
  std::size_t bytes{0};
  std::vector<RawUpload> raw;
  std::vector<ConvertedUpload> converted;
  std::vector<std::function<void(char*)>> fixups;

  void Fail(std::string message) {
    if (ok && error != nullptr)
      *error = std::move(message);
    ok = false;
  }

  std::size_t Reserve(std::size_t size) {
    const std::size_t offset = (bytes + 255) & ~std::size_t{255};
    bytes = offset + size;
    return offset;
  }

  const SourceTensor* Require(const std::string& name, safetensors::Dtype dtype,
                              const std::vector<std::uint64_t>& shape) {
    const auto* tensor = source.Find(name);
    if (tensor == nullptr) {
      Fail("missing tensor " + name);
      return nullptr;
    }
    if (tensor->dtype != dtype) {
      Fail("tensor " + name + " has dtype " +
           std::string(safetensors::Name(tensor->dtype)) + ", expected " +
           std::string(safetensors::Name(dtype)));
      return nullptr;
    }
    if (tensor->shape != shape) {
      Fail("tensor " + name + " has shape " + ShapeString(tensor->shape) +
           ", expected " + ShapeString(shape));
      return nullptr;
    }
    return tensor;
  }

  float ReadFloat(const SourceTensor& tensor, std::uint64_t index) {
    const std::uint8_t* base = tensor.data;
    switch (tensor.dtype) {
      case safetensors::Dtype::kF32: {
        float v;
        std::memcpy(&v, base + index * 4, sizeof(v));
        return v;
      }
      case safetensors::Dtype::kBF16: {
        std::uint16_t b;
        std::memcpy(&b, base + index * 2, sizeof(b));
        return Bf16ToF32(b);
      }
      case safetensors::Dtype::kF16: {
        std::uint16_t b;
        std::memcpy(&b, base + index * 2, sizeof(b));
        return F16ToF32(b);
      }
      default:
        return 0.0f;
    }
  }

  bool BindVec(const std::string& name, VecF32* out, std::uint32_t size,
               VecTransform transform = VecTransform::kIdentity) {
    const auto* tensor = source.Find(name);
    if (tensor == nullptr) {
      Fail("missing tensor " + name);
      return false;
    }
    const bool float_dtype = tensor->dtype == safetensors::Dtype::kBF16 ||
                             tensor->dtype == safetensors::Dtype::kF32 ||
                             tensor->dtype == safetensors::Dtype::kF16;
    if (!float_dtype || tensor->shape != std::vector<std::uint64_t>{size}) {
      Fail("tensor " + name + " has unexpected dtype or shape");
      return false;
    }
    ConvertedUpload item;
    item.bytes.resize((std::size_t)size * sizeof(float));
    auto* dst = reinterpret_cast<float*>(item.bytes.data());
    for (std::uint32_t i = 0; i < size; ++i) {
      float v = ReadFloat(*tensor, i);
      switch (transform) {
        case VecTransform::kSigmoid:
          v = Sigmoid(v);
          break;
        case VecTransform::kTwoSigmoid:
          v = 2.0f * Sigmoid(v);
          break;
        case VecTransform::kNegExp:
          v = -std::exp(v);
          break;
        case VecTransform::kIdentity:
          break;
      }
      dst[i] = v;
    }
    item.offset = Reserve(item.bytes.size());
    const std::size_t offset = item.offset;
    converted.push_back(std::move(item));
    out->size = size;
    fixups.push_back([out, offset](char* base) {
      out->data = reinterpret_cast<const float*>(base + offset);
    });
    return true;
  }

  bool BindMix(const std::string& name, VecF32* out) {
    const auto* tensor = Require(name, safetensors::Dtype::kBF16, {kNStreams});
    if (tensor == nullptr)
      return false;
    ConvertedUpload item;
    item.bytes.resize(kNStreams * sizeof(float));
    auto* dst = reinterpret_cast<float*>(item.bytes.data());
    for (std::uint32_t i = 0; i < kNStreams; ++i) {
      const float retention = ReadFloat(*tensor, i);
      dst[i] = 1.0f - 0.1f * Sigmoid(-retention);
    }
    item.offset = Reserve(item.bytes.size());
    const std::size_t offset = item.offset;
    converted.push_back(std::move(item));
    out->size = kNStreams;
    fixups.push_back([out, offset](char* base) {
      out->data = reinterpret_cast<const float*>(base + offset);
    });
    return true;
  }

  bool BindConv(const std::string& prefix, VecF32* out) {
    const auto* q = Require(prefix + "q_conv1d.weight",
                            safetensors::Dtype::kBF16, {3072, 4});
    const auto* k = Require(prefix + "k_conv1d.weight",
                            safetensors::Dtype::kBF16, {9216, 4});
    const auto* v = Require(prefix + "v_conv1d.weight",
                            safetensors::Dtype::kBF16, {4608, 4});
    if (q == nullptr || k == nullptr || v == nullptr)
      return false;
    ConvertedUpload item;
    item.bytes.resize((std::size_t)kNGdpChannels * 4 * sizeof(float));
    auto* dst = reinterpret_cast<float*>(item.bytes.data());
    auto copy_rows = [&](const SourceTensor& tensor, RowOrder order,
                         std::uint32_t dst_channel, std::uint32_t rows) {
      for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint32_t src_row = order.SourceRow(r);
        for (std::uint32_t tap = 0; tap < 4; ++tap)
          dst[(std::size_t)(dst_channel + r) * 4 + tap] =
              ReadFloat(tensor, (std::uint64_t)src_row * 4 + tap);
      }
    };
    copy_rows(*q, RowOrder{}, 0, 3072);
    copy_rows(*k, RowOrder{24, 3, 128, true}, 3072, 9216);
    copy_rows(*v, RowOrder{24, 3, 64, true}, 3072 + 9216, 4608);
    item.offset = Reserve(item.bytes.size());
    const std::size_t offset = item.offset;
    converted.push_back(std::move(item));
    out->size = kNGdpChannels * 4;
    fixups.push_back([out, offset](char* base) {
      out->data = reinterpret_cast<const float*>(base + offset);
    });
    return true;
  }

  bool BindDense(const std::string& name, DenseWeight* out, std::uint32_t rows,
                 std::uint32_t cols, RowOrder order = RowOrder{},
                 bool npu_offload = false) {
    const auto* tensor = Require(name, safetensors::Dtype::kBF16, {rows, cols});
    if (tensor == nullptr)
      return false;
    out->rows = rows;
    out->cols = cols;
    out->npu_id = -1;
    if (npu != nullptr && npu_offload) {
      std::string npu_error;
      const int id = npu->UploadBf16(
          rows, cols, tensor->data,
          DenseNpu::RowOrder{order.heads, order.steps, order.dim, order.active},
          &npu_error);
      if (id < 0) {
        Fail("NPU upload of " + name + " failed: " + npu_error);
        return false;
      }
      out->npu_id = id;
    }
    if (dense_q8 && cols % 128 == 0) {
      if (name != "tok_embeddings.weight" && cols % 32 == 0) {
        const std::uint32_t blocks = cols / kQ8BlockValues;
        const std::uint32_t ldq = (cols % 1024 == 0) ? cols + 256 : cols;
        const std::size_t qs_bytes = (std::size_t)rows * ldq;
        const std::size_t d_bytes = (std::size_t)rows * blocks * 2;
        ConvertedUpload item;
        item.bytes.resize(qs_bytes + d_bytes);
        auto* dst_qs = item.bytes.data();
        auto* dst_d =
            reinterpret_cast<std::uint16_t*>(item.bytes.data() + qs_bytes);
#pragma omp parallel for schedule(static)
        for (std::uint32_t r = 0; r < rows; ++r) {
          const std::uint32_t src_row = order.SourceRow(r);
          QuantizeQ8PackedRow(tensor->data + (std::uint64_t)src_row * cols * 2,
                              cols, ldq, dst_qs + (std::size_t)r * ldq,
                              dst_d + (std::size_t)r * blocks);
        }
        item.offset = Reserve(item.bytes.size());
        const std::size_t offset = item.offset;
        converted.push_back(std::move(item));
        out->format = DenseFormat::kQ8_0Gguf;
        out->q8_ldq = ldq;
        out->q8_raw = nullptr;
        std::size_t q4_offset = 0;
        std::size_t q4_qs_bytes = 0;
        bool do_lowbit = lowbit_dense;
        int bits = lowbit_bits;
        for (const auto& [pattern, value] : lowbit_bits_map)
          if (name.find(pattern) != std::string::npos)
            bits = value;
        for (const auto& pattern : lowbit_skip)
          if (name.find(pattern) != std::string::npos)
            do_lowbit = false;
        if (do_lowbit && (bits == 4 || bits == 5 || bits == 6)) {
          const std::uint32_t block_bytes =
              static_cast<std::uint32_t>(bits * 4);
          const std::uint32_t levels = (1u << (bits - 1)) - 1u;
          const std::uint32_t bias = 1u << (bits - 1);
          q4_qs_bytes = (std::size_t)rows * blocks * block_bytes;
          const std::size_t q4_d_bytes = (std::size_t)rows * blocks * 2;
          ConvertedUpload q4;
          q4.bytes.resize(q4_qs_bytes + q4_d_bytes);
          auto* dst_qs4 = q4.bytes.data();
          auto* dst_d4 =
              reinterpret_cast<std::uint16_t*>(q4.bytes.data() + q4_qs_bytes);
#pragma omp parallel for schedule(static)
          for (std::uint32_t r = 0; r < rows; ++r) {
            const std::uint32_t src_row = order.SourceRow(r);
            const std::uint8_t* srow =
                tensor->data + (std::uint64_t)src_row * cols * 2;
            std::uint8_t* q4row =
                dst_qs4 + (std::size_t)r * blocks * block_bytes;
            std::uint16_t* d4row = dst_d4 + (std::size_t)r * blocks;
            for (std::uint32_t b = 0; b < blocks; ++b) {
              const std::uint8_t* blk = srow + (std::size_t)b * 64;
              float values[32];
              float max_abs = 0.0f;
              for (int j = 0; j < 32; ++j) {
                std::uint16_t bb;
                std::memcpy(&bb, blk + j * 2, sizeof(bb));
                const float v = Bf16ToF32(bb);
                values[j] = v;
                max_abs = std::max(max_abs, std::fabs(v));
              }
              const int max_code = static_cast<int>(levels);
              const bool soa5 = bits == 5;
              std::uint8_t* outblk =
                  soa5 ? q4row + static_cast<std::size_t>(b) * 16
                       : q4row + static_cast<std::size_t>(b) * block_bytes;
              std::uint8_t* outhi =
                  soa5 ? q4row + static_cast<std::size_t>(blocks) * 16 +
                             static_cast<std::size_t>(b) * 4
                       : nullptr;
              if (bits == 6 || max_abs == 0.0f) {
                const float step = max_abs > 0.0f
                                       ? max_abs / static_cast<float>(levels)
                                       : 0.0f;
                const std::uint16_t step_bits = F32ToF16Bits(step);
                const float sh = F16ToF32(step_bits);
                const float inv = sh > 0.0f ? 1.0f / sh : 0.0f;
                std::memset(outblk, 0, soa5 ? 16 : block_bytes);
                std::uint32_t hi = 0;
                for (int j = 0; j < 32; ++j) {
                  int code = static_cast<int>(std::lrintf(values[j] * inv));
                  code = std::max(-max_code, std::min(max_code, code));
                  const std::uint32_t packed =
                      static_cast<std::uint32_t>(code) + bias;
                  if (soa5) {
                    outblk[j / 2] |=
                        static_cast<std::uint8_t>((packed & 15u)
                                                  << (4 * (j & 1)));
                    hi |= ((packed >> 4) & 1u) << j;
                  } else {
                    const std::uint32_t bit =
                        static_cast<std::uint32_t>(j * bits);
                    const std::uint32_t byte = bit >> 3;
                    const std::uint32_t shift = bit & 7u;
                    const std::uint32_t v = packed << shift;
                    outblk[byte] |= static_cast<std::uint8_t>(v & 0xffu);
                    if (shift + bits > 8)
                      outblk[byte + 1] |= static_cast<std::uint8_t>(v >> 8);
                  }
                }
                if (soa5)
                  std::memcpy(outhi, &hi, 4);
                d4row[b] = step_bits;
              } else {
                static constexpr float kAlphas4[5] = {1.0f, 0.95f, 0.9f,
                                                      0.85f, 0.8f};
                static constexpr float kAlphas5[3] = {1.0f, 0.95f, 0.9f};
                const float* alphas = bits == 4 ? kAlphas4 : kAlphas5;
                const int ncand =
                    bits == 4 ? 5 : (bits == 5 ? 3 : 1);
                float best_err = 1e30f;
                std::uint16_t best_bits = 0;
                std::int8_t best_codes[32];
                for (int ci = 0; ci < ncand; ++ci) {
                  const float step =
                      max_abs / static_cast<float>(levels) * alphas[ci];
                  const std::uint16_t step_bits = F32ToF16Bits(step);
                  const float sh = F16ToF32(step_bits);
                  const float inv = sh > 0.0f ? 1.0f / sh : 0.0f;
                  std::int8_t codes[32];
                  float err = 0.0f;
                  for (int j = 0; j < 32; ++j) {
                    int code = static_cast<int>(std::lrintf(values[j] * inv));
                    code = std::max(-max_code, std::min(max_code, code));
                    codes[j] = static_cast<std::int8_t>(code);
                    const float d = static_cast<float>(code) * sh - values[j];
                    err = std::fmaf(d, d, err);
                  }
                  if (err < best_err) {
                    best_err = err;
                    best_bits = step_bits;
                    std::memcpy(best_codes, codes, 32);
                  }
                }
                std::memset(outblk, 0, soa5 ? 16 : block_bytes);
                std::uint32_t hi = 0;
                for (int j = 0; j < 32; ++j) {
                  const std::uint32_t packed =
                      static_cast<std::uint32_t>(best_codes[j]) + bias;
                  if (soa5) {
                    outblk[j / 2] |=
                        static_cast<std::uint8_t>((packed & 15u)
                                                  << (4 * (j & 1)));
                    hi |= ((packed >> 4) & 1u) << j;
                  } else {
                    const std::uint32_t bit =
                        static_cast<std::uint32_t>(j * bits);
                    const std::uint32_t byte = bit >> 3;
                    const std::uint32_t shift = bit & 7u;
                    const std::uint32_t v = packed << shift;
                    outblk[byte] |= static_cast<std::uint8_t>(v & 0xffu);
                    if (shift + bits > 8)
                      outblk[byte + 1] |= static_cast<std::uint8_t>(v >> 8);
                  }
                }
                if (soa5)
                  std::memcpy(outhi, &hi, 4);
                d4row[b] = best_bits;
              }
            }
          }
          q4_offset = Reserve(q4.bytes.size());
          q4.offset = q4_offset;
          converted.push_back(std::move(q4));
          out->lowbit_bits = static_cast<std::uint8_t>(bits);
        }
        fixups.push_back([out, offset, qs_bytes, q4_offset,
                          q4_qs_bytes](char* base) {
          out->data = reinterpret_cast<const std::uint16_t*>(base + offset);
          out->q8_qs = reinterpret_cast<const std::uint8_t*>(base + offset);
          out->q8_d =
              reinterpret_cast<const std::uint16_t*>(base + offset + qs_bytes);
          if (q4_qs_bytes != 0) {
            out->q4_qs =
                reinterpret_cast<const std::uint8_t*>(base + q4_offset);
            out->q4_d = reinterpret_cast<const std::uint16_t*>(
                base + q4_offset + q4_qs_bytes);
          }
        });
        return true;
      }
      const std::size_t row_bytes =
          (std::size_t)cols + (std::size_t)(cols / kQ8BlockValues) * 4;
      ConvertedUpload item;
      item.bytes.resize((std::size_t)rows * row_bytes);
#pragma omp parallel for schedule(static)
      for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint32_t src_row = order.SourceRow(r);
        QuantizeQ8Row(tensor->data + (std::uint64_t)src_row * cols * 2, cols,
                      item.bytes.data() + (std::size_t)r * row_bytes);
      }
      item.offset = Reserve(item.bytes.size());
      const std::size_t offset = item.offset;
      converted.push_back(std::move(item));
      out->format = DenseFormat::kQ8_0;
      fixups.push_back([out, offset](char* base) {
        out->data = reinterpret_cast<const std::uint16_t*>(base + offset);
      });
      return true;
    }
    out->format = DenseFormat::kBF16;
    if (!order.active) {
      const std::size_t size = (std::size_t)rows * cols * 2;
      const std::size_t offset = Reserve(size);
      raw.push_back({tensor->data, size, offset, "dense"});
      fixups.push_back([out, offset](char* base) {
        out->data = reinterpret_cast<const std::uint16_t*>(base + offset);
      });
      return true;
    }
    ConvertedUpload item;
    item.bytes.resize((std::size_t)rows * cols * 2);
    for (std::uint32_t r = 0; r < rows; ++r) {
      const std::uint32_t src_row = order.SourceRow(r);
      std::memcpy(item.bytes.data() + (std::size_t)r * cols * 2,
                  tensor->data + (std::uint64_t)src_row * cols * 2,
                  (std::size_t)cols * 2);
    }
    item.offset = Reserve(item.bytes.size());
    const std::size_t offset = item.offset;
    converted.push_back(std::move(item));
    fixups.push_back([out, offset](char* base) {
      out->data = reinterpret_cast<const std::uint16_t*>(base + offset);
    });
    return true;
  }

  bool BindExperts(const std::string& prefix, NemoLayerWeights* layer) {
    if (custom_mx4i) {
      const auto require_bytes = [&](const std::string& name,
                                     std::size_t expected) {
        const auto* tensor = source.Find(prefix + name);
        if (tensor == nullptr) {
          Fail("missing tensor " + prefix + name);
          return static_cast<const SourceTensor*>(nullptr);
        }
        if (tensor->dtype != safetensors::Dtype::kU8 ||
            tensor->bytes != expected) {
          Fail("tensor " + prefix + name + " has unexpected type or size");
          return static_cast<const SourceTensor*>(nullptr);
        }
        return tensor;
      };
      const std::size_t up_bytes =
          (std::size_t)kNExperts * kNExpertBytesPerUp;
      const std::size_t dn_bytes =
          (std::size_t)kNExperts * kNExpertBytesPerDown;
      const auto* up_w = require_bytes("gufo_mx4i_up_weights", up_bytes);
      const auto* dn_w = require_bytes("gufo_mx4i_down_weights", dn_bytes);
      if (!ok || !up_w || !dn_w)
        return false;
      const std::size_t up_off = Reserve(up_bytes);
      const std::size_t dn_off = Reserve(dn_bytes);
      raw.push_back({up_w->data, up_bytes, up_off, "mx4i up weights"});
      raw.push_back({dn_w->data, dn_bytes, dn_off, "mx4i down weights"});
      fixups.push_back([layer, up_off, dn_off](char* base) {
        layer->experts_up = reinterpret_cast<const std::uint8_t*>(base + up_off);
        layer->experts_down =
            reinterpret_cast<const std::uint8_t*>(base + dn_off);
        layer->experts_up_scale = nullptr;
        layer->experts_down_scale = nullptr;
        layer->experts_up_bytes = kNExpertBytesPerUp;
        layer->experts_down_bytes = kNExpertBytesPerDown;
        layer->experts_up_type = 39;
        layer->experts_down_type = 39;
      });
      return true;
    }
    const auto require_expert = [&](const std::string& name,
                                    const std::vector<std::uint64_t>& shape) {
      return Require(prefix + name, safetensors::Dtype::kU8, shape);
    };
    const std::size_t up_packed_off =
        Reserve((std::size_t)kNExperts * kNExpertPackedUpBytes);
    const std::size_t up_scale_off =
        Reserve((std::size_t)kNExperts * kNExpertScaleUpBytes);
    const std::size_t down_packed_off =
        Reserve((std::size_t)kNExperts * kNExpertPackedDownBytes);
    const std::size_t down_scale_off =
        Reserve((std::size_t)kNExperts * kNExpertScaleDownBytes);
    fixups.push_back([layer, up_packed_off, up_scale_off, down_packed_off,
                      down_scale_off](char* base) {
      layer->experts_up =
          reinterpret_cast<const std::uint8_t*>(base + up_packed_off);
      layer->experts_up_scale =
          reinterpret_cast<const std::uint8_t*>(base + up_scale_off);
      layer->experts_down =
          reinterpret_cast<const std::uint8_t*>(base + down_packed_off);
      layer->experts_down_scale =
          reinterpret_cast<const std::uint8_t*>(base + down_scale_off);
    });
    for (std::uint32_t e = 0; e < kNExperts && ok; ++e) {
      const std::string base = "experts." + std::to_string(e) + ".";
      const auto* w1 = require_expert(base + "w1.weight", {4096, 384});
      if (!ok)
        return false;
      const auto* s1 = require_expert(base + "w1.weight_scale", {4096, 24});
      if (!ok)
        return false;
      const auto* w2 = require_expert(base + "w2.weight", {768, 2048});
      if (!ok)
        return false;
      const auto* s2 = require_expert(base + "w2.weight_scale", {768, 128});
      if (!ok)
        return false;
      raw.push_back({w1->data, (std::size_t)kNExpertPackedUpBytes,
                     up_packed_off + (std::size_t)e * kNExpertPackedUpBytes,
                     "expert up"});
      raw.push_back({s1->data, (std::size_t)kNExpertScaleUpBytes,
                     up_scale_off + (std::size_t)e * kNExpertScaleUpBytes,
                     "expert up scale"});
      raw.push_back({w2->data, (std::size_t)kNExpertPackedDownBytes,
                     down_packed_off + (std::size_t)e * kNExpertPackedDownBytes,
                     "expert down"});
      raw.push_back({s2->data, (std::size_t)kNExpertScaleDownBytes,
                     down_scale_off + (std::size_t)e * kNExpertScaleDownBytes,
                     "expert down scale"});
    }
    return ok;
  }
};

}  // namespace

bool NemoModel::LoadSafetensorsWeights(const std::string& path,
                                       std::string* error) {
  const std::filesystem::path dir(path);
  const auto set_error = [&](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
    return false;
  };
  std::string params_text;
  if (!ReadTextFile(dir / "params.json", &params_text, error))
    return false;
  json::Value params;
  try {
    params = json::parse(params_text);
  } catch (const std::exception& failure) {
    return set_error(std::string("cannot parse params.json: ") +
                     failure.what());
  }
  if (!params.is_object())
    return set_error("params.json is not an object");
  if (params.member_size("dim") != kNEmbd ||
      params.member_size("head_dim") != kNAttnHeadDim ||
      params.member_size("n_heads") != kNAttnHeads ||
      params.member_size("vocab_size") != kNVocab)
    return set_error("params.json dimensions do not match Nano");
  std::vector<BlockInfo> blocks;
  if (!ParsePattern(params.member_str("hybrid_layer_pattern"), &blocks, error))
    return false;
  rms_eps_ = static_cast<float>(params.member_double("norm_eps", 1e-5));
  if (const auto* dsa = params.find("dsa"); dsa != nullptr && dsa->is_object())
    norm_eps_ = static_cast<float>(dsa->member_double("norm_eps", 1e-6));
  if (const auto* moe = params.find("moe"); moe != nullptr && moe->is_object())
    expert_scale_ =
        static_cast<float>(moe->member_double("routed_scale", 3.16));
  native_context_ = static_cast<std::uint32_t>(
      params.member_size("max_position_embeddings", 1048576));

  tokenizer_ = text::Tokenizer::CreateFromTekkenJson(
      (dir / "tekken.json").string(), error);
  if (!tokenizer_)
    return false;
  if (tokenizer_->VocabSize() != kNVocab)
    return set_error("NemoChonk Tekken vocabulary size is " +
                     std::to_string(tokenizer_->VocabSize()) + ", expected " +
                     std::to_string(kNVocab));
  model_name_ = dir.filename().string();
  if (model_name_.empty())
    model_name_ = "nemochonk";

  SourceIndex source;
  if (!LoadSourceIndex(dir, &source, error))
    return false;
  if (options_.npu) {
    std::string npu_error;
    npu_ = DenseNpu::Create(&npu_error);
    if (!npu_)
      return set_error("NemoChonk NPU unavailable: " + npu_error);
    std::fprintf(stderr, "nemochonk npu: dense offload enabled (bfpgemm)\n");
  }
  bool custom_mx4i = false;
  if (const auto* q = params.find("gufo_expert_quant");
      q != nullptr && q->is_string()) {
    if (q->str() == "mx4i") {
      custom_mx4i = true;
    } else {
      return set_error("unsupported gufo_expert_quant: " + q->str());
    }
  }
  std::vector<std::string> lowbit_skip;
  if (const auto* skip = params.find("gufo_lowbit_dense_skip");
      skip != nullptr && skip->is_array()) {
    for (const auto& item : skip->items())
      if (item.is_string())
        lowbit_skip.push_back(item.str());
  }
  int lowbit_bits = 4;
  if (const auto* bits = params.find("gufo_lowbit_dense_bits");
      bits != nullptr && bits->is_number())
    lowbit_bits = static_cast<int>(bits->as_size(4));
  std::vector<std::pair<std::string, int>> lowbit_bits_map;
  if (const auto* mapv = params.find("gufo_lowbit_dense_bits_map");
      mapv != nullptr && mapv->is_object()) {
    for (const auto& [pattern, value] : mapv->members())
      if (value.is_number())
        lowbit_bits_map.emplace_back(pattern,
                                     static_cast<int>(value.as_size(4)));
  }
  Builder b{source,
            options_.dense_q8,
            options_.lowbit_dense,
            custom_mx4i,
            std::move(lowbit_skip),
            lowbit_bits,
            std::move(lowbit_bits_map),
            error,
            npu_.get()};
  auto& layers = layers_;
  n_gdp_layers_ = 0;
  n_attention_layers_ = 0;
  for (std::uint32_t i = 0; i <= kNLayer; ++i)
    attn_layer_index_[i] = gdp_layer_index_[i] = 0xffffffffu;

  for (std::uint32_t i = 0; i < kNLayer && b.ok; ++i) {
    const BlockInfo& info = blocks[i];
    auto& l = layers[i];
    const std::string base =
        "layers." + std::to_string(info.source_layer) + ".";
    l.is_gdp = info.mixer == 'M';
    l.is_attention = info.mixer == '*';
    if (l.is_gdp)
      gdp_layer_index_[i] = n_gdp_layers_++;
    else
      attn_layer_index_[i] = n_attention_layers_++;

    b.BindVec(base + "attention_norm.weight", &l.attn_norm, kNEmbd);
    b.BindVec(base + "attention_connection.reader.read_logit", &l.hc_attn_read,
              kNStreams, VecTransform::kSigmoid);
    b.BindVec(base + "attention_connection.writer.write_logit",
              &l.hc_attn_write, kNStreams, VecTransform::kTwoSigmoid);
    b.BindMix(base + "attention_connection.writer.discount.retention_logit",
              &l.hc_attn_mix);

    if (l.is_gdp) {
      b.BindDense(base + "attention.wq.weight", &l.gdp_wq, kNGdpHeads * kNGdpD,
                  kNEmbd, RowOrder{}, false);
      b.BindDense(base + "attention.wk.weight", &l.gdp_wk,
                  kNGdpHeads * kNGdpR * kNGdpD, kNEmbd,
                  RowOrder{24, 3, 128, true}, false);
      b.BindDense(base + "attention.wv.weight", &l.gdp_wv,
                  kNGdpHeads * kNGdpR * kNGdpV, kNEmbd,
                  RowOrder{24, 3, 64, true}, false);
      b.BindDense(base + "attention.wo.weight", &l.gdp_wo, kNEmbd,
                  kNGdpHeads * kNGdpV);
      b.BindDense(base + "attention.wo_gate.weight", &l.gdp_wg,
                  kNGdpHeads * kNGdpV, kNEmbd);
      b.BindConv(base + "attention.", &l.ssm_conv1d);
      b.BindDense(base + "attention.w_decay.weight", &l.ssm_alpha, kNGdpHeads,
                  kNEmbd);
      b.BindDense(base + "attention.w_beta.weight", &l.ssm_beta,
                  kNGdpHeads * kNGdpR, kNEmbd, RowOrder{24, 3, 1, true});
      b.BindVec(base + "attention.decay.A_log", &l.ssm_a, kNGdpHeads,
                VecTransform::kNegExp);
      b.BindVec(base + "attention.decay.dt_bias", &l.ssm_dt_b, kNGdpHeads);
      b.BindVec(base + "attention.o_norm.weight", &l.ssm_norm,
                kNGdpHeads * kNGdpV);
    } else {
      b.BindDense(base + "attention.wq.weight", &l.attn_wq,
                  kNAttnHeads * kNAttnHeadDim, kNEmbd);
      b.BindDense(base + "attention.wk.weight", &l.attn_wk, kNAttnHeadDim,
                  kNEmbd);
      b.BindDense(base + "attention.wv.weight", &l.attn_wv, kNAttnHeadDim,
                  kNEmbd);
      b.BindDense(base + "attention.wo.weight", &l.attn_wo, kNEmbd,
                  kNAttnHeads * kNAttnHeadDim);
      b.BindVec(base + "attention.indexer.q_input_norm.weight",
                &l.indexer_q_norm_w, kNEmbd);
      b.BindVec(base + "attention.indexer.q_input_norm.bias",
                &l.indexer_q_norm_b, kNEmbd);
      b.BindVec(base + "attention.indexer.k_norm.weight", &l.indexer_k_norm_w,
                kNIndexDim);
      b.BindVec(base + "attention.indexer.k_norm.bias", &l.indexer_k_norm_b,
                kNIndexDim);
      b.BindDense(base + "attention.indexer.wq_b.weight", &l.indexer_q_b,
                  kNIndexHeads * kNIndexDim, kNEmbd);
      b.BindDense(base + "attention.indexer.wk.weight", &l.indexer_k,
                  kNIndexDim, kNEmbd);
      b.BindDense(base + "attention.indexer.weights_proj.weight",
                  &l.indexer_proj, kNIndexHeads, kNEmbd);
    }

    if (!info.dense_ffn && !info.moe_ffn)
      continue;
    const std::string ffn_base =
        "layers." +
        std::to_string(info.dense_ffn ? info.source_layer + 1
                                      : info.source_layer) +
        ".";
    l.has_ffn = true;
    b.BindVec(ffn_base + "ffn_norm.weight", &l.ffn_norm, kNEmbd);
    b.BindVec(ffn_base + "ffn_connection.reader.read_logit", &l.hc_ffn_read,
              kNStreams, VecTransform::kSigmoid);
    b.BindVec(ffn_base + "ffn_connection.writer.write_logit", &l.hc_ffn_write,
              kNStreams, VecTransform::kTwoSigmoid);
    b.BindMix(ffn_base + "ffn_connection.writer.discount.retention_logit",
              &l.hc_ffn_mix);
    if (info.dense_ffn) {
      b.BindDense(ffn_base + "ffn.ffn.w1.weight", &l.ffn_up, 12288, kNEmbd);
      b.BindDense(ffn_base + "ffn.ffn.w2.weight", &l.ffn_down, kNEmbd, 12288);
    } else {
      l.is_moe = true;
      b.BindVec(ffn_base + "shortcut_moe_reader.read_logit", &l.hc_moe_read,
                kNStreams, VecTransform::kSigmoid);
      b.BindVec(ffn_base + "shortcut_moe_pre_norm.weight", &l.moe_pre_exp_norm,
                kNEmbd);
      b.BindDense(ffn_base + "gate.weight", &l.moe_gate_inp, kNExperts, kNEmbd);
      b.BindVec(ffn_base + "router_biases", &l.moe_exp_probs_b, kNExperts);
      b.BindDense(ffn_base + "routed_expert_down_proj.weight",
                  &l.moe_latent_down, kNLatent, kNEmbd);
      b.BindDense(ffn_base + "routed_expert_up_proj.weight", &l.moe_latent_up,
                  kNEmbd, kNLatent);
      b.BindVec(ffn_base + "routed_expert_norm.weight", &l.moe_routed_norm,
                kNLatent);
      b.BindDense(ffn_base + "shared_experts.w1.weight", &l.moe_shared_up,
                  kExpertFF, kNEmbd, RowOrder{}, true);
      b.BindDense(ffn_base + "shared_experts.w2.weight", &l.moe_shared_down,
                  kNEmbd, kExpertFF, RowOrder{}, true);
      b.BindExperts(ffn_base, &l);
    }
  }

  if (options_.load_mtp && b.ok) {
    const std::string base = "mtp_layers.0.";
    auto& l = layers[kNLayer];
    l.is_attention = true;
    l.is_gdp = false;
    attn_layer_index_[kNLayer] = 0xffffffffu;
    b.BindVec(base + "attention_norm.weight", &l.attn_norm, kNEmbd);
    b.BindDense(base + "attention.wq.weight", &l.attn_wq,
                kNAttnHeads * kNAttnHeadDim, kNEmbd);
    b.BindDense(base + "attention.wk.weight", &l.attn_wk, kNAttnHeadDim,
                kNEmbd);
    b.BindDense(base + "attention.wv.weight", &l.attn_wv, kNAttnHeadDim,
                kNEmbd);
    b.BindDense(base + "attention.wo.weight", &l.attn_wo, kNEmbd,
                kNAttnHeads * kNAttnHeadDim);
    b.BindVec(base + "attention.indexer.q_input_norm.weight",
              &l.indexer_q_norm_w, kNEmbd);
    b.BindVec(base + "attention.indexer.q_input_norm.bias", &l.indexer_q_norm_b,
              kNEmbd);
    b.BindVec(base + "attention.indexer.k_norm.weight", &l.indexer_k_norm_w,
              kNIndexDim);
    b.BindVec(base + "attention.indexer.k_norm.bias", &l.indexer_k_norm_b,
              kNIndexDim);
    b.BindDense(base + "attention.indexer.wq_b.weight", &l.indexer_q_b,
                kNIndexHeads * kNIndexDim, kNEmbd);
    b.BindDense(base + "attention.indexer.wk.weight", &l.indexer_k, kNIndexDim,
                kNEmbd);
    b.BindDense(base + "attention.indexer.weights_proj.weight", &l.indexer_proj,
                kNIndexHeads, kNEmbd);
    b.BindDense("mtp_linear.weight", &l.nextn_eh_proj, kNEmbd, 2 * kNEmbd);
    b.BindVec("mtp_norm_e.weight", &l.nextn_enorm, kNEmbd);
    b.BindVec("mtp_norm_h.weight", &l.nextn_hnorm, kNEmbd);
    b.BindVec("mtp_norm.weight", &l.nextn_shared_head_norm, kNEmbd);
    b.BindVec(base + "ffn_norm.weight", &l.ffn_norm, kNEmbd);
    l.has_ffn = true;
    l.is_moe = true;
    b.BindVec(base + "shortcut_moe_pre_norm.weight", &l.moe_pre_exp_norm,
              kNEmbd);
    b.BindDense(base + "gate.weight", &l.moe_gate_inp, kNExperts, kNEmbd);
    b.BindVec(base + "router_biases", &l.moe_exp_probs_b, kNExperts);
    b.BindDense(base + "routed_expert_down_proj.weight", &l.moe_latent_down,
                kNLatent, kNEmbd);
    b.BindDense(base + "routed_expert_up_proj.weight", &l.moe_latent_up, kNEmbd,
                kNLatent);
    b.BindVec(base + "routed_expert_norm.weight", &l.moe_routed_norm, kNLatent);
    b.BindDense(base + "shared_experts.w1.weight", &l.moe_shared_up, kExpertFF,
                kNEmbd);
    b.BindDense(base + "shared_experts.w2.weight", &l.moe_shared_down, kNEmbd,
                kExpertFF);
    b.BindExperts(base, &l);
  }

  DenseWeight token_embd, output;
  VecF32 output_norm, hc_head_read;
  b.BindDense("tok_embeddings.weight", &token_embd, kNVocab, kNEmbd);
  b.BindDense("output.weight", &output, kNVocab, kNEmbd);
  b.BindVec("norm.weight", &output_norm, kNEmbd);
  b.BindVec("wide_residual_readout.read_logit", &hc_head_read, kNStreams,
            VecTransform::kSigmoid);
  if (!b.ok)
    return false;

  weight_bytes_ = b.bytes;
  gufo::hip::WeightAllocator allocator(weight_bytes_);
  void* device = nullptr;
  const auto status = allocator.Allocate(&device, weight_bytes_);
  if (status != hipSuccess || device == nullptr)
    return set_error(std::string("failed to allocate NemoChonk weights: ") +
                     hipGetErrorString(status));
  weight_allocation_ =
      std::shared_ptr<void>(device, [](void* p) { (void)hipFree(p); });

  std::string upload_error;
  auto uploader =
      gufo::hip::WeightUpload::Create(source.regions, &upload_error);
  if (!uploader)
    return set_error("failed to create weight uploader: " + upload_error);
  for (const auto& item : b.raw) {
    if (!uploader->CopyMapped(item.source, item.bytes,
                              static_cast<char*>(device) + item.offset,
                              &upload_error))
      return set_error(std::string("failed to upload ") + item.name + ": " +
                       upload_error);
  }
  if (!uploader->Finish(&upload_error))
    return set_error("failed to finish weight upload: " + upload_error);
  uploader.reset();

  hipStream_t stream = nullptr;
  if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess)
    return set_error("failed to create NemoChonk load stream");
  for (const auto& item : b.converted) {
    const auto err = hipMemcpyAsync(static_cast<char*>(device) + item.offset,
                                    item.bytes.data(), item.bytes.size(),
                                    hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
      (void)hipStreamDestroy(stream);
      return set_error(std::string("converted weight upload failed: ") +
                       hipGetErrorString(err));
    }
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    (void)hipStreamDestroy(stream);
    return set_error("converted weight upload sync failed");
  }
  (void)hipStreamDestroy(stream);

  char* base = static_cast<char*>(device);
  for (auto& fixup : b.fixups)
    fixup(base);
  token_embd_ = token_embd;
  output_ = output;
  output_norm_ = output_norm;
  hc_head_read_ = hc_head_read;
  if (options_.load_mtp && output.format == DenseFormat::kQ8_0Gguf &&
      output.q8_qs != nullptr &&
      output.q8_d != nullptr && output.rows == kNVocab) {
    const std::uint32_t rows =
        std::min<std::uint32_t>(kDraftHeadVocab, output.rows);
    const std::size_t kb = output.cols / 32;
    const std::size_t qs_bytes = (std::size_t)rows * kb * 16;
    const std::size_t d_bytes = (std::size_t)rows * kb * 2;
    void* draft = nullptr;
    if (hipMalloc(&draft, qs_bytes + d_bytes) == hipSuccess &&
        draft != nullptr) {
      auto* qs = static_cast<std::uint8_t*>(draft);
      auto* dv = reinterpret_cast<std::uint16_t*>(qs + qs_bytes);
      if (nemo_q8_packed_to_q4(output.q8_qs, output.q8_d, output.q8_ldq, qs,
                               dv, rows, output.cols) == 0) {
        draft_head_allocation_ =
            std::shared_ptr<void>(draft, [](void* p) { (void)hipFree(p); });
        draft_head_qs_ = qs;
        draft_head_d_ = dv;
        draft_head_rows_ = rows;
      } else {
        (void)hipFree(draft);
      }
    }
  }
  if (output.format == DenseFormat::kQ8_0Gguf && output.q8_qs != nullptr &&
      output.q8_d != nullptr && output.rows == kNVocab &&
      output.cols == kNEmbd && output.cols % 32 == 0) {
    const std::size_t half_bytes = (std::size_t)output.rows * (output.cols / 2);
    void* planes = nullptr;
    if (hipMalloc(&planes, 2 * half_bytes) == hipSuccess && planes != nullptr) {
      auto* hi = static_cast<std::uint8_t*>(planes);
      auto* lo = hi + half_bytes;
      if (nemo_q8_split_head(output.q8_qs, output.q8_ldq, output.rows,
                             output.cols, hi, lo) == 0 &&
          hipStreamSynchronize(nullptr) == hipSuccess) {
        head_plane_allocation_ =
            std::shared_ptr<void>(planes, [](void* p) { (void)hipFree(p); });
        head_hi4_ = hi;
        head_lo4_ = lo;
      } else {
        (void)hipFree(planes);
      }
    }
  }
  experts_native_layout_ = !custom_mx4i;
  experts_custom_mx4i_ = custom_mx4i;
  // Fuse each GDP layer's Q,K,V,gate,alpha,beta Q8 matrices into one device
  // matrix for the fused projection/conv prefill path. All have k=3072 and
  // the same packed Q8 row stride, so the rows are contiguous slices.
  {
    std::uint32_t gdp_layers = 0;
    std::uint32_t fused_ldq = 0, fused_kb = 0;
    bool can_fuse = true;
    for (std::uint32_t i = 0; i < kNLayer; ++i) {
      auto& l = layers_[i];
      if (!l.is_gdp)
        continue;
      ++gdp_layers;
      DenseWeight* const mats[6] = {&l.gdp_wq, &l.gdp_wk, &l.gdp_wv,
                                    &l.gdp_wg, &l.ssm_alpha, &l.ssm_beta};
      const std::uint32_t want_rows[6] = {3072, 9216, 4608, 1536, 24, 72};
      for (int k = 0; k < 6; ++k) {
        const auto& w = *mats[k];
        if (w.format != DenseFormat::kQ8_0Gguf || w.cols != kNEmbd ||
            w.rows != want_rows[k] || w.q8_qs == nullptr || w.q8_d == nullptr ||
            (fused_ldq != 0 && (w.q8_ldq != fused_ldq ||
                                w.cols / 32 != fused_kb))) {
          can_fuse = false;
          break;
        }
        fused_ldq = w.q8_ldq;
        fused_kb = w.cols / 32;
      }
      if (!can_fuse)
        break;
    }
    if (can_fuse && gdp_layers > 0 && fused_ldq != 0) {
      const std::size_t qs_per_layer = (std::size_t)kFusedGdpRows * fused_ldq;
      const std::size_t d_per_layer = (std::size_t)kFusedGdpRows * fused_kb * 2;
      const std::size_t layer_stride =
          ((qs_per_layer + d_per_layer + 255) / 256) * 256;
      void* fused = nullptr;
      if (hipMalloc(&fused, (std::size_t)gdp_layers * layer_stride) ==
              hipSuccess &&
          fused != nullptr) {
        auto* qs_base = static_cast<std::uint8_t*>(fused);
        std::uint32_t layer_ord = 0;
        bool copied = true;
        for (std::uint32_t i = 0; i < kNLayer && copied; ++i) {
          auto& l = layers_[i];
          if (!l.is_gdp)
            continue;
          auto* lq = static_cast<std::uint8_t*>(fused) +
                     (std::size_t)layer_ord * layer_stride;
          auto* ld = reinterpret_cast<std::uint16_t*>(
              lq + qs_per_layer);
          DenseWeight* const mats[6] = {&l.gdp_wq, &l.gdp_wk, &l.gdp_wv,
                                        &l.gdp_wg, &l.ssm_alpha, &l.ssm_beta};
          std::uint32_t row0 = 0;
          for (int k = 0; k < 6; ++k) {
            const auto& w = *mats[k];
            const std::size_t qbytes = (std::size_t)w.rows * fused_ldq;
            const std::size_t dbytes =
                (std::size_t)w.rows * fused_kb * sizeof(std::uint16_t);
            if (hipMemcpy(lq + (std::size_t)row0 * fused_ldq, w.q8_qs,
                          qbytes, hipMemcpyDeviceToDevice) != hipSuccess ||
                hipMemcpy(ld + (std::size_t)row0 * fused_kb, w.q8_d, dbytes,
                          hipMemcpyDeviceToDevice) != hipSuccess) {
              copied = false;
              break;
            }
            row0 += w.rows;
          }
          if (copied) {
            l.gdp_fused_qs = lq;
            l.gdp_fused_d = ld;
          }
          ++layer_ord;
        }
        if (copied) {
          gdp_fused_allocation_ =
              std::shared_ptr<void>(fused, [](void* p) { (void)hipFree(p); });
        } else {
          (void)hipFree(fused);
          for (std::uint32_t i = 0; i < kNLayer; ++i) {
            layers_[i].gdp_fused_qs = nullptr;
            layers_[i].gdp_fused_d = nullptr;
          }
        }
      }
    }
  }
  std::string vision_error;
  vision_ = native_vision::VisionEncoder::Load(source, &vision_error);
  if (!vision_)
    return set_error("failed to load NemoChonk vision weights: " +
                     vision_error);
  if (npu_) {
    std::string npu_error;
    if (!npu_->Warmup(&npu_error))
      return set_error("NemoChonk NPU warmup failed: " + npu_error);
  }
  return true;
}

}  // namespace gufo::models::nemochonk
