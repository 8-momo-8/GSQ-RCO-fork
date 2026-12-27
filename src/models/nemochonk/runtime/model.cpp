#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/models/nemochonk/runtime/dense_npu.hpp"
#include "src/models/nemochonk/runtime/engine.hpp"
#include "src/models/nemochonk/runtime/workspace.hpp"
#include "src/models/nemochonk/vision/encoder.hpp"

namespace gufo::models::nemochonk {

namespace {

using core::GgmlType;
using core::GgufReader;
using core::GgufTensorInfo;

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

bool IsFloatType(GgmlType type) {
  return type == GgmlType::kF32 || type == GgmlType::kBF16 ||
         type == GgmlType::kF16;
}

float ReadFloat(const GgufTensorInfo& info, std::uint64_t index) {
  const std::uint8_t* base = static_cast<const std::uint8_t*>(info.data);
  switch (info.type) {
    case GgmlType::kF32: {
      float v;
      std::memcpy(&v, base + index * 4, sizeof(v));
      return v;
    }
    case GgmlType::kBF16: {
      std::uint16_t b;
      std::memcpy(&b, base + index * 2, sizeof(b));
      const std::uint32_t bits = (std::uint32_t)b << 16;
      float v;
      std::memcpy(&v, &bits, sizeof(v));
      return v;
    }
    case GgmlType::kF16: {
      const std::uint16_t bits =
          *reinterpret_cast<const std::uint16_t*>(base + index * 2);
      // IEEE half to float.
      const std::uint32_t sign = (std::uint32_t)(bits & 0x8000u) << 16;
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
          out = sign | (std::uint32_t)(127 - 15 - e) << 23 |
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
    default:
      return 0.0f;
  }
}

struct RawUpload {
  const void* source;
  std::size_t bytes;
  std::size_t offset;
  const char* name;
};

struct ConvertedUpload {
  std::vector<std::uint8_t> bytes;
  std::size_t offset;
};

std::uint16_t Bf16Bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >>
                                    16);
}

float F16BitsToFloat(std::uint16_t bits) {
  const std::uint32_t sign = (std::uint32_t)(bits & 0x8000u) << 16;
  const std::uint32_t exp = (bits >> 10) & 0x1fu;
  const std::uint32_t mant = bits & 0x3ffu;
  std::uint32_t out;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      int e = -1;
      std::uint32_t m = mant;
      do {
        e++;
        m <<= 1;
      } while ((m & 0x400u) == 0);
      out = sign | (std::uint32_t)(127 - 15 - e) << 23 | (m & 0x3ffu) << 13;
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

std::uint16_t F32ToF16Bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
  const std::uint32_t abs = bits & 0x7fffffffu;
  if (abs == 0)
    return sign;
  if ((bits >> 23 & 0xffu) == 0xffu)
    return static_cast<std::uint16_t>(sign | 0x7c00u |
                                      (abs & 0x7fffffu ? 0x200u : 0u));
  int exp = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
  std::uint32_t mant = bits & 0x7fffffu;
  if (exp <= 0) {
    if (exp < -10)
      return sign;
    mant |= 0x800000u;
    const int shift = 14 - exp;
    std::uint32_t half = mant >> shift;
    const std::uint32_t rem = mant & ((1u << shift) - 1u);
    const std::uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (half & 1u)))
      half++;
    return static_cast<std::uint16_t>(sign | half);
  }
  if (exp >= 31)
    return static_cast<std::uint16_t>(sign | 0x7c00u);
  std::uint32_t mant10 = mant >> 13;
  const std::uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (mant10 & 1u))) {
    mant10++;
    if (mant10 == 0x400u) {
      mant10 = 0;
      exp++;
      if (exp >= 31)
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
  }
  return static_cast<std::uint16_t>(sign | (exp << 10) | mant10);
}

struct Builder {
  const GgufReader& reader;
  DenseNpu* npu;
  std::string* error;
  bool lowbit_dense{false};
  bool ok{true};
  std::size_t bytes{0};
  std::vector<RawUpload> raw;
  std::vector<ConvertedUpload> converted;
  std::vector<std::function<void(char*)>> fixups;

  std::size_t Reserve(std::size_t size) {
    const std::size_t offset = (bytes + 255) & ~std::size_t{255};
    bytes = offset + size;
    return offset;
  }

  void Fail(std::string message) {
    if (ok && error != nullptr)
      *error = std::move(message);
    ok = false;
  }

  const GgufTensorInfo* Find(const std::string& name,
                             const std::vector<std::uint64_t>& dims,
                             std::initializer_list<GgmlType> types,
                             bool required = true) {
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      if (required) {
        Fail("missing tensor " + name);
      }
      return nullptr;
    }
    std::vector<std::uint64_t> actual = info->dimensions;
    while (actual.size() > dims.size() && actual.back() == 1)
      actual.pop_back();
    if (actual != dims) {
      Fail("tensor " + name + " has shape " + ShapeString(info->dimensions) +
           ", expected " + ShapeString(dims));
      return nullptr;
    }
    bool type_ok = false;
    for (const auto t : types)
      type_ok = type_ok || t == info->type;
    if (!type_ok) {
      Fail("tensor " + name + " has unsupported type " +
           std::string(core::ToString(info->type)));
      return nullptr;
    }
    if (!info->sized) {
      Fail("tensor " + name + " could not be sized");
      return nullptr;
    }
    return info;
  }

  bool BindDense(const std::string& name, DenseWeight* out, std::uint32_t rows,
                 std::uint32_t cols, bool npu_offload = false) {
    const auto* info =
        Find(name, {cols, rows},
             {GgmlType::kBF16, GgmlType::kF32, GgmlType::kQ8_0, GgmlType::kQ5_K,
              GgmlType::kQ6_K, GgmlType::kIQ2_XXS, GgmlType::kIQ2_XS,
              GgmlType::kIQ3_XXS});
    if (info == nullptr)
      return false;
    if (info->type == GgmlType::kIQ2_XXS || info->type == GgmlType::kIQ2_XS ||
        info->type == GgmlType::kIQ3_XXS) {
      if (cols % 256 != 0) {
        Fail("tensor " + name + " is not IQ aligned");
        return false;
      }
      const std::size_t row_bytes = static_cast<std::size_t>(cols / 256) *
                                    (info->type == GgmlType::kIQ2_XXS  ? 66u
                                     : info->type == GgmlType::kIQ2_XS ? 74u
                                                                       : 98u);
      if (info->size_bytes != row_bytes * rows) {
        Fail("tensor " + name + " has unexpected byte size");
        return false;
      }
      ConvertedUpload item;
      item.bytes.resize((std::size_t)rows * cols * sizeof(float));
      const auto* src = static_cast<const std::uint8_t*>(info->data);
      auto* dst = reinterpret_cast<float*>(item.bytes.data());
      for (std::uint32_t r = 0; r < rows; ++r)
        gufo::quant::DequantizeRow(info->type, src + r * row_bytes,
                                   dst + (std::size_t)r * cols, cols);
      item.offset = Reserve(item.bytes.size());
      const std::size_t offset = item.offset;
      converted.push_back(std::move(item));
      out->rows = rows;
      out->cols = cols;
      out->format = DenseFormat::kF32;
      out->npu_id = -1;
      fixups.push_back([out, offset](char* base) {
        out->data = reinterpret_cast<const std::uint16_t*>(base + offset);
      });
      return true;
    }
    DenseFormat format = DenseFormat::kBF16;
    std::size_t size = 0;
    switch (info->type) {
      case GgmlType::kF32: {
        const auto* src = static_cast<const std::uint32_t*>(info->data);
        const std::size_t count = (std::size_t)rows * cols;
        bool bf16_exact = true;
        for (std::size_t i = 0; i < count; ++i) {
          if ((src[i] & 0xffffu) != 0) {
            bf16_exact = false;
            break;
          }
        }
        if (bf16_exact && !(npu != nullptr && npu_offload)) {
          // Values came from BF16: store the exact BF16 high halves and use
          // the native BF16 GEMV/WMMA kernels (half the weight bytes).
          ConvertedUpload item;
          item.bytes.resize(count * 2);
          auto* dst = reinterpret_cast<std::uint16_t*>(item.bytes.data());
          for (std::size_t i = 0; i < count; ++i)
            dst[i] = static_cast<std::uint16_t>(src[i] >> 16);
          item.offset = Reserve(item.bytes.size());
          const std::size_t offset = item.offset;
          converted.push_back(std::move(item));
          out->rows = rows;
          out->cols = cols;
          out->format = DenseFormat::kBF16;
          out->npu_id = -1;
          out->f32_bf16_exact = false;
          fixups.push_back([out, offset](char* base) {
            out->data = reinterpret_cast<const std::uint16_t*>(base + offset);
          });
          return true;
        }
        format = DenseFormat::kF32;
        size = (std::size_t)rows * cols * 4;
        break;
      }
      case GgmlType::kBF16:
        format = DenseFormat::kBF16;
        size = (std::size_t)rows * cols * 2;
        break;
      case GgmlType::kQ8_0: {
        if (cols % 32 != 0) {
          Fail("tensor " + name + " is not Q8_0 aligned");
          return false;
        }
        const std::uint32_t blocks = cols / 32;
        const std::size_t gguf_size = (std::size_t)rows * blocks * 34;
        if (info->size_bytes != gguf_size) {
          Fail("tensor " + name + " has unexpected byte size");
          return false;
        }
        const auto* src = static_cast<const std::uint8_t*>(info->data);
        // Repack to the matrix-core kernels' SoA layout: int8 rows (padded
        // when k is a multiple of 1024 to avoid DRAM-channel aliasing) and
        // exact F16 block scales. Values are unchanged.
        const std::uint32_t ldq = (cols % 1024 == 0) ? cols + 256 : cols;
        const std::size_t qs_bytes = (std::size_t)rows * ldq;
        const std::size_t d_bytes = (std::size_t)rows * blocks * 2;
        const std::size_t raw_offset = Reserve(gguf_size);
        raw.push_back({src, gguf_size, raw_offset, "q8 raw"});
        ConvertedUpload item;
        item.bytes.resize(qs_bytes + d_bytes);
        std::uint8_t* dst_qs = item.bytes.data();
        std::uint16_t* dst_d =
            reinterpret_cast<std::uint16_t*>(item.bytes.data() + qs_bytes);
        const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::thread> workers;
        workers.reserve(nt);
        for (unsigned ti = 0; ti < nt; ++ti) {
          workers.emplace_back([&, ti]() {
            for (std::uint32_t r = ti; r < rows; r += nt) {
              const std::uint8_t* srow = src + (std::size_t)r * blocks * 34;
              std::uint8_t* qrow = dst_qs + (std::size_t)r * ldq;
              std::uint16_t* drow = dst_d + (std::size_t)r * blocks;
              for (std::uint32_t b = 0; b < blocks; ++b) {
                const std::uint8_t* blk = srow + (std::size_t)b * 34;
                drow[b] = static_cast<std::uint16_t>(blk[0] | (blk[1] << 8));
                std::memcpy(qrow + (std::size_t)b * 32, blk + 2, 32);
              }
            }
          });
        }
        for (auto& t : workers)
          t.join();
        item.offset = Reserve(item.bytes.size());
        const std::size_t offset = item.offset;
        converted.push_back(std::move(item));
        out->rows = rows;
        out->cols = cols;
        out->format = DenseFormat::kQ8_0Gguf;
        out->npu_id = -1;
        out->data = nullptr;
        out->q8_ldq = ldq;
        if (npu != nullptr && npu_offload) {
          std::vector<std::uint16_t> npu_bf16((std::size_t)rows * cols);
          for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t b = 0; b < blocks; ++b) {
              const std::uint8_t* blk =
                  src + ((std::size_t)r * blocks + b) * 34;
              std::uint16_t d_bits;
              std::memcpy(&d_bits, blk, 2);
              const float d = F16BitsToFloat(d_bits);
              for (int j = 0; j < 32; ++j)
                npu_bf16[(std::size_t)r * cols + b * 32 + j] =
                    Bf16Bits(d * static_cast<float>(
                                     static_cast<std::int8_t>(blk[2 + j])));
            }
          std::string npu_error;
          const int id = npu->UploadBf16(
              rows, cols,
              reinterpret_cast<const std::uint8_t*>(npu_bf16.data()),
              DenseNpu::RowOrder{}, &npu_error);
          if (id < 0) {
            Fail("NPU upload of " + name + " failed: " + npu_error);
            return false;
          }
          out->npu_id = id;
        }
        std::size_t q4_offset = 0;
        std::size_t q4_qs_bytes = 0;
        std::size_t q4_d_bytes = 0;
        if (lowbit_dense) {
          q4_qs_bytes = static_cast<std::size_t>(rows) * blocks * 16;
          q4_d_bytes = static_cast<std::size_t>(rows) * blocks * 2;
          ConvertedUpload q4;
          q4.bytes.resize(q4_qs_bytes + q4_d_bytes);
          auto* dst_qs4 = q4.bytes.data();
          auto* dst_d4 =
              reinterpret_cast<std::uint16_t*>(q4.bytes.data() + q4_qs_bytes);
          for (std::uint32_t r = 0; r < rows; ++r) {
            const std::uint8_t* srow =
                src + static_cast<std::size_t>(r) * blocks * 34;
            std::uint8_t* q4row =
                dst_qs4 + static_cast<std::size_t>(r) * blocks * 16;
            std::uint16_t* d4row =
                dst_d4 + static_cast<std::size_t>(r) * blocks;
            for (std::uint32_t b = 0; b < blocks; ++b) {
              const std::uint8_t* blk = srow + static_cast<std::size_t>(b) * 34;
              std::uint16_t dbits;
              std::memcpy(&dbits, blk, 2);
              const float d = F16BitsToFloat(dbits);
              float max_abs = 0.0f;
              for (int j = 0; j < 32; ++j) {
                const int8_t q = static_cast<int8_t>(blk[2 + j]);
                max_abs = std::max(max_abs, std::fabs(static_cast<float>(q)));
              }
              const float scale = max_abs > 0.0f ? d * max_abs / 7.0f : 0.0f;
              const float inv = max_abs > 0.0f ? 7.0f / max_abs : 0.0f;
              std::uint32_t words[4] = {0, 0, 0, 0};
              for (int j = 0; j < 32; ++j) {
                const int8_t q8v = static_cast<int8_t>(blk[2 + j]);
                int code =
                    static_cast<int>(std::lrint(static_cast<float>(q8v) * inv));
                code = std::max(-7, std::min(7, code));
                const std::uint32_t nib = static_cast<std::uint32_t>(code + 8);
                words[j / 8] |= nib << (4 * (j % 8));
              }
              std::uint8_t* outblk = q4row + static_cast<std::size_t>(b) * 16;
              std::memcpy(outblk, words, 16);
              d4row[b] = F32ToF16Bits(scale);
            }
          }
          q4_offset = Reserve(q4.bytes.size());
          q4.offset = q4_offset;
          converted.push_back(std::move(q4));
        }
        fixups.push_back([out, offset, qs_bytes, raw_offset, q4_offset,
                          q4_qs_bytes](char* base) {
          out->q8_qs = reinterpret_cast<const std::uint8_t*>(base + offset);
          out->q8_d =
              reinterpret_cast<const std::uint16_t*>(base + offset + qs_bytes);
          out->q8_raw =
              reinterpret_cast<const std::uint8_t*>(base + raw_offset);
          if (q4_qs_bytes != 0) {
            out->q4_qs =
                reinterpret_cast<const std::uint8_t*>(base + q4_offset);
            out->q4_d = reinterpret_cast<const std::uint16_t*>(
                base + q4_offset + q4_qs_bytes);
          }
        });
        return true;
      }
      case GgmlType::kQ5_K:
        if (cols % 256 != 0) {
          Fail("tensor " + name + " is not Q5_K aligned");
          return false;
        }
        format = DenseFormat::kQ5_K;
        size = (std::size_t)rows * (cols / 256) * 176;
        break;
      case GgmlType::kQ6_K:
        if (cols % 256 != 0) {
          Fail("tensor " + name + " is not Q6_K aligned");
          return false;
        }
        format = DenseFormat::kQ6_K;
        size = (std::size_t)rows * (cols / 256) * 210;
        break;
      default:
        return false;
    }
    if (info->size_bytes != size) {
      Fail("tensor " + name + " has unexpected byte size");
      return false;
    }
    const std::size_t offset = Reserve(size);
    raw.push_back({info->data, size, offset, "dense"});
    out->rows = rows;
    out->cols = cols;
    out->format = format;
    out->npu_id = -1;
    out->f32_bf16_exact = false;
    if (npu != nullptr && npu_offload) {
      std::vector<std::uint16_t> bf16((std::size_t)rows * cols);
      if (format == DenseFormat::kQ8_0Gguf) {
        const auto* bytes = static_cast<const std::uint8_t*>(info->data);
        const std::uint32_t blocks = cols / 32;
        for (std::uint32_t r = 0; r < rows; ++r)
          for (std::uint32_t b = 0; b < blocks; ++b) {
            const std::uint8_t* blk =
                bytes + ((std::size_t)r * blocks + b) * 34;
            std::uint16_t d_bits;
            std::memcpy(&d_bits, blk, 2);
            const float d = F16BitsToFloat(d_bits);
            for (int j = 0; j < 32; ++j) {
              const float q =
                  static_cast<float>(static_cast<std::int8_t>(blk[2 + j]));
              bf16[(std::size_t)r * cols + b * 32 + j] = Bf16Bits(d * q);
            }
          }
      } else if (format == DenseFormat::kF32) {
        const auto* src = static_cast<const float*>(info->data);
        for (std::size_t i = 0; i < bf16.size(); ++i)
          bf16[i] = Bf16Bits(src[i]);
      } else if (format == DenseFormat::kBF16) {
        std::memcpy(bf16.data(), info->data, bf16.size() * 2);
      } else {
        Fail("NPU upload of " + name + " does not support this format");
        return false;
      }
      std::string npu_error;
      const int id = npu->UploadBf16(
          rows, cols, reinterpret_cast<const std::uint8_t*>(bf16.data()),
          DenseNpu::RowOrder{}, &npu_error);
      if (id < 0) {
        Fail("NPU upload of " + name + " failed: " + npu_error);
        return false;
      }
      out->npu_id = id;
    }
    fixups.push_back([out, offset](char* base) {
      out->data = reinterpret_cast<const std::uint16_t*>(base + offset);
    });
    return true;
  }

  // Bind a small vector and store it as F32 on device.
  bool BindVec(const std::string& name, VecF32* out, std::uint32_t size) {
    const auto* info =
        Find(name, {size}, {GgmlType::kF32, GgmlType::kBF16, GgmlType::kF16});
    if (info == nullptr)
      return false;
    ConvertedUpload item;
    item.bytes.resize((std::size_t)size * sizeof(float));
    float* dst = reinterpret_cast<float*>(item.bytes.data());
    for (std::uint32_t i = 0; i < size; ++i)
      dst[i] = ReadFloat(*info, i);
    item.offset = Reserve(item.bytes.size());
    const std::size_t offset = item.offset;
    converted.push_back(std::move(item));
    out->size = size;
    fixups.push_back([out, offset](char* base) {
      out->data = reinterpret_cast<const float*>(base + offset);
    });
    return true;
  }

  // Bind a diagonal 3x3 stream mix matrix and keep only its diagonal.
  bool BindMix(const std::string& name, VecF32* out) {
    const auto* info =
        Find(name, {3, 3}, {GgmlType::kF32, GgmlType::kBF16, GgmlType::kF16});
    if (info == nullptr)
      return false;
    ConvertedUpload item;
    item.bytes.resize(3 * sizeof(float));
    float* dst = reinterpret_cast<float*>(item.bytes.data());
    for (int i = 0; i < 3; ++i)
      dst[i] = ReadFloat(*info, (std::uint64_t)i * 3 + i);
    item.offset = Reserve(item.bytes.size());
    const std::size_t offset = item.offset;
    converted.push_back(std::move(item));
    out->size = 3;
    fixups.push_back([out, offset](char* base) {
      out->data = reinterpret_cast<const float*>(base + offset);
    });
    return true;
  }

  // Bind a small 2D F32-converted tensor (conv1d weights).
  bool BindVectorised(const std::string& name, VecF32* out, std::uint32_t dim0,
                      std::uint32_t dim1, std::uint32_t total) {
    const auto* info = Find(name, {dim0, dim1},
                            {GgmlType::kF32, GgmlType::kBF16, GgmlType::kF16});
    if (info == nullptr)
      return false;
    if ((std::uint64_t)dim0 * dim1 != total) {
      Fail("tensor " + name + " has unexpected element count");
      return false;
    }
    ConvertedUpload item;
    item.bytes.resize((std::size_t)total * sizeof(float));
    float* dst = reinterpret_cast<float*>(item.bytes.data());
    for (std::uint32_t i = 0; i < total; ++i)
      dst[i] = ReadFloat(*info, i);
    item.offset = Reserve(item.bytes.size());
    const std::size_t offset = item.offset;
    converted.push_back(std::move(item));
    out->size = total;
    fixups.push_back([out, offset](char* base) {
      out->data = reinterpret_cast<const float*>(base + offset);
    });
    return true;
  }

  bool BindExperts(const std::string& name, const uint8_t** out,
                   std::uint32_t cols, std::uint32_t rows,
                   std::uint32_t experts, uint16_t* out_type,
                   uint64_t* out_bytes) {
    const auto* info = Find(name, {cols, rows, experts},
                            {GgmlType::kMXFP4, GgmlType::kIQ2_XXS,
                             GgmlType::kIQ2_XS, GgmlType::kIQ3_XXS});
    if (info == nullptr)
      return false;
    std::uint32_t qk = 32;
    std::uint32_t block_bytes = 17;
    switch (info->type) {
      case GgmlType::kMXFP4:
        qk = 32;
        block_bytes = 17;
        break;
      case GgmlType::kIQ2_XXS:
        qk = 256;
        block_bytes = 66;
        break;
      case GgmlType::kIQ2_XS:
        qk = 256;
        block_bytes = 74;
        break;
      case GgmlType::kIQ3_XXS:
        qk = 256;
        block_bytes = 98;
        break;
      default:
        return false;
    }
    if (cols % qk != 0) {
      Fail("tensor " + name + " is not aligned for its expert format");
      return false;
    }
    const std::uint64_t expected =
        (std::uint64_t)experts * rows * (cols / qk) * block_bytes;
    if (info->size_bytes != expected) {
      Fail("tensor " + name + " has unexpected expert byte size");
      return false;
    }
    const std::size_t offset = Reserve(info->size_bytes);
    raw.push_back({info->data, info->size_bytes, offset, "experts"});
    if (out_type != nullptr)
      *out_type = static_cast<uint16_t>(info->type);
    if (out_bytes != nullptr)
      *out_bytes = info->size_bytes / experts;
    fixups.push_back([out, offset](char* base) {
      *out = reinterpret_cast<const uint8_t*>(base + offset);
    });
    return true;
  }

  const GgufTensorInfo* FindDenseInfo(const std::string& name,
                                      std::uint32_t rows, std::uint32_t cols) {
    return Find(name, {cols, rows}, {GgmlType::kBF16});
  }
};

std::size_t Align(std::size_t n) {
  return (n + 255) & ~std::size_t{255};
}

}  // namespace

NemoModel::NemoModel() = default;

NemoModel::~NemoModel() = default;

bool NemoModel::LoadWeights(const std::string& path, std::string* error) {
  if (options_.npu) {
    std::string npu_error;
    npu_ = DenseNpu::Create(&npu_error);
    if (!npu_) {
      if (error)
        *error = "NemoChonk NPU unavailable: " + npu_error;
      return false;
    }
  }
  std::string why;
  auto reader = GgufReader::OpenFile(path, &why);
  if (!reader) {
    if (error)
      *error = "failed to open NemoChonk GGUF: " + why;
    return false;
  }
  const auto arch = reader->GetMetadataString("general.architecture");
  if (!arch || *arch != "nemochonk") {
    if (error)
      *error = "GGUF is not a nemochonk model: " + path;
    return false;
  }
  if (const auto name = reader->GetMetadataString("general.name"))
    model_name_ = std::string(*name);
  if (model_name_.empty())
    model_name_ = "nemochonk";
  if (const auto eps = reader->GetMetadataFloat32(
          "nemochonk.attention.layer_norm_rms_epsilon"))
    rms_eps_ = *eps;
  if (const auto eps =
          reader->GetMetadataFloat32("nemochonk.attention.layer_norm_epsilon"))
    norm_eps_ = *eps;
  if (const auto dm = reader->GetMetadataFloat32("nemochonk.ssm.decay_min")) {
    has_decay_min_ = true;
    decay_min_ = *dm;
  }
  if (const auto scale =
          reader->GetMetadataFloat32("nemochonk.expert_weights_scale"))
    expert_scale_ = *scale;
  if (const auto ctx = reader->GetMetadataUint32("nemochonk.context_length"))
    native_context_ = *ctx;

  tokenizer_ = text::Tokenizer::CreateFromGguf(*reader, &why);
  if (!tokenizer_) {
    if (error)
      *error = "failed to create NemoChonk tokenizer: " + why;
    return false;
  }
  if (tokenizer_->VocabSize() != kNVocab) {
    if (error)
      *error = "NemoChonk vocabulary size " +
               std::to_string(tokenizer_->VocabSize()) + " != 262144";
    return false;
  }

  Builder b{*reader, npu_.get(), error, options_.lowbit_dense};
  auto& layers = layers_;
  n_gdp_layers_ = 0;
  n_attention_layers_ = 0;
  for (uint32_t i = 0; i <= kNLayer; ++i)
    attn_layer_index_[i] = gdp_layer_index_[i] = 0xffffffffu;

  auto bind_hc = [&](uint32_t i, NemoLayerWeights& l, bool is_mtp) {
    if (!is_mtp) {
      const std::string p = "blk." + std::to_string(i) + ".";
      b.BindVec(p + "hc_attn_read.weight", &l.hc_attn_read, kNStreams);
      b.BindVec(p + "hc_attn_write.weight", &l.hc_attn_write, kNStreams);
      b.BindMix(p + "hc_attn_mix.weight", &l.hc_attn_mix);
    }
  };

  for (uint32_t i = 0; i < kNLayer && b.ok; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    auto& l = layers[i];
    const bool is_gdp = reader->FindTensor(p + "ssm_conv1d.weight") != nullptr;
    l.is_gdp = is_gdp;
    l.is_attention = !is_gdp;
    if (is_gdp) {
      gdp_layer_index_[i] = n_gdp_layers_++;
    } else {
      attn_layer_index_[i] = n_attention_layers_++;
    }
    b.BindVec(p + "attn_norm.weight", &l.attn_norm, kNEmbd);
    bind_hc(i, l, false);
    if (is_gdp) {
      b.BindDense(p + "attn_q.weight", &l.gdp_wq, kNGdpHeads * kNGdpD, kNEmbd,
                  true);
      b.BindDense(p + "attn_k.weight", &l.gdp_wk, kNGdpHeads * kNGdpR * kNGdpD,
                  kNEmbd, true);
      b.BindDense(p + "attn_v.weight", &l.gdp_wv, kNGdpHeads * kNGdpR * kNGdpV,
                  kNEmbd, true);
      b.BindDense(p + "attn_output.weight", &l.gdp_wo, kNEmbd,
                  kNGdpHeads * kNGdpV);
      b.BindDense(p + "attn_gate.weight", &l.gdp_wg, kNGdpHeads * kNGdpV,
                  kNEmbd);
      b.BindVectorised(p + "ssm_conv1d.weight", &l.ssm_conv1d, 4, kNGdpChannels,
                       4 * kNGdpChannels);
      b.BindDense(p + "ssm_alpha.weight", &l.ssm_alpha, kNGdpHeads, kNEmbd);
      b.BindDense(p + "ssm_beta.weight", &l.ssm_beta, kNGdpHeads * kNGdpR,
                  kNEmbd);
      b.BindVec(p + "ssm_a.weight", &l.ssm_a, kNGdpHeads);
      b.BindVec(p + "ssm_dt.bias", &l.ssm_dt_b, kNGdpHeads);
      b.BindVec(p + "ssm_norm.weight", &l.ssm_norm, kNGdpHeads * kNGdpV);
    } else {
      b.BindDense(p + "attn_q.weight", &l.attn_wq, kNAttnHeads * kNAttnHeadDim,
                  kNEmbd);
      b.BindDense(p + "attn_k.weight", &l.attn_wk, kNAttnHeadDim, kNEmbd);
      b.BindDense(p + "attn_v.weight", &l.attn_wv, kNAttnHeadDim, kNEmbd);
      b.BindDense(p + "attn_output.weight", &l.attn_wo, kNEmbd,
                  kNAttnHeads * kNAttnHeadDim);
      b.BindVec(p + "indexer.q_norm.weight", &l.indexer_q_norm_w, kNEmbd);
      b.BindVec(p + "indexer.q_norm.bias", &l.indexer_q_norm_b, kNEmbd);
      b.BindVec(p + "indexer.k_norm.weight", &l.indexer_k_norm_w, kNIndexDim);
      b.BindVec(p + "indexer.k_norm.bias", &l.indexer_k_norm_b, kNIndexDim);
      b.BindDense(p + "indexer.attn_q_b.weight", &l.indexer_q_b,
                  kNIndexHeads * kNIndexDim, kNEmbd);
      b.BindDense(p + "indexer.attn_k.weight", &l.indexer_k, kNIndexDim,
                  kNEmbd);
      b.BindDense(p + "indexer.proj.weight", &l.indexer_proj, kNIndexHeads,
                  kNEmbd);
    }
    if (reader->FindTensor(p + "ffn_norm.weight") != nullptr) {
      l.has_ffn = true;
      b.BindVec(p + "ffn_norm.weight", &l.ffn_norm, kNEmbd);
      if (!is_gdp) {
        // Attention blocks still have hc_ffn_*; GDP blocks too.
      }
      if (reader->FindTensor(p + "hc_ffn_read.weight") != nullptr) {
        b.BindVec(p + "hc_ffn_read.weight", &l.hc_ffn_read, kNStreams);
        b.BindVec(p + "hc_ffn_write.weight", &l.hc_ffn_write, kNStreams);
        b.BindMix(p + "hc_ffn_mix.weight", &l.hc_ffn_mix);
      }
      if (reader->FindTensor(p + "ffn_up_exps.weight") != nullptr) {
        l.is_moe = true;
        b.BindVec(p + "hc_moe_read.weight", &l.hc_moe_read, kNStreams);
        b.BindVec(p + "ffn_pre_exp_norm.weight", &l.moe_pre_exp_norm, kNEmbd);
        b.BindDense(p + "ffn_gate_inp.weight", &l.moe_gate_inp, kNExperts,
                    kNEmbd);
        b.BindVec(p + "exp_probs_b.bias", &l.moe_exp_probs_b, kNExperts);
        b.BindDense(p + "ffn_latent_down.weight", &l.moe_latent_down, kNLatent,
                    kNEmbd);
        b.BindDense(p + "ffn_latent_up.weight", &l.moe_latent_up, kNEmbd,
                    kNLatent);
        b.BindVec(p + "ffn_routed_norm.weight", &l.moe_routed_norm, kNLatent);
        b.BindDense(p + "ffn_up_shexp.weight", &l.moe_shared_up, kExpertFF,
                    kNEmbd);
        b.BindDense(p + "ffn_down_shexp.weight", &l.moe_shared_down, kNEmbd,
                    kExpertFF);
        b.BindExperts(p + "ffn_up_exps.weight", &l.experts_up, kNLatent,
                      kExpertFF, kNExperts, &l.experts_up_type,
                      &l.experts_up_bytes);
        b.BindExperts(p + "ffn_down_exps.weight", &l.experts_down, kExpertFF,
                      kNLatent, kNExperts, &l.experts_down_type,
                      &l.experts_down_bytes);
      } else if (reader->FindTensor(p + "ffn_up.weight") != nullptr) {
        b.BindDense(p + "ffn_up.weight", &l.ffn_up, 12288, kNEmbd);
        b.BindDense(p + "ffn_down.weight", &l.ffn_down, kNEmbd, 12288);
      } else {
        b.Fail("block " + std::to_string(i) + " has an ffn_norm but no FFN");
      }
    }
  }

  std::shared_ptr<GgufReader> mtp_sidecar;
  std::vector<RawUpload> sidecar_raw;
  if (options_.load_mtp && b.ok) {
    auto bind_mtp = [&](Builder& bb) {
      const uint32_t i = kNLayer;
      const std::string p = "blk." + std::to_string(i) + ".";
      auto& l = layers[i];
      l.is_attention = true;
      l.is_gdp = false;
      attn_layer_index_[i] = 0xffffffffu;
      bb.BindVec(p + "attn_norm.weight", &l.attn_norm, kNEmbd);
      bb.BindDense(p + "attn_q.weight", &l.attn_wq, kNAttnHeads * kNAttnHeadDim,
                   kNEmbd);
      bb.BindDense(p + "attn_k.weight", &l.attn_wk, kNAttnHeadDim, kNEmbd);
      bb.BindDense(p + "attn_v.weight", &l.attn_wv, kNAttnHeadDim, kNEmbd);
      bb.BindDense(p + "attn_output.weight", &l.attn_wo, kNEmbd,
                   kNAttnHeads * kNAttnHeadDim);
      bb.BindVec(p + "indexer.q_norm.weight", &l.indexer_q_norm_w, kNEmbd);
      bb.BindVec(p + "indexer.q_norm.bias", &l.indexer_q_norm_b, kNEmbd);
      bb.BindVec(p + "indexer.k_norm.weight", &l.indexer_k_norm_w, kNIndexDim);
      bb.BindVec(p + "indexer.k_norm.bias", &l.indexer_k_norm_b, kNIndexDim);
      bb.BindDense(p + "indexer.attn_q_b.weight", &l.indexer_q_b,
                   kNIndexHeads * kNIndexDim, kNEmbd);
      bb.BindDense(p + "indexer.attn_k.weight", &l.indexer_k, kNIndexDim,
                   kNEmbd);
      bb.BindDense(p + "indexer.proj.weight", &l.indexer_proj, kNIndexHeads,
                   kNEmbd);
      bb.BindDense(p + "nextn.eh_proj.weight", &l.nextn_eh_proj, kNEmbd,
                   2 * kNEmbd);
      bb.BindVec(p + "nextn.enorm.weight", &l.nextn_enorm, kNEmbd);
      bb.BindVec(p + "nextn.hnorm.weight", &l.nextn_hnorm, kNEmbd);
      bb.BindVec(p + "nextn.shared_head_norm.weight", &l.nextn_shared_head_norm,
                 kNEmbd);
      bb.BindVec(p + "ffn_norm.weight", &l.ffn_norm, kNEmbd);
      l.has_ffn = true;
      l.is_moe = true;
      bb.BindVec(p + "ffn_pre_exp_norm.weight", &l.moe_pre_exp_norm, kNEmbd);
      bb.BindDense(p + "ffn_gate_inp.weight", &l.moe_gate_inp, kNExperts,
                   kNEmbd);
      bb.BindVec(p + "exp_probs_b.bias", &l.moe_exp_probs_b, kNExperts);
      bb.BindDense(p + "ffn_latent_down.weight", &l.moe_latent_down, kNLatent,
                   kNEmbd);
      bb.BindDense(p + "ffn_latent_up.weight", &l.moe_latent_up, kNEmbd,
                   kNLatent);
      bb.BindVec(p + "ffn_routed_norm.weight", &l.moe_routed_norm, kNLatent);
      bb.BindDense(p + "ffn_up_shexp.weight", &l.moe_shared_up, kExpertFF,
                   kNEmbd);
      bb.BindDense(p + "ffn_down_shexp.weight", &l.moe_shared_down, kNEmbd,
                   kExpertFF);
      bb.BindExperts(p + "ffn_up_exps.weight", &l.experts_up, kNLatent,
                     kExpertFF, kNExperts, &l.experts_up_type,
                     &l.experts_up_bytes);
      bb.BindExperts(p + "ffn_down_exps.weight", &l.experts_down, kExpertFF,
                     kNLatent, kNExperts, &l.experts_down_type,
                     &l.experts_down_bytes);
    };
    const bool in_main =
        reader->FindTensor("blk.40.nextn.eh_proj.weight") != nullptr;
    if (in_main) {
      bind_mtp(b);
    } else {
      if (options_.mtp_path.empty()) {
        b.Fail("NemoChonk MTP weights are not in the model; pass --mtp-model");
      } else {
        std::string why_mtp;
        mtp_sidecar = GgufReader::OpenFile(options_.mtp_path, &why_mtp);
        if (!mtp_sidecar) {
          b.Fail("failed to open NemoChonk MTP sidecar: " + why_mtp);
        } else {
          Builder mb{*mtp_sidecar, npu_.get(), error, options_.lowbit_dense};
          mb.bytes = Align(b.bytes);
          bind_mtp(mb);
          if (mb.ok) {
            for (auto& r : mb.raw)
              sidecar_raw.push_back(r);
            for (auto& c : mb.converted)
              b.converted.push_back(std::move(c));
            for (auto& f : mb.fixups)
              b.fixups.push_back(std::move(f));
            b.bytes = mb.bytes;
          } else {
            b.Fail(error && !error->empty() ? *error : "invalid MTP sidecar");
            b.ok = false;
          }
        }
      }
    }
  }
  // Global tensors.
  DenseWeight token_embd, output;
  VecF32 output_norm, hc_head_read;
  b.BindDense("token_embd.weight", &token_embd, kNVocab, kNEmbd);
  b.BindDense("output.weight", &output, kNVocab, kNEmbd);
  b.BindVec("output_norm.weight", &output_norm, kNEmbd);
  b.BindVec("hc_head_read.weight", &hc_head_read, kNStreams);
  if (!b.ok)
    return false;

  weight_bytes_ = b.bytes;

  gufo::hip::WeightAllocator allocator(weight_bytes_);
  void* device = nullptr;
  const auto status = allocator.Allocate(&device, weight_bytes_);
  if (status != hipSuccess || device == nullptr) {
    if (error)
      *error = std::string("failed to allocate NemoChonk weights: ") +
               hipGetErrorString(status);
    return false;
  }
  weight_allocation_ =
      std::shared_ptr<void>(device, [](void* p) { (void)hipFree(p); });

  std::string upload_error;
  auto uploader = gufo::hip::WeightUpload::Create(reader->GetMappedRegions(),
                                                  &upload_error);
  if (!uploader) {
    if (error)
      *error = "failed to create weight uploader: " + upload_error;
    return false;
  }
  for (const auto& item : b.raw) {
    if (!uploader->CopyMapped(item.source, item.bytes,
                              static_cast<char*>(device) + item.offset,
                              &upload_error)) {
      if (error)
        *error =
            std::string("failed to upload ") + item.name + ": " + upload_error;
      return false;
    }
  }
  if (!uploader->Finish(&upload_error)) {
    if (error)
      *error = "failed to finish weight upload: " + upload_error;
    return false;
  }
  uploader.reset();
  if (!sidecar_raw.empty() && mtp_sidecar) {
    std::string sidecar_error;
    auto sidecar_uploader = gufo::hip::WeightUpload::Create(
        mtp_sidecar->GetMappedRegions(), &sidecar_error);
    if (!sidecar_uploader) {
      if (error)
        *error = "failed to create MTP sidecar uploader: " + sidecar_error;
      return false;
    }
    for (const auto& item : sidecar_raw) {
      if (!sidecar_uploader->CopyMapped(
              item.source, item.bytes, static_cast<char*>(device) + item.offset,
              &sidecar_error)) {
        if (error)
          *error = "failed to upload MTP sidecar tensor: " + sidecar_error;
        return false;
      }
    }
    if (!sidecar_uploader->Finish(&sidecar_error)) {
      if (error)
        *error = "failed to finish MTP sidecar upload: " + sidecar_error;
      return false;
    }
  }
  hipStream_t stream = nullptr;
  for (const auto& item : b.converted) {
    const auto err = hipMemcpyAsync(static_cast<char*>(device) + item.offset,
                                    item.bytes.data(), item.bytes.size(),
                                    hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
      if (error)
        *error = std::string("converted weight upload failed: ") +
                 hipGetErrorString(err);
      return false;
    }
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    if (error)
      *error = "converted weight upload sync failed";
    return false;
  }
  char* base = static_cast<char*>(device);
  for (auto& fixup : b.fixups)
    fixup(base);

  // Keep global tensors in fields on the model.
  token_embd_ = token_embd;
  output_ = output;
  output_norm_ = output_norm;
  hc_head_read_ = hc_head_read;
  if ((options_.load_mtp || options_.lowbit_dense) &&
      output.format == DenseFormat::kQ6_K && output.rows == kNVocab) {
    const std::size_t kb = output.cols / 32;
    const std::size_t qs_bytes = (std::size_t)output.rows * kb * 16;
    const std::size_t d_bytes = (std::size_t)output.rows * kb * 2;
    void* draft = nullptr;
    if (hipMalloc(&draft, qs_bytes + d_bytes) == hipSuccess &&
        draft != nullptr) {
      auto* qs = static_cast<std::uint8_t*>(draft);
      auto* dv = reinterpret_cast<std::uint16_t*>(qs + qs_bytes);
      const int rc =
          nemo_q6_k_to_q4(reinterpret_cast<const std::uint8_t*>(output.data),
                          qs, dv, output.rows, output.cols);
      if (rc == 0) {
        draft_head_allocation_ =
            std::shared_ptr<void>(draft, [](void* p) { (void)hipFree(p); });
        draft_head_qs_ = qs;
        draft_head_d_ = dv;
        draft_head_rows_ = output.rows;
      } else {
        (void)hipFree(draft);
      }
    }
  }
  if (npu_) {
    std::string npu_error;
    if (!npu_->Warmup(&npu_error)) {
      if (error)
        *error = "NemoChonk NPU warmup failed: " + npu_error;
      return false;
    }
  }
  return true;
}

std::shared_ptr<NemoModel> NemoModel::Load(const std::string& model_path,
                                           const NemoOptions& options,
                                           std::string* error) {
  if (model_path.empty()) {
    if (error)
      *error = "NemoChonk model path is empty";
    return nullptr;
  }
  std::shared_ptr<NemoModel> model(new NemoModel());
  model->options_ = options;
  if (model->options_.prefill_batch == 0)
    model->options_.prefill_batch = 8192;
  std::error_code path_error;
  const bool is_directory =
      std::filesystem::is_directory(model_path, path_error) &&
      std::filesystem::is_regular_file(
          std::filesystem::path(model_path) / "params.json", path_error);
  if (is_directory) {
    if (!model->LoadSafetensorsWeights(model_path, error))
      return nullptr;
  } else if (!model->LoadWeights(model_path, error)) {
    return nullptr;
  }
  if (model->options_.max_context == 0)
    model->options_.max_context = model->native_context_;
  std::string workspace_error;
  model->workspace_ = std::make_unique<NemoWorkspace>();
  if (!model->workspace_->Init(model->options_.prefill_batch,
                               model->options_.prefill_batch,
                               model->options_.max_context, &workspace_error)) {
    if (error)
      *error = "failed to initialize NemoChonk workspace: " + workspace_error;
    return nullptr;
  }
  return model;
}

}  // namespace gufo::models::nemochonk
