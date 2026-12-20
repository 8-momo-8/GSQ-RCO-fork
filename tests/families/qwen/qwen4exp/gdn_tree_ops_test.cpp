#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

constexpr float kEps = 1e-6F;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kKernel = 4;
constexpr std::uint32_t kPathStride = q::kGdnTreePathStride;
constexpr std::size_t kQ8TileTokens = 16;
constexpr std::size_t kQ8TileBytes = 576;

struct Geometry {
  std::uint32_t k_heads{0};
  std::uint32_t v_heads{0};
  std::uint32_t channels{0};
  std::uint32_t z{0};
  std::size_t state_count{0};
  std::size_t conv_count{0};
  std::size_t row_floats{0};
};

Geometry MakeGeometry(std::uint32_t k_heads, std::uint32_t v_heads) {
  Geometry g;
  g.k_heads = k_heads;
  g.v_heads = v_heads;
  g.channels = 2 * k_heads * kDim + v_heads * kDim;
  g.z = v_heads * kDim;
  g.state_count = std::size_t{v_heads} * kDim * kDim;
  g.conv_count = std::size_t{kKernel - 1} * g.channels;
  g.row_floats = q::GdnRollbackRowFloats(1, k_heads, v_heads, kDim);
  return g;
}

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;

  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] const T* get() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }
  [[nodiscard]] std::size_t count() const noexcept { return count_; }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale, float offset = 0.0F) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = offset +
            scale *
                static_cast<float>(
                    static_cast<int>(NextRandom(&seed) & 0xFFFFU) - 32768) /
                32768.0F;
  }
  return values;
}

void Upload(HipBuffer<float>* destination, const std::vector<float>& source) {
  if (source.size() != destination->count()) {
    throw std::runtime_error("upload size mismatch");
  }
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

template<typename T>
void Upload(HipBuffer<T>* destination, const std::vector<T>& source) {
  if (source.size() != destination->count()) {
    throw std::runtime_error("upload size mismatch");
  }
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

std::vector<float> Download(const HipBuffer<float>& source) {
  std::vector<float> values(source.count());
  CheckHip(hipMemcpy(values.data(), source.get(), source.bytes(),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

std::vector<std::uint8_t> DownloadBytes(const void* source, std::size_t bytes) {
  std::vector<std::uint8_t> values(bytes);
  if (bytes != 0) {
    CheckHip(hipMemcpy(values.data(), source, bytes, hipMemcpyDeviceToHost),
             "download bytes");
  }
  return values;
}

template<typename T>
void RequireSame(const std::vector<T>& a, const std::vector<T>& b,
                 const std::string& what) {
  if (a.size() != b.size() ||
      (a.size() != 0 &&
       std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) != 0)) {
    throw std::runtime_error("byte mismatch: " + what);
  }
}

void RequireDifferent(const std::vector<float>& a, const std::vector<float>& b,
                      const std::string& what) {
  if (a.size() != b.size() ||
      std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0) {
    throw std::runtime_error("unexpected equal siblings: " + what);
  }
}

struct DeviceWeights {
  HipBuffer<float> conv_w;
  HipBuffer<float> a;
  HipBuffer<float> dt;
  HipBuffer<float> norm_w;

  explicit DeviceWeights(const Geometry& g)
      : conv_w(std::size_t{g.channels} * kKernel),
        a(g.v_heads),
        dt(g.v_heads),
        norm_w(kDim) {
    Upload(&conv_w, MakeValues(conv_w.count(), 0xC0471234U, 0.5F));
    Upload(&a, MakeValues(a.count(), 0xC0FFEE11U, 1.0F, -1.5F));
    Upload(&dt, MakeValues(dt.count(), 0xFEEDFACEU, 1.0F));
    Upload(&norm_w, MakeValues(norm_w.count(), 0x600DCAFEU, 0.5F, 1.0F));
  }
};

struct HostInputs {
  std::vector<float> qkv;
  std::vector<float> z;
  std::vector<float> ab;
};

HostInputs MakeInputs(const Geometry& g, std::uint32_t n, std::uint32_t seed) {
  HostInputs in;
  in.qkv = MakeValues(std::size_t{n} * g.channels, seed, 1.0F);
  in.z = MakeValues(std::size_t{n} * g.z, seed ^ 0x9E3779B9U, 2.0F);
  in.ab = MakeValues(std::size_t{n} * 2 * g.v_heads, seed ^ 0x85EBCA6BU, 2.0F);
  return in;
}

HostInputs GatherInputs(const Geometry& g, const HostInputs& all,
                        const std::vector<std::uint32_t>& rows) {
  HostInputs in;
  in.qkv.resize(rows.size() * g.channels);
  in.z.resize(rows.size() * g.z);
  in.ab.resize(rows.size() * 2 * g.v_heads);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const std::uint32_t row = rows[i];
    std::memcpy(in.qkv.data() + i * g.channels,
                all.qkv.data() + std::size_t{row} * g.channels,
                std::size_t{g.channels} * sizeof(float));
    std::memcpy(in.z.data() + i * g.z, all.z.data() + std::size_t{row} * g.z,
                std::size_t{g.z} * sizeof(float));
    std::memcpy(in.ab.data() + i * 2 * g.v_heads,
                all.ab.data() + std::size_t{row} * 2 * g.v_heads,
                std::size_t{2 * g.v_heads} * sizeof(float));
  }
  return in;
}

enum class OutMode { kF32, kHalf, kHalfPadded, kQ8, kF32Q8_1 };

std::uint32_t HalfStride(const Geometry& g, OutMode mode) {
  return mode == OutMode::kHalfPadded ? g.z + 32 : 0;
}

std::size_t OutBytes(const Geometry& g, std::uint32_t n, OutMode mode) {
  switch (mode) {
    case OutMode::kF32:
    case OutMode::kF32Q8_1:
      return std::size_t{n} * g.z * sizeof(float);
    case OutMode::kHalf:
      return std::size_t{n} * g.z * sizeof(__half);
    case OutMode::kHalfPadded:
      return std::size_t{n} * (g.z + 32) * sizeof(__half);
    case OutMode::kQ8:
      return ((n + kQ8TileTokens - 1) / kQ8TileTokens) *
             (std::size_t{g.z} / 32) * kQ8TileBytes;
  }
  return 0;
}

std::size_t Q8_1Bytes(const Geometry& g, std::uint32_t n) {
  return std::size_t{n} * (std::size_t{g.z} / 32) * 36;
}

struct LinearOutputs {
  std::vector<std::uint8_t> out_bytes;
  std::vector<std::uint8_t> q8_1_bytes;
  std::vector<float> raw;
  std::vector<float> state;
  std::vector<float> conv_state;
  std::vector<float> conv_out;
  std::vector<float> qn;
  std::vector<float> kn;
};

LinearOutputs RunLinear(const Geometry& g, const DeviceWeights& dw,
                        const std::vector<float>& qkv,
                        const std::vector<float>& z,
                        const std::vector<float>& ab, std::uint32_t n,
                        const std::vector<float>& state0,
                        const std::vector<float>& conv0, OutMode mode,
                        bool fused) {
  if (fused && mode != OutMode::kF32) {
    throw std::runtime_error("fused reference only supports F32 output");
  }
  HipBuffer<float> d_qkv(std::size_t{n} * g.channels);
  HipBuffer<float> d_z(std::size_t{n} * g.z);
  HipBuffer<float> d_ab(std::size_t{n} * 2 * g.v_heads);
  HipBuffer<float> d_state(g.state_count);
  HipBuffer<float> d_conv(g.conv_count);
  HipBuffer<float> d_conv_scratch(std::size_t{n + kKernel} * g.channels);
  HipBuffer<float> d_qn(std::size_t{n} * g.k_heads * kDim);
  HipBuffer<float> d_kn(std::size_t{n} * g.k_heads * kDim);
  HipBuffer<float> d_raw(std::size_t{n} * g.z);
  Upload(&d_qkv, qkv);
  Upload(&d_z, z);
  Upload(&d_ab, ab);
  Upload(&d_state, state0);
  Upload(&d_conv, conv0);

  const std::size_t out_bytes = OutBytes(g, n, mode);
  HipBuffer<float> d_out_f32(
      (mode == OutMode::kF32 || mode == OutMode::kF32Q8_1)
          ? std::size_t{n} * g.z
          : 1);
  const std::size_t half_elems =
      mode == OutMode::kHalfPadded
          ? std::size_t{n} * (g.z + 32)
          : (mode == OutMode::kHalf ? std::size_t{n} * g.z : 1);
  HipBuffer<__half> d_out_half(half_elems);
  HipBuffer<std::uint8_t> d_out_q8(mode == OutMode::kQ8 ? out_bytes : 1);
  HipBuffer<std::uint8_t> d_q8_1(mode == OutMode::kF32Q8_1 ? Q8_1Bytes(g, n)
                                                           : 1);
  if (mode == OutMode::kF32 || mode == OutMode::kF32Q8_1) {
    CheckHip(hipMemset(d_out_f32.get(), 0x5A, d_out_f32.bytes()),
             "sentinel F32 output");
  }
  if (mode == OutMode::kHalf || mode == OutMode::kHalfPadded) {
    CheckHip(hipMemset(d_out_half.get(), 0x5A, d_out_half.bytes()),
             "sentinel F16 output");
  }
  if (mode == OutMode::kQ8) {
    CheckHip(hipMemset(d_out_q8.get(), 0x5A, d_out_q8.bytes()),
             "sentinel Q8 output");
  }
  if (mode == OutMode::kF32Q8_1) {
    CheckHip(hipMemset(d_q8_1.get(), 0x5A, d_q8_1.bytes()),
             "sentinel Q8_1 output");
  }
  HipBuffer<std::uint8_t> fused_state(fused ? q::GdnFusedStateBytes() : 1);
  if (fused) {
    CheckHip(hipMemset(fused_state.get(), 0, fused_state.bytes()),
             "fused state");
  }
  const auto half_stride = HalfStride(g, mode);
  const bool ok = q::GatedDeltaNet(
      d_qkv.get(), g.channels, d_z.get(), g.z, d_ab.get(), dw.conv_w.get(),
      dw.a.get(), dw.dt.get(), dw.norm_w.get(), d_conv.get(),
      d_conv_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(), d_state.get(),
      (mode == OutMode::kF32 || mode == OutMode::kF32Q8_1) ? d_out_f32.get()
                                                           : nullptr,
      mode == OutMode::kQ8 ? static_cast<void*>(d_out_q8.get()) : nullptr, {},
      {}, n, g.k_heads, g.v_heads, kDim, kKernel, false, false, kEps, nullptr,
      (mode == OutMode::kHalf || mode == OutMode::kHalfPadded)
          ? d_out_half.get()
          : nullptr,
      q::GdnCheckpoint{}, half_stride,
      mode == OutMode::kF32Q8_1 ? static_cast<void*>(d_q8_1.get()) : nullptr,
      nullptr, fused ? static_cast<void*>(fused_state.get()) : nullptr);
  if (!ok) {
    throw std::runtime_error("linear GatedDeltaNet launch failed");
  }
  CheckHip(hipDeviceSynchronize(), "linear GatedDeltaNet");
  LinearOutputs out;
  switch (mode) {
    case OutMode::kF32:
      out.out_bytes = DownloadBytes(d_out_f32.get(), out_bytes);
      break;
    case OutMode::kF32Q8_1:
      out.out_bytes = DownloadBytes(d_out_f32.get(), out_bytes);
      out.q8_1_bytes = DownloadBytes(d_q8_1.get(), d_q8_1.count());
      break;
    case OutMode::kHalf:
    case OutMode::kHalfPadded:
      out.out_bytes = DownloadBytes(d_out_half.get(), out_bytes);
      break;
    case OutMode::kQ8:
      out.out_bytes = DownloadBytes(d_out_q8.get(), out_bytes);
      break;
  }
  out.raw = Download(d_raw);
  out.state = Download(d_state);
  out.conv_state = Download(d_conv);
  out.qn = Download(d_qn);
  out.kn = Download(d_kn);
  std::vector<float> scratch = Download(d_conv_scratch);
  out.conv_out.assign(scratch.begin(),
                      scratch.begin() + std::size_t{n} * g.channels);
  return out;
}

std::vector<float> RunLinearUpdates(
    const Geometry& g, const DeviceWeights& dw, const std::vector<float>& qkv,
    const std::vector<float>& z, const std::vector<float>& ab, std::uint32_t n,
    const std::vector<float>& state0, const std::vector<float>& conv0) {
  HipBuffer<float> d_qkv(std::size_t{n} * g.channels);
  HipBuffer<float> d_z(std::size_t{n} * g.z);
  HipBuffer<float> d_ab(std::size_t{n} * 2 * g.v_heads);
  HipBuffer<float> d_state(g.state_count);
  HipBuffer<float> d_conv(g.conv_count);
  HipBuffer<float> d_conv_scratch(std::size_t{n + kKernel} * g.channels);
  HipBuffer<float> d_qn(std::size_t{n} * g.k_heads * kDim);
  HipBuffer<float> d_kn(std::size_t{n} * g.k_heads * kDim);
  HipBuffer<float> d_raw(std::size_t{n} * g.z);
  HipBuffer<float> d_out(std::size_t{n} * g.z);
  HipBuffer<float> d_ring(q::kGdnChainSlots * g.row_floats);
  HipBuffer<q::GdnBatchItem> d_item(1);
  Upload(&d_qkv, qkv);
  Upload(&d_z, z);
  Upload(&d_ab, ab);
  Upload(&d_state, state0);
  Upload(&d_conv, conv0);
  CheckHip(hipMemset(d_ring.get(), 0, d_ring.bytes()), "ring");
  q::GdnBatchItem item{};
  item.qkv = d_qkv.get();
  item.z = d_z.get();
  item.alpha_beta = d_ab.get();
  item.conv_state = d_conv.get();
  item.conv_scratch = d_conv_scratch.get();
  item.qn = d_qn.get();
  item.kn = d_kn.get();
  item.raw = d_raw.get();
  item.state = d_state.get();
  item.out = d_out.get();
  item.n_tokens = n;
  item.ring = d_ring.get();
  item.conv_history = nullptr;
  item.chain = q::GdnChainWords{0, 0, 0, 0};
  std::array<q::GdnBatchItem, 1> items{item};
  CheckHip(hipMemcpy(d_item.get(), items.data(), sizeof(item),
                     hipMemcpyHostToDevice),
           "upload batch item");
  if (!q::GatedDeltaNetBatch(d_item.get(), 1, n, 1U, g.channels, g.z,
                             dw.conv_w.get(), dw.a.get(), dw.dt.get(),
                             dw.norm_w.get(), g.k_heads, g.v_heads, kEps,
                             nullptr, nullptr, nullptr, nullptr)) {
    throw std::runtime_error("linear chained batch launch failed");
  }
  CheckHip(hipDeviceSynchronize(), "linear chained batch");
  std::vector<float> ring = Download(d_ring);
  std::vector<float> updates(std::size_t{n} * g.row_floats);
  std::memcpy(updates.data(), ring.data(), updates.size() * sizeof(float));
  return updates;
}

struct TreeOutputs {
  std::vector<float> conv;
  std::vector<float> qn;
  std::vector<float> kn;
  std::vector<float> raw;
  std::vector<float> updates;
  std::vector<float> state;
  std::vector<float> live_state;
  std::vector<float> live_conv;
  std::vector<std::vector<std::uint8_t>> out;
  std::vector<std::vector<std::uint8_t>> q8_1;
};

TreeOutputs RunTree(
    const Geometry& g, const DeviceWeights& dw, const std::vector<float>& qkv,
    const std::vector<float>& z, const std::vector<float>& ab, std::uint32_t n,
    std::uint32_t base, const std::vector<std::uint32_t>& positions,
    const std::vector<std::uint32_t>& path, const std::vector<float>& state0,
    const std::vector<float>& conv0, const std::vector<OutMode>& modes) {
  HipBuffer<float> d_qkv(std::size_t{n} * g.channels);
  HipBuffer<float> d_z(std::size_t{n} * g.z);
  HipBuffer<float> d_ab(std::size_t{n} * 2 * g.v_heads);
  HipBuffer<std::uint32_t> d_positions(n);
  HipBuffer<std::uint32_t> d_path(std::size_t{n} * kPathStride);
  HipBuffer<float> d_state(g.state_count);
  HipBuffer<float> d_conv(g.conv_count);
  HipBuffer<float> d_tree_conv(std::size_t{n} * g.channels);
  HipBuffer<float> d_tree_qn(std::size_t{n} * g.k_heads * kDim);
  HipBuffer<float> d_tree_kn(std::size_t{n} * g.k_heads * kDim);
  HipBuffer<float> d_tree_raw(std::size_t{n} * g.z);
  HipBuffer<float> d_tree_updates(std::size_t{n} * g.row_floats);
  HipBuffer<float> d_tree_state(std::size_t{n} * g.state_count);
  Upload(&d_qkv, qkv);
  Upload(&d_z, z);
  Upload(&d_ab, ab);
  Upload(&d_positions, positions);
  Upload(&d_path, path);
  Upload(&d_state, state0);
  Upload(&d_conv, conv0);
  if (!q::GdnConvTree(d_qkv.get(), g.channels, dw.conv_w.get(), d_conv.get(),
                      d_positions.get(), d_path.get(), d_tree_conv.get(), n,
                      base, g.channels, nullptr)) {
    throw std::runtime_error("GdnConvTree failed");
  }
  if (!q::GdnPrepTree(d_tree_conv.get(), d_tree_qn.get(), d_tree_kn.get(), n,
                      g.k_heads, g.channels, kEps, nullptr)) {
    throw std::runtime_error("GdnPrepTree failed");
  }
  if (!q::GdnTree(d_tree_conv.get(), d_tree_qn.get(), d_tree_kn.get(),
                  d_ab.get(), dw.a.get(), dw.dt.get(), d_state.get(),
                  d_tree_state.get(), d_tree_raw.get(), d_tree_updates.get(),
                  d_positions.get(), d_path.get(), n, base, g.k_heads,
                  g.v_heads, nullptr)) {
    throw std::runtime_error("GdnTree failed");
  }
  CheckHip(hipDeviceSynchronize(), "GDN tree core");
  TreeOutputs out;
  out.live_state = Download(d_state);
  out.live_conv = Download(d_conv);
  out.conv = Download(d_tree_conv);
  out.qn = Download(d_tree_qn);
  out.kn = Download(d_tree_kn);
  out.raw = Download(d_tree_raw);
  out.updates = Download(d_tree_updates);
  out.state = Download(d_tree_state);
  for (const OutMode mode : modes) {
    const std::size_t out_bytes = OutBytes(g, n, mode);
    HipBuffer<float> d_out_f32(
        (mode == OutMode::kF32 || mode == OutMode::kF32Q8_1)
            ? std::size_t{n} * g.z
            : 1);
    const std::size_t half_elems =
        mode == OutMode::kHalfPadded
            ? std::size_t{n} * (g.z + 32)
            : (mode == OutMode::kHalf ? std::size_t{n} * g.z : 1);
    HipBuffer<__half> d_out_half(half_elems);
    HipBuffer<std::uint8_t> d_out_q8(mode == OutMode::kQ8 ? out_bytes : 1);
    HipBuffer<std::uint8_t> d_q8_1(mode == OutMode::kF32Q8_1 ? Q8_1Bytes(g, n)
                                                             : 1);
    if (mode == OutMode::kF32 || mode == OutMode::kF32Q8_1) {
      CheckHip(hipMemset(d_out_f32.get(), 0x5A, d_out_f32.bytes()),
               "sentinel F32 tree output");
    }
    if (mode == OutMode::kHalf || mode == OutMode::kHalfPadded) {
      CheckHip(hipMemset(d_out_half.get(), 0x5A, d_out_half.bytes()),
               "sentinel F16 tree output");
    }
    if (mode == OutMode::kQ8) {
      CheckHip(hipMemset(d_out_q8.get(), 0x5A, d_out_q8.bytes()),
               "sentinel Q8 tree output");
    }
    if (mode == OutMode::kF32Q8_1) {
      CheckHip(hipMemset(d_q8_1.get(), 0x5A, d_q8_1.bytes()),
               "sentinel Q8_1 tree output");
    }
    if (!q::GdnEpilogueTree(
            d_tree_raw.get(), d_z.get(), g.z, dw.norm_w.get(),
            (mode == OutMode::kF32 || mode == OutMode::kF32Q8_1)
                ? d_out_f32.get()
                : nullptr,
            mode == OutMode::kQ8 ? static_cast<void*>(d_out_q8.get()) : nullptr,
            (mode == OutMode::kHalf || mode == OutMode::kHalfPadded)
                ? d_out_half.get()
                : nullptr,
            mode == OutMode::kF32Q8_1 ? static_cast<void*>(d_q8_1.get())
                                      : nullptr,
            HalfStride(g, mode), n, g.v_heads, kEps, nullptr)) {
      throw std::runtime_error("GdnEpilogueTree failed");
    }
    CheckHip(hipDeviceSynchronize(), "GDN tree epilogue");
    switch (mode) {
      case OutMode::kF32:
        out.out.push_back(DownloadBytes(d_out_f32.get(), out_bytes));
        out.q8_1.emplace_back();
        break;
      case OutMode::kF32Q8_1:
        out.out.push_back(DownloadBytes(d_out_f32.get(), out_bytes));
        out.q8_1.push_back(DownloadBytes(d_q8_1.get(), d_q8_1.count()));
        break;
      case OutMode::kHalf:
      case OutMode::kHalfPadded:
        out.out.push_back(DownloadBytes(d_out_half.get(), out_bytes));
        out.q8_1.emplace_back();
        break;
      case OutMode::kQ8:
        out.out.push_back(DownloadBytes(d_out_q8.get(), out_bytes));
        out.q8_1.emplace_back();
        break;
    }
  }
  return out;
}

struct CommitResult {
  std::vector<float> state;
  std::vector<float> conv;
};

CommitResult RunCommit(const Geometry& g, const std::vector<float>& state0,
                       const std::vector<float>& conv0,
                       const std::vector<float>& qkv,
                       const std::vector<float>& updates,
                       const std::vector<std::uint32_t>& path_nodes) {
  HipBuffer<float> d_qkv(qkv.size());
  HipBuffer<float> d_updates(updates.size());
  HipBuffer<float> d_state(g.state_count);
  HipBuffer<float> d_conv(g.conv_count);
  HipBuffer<std::uint32_t> d_path(path_nodes.size());
  Upload(&d_qkv, qkv);
  Upload(&d_updates, updates);
  Upload(&d_state, state0);
  Upload(&d_conv, conv0);
  Upload(&d_path, path_nodes);
  if (!q::GdnCommitTree(d_state.get(), d_updates.get(), d_conv.get(),
                        d_qkv.get(), g.channels, d_path.get(),
                        static_cast<std::uint32_t>(path_nodes.size()),
                        g.k_heads, g.v_heads, g.channels, nullptr)) {
    throw std::runtime_error("GdnCommitTree failed");
  }
  CheckHip(hipDeviceSynchronize(), "GDN tree commit");
  return {Download(d_state), Download(d_conv)};
}

template<typename T>
std::vector<T> Slice(const std::vector<T>& source, std::size_t offset,
                     std::size_t count) {
  if (offset + count > source.size()) {
    throw std::runtime_error("slice out of range");
  }
  return std::vector<T>(
      source.begin() + static_cast<std::ptrdiff_t>(offset),
      source.begin() + static_cast<std::ptrdiff_t>(offset + count));
}

std::vector<std::uint32_t> BuildChainPath(std::uint32_t n) {
  std::vector<std::uint32_t> path(std::size_t{n} * kPathStride, 0);
  for (std::uint32_t i = 0; i < n; ++i) {
    for (std::uint32_t d = 0; d <= i; ++d) {
      path[std::size_t{i} * kPathStride + d] = d;
    }
  }
  return path;
}

std::vector<std::uint32_t> ChainPositions(std::uint32_t n, std::uint32_t base) {
  std::vector<std::uint32_t> positions(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    positions[i] = base + i;
  }
  return positions;
}

void CheckChain(const Geometry& g, const DeviceWeights& dw, std::uint32_t n,
                std::uint32_t base, bool full_modes) {
  const std::string context =
      "chain n=" + std::to_string(n) + " base=" + std::to_string(base);
  const auto state0 = MakeValues(g.state_count, 0x2468ACE0U, 0.1F);
  const auto conv0 = MakeValues(g.conv_count, 0x13579BDFU, 1.0F);
  const auto inputs = MakeInputs(g, n, 0x12340000U + base * 37U + n);
  const auto positions = ChainPositions(n, base);
  const auto path = BuildChainPath(n);
  std::vector<OutMode> modes{OutMode::kF32};
  if (full_modes) {
    modes = {OutMode::kF32, OutMode::kHalf, OutMode::kHalfPadded, OutMode::kQ8,
             OutMode::kF32Q8_1};
  }
  const auto tree = RunTree(g, dw, inputs.qkv, inputs.z, inputs.ab, n, base,
                            positions, path, state0, conv0, modes);
  RequireSame(tree.live_state, state0, context + " live state mutated");
  RequireSame(tree.live_conv, conv0, context + " live conv mutated");

  const auto sep = RunLinear(g, dw, inputs.qkv, inputs.z, inputs.ab, n, state0,
                             conv0, OutMode::kF32, false);
  RequireSame(tree.conv, sep.conv_out, context + " conv");
  RequireSame(tree.qn, sep.qn, context + " qn");
  RequireSame(tree.kn, sep.kn, context + " kn");
  RequireSame(tree.raw, sep.raw, context + " raw");
  RequireSame(
      Slice(tree.state, std::size_t{n - 1} * g.state_count, g.state_count),
      sep.state, context + " final state");
  RequireSame(tree.out[0], sep.out_bytes, context + " F32 epilogue");
  RequireSame(tree.q8_1[0], sep.q8_1_bytes, context + " F32 Q8_1 empty");

  const auto fused = RunLinear(g, dw, inputs.qkv, inputs.z, inputs.ab, n,
                               state0, conv0, OutMode::kF32, true);
  RequireSame(tree.conv, fused.conv_out, context + " fused conv");
  RequireSame(tree.qn, fused.qn, context + " fused qn");
  RequireSame(tree.kn, fused.kn, context + " fused kn");
  RequireSame(tree.raw, fused.raw, context + " fused raw");
  RequireSame(
      Slice(tree.state, std::size_t{n - 1} * g.state_count, g.state_count),
      fused.state, context + " fused final state");
  RequireSame(tree.out[0], fused.out_bytes, context + " fused F32 epilogue");
  RequireSame(sep.raw, fused.raw, context + " linear raw changed");
  RequireSame(sep.state, fused.state, context + " linear state changed");
  RequireSame(sep.conv_out, fused.conv_out, context + " linear conv changed");
  RequireSame(sep.out_bytes, fused.out_bytes,
              context + " linear output changed");

  const auto linear_updates = RunLinearUpdates(g, dw, inputs.qkv, inputs.z,
                                               inputs.ab, n, state0, conv0);
  RequireSame(tree.updates, linear_updates, context + " compact updates");

  std::vector<std::uint32_t> accepted(n);
  std::iota(accepted.begin(), accepted.end(), 0U);
  const auto commit =
      RunCommit(g, state0, conv0, inputs.qkv, tree.updates, accepted);
  RequireSame(commit.state, sep.state, context + " commit state");
  RequireSame(commit.conv, sep.conv_state, context + " commit conv");

  for (std::size_t i = 1; i < modes.size(); ++i) {
    const auto lin = RunLinear(g, dw, inputs.qkv, inputs.z, inputs.ab, n,
                               state0, conv0, modes[i], false);
    RequireSame(tree.out[i], lin.out_bytes,
                context + " epilogue mode " + std::to_string(i));
    RequireSame(tree.q8_1[i], lin.q8_1_bytes,
                context + " Q8_1 mode " + std::to_string(i));
  }
  std::cout << context << (full_modes ? " full modes" : " F32") << ": exact\n";
}

void CheckBranching(const Geometry& g, const DeviceWeights& dw,
                    std::uint32_t base) {
  constexpr std::uint32_t n = 8;
  const std::string context = "branch base=" + std::to_string(base);
  constexpr std::array<std::int32_t, n> parent = {-1, 0, 1, 1, 3, 0, 5, 5};
  constexpr std::array<std::uint32_t, n> depth = {0, 1, 2, 2, 3, 1, 2, 2};
  std::vector<std::uint32_t> positions(n);
  std::vector<std::uint32_t> path(std::size_t{n} * kPathStride, 0);
  for (std::uint32_t i = 0; i < n; ++i) {
    positions[i] = base + depth[i];
    if (parent[i] < 0) {
      path[0] = 0;
      continue;
    }
    const auto parent_index = static_cast<std::uint32_t>(parent[i]);
    for (std::uint32_t d = 0; d < depth[i]; ++d) {
      path[std::size_t{i} * kPathStride + d] =
          path[std::size_t{parent_index} * kPathStride + d];
    }
    path[std::size_t{i} * kPathStride + depth[i]] = i;
  }
  const auto state0 = MakeValues(g.state_count, 0x2468ACE0U, 0.1F);
  const auto conv0 = MakeValues(g.conv_count, 0x13579BDFU, 1.0F);
  const auto inputs = MakeInputs(g, n, 0x0B4A4C48U + base * 13U);
  const auto tree = RunTree(g, dw, inputs.qkv, inputs.z, inputs.ab, n, base,
                            positions, path, state0, conv0, {OutMode::kF32});
  RequireSame(tree.live_state, state0, context + " live state mutated");
  RequireSame(tree.live_conv, conv0, context + " live conv mutated");

  for (std::uint32_t v = 0; v < n; ++v) {
    std::vector<std::uint32_t> ancestors;
    for (std::uint32_t d = 0; d <= depth[v]; ++d) {
      ancestors.push_back(path[std::size_t{v} * kPathStride + d]);
    }
    const auto path_inputs = GatherInputs(g, inputs, ancestors);
    const auto lin =
        RunLinear(g, dw, path_inputs.qkv, path_inputs.z, path_inputs.ab,
                  static_cast<std::uint32_t>(ancestors.size()), state0, conv0,
                  OutMode::kF32, false);
    RequireSame(
        Slice(tree.state, std::size_t{v} * g.state_count, g.state_count),
        lin.state, context + " node " + std::to_string(v) + " state");
    RequireSame(Slice(tree.raw, std::size_t{v} * g.z, g.z),
                Slice(lin.raw, lin.raw.size() - g.z, g.z),
                context + " node " + std::to_string(v) + " raw");
    RequireSame(Slice(tree.out[0], std::size_t{v} * g.z * sizeof(float),
                      std::size_t{g.z} * sizeof(float)),
                Slice(lin.out_bytes, lin.out_bytes.size() - g.z * sizeof(float),
                      std::size_t{g.z} * sizeof(float)),
                context + " node " + std::to_string(v) + " out");
    const auto commit =
        RunCommit(g, state0, conv0, inputs.qkv, tree.updates, ancestors);
    RequireSame(commit.state, lin.state,
                context + " node " + std::to_string(v) + " commit state");
    RequireSame(commit.conv, lin.conv_state,
                context + " node " + std::to_string(v) + " commit conv");
  }

  for (const std::uint32_t leaf : {2U, 4U, 6U, 7U}) {
    std::vector<std::uint32_t> ancestors;
    for (std::uint32_t d = 0; d <= depth[leaf]; ++d) {
      ancestors.push_back(path[std::size_t{leaf} * kPathStride + d]);
    }
    const auto path_inputs = GatherInputs(g, inputs, ancestors);
    const auto ring = RunLinearUpdates(
        g, dw, path_inputs.qkv, path_inputs.z, path_inputs.ab,
        static_cast<std::uint32_t>(ancestors.size()), state0, conv0);
    std::vector<float> tree_updates;
    for (const std::uint32_t node : ancestors) {
      const auto row =
          Slice(tree.updates, std::size_t{node} * g.row_floats, g.row_floats);
      tree_updates.insert(tree_updates.end(), row.begin(), row.end());
    }
    RequireSame(tree_updates, ring,
                context + " leaf " + std::to_string(leaf) + " updates");
  }

  const auto state1 = Slice(tree.state, 1 * g.state_count, g.state_count);
  const auto state5 = Slice(tree.state, 5 * g.state_count, g.state_count);
  const auto state2 = Slice(tree.state, 2 * g.state_count, g.state_count);
  const auto state3 = Slice(tree.state, 3 * g.state_count, g.state_count);
  const auto state6 = Slice(tree.state, 6 * g.state_count, g.state_count);
  const auto state7 = Slice(tree.state, 7 * g.state_count, g.state_count);
  RequireDifferent(state1, state5, context + " depth-1 siblings");
  RequireDifferent(state2, state3, context + " node 1 siblings");
  RequireDifferent(state6, state7, context + " node 5 siblings");
  RequireDifferent(Slice(tree.raw, std::size_t{2} * g.z, g.z),
                   Slice(tree.raw, std::size_t{3} * g.z, g.z),
                   context + " raw siblings");
  RequireDifferent(Slice(tree.raw, std::size_t{6} * g.z, g.z),
                   Slice(tree.raw, std::size_t{7} * g.z, g.z),
                   context + " raw siblings 5");
  std::cout << context << ": exact (" << n << " nodes, 4 leaves)\n";
}

}  // namespace

int main() {
  try {
    const auto qwen4 = MakeGeometry(16, 48);
    const auto alt = MakeGeometry(16, 32);
    if (qwen4.channels != 10240 || qwen4.z != 6144 ||
        qwen4.row_floats != 8288 || alt.channels != 8192 || alt.z != 4096 ||
        alt.row_floats != 6208) {
      throw std::runtime_error("Qwen4 GDN geometry mismatch");
    }
    const DeviceWeights dw48(qwen4);
    const DeviceWeights dw32(alt);

    for (std::uint32_t n = 1; n <= 8; ++n) {
      CheckChain(qwen4, dw48, n, 3, true);
    }
    for (const std::uint32_t base : {0U, 1U, 2U, 3U, 7U, 257U, 2048U, 4096U}) {
      CheckChain(qwen4, dw48, 5, base, false);
    }
    CheckBranching(qwen4, dw48, 3);
    CheckBranching(qwen4, dw48, 0);

    CheckChain(alt, dw32, 1, 3, true);
    CheckChain(alt, dw32, 4, 3, true);
    CheckChain(alt, dw32, 8, 3, true);
    CheckChain(alt, dw32, 4, 0, false);
    CheckBranching(alt, dw32, 2);

    std::cout << "GDN tree operators: all exact\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
