#include "src/models/nemochonk/runtime/dense_npu.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/models/nemochonk/runtime/kernels.hpp"
#include "src/platform/npu/bfp_gemm.hpp"
#include "src/platform/npu/npu.hpp"

namespace gufo::models::nemochonk {

struct DenseNpu::Impl {
  gufo::npu::Device device;
  gufo::npu::BfpGemm gemm;
  std::mutex mutex;
  bool failed{false};

  // Pinned host rows: BfpGemm reads and writes host memory while the GPU
  // copies the input in and expands the BF16 output directly.
  float* x_host{nullptr};
  std::size_t x_capacity{0};
  const float* last_x{nullptr};
  std::uint32_t last_tokens{0};
  std::uint32_t last_cols{0};
  bool x_valid{false};

  std::uint16_t* y_bf16{nullptr};
  std::size_t y_capacity{0};
  std::uint16_t* shared_bf16{nullptr};
  std::size_t shared_capacity{0};
  std::uint16_t* act_bf16{nullptr};
  std::size_t act_capacity{0};
  hipEvent_t decode_done{nullptr};
  hipStream_t copy_stream{nullptr};
  bool decode_pending{false};

  int first_id{-1};
  std::uint32_t first_rows{0};
  std::uint32_t first_cols{0};

  ~Impl() {
    if (decode_done != nullptr) {
      (void)hipEventSynchronize(decode_done);
      (void)hipEventDestroy(decode_done);
    }
    if (y_bf16 != nullptr)
      (void)hipHostFree(y_bf16);
    if (shared_bf16 != nullptr)
      (void)hipHostFree(shared_bf16);
    if (act_bf16 != nullptr)
      (void)hipHostFree(act_bf16);
    if (x_host != nullptr)
      (void)hipHostFree(x_host);
    if (copy_stream != nullptr)
      (void)hipStreamDestroy(copy_stream);
  }

  void EnsureX(std::size_t count) {
    if (count <= x_capacity)
      return;
    if (x_host != nullptr)
      (void)hipHostFree(x_host);
    x_host = nullptr;
    x_capacity = 0;
    void* pointer = nullptr;
    if (hipHostMalloc(&pointer, count * sizeof(float)) != hipSuccess ||
        pointer == nullptr) {
      throw std::runtime_error("NPU activation staging allocation failed");
    }
    x_host = static_cast<float*>(pointer);
    x_capacity = count;
  }

  void WaitDecode() {
    if (!decode_pending)
      return;
    if (decode_done == nullptr ||
        hipEventSynchronize(decode_done) != hipSuccess) {
      throw std::runtime_error("NPU output decode wait failed");
    }
    decode_pending = false;
  }

  static float Bf16ToF32(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float v;
    std::memcpy(&v, &u, sizeof(v));
    return v;
  }

  static std::uint16_t F32ToBf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>(rounded >> 16);
  }

  void EnsurePinned(std::uint16_t** buffer, std::size_t* capacity,
                    std::size_t count) {
    if (count <= *capacity)
      return;
    if (*buffer != nullptr)
      (void)hipHostFree(*buffer);
    *buffer = nullptr;
    *capacity = 0;
    void* pointer = nullptr;
    if (hipHostMalloc(&pointer, count * sizeof(std::uint16_t)) != hipSuccess ||
        pointer == nullptr) {
      throw std::runtime_error("NPU output staging allocation failed");
    }
    *buffer = static_cast<std::uint16_t*>(pointer);
    *capacity = count;
  }

  void EnsureY(std::size_t count) {
    WaitDecode();
    if (count <= y_capacity)
      return;
    if (y_bf16 != nullptr)
      (void)hipHostFree(y_bf16);
    y_bf16 = nullptr;
    y_capacity = 0;
    void* pointer = nullptr;
    if (hipHostMalloc(&pointer, count * sizeof(std::uint16_t)) != hipSuccess ||
        pointer == nullptr) {
      throw std::runtime_error("NPU output staging allocation failed");
    }
    y_bf16 = static_cast<std::uint16_t*>(pointer);
    y_capacity = count;
  }
};

DenseNpu::DenseNpu() : impl_(std::make_unique<Impl>()) {}
DenseNpu::~DenseNpu() = default;

std::unique_ptr<DenseNpu> DenseNpu::Create(std::string* error) {
  try {
    auto npu = std::unique_ptr<DenseNpu>(new DenseNpu());
    npu->impl_->device = gufo::npu::Device::Open();
    // 2040 MiB is the largest arena bfpgemm's int32-word DMA offsets support.
    npu->impl_->gemm = gufo::npu::BfpGemm::Open(
        npu->impl_->device, gufo::npu::FindDesign("bfpgemm"),
        (std::size_t(2040) << 20));
    if (hipEventCreateWithFlags(&npu->impl_->decode_done,
                                hipEventDisableTiming) != hipSuccess) {
      npu->impl_->decode_done = nullptr;
      throw std::runtime_error("NPU decode event creation failed");
    }
    if (hipStreamCreateWithFlags(&npu->impl_->copy_stream,
                                 hipStreamNonBlocking) != hipSuccess) {
      npu->impl_->copy_stream = nullptr;
      throw std::runtime_error("NPU copy stream creation failed");
    }
    return npu;
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
    return nullptr;
  }
}

int DenseNpu::UploadBf16(std::uint32_t rows, std::uint32_t cols,
                         const std::uint8_t* bf16, RowOrder order,
                         std::string* error) {
  Impl& m = *impl_;
  std::lock_guard lock(m.mutex);
  if (m.failed) {
    if (error != nullptr)
      *error = "NPU path is unavailable";
    return -1;
  }
  try {
    const std::size_t count = std::size_t(rows) * cols;
    int id = -1;
    if (!order.active) {
      const auto* bits = reinterpret_cast<const std::uint16_t*>(bf16);
      id = m.gemm.UploadBf16(static_cast<int>(rows), static_cast<int>(cols),
                             std::span<const std::uint16_t>(bits, count));
    } else {
      std::vector<std::uint16_t> reordered(count);
      for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint32_t step = r / (order.heads * order.dim);
        const std::uint32_t rem = r % (order.heads * order.dim);
        const std::uint32_t head = rem / order.dim;
        const std::uint32_t d = rem % order.dim;
        const std::uint32_t src_row =
            head * (order.steps * order.dim) + step * order.dim + d;
        std::memcpy(reordered.data() + std::size_t(r) * cols,
                    bf16 + std::size_t(src_row) * cols * 2,
                    std::size_t(cols) * 2);
      }
      id = m.gemm.UploadBf16(static_cast<int>(rows), static_cast<int>(cols),
                             reordered);
    }
    if (m.first_id < 0) {
      m.first_id = id;
      m.first_rows = rows;
      m.first_cols = cols;
    }
    return id;
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
    return -1;
  }
}

bool DenseNpu::Run(int id, const float* x, float* y, std::uint32_t tokens,
                   std::uint32_t cols, std::uint32_t rows, std::string* error) {
  const int ids[1] = {id};
  float* ys[1] = {y};
  const std::uint32_t all_rows[1] = {rows};
  return RunBatch(ids, ys, all_rows, 1, x, tokens, cols, error);
}

bool DenseNpu::RunBatch(const int* ids, float* const* ys,
                        const std::uint32_t* rows, std::size_t count,
                        const float* x, std::uint32_t tokens,
                        std::uint32_t cols, std::string* error) {
  Impl& m = *impl_;
  std::lock_guard lock(m.mutex);
  if (m.failed) {
    if (error != nullptr)
      *error = "NPU path is unavailable";
    return false;
  }
  try {
    if (count == 0 || count > 16)
      throw std::runtime_error("invalid NPU product batch size");
    const std::size_t x_count = std::size_t(tokens) * cols;
    const bool reuse = m.x_valid && m.last_x == x && m.last_tokens == tokens &&
                       m.last_cols == cols;
    if (!reuse) {
      // The default stream holds the kernels that produced x; wait for them
      // before copying the rows into host memory.
      if (hipStreamSynchronize(nullptr) != hipSuccess)
        throw std::runtime_error("HIP stream synchronization failed");
      m.EnsureX(x_count);
      if (hipMemcpy(m.x_host, x, x_count * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess)
        throw std::runtime_error("activation copy to host failed");
      m.last_x = x;
      m.last_tokens = tokens;
      m.last_cols = cols;
      m.x_valid = true;
    }
    std::vector<std::size_t> offsets(count, 0);
    std::vector<std::size_t> counts(count, 0);
    std::size_t total = 0;
    for (std::size_t i = 0; i < count; ++i) {
      if (ids[i] < 0 || ys[i] == nullptr)
        throw std::runtime_error("invalid NPU product");
      offsets[i] = total;
      counts[i] = std::size_t(tokens) * rows[i];
      total += counts[i];
    }
    m.EnsureY(total);
    std::vector<gufo::npu::BfpGemm::Epilogue> epilogues(count);
    std::vector<gufo::npu::BfpGemm::Call> calls;
    calls.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      std::uint16_t* const dst = m.y_bf16 + offsets[i];
      const std::uint32_t pitch = rows[i];
      epilogues[i] = [dst, pitch](int r0, int nrows, int n0, int w,
                                  const std::uint16_t* tile) {
        for (int r = 0; r < nrows; ++r)
          std::memcpy(dst + std::size_t(r0 + r) * pitch + n0,
                      tile + std::size_t(r) * 128,
                      std::size_t(w) * sizeof(std::uint16_t));
      };
      calls.push_back(
          gufo::npu::BfpGemm::Call{ids[i], m.x_host, static_cast<int>(tokens),
                                   nullptr, nullptr, &epilogues[i]});
    }
    m.gemm.Run(calls);
    for (std::size_t i = 0; i < count; ++i) {
      if (nemo_bf16_to_f32_rows(m.y_bf16 + offsets[i], ys[i], counts[i]) != 0)
        throw std::runtime_error("NPU output decode launch failed");
    }
    if (hipEventRecord(m.decode_done, nullptr) != hipSuccess)
      throw std::runtime_error("NPU output decode event record failed");
    m.decode_pending = true;
    return true;
  } catch (const std::exception& e) {
    m.failed = true;
    m.x_valid = false;
    if (error != nullptr)
      *error = e.what();
    return false;
  }
}

bool DenseNpu::RunSharedPair(int up_id, int down_id, const float* x,
                             std::uint32_t tokens, std::uint32_t cols,
                             std::uint32_t mid_rows, std::uint32_t out_rows,
                             void* ready, const std::uint16_t** out_bf16,
                             std::string* error) {
  Impl& m = *impl_;
  std::lock_guard lock(m.mutex);
  if (m.failed) {
    if (error != nullptr)
      *error = "NPU path is unavailable";
    return false;
  }
  try {
    if (up_id < 0 || down_id < 0 || x == nullptr || tokens == 0 ||
        cols == 0 || mid_rows == 0 || out_rows == 0 || out_bf16 == nullptr)
      throw std::runtime_error("invalid NPU shared-expert product");
    if (ready != nullptr &&
        hipEventSynchronize(reinterpret_cast<hipEvent_t>(ready)) !=
            hipSuccess)
      throw std::runtime_error("NPU shared input wait failed");
    m.EnsureX(std::size_t(tokens) * cols);
    if (m.copy_stream == nullptr ||
        hipMemcpyAsync(m.x_host, x, std::size_t(tokens) * cols * sizeof(float),
                       hipMemcpyDeviceToHost, m.copy_stream) != hipSuccess ||
        hipStreamSynchronize(m.copy_stream) != hipSuccess)
      throw std::runtime_error("NPU shared activation copy failed");
    const std::size_t mid_count = std::size_t(tokens) * mid_rows;
    const std::size_t out_count = std::size_t(tokens) * out_rows;
    m.EnsurePinned(&m.act_bf16, &m.act_capacity, mid_count);
    m.EnsurePinned(&m.shared_bf16, &m.shared_capacity, out_count);
    std::uint16_t* act = m.act_bf16;
    std::uint16_t* down = m.shared_bf16;
    gufo::npu::BfpGemm::Epilogue up_epilogue =
        [act, mid_rows](int r0, int nrows, int n0, int w,
                        const std::uint16_t* tile) {
          for (int r = 0; r < nrows; ++r) {
            const std::uint16_t* src =
                tile + std::size_t(r) * 128;
            std::uint16_t* dst =
                act + std::size_t(r0 + r) * mid_rows + n0;
            for (int j = 0; j < w; ++j) {
              float v = Impl::Bf16ToF32(src[j]);
              v = std::max(v, 0.0f);
              v = 16.0f * std::tanh(v / 16.0f);
              v *= v;
              dst[j] = Impl::F32ToBf16(v);
            }
          }
        };
    gufo::npu::BfpGemm::Epilogue down_epilogue =
        [down, out_rows](int r0, int nrows, int n0, int w,
                         const std::uint16_t* tile) {
          for (int r = 0; r < nrows; ++r)
            std::memcpy(down + std::size_t(r0 + r) * out_rows + n0,
                        tile + std::size_t(r) * 128,
                        std::size_t(w) * sizeof(std::uint16_t));
        };
    gufo::npu::BfpGemm::Call up{up_id, m.x_host, static_cast<int>(tokens),
                                nullptr, nullptr, &up_epilogue};
    m.gemm.Run(std::span<const gufo::npu::BfpGemm::Call>(&up, 1));
    gufo::npu::BfpGemm::Call dn{down_id, nullptr, static_cast<int>(tokens),
                                nullptr, act, &down_epilogue};
    m.gemm.Run(std::span<const gufo::npu::BfpGemm::Call>(&dn, 1));
    *out_bf16 = down;
    return true;
  } catch (const std::exception& e) {
    m.failed = true;
    m.x_valid = false;
    if (error != nullptr)
      *error = e.what();
    return false;
  }
}

bool DenseNpu::Warmup(std::string* error) {
  Impl& m = *impl_;
  std::lock_guard lock(m.mutex);
  if (m.failed) {
    if (error != nullptr)
      *error = "NPU path is unavailable";
    return false;
  }
  if (m.first_id < 0)
    return true;
  try {
    m.WaitDecode();
    constexpr std::uint32_t kRows = 512;
    std::vector<float> x(std::size_t(kRows) * m.first_cols, 0.0f);
    std::vector<float> y(std::size_t(kRows) * m.first_rows, 0.0f);
    gufo::npu::BfpGemm::Call call{m.first_id, x.data(), static_cast<int>(kRows),
                                  y.data()};
    m.gemm.Run(std::span<const gufo::npu::BfpGemm::Call>(&call, 1));
    return true;
  } catch (const std::exception& e) {
    m.failed = true;
    if (error != nullptr)
      *error = e.what();
    return false;
  }
}

void DenseNpu::InvalidateInput() noexcept {
  std::lock_guard lock(impl_->mutex);
  impl_->x_valid = false;
  impl_->last_x = nullptr;
}

bool DenseNpu::failed() const noexcept {
  return impl_->failed;
}

void DenseNpu::MarkFailed() noexcept {
  std::lock_guard lock(impl_->mutex);
  impl_->failed = true;
}

}  // namespace gufo::models::nemochonk
