#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace gufo::models::nemochonk {

/// Optional XDNA NPU offload for NemoChonk's dense GDP projections. The
/// matrices are packed into bfpgemm's weight arena from the source BF16 rows;
/// BfpGemm needs host pointers for its operands, so the session stages the
/// activation rows through host memory around each product.
class DenseNpu {
public:
  struct RowOrder {
    std::uint32_t heads{0};
    std::uint32_t steps{0};
    std::uint32_t dim{0};
    bool active{false};
  };

  ~DenseNpu();
  DenseNpu(const DenseNpu&) = delete;
  DenseNpu& operator=(const DenseNpu&) = delete;

  /// Opens the NPU and the bfpgemm design. Returns null with `error` set when
  /// the NPU or design is unavailable.
  [[nodiscard]] static std::unique_ptr<DenseNpu> Create(std::string* error);

  /// Packs a [rows][cols] BF16 matrix into the NPU weight arena, applying
  /// `order` to the source rows when active. Returns the matrix id, or -1.
  [[nodiscard]] int UploadBf16(std::uint32_t rows, std::uint32_t cols,
                               const std::uint8_t* bf16, RowOrder order,
                               std::string* error);

  /// Computes y [tokens][rows] = x [tokens][cols] * W^T. x and y point to
  /// device memory. Returns false once the NPU path has failed; the caller
  /// then falls back to the GPU.
  [[nodiscard]] bool Run(int id, const float* x, float* y, std::uint32_t tokens,
                         std::uint32_t cols, std::uint32_t rows,
                         std::string* error);

  /// Runs several products sharing one input activation matrix in one
  /// BfpGemm dispatch. `ids`, `ys` and `rows` hold `count` entries.
  [[nodiscard]] bool RunBatch(const int* ids, float* const* ys,
                              const std::uint32_t* rows, std::size_t count,
                              const float* x, std::uint32_t tokens,
                              std::uint32_t cols, std::string* error);

  /// Runs the shared-expert pair on the NPU: up projection, the squared-ReLU
  /// clamp activation in the output epilogue, then the down projection.
  /// `ready` is a hip event recorded after the device stream produced `x`.
  /// The down result stays in pinned host BF16 memory until the next call;
  /// the caller reads it back with `out_bf16` after RunSharedPair returns.
  [[nodiscard]] bool RunSharedPair(int up_id, int down_id, const float* x,
                                   std::uint32_t tokens, std::uint32_t cols,
                                   std::uint32_t mid_rows,
                                   std::uint32_t out_rows, void* ready,
                                   const std::uint16_t** out_bf16,
                                   std::string* error);

  /// Runs a first product on the already uploaded weights, paying the NPU
  /// program's lazy first-dispatch cost at model load time.
  [[nodiscard]] bool Warmup(std::string* error);

  /// Invalidates the cached host copy of the input activation rows; call when
  /// the same device buffer may hold new contents (once per layer).
  void InvalidateInput() noexcept;

  [[nodiscard]] bool failed() const noexcept;
  void MarkFailed() noexcept;

private:
  DenseNpu();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::nemochonk
