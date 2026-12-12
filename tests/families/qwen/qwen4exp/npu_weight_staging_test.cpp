// The NPU whole-projection GEMM consumes weights only as block-float tiles:
// one exponent byte plus eight int8 mantissas per 8 consecutive K values.
// Two-bank prefill stages ssm_in / attn_qkv from whatever rows the upload left
// on the device — Q8_0 codes (UD-Q4_K_XL) or exact F16/F32 rows widened from
// the mixed part stacks (GSQ-RCO IQ3 packs). This checks the staging, not the
// format: the same values must produce the same tiles from every source
// format, and the tile round trip must stay inside one exponent's rounding
// (half of a 1/64 step of the group's leading bit). A source format must
// therefore never be the reason two models' two-bank quality differs, which is
// what the old GSQ two-bank gate assumed.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

class Device {
public:
  explicit Device(std::size_t bytes) : bytes_(bytes) {
    CheckHip(hipMalloc(&p_, bytes), "hipMalloc");
    CheckHip(hipMemset(p_, 0, bytes), "hipMemset");
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { (void)hipFree(p_); }

  void* get() const { return p_; }

  template<typename T>
  void Upload(const std::vector<T>& host) {
    if (host.size() * sizeof(T) > bytes_)
      throw std::runtime_error("upload larger than buffer");
    CheckHip(hipMemcpy(p_, host.data(), host.size() * sizeof(T),
                       hipMemcpyHostToDevice),
             "hipMemcpy");
  }

  [[nodiscard]] std::vector<std::uint8_t> Download() const {
    std::vector<std::uint8_t> host(bytes_);
    CheckHip(hipMemcpy(host.data(), p_, bytes_, hipMemcpyDeviceToHost),
             "hipMemcpy");
    return host;
  }

private:
  void* p_{nullptr};
  std::size_t bytes_;
};

// One staged whole-projection slice: n = 1024 rows of K = 2048 weights. The
// tile geometry is the NPU program's (64 K x 128 n, 9 bytes per 8 values).
constexpr std::uint32_t kK = 2048;
constexpr std::uint32_t kN = 1024;
constexpr std::uint32_t kTileK = 64;
constexpr std::uint32_t kTileN = 128;
constexpr std::uint32_t kGroupBytes = 9;
constexpr std::size_t kStreamBytes = std::size_t{kK} * kN / 8 * kGroupBytes;

// The inverse of the weight tile mapping in NpuEncodeWeightsF16Kernel /
// F32 / Q8: group g lands in tile (k tile `tile_row`, n tile `tile_col`), and
// its eight mantissas run along K for one n row.
std::vector<float> DecodeWeightTiles(const std::vector<std::uint8_t>& stream) {
  std::vector<float> out(std::size_t{kN} * kK, 0.0F);
  const std::uint32_t tiles_k = kK / kTileK;
  constexpr std::uint32_t kGroupsPerTile = kTileK * kTileN / 8;
  const std::size_t groups = kStreamBytes / kGroupBytes;
  for (std::size_t g = 0; g < groups; ++g) {
    const std::uint8_t* p = stream.data() + g * kGroupBytes;
    const std::uint32_t tile = static_cast<std::uint32_t>(g / kGroupsPerTile);
    const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
    const std::uint32_t cib = gi & 7;
    const std::uint32_t block = (gi >> 3) & 1;
    const std::uint32_t sr = (gi >> 4) & 7;
    const std::uint32_t sc2 = gi >> 7;
    const std::uint32_t kk = (tile % tiles_k) * kTileK + sr * 8;
    const std::uint32_t nn =
        (tile / tiles_k) * kTileN + (sc2 * 2 + block) * 8 + cib;
    const float mult = std::ldexp(1.0F, static_cast<int>(p[0]) - 127) / 64.0F;
    for (std::uint32_t i = 0; i < 8; ++i) {
      out[std::size_t{nn} * kK + kk + i] =
          static_cast<float>(static_cast<std::int8_t>(p[1 + i])) * mult;
    }
  }
  return out;
}

/// Values shape the bad case for one shared exponent: each 32-value block
/// takes its own power-of-two scale and every 8-value group mixes magnitudes
/// from one small codebook, zeros included (an IQ3_XXS-style grid). Every
/// value is a multiple of 2^-7 no larger than 255/128, so F16 and BF16 hold
/// them exactly and the Q8_0 copy can be built from them, while the group
/// maxima stay below 8 bits — the bf8 tile then has to round.
std::vector<float> Iq3LikeValues(std::uint32_t* state) {
  constexpr float kCodebook[] = {0.0F,  1.0F,  3.0F,  5.0F,  9.0F,
                                 17.0F, 33.0F, 65.0F, 255.0F};
  std::vector<float> values(std::size_t{kN} * kK);
  for (std::size_t row = 0; row < kN; ++row) {
    for (std::uint32_t block = 0; block < kK / 32; ++block) {
      const float scale =
          std::ldexp(1.0F, -7 - static_cast<int>(Next(state) % 7));
      for (std::uint32_t i = 0; i < 32; ++i) {
        const float magnitude = kCodebook[Next(state) % 9];
        const float sign = (Next(state) & 1) != 0 ? -1.0F : 1.0F;
        values[row * kK + block * 32 + i] = sign * magnitude * scale;
      }
    }
  }
  return values;
}

std::vector<std::uint16_t> NarrowF16(const std::vector<float>& values) {
  std::vector<std::uint16_t> half(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto h = static_cast<_Float16>(values[i]);
    if (static_cast<float>(h) != values[i])
      throw std::runtime_error("fixture value is not exact in F16");
    std::memcpy(&half[i], &h, 2);
  }
  return half;
}

std::vector<std::uint16_t> NarrowBf16(const std::vector<float>& values) {
  std::vector<std::uint16_t> bits(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::uint32_t raw = 0;
    std::memcpy(&raw, &values[i], 4);
    if ((raw & 0xFFFFu) != 0)
      throw std::runtime_error("fixture value is not exact in BF16");
    bits[i] = static_cast<std::uint16_t>(raw >> 16);
  }
  return bits;
}

/// Q8_0 rows of the values as the stack's CopyAsQ8_0 would write them, and the
/// float each code decodes to (what NpuEncodeWeights reads).
struct Q8Rows {
  std::vector<std::uint8_t> bytes;
  std::vector<float> decoded;
};

Q8Rows QuantizeQ8(const std::vector<float>& values) {
  Q8Rows rows;
  rows.bytes.resize(std::size_t{kN} * (kK / 32) * 34);
  rows.decoded.resize(values.size());
  for (std::size_t row = 0; row < kN; ++row) {
    for (std::uint32_t block = 0; block < kK / 32; ++block) {
      float peak = 0.0F;
      for (std::uint32_t i = 0; i < 32; ++i)
        peak = std::max(peak, std::fabs(values[row * kK + block * 32 + i]));
      const float scale = peak == 0.0F ? 1.0F : peak / 127.0F;
      const auto d = static_cast<_Float16>(scale);
      std::uint8_t* out = rows.bytes.data() + (row * (kK / 32) + block) * 34;
      std::memcpy(out, &d, 2);
      for (std::uint32_t i = 0; i < 32; ++i) {
        const float value = values[row * kK + block * 32 + i];
        const auto code = static_cast<std::int8_t>(
            std::clamp(std::nearbyint(value / scale), -128.0F, 127.0F));
        out[2 + i] = static_cast<std::uint8_t>(code);
        rows.decoded[row * kK + block * 32 + i] =
            static_cast<float>(d) * static_cast<float>(code);
      }
    }
  }
  return rows;
}

int failures = 0;

void Report(const char* what, bool ok, const std::string& detail = {}) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s: %s\n", what, detail.c_str());
    ++failures;
  }
}

/// The tile round trip must stay inside one exponent's rounding: with m the
/// leading bit of the group's largest magnitude, one mantissa step is
/// 2^-(m+6), so every value may miss by at most half of it. Returns the
/// relative RMS error.
double CheckTilePrecision(const std::vector<float>& exact,
                          const std::vector<float>& decoded) {
  double square_error = 0.0;
  double square_exact = 0.0;
  std::size_t checked = 0;
  for (std::size_t row = 0; row < kN; ++row) {
    for (std::uint32_t group = 0; group < kK / 8; ++group) {
      float peak = 0.0F;
      for (std::uint32_t i = 0; i < 8; ++i)
        peak = std::max(peak, std::fabs(exact[row * kK + group * 8 + i]));
      if (peak == 0.0F)
        continue;
      const float bound =
          std::ldexp(1.0F, static_cast<int>(std::ilogb(peak)) - 6) * 0.5F;
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::size_t index = row * kK + group * 8 + i;
        const double error =
            std::fabs(static_cast<double>(decoded[index]) - exact[index]);
        square_error += error * error;
        square_exact += static_cast<double>(exact[index]) * exact[index];
        ++checked;
        if (error > bound + 1e-6F) {
          std::fprintf(stderr,
                       "FAIL group bound: row %zu k %u value %g decoded %g "
                       "bound %g\n",
                       row, group * 8 + i, exact[index], decoded[index], bound);
          ++failures;
          return -1.0;
        }
      }
    }
  }
  const double rms = checked == 0 ? 0.0 : std::sqrt(square_error / checked);
  const double relative =
      square_exact == 0.0 ? 0.0 : std::sqrt(square_error / square_exact);
  std::printf("  bf8 tiles: rms %.6g, relative %.4f%%\n", rms,
              relative * 100.0);
  return relative;
}

/// The mixed-part stack converts each part to exact F16/F32 rows before the
/// NPU staging ever sees it (StackDeviceParts). ConvertRowsTo is that step.
void CheckStackConversion(const std::vector<float>& values) {
  constexpr std::uint32_t kRows = 8;
  const Q8Rows rows = QuantizeQ8(values);
  Device source(std::size_t{kRows} * (kK / 32) * 34);
  Device destination(std::size_t{kRows} * kK * 2);
  std::vector<std::uint8_t> head(rows.bytes.begin(),
                                 rows.bytes.begin() + kRows * (kK / 32) * 34);
  source.Upload(head);
  q::ConvertRowsTo(source.get(), destination.get(), kK, kRows, 0, false,
                   nullptr);
  const std::vector<std::uint8_t> converted = destination.Download();
  const auto* half = reinterpret_cast<const std::uint16_t*>(converted.data());
  int bad = 0;
  for (std::size_t i = 0; i < std::size_t{kRows} * kK; ++i) {
    const auto expected = static_cast<_Float16>(rows.decoded[i]);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &expected, 2);
    if (bits != half[i]) {
      if (bad < 5)
        std::fprintf(stderr,
                     "  mismatch %zu: value %g expected 0x%04x got 0x%04x\n", i,
                     rows.decoded[i], bits, half[i]);
      ++bad;
    }
  }
  Report("Q8_0 rows widen to exact F16", bad == 0,
         std::to_string(bad) + " values differ");
}

}  // namespace

int main() try {
  std::uint32_t state = 0x5EED1234;
  const std::vector<float> values = Iq3LikeValues(&state);
  const Q8Rows q8 = QuantizeQ8(values);

  Device f32_source(std::size_t{kN} * kK * 4);
  Device f16_source(std::size_t{kN} * kK * 2);
  Device bf16_source(std::size_t{kN} * kK * 2);
  Device q8_source(q8.bytes.size());
  Device f32_decoded_source(std::size_t{kN} * kK * 4);
  Device stream_f32(kStreamBytes);
  Device stream_f16(kStreamBytes);
  Device stream_bf16(kStreamBytes);
  Device stream_q8(kStreamBytes);
  Device stream_dequant(kStreamBytes);

  f32_source.Upload(values);
  f16_source.Upload(NarrowF16(values));
  bf16_source.Upload(NarrowBf16(values));
  q8_source.Upload(q8.bytes);
  f32_decoded_source.Upload(q8.decoded);

  q::NpuEncodeWeightsF32(f32_source.get(), kK, 0, kN, kK, 0, kK,
                         stream_f32.get(), nullptr);
  q::NpuEncodeWeightsF16(f16_source.get(), kK, 0, kN, kK, 0, kK,
                         stream_f16.get(), nullptr);
  q::NpuEncodeWeightsBf16(bf16_source.get(), kK, 0, kN, kK, 0, kK,
                          stream_bf16.get(), nullptr);
  q::NpuEncodeWeights(q8_source.get(), kK, 0, kN, kK, 0, kK, stream_q8.get(),
                      nullptr);
  q::NpuEncodeWeightsF32(f32_decoded_source.get(), kK, 0, kN, kK, 0, kK,
                         stream_dequant.get(), nullptr);
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");

  const std::vector<std::uint8_t> bytes_f32 = stream_f32.Download();
  const std::vector<std::uint8_t> bytes_f16 = stream_f16.Download();
  const std::vector<std::uint8_t> bytes_bf16 = stream_bf16.Download();
  const std::vector<std::uint8_t> bytes_q8 = stream_q8.Download();
  const std::vector<std::uint8_t> bytes_dequant = stream_dequant.Download();

  std::printf("NPU weight tile staging (K=%u, n=%u)\n", kK, kN);
  // The tiles depend on the values alone: every exact source format stages
  // the same bytes, and the Q8_0 route matches the widened route over the
  // values that route decodes.
  Report("F16 rows stage as F32 rows", bytes_f16 == bytes_f32);
  Report("BF16 rows stage as F32 rows", bytes_bf16 == bytes_f32);
  Report("Q8_0 codes stage as their widened rows", bytes_q8 == bytes_dequant);

  const std::vector<float> decoded = DecodeWeightTiles(bytes_f32);
  const double relative = CheckTilePrecision(values, decoded);
  // The fixture must exercise the tiles' rounding, so an exact fixture cannot
  // turn the precision check into a no-op.
  Report("fixture exercises bf8 rounding", relative > 1e-3,
         "relative RMS " + std::to_string(relative * 100.0) + "%");
  CheckStackConversion(values);

  if (failures != 0) {
    std::fprintf(stderr, "%d weight staging check(s) failed\n", failures);
    return 1;
  }
  std::printf("NPU weight staging is source-format independent\n");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
