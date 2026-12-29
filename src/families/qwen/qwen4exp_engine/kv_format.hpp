#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KV_FORMAT_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_KV_FORMAT_HPP_

#include <cstdint>
#include <cstdlib>

/// Low-bit KV cache row layouts used by --qwen4-fast. K and V caches use the
/// same row stride. Int8 stores one int8 value per element and an F16
/// per-64-element scale. Int2 packs the Lloyd-Max 2-bit Gaussian codebook
/// around each 128-element block's mean, with one signed E4M3 mean byte and
/// one unsigned E4M3 sigma byte per block of each head. Keys, queries, and
/// values use the normalized Hadamard basis, and attention outputs undo it.
/// Row starts stay 4-byte aligned.
namespace gufo::models::qwen4exp {

enum class KvFormat : std::uint32_t { kF16 = 0, kInt8 = 1, kInt2 = 2 };

/// Optional high-precision side cache for int2 KV rows: the first `sink`
/// tokens and the most recent tokens (power-of-two `recent`) are kept as F16
/// rows, tagged with their absolute positions so stale slots after rollback
/// or restore fall back to the packed rows. Until the context outgrows this
/// window the rows stay unrotated and attention runs the exact F16 path; on
/// the first mixed pass the rows are rotated in place into the int2 basis.
/// The side rows are zero-copy views into per-session device storage.
struct KvSideCache {
  void* k{nullptr};
  void* v{nullptr};
  std::uint32_t* tags{nullptr};
  std::uint32_t sink{0};
  std::uint32_t recent{0};
};

/// Default side window: 16K sink + 32K recent keeps contexts up to 49,152
/// tokens on the exact F16 path and still fits 20 full 1M-context sessions.
inline constexpr std::uint32_t KvSideSinkTokens = 16384;
inline constexpr std::uint32_t KvSideRecentTokens = 32768;


inline constexpr std::uint32_t KvInt8BlockSize = 64;
inline constexpr std::uint32_t KvInt8Blocks(std::uint32_t d) {
  return (d + KvInt8BlockSize - 1) / KvInt8BlockSize;
}
inline constexpr std::uint32_t KvInt8HeaderBytes(std::uint32_t kv_heads,
                                                 std::uint32_t d) {
  return (kv_heads * KvInt8Blocks(d) * 2u + 15u) & ~15u;
}
inline constexpr std::uint32_t KvInt8RowBytes(std::uint32_t kv_heads,
                                              std::uint32_t d) {
  return kv_heads * d + KvInt8HeaderBytes(kv_heads, d);
}
inline constexpr std::uint32_t KvInt2BlockSize = 128;
inline constexpr std::uint32_t KvInt2Blocks(std::uint32_t d) {
  return (d + KvInt2BlockSize - 1) / KvInt2BlockSize;
}
inline constexpr std::uint32_t KvInt2DataBytes(std::uint32_t kv_heads,
                                               std::uint32_t d) {
  return ((kv_heads * d + 3u) / 4u + 3u) & ~3u;
}
inline constexpr std::uint32_t KvInt2HeaderBytes(std::uint32_t kv_heads,
                                                 std::uint32_t d) {
  return (kv_heads * KvInt2Blocks(d) * 2u + 3u) & ~3u;
}
inline constexpr std::uint32_t KvInt2RowBytes(std::uint32_t kv_heads,
                                              std::uint32_t d) {
  return KvInt2DataBytes(kv_heads, d) + KvInt2HeaderBytes(kv_heads, d);
}
inline constexpr std::uint32_t KvCacheRowBytes(std::uint32_t kv_heads,
                                               std::uint32_t d,
                                               KvFormat kv) {
  return kv == KvFormat::kInt8   ? KvInt8RowBytes(kv_heads, d)
         : kv == KvFormat::kInt2 ? KvInt2RowBytes(kv_heads, d)
                                 : kv_heads * d * 2u;
}

/// Fast-mode indexer storage. The raw ring keeps either FP32 rows or
/// symmetric int8 rows with one F32 scale after the data; pooled block keys
/// keep either F16 rows or the same int8 layout. Both int8 rows stay 4-byte
/// aligned (head dim 128 on Qwen4).
inline constexpr std::uint32_t IndexRawRowBytes(std::uint32_t d,
                                                bool int8) {
  return int8 ? d + 4u : d * static_cast<std::uint32_t>(sizeof(float));
}
inline constexpr std::uint32_t IndexBlockRowBytes(std::uint32_t d,
                                                  bool int8) {
  return int8 ? d + 4u : d * 2u;
}

/// Fast-mode KV format selected by the environment. The default is the
/// packed 2-bit layout used for 20 x 1M sessions. GUFO_FAST_KV_BITS overrides
/// it with 16 (or 0), 8, or 2. For compatibility, GUFO_FAST_KV_INT8=0
/// selects F16 and =1 selects int8 when GUFO_FAST_KV_BITS is unset.
inline KvFormat FastKvFormatFromEnv() {
  if (const char* bits = std::getenv("GUFO_FAST_KV_BITS");
      bits != nullptr && *bits != '\0') {
    const long value = std::strtol(bits, nullptr, 10);
    if (value == 16 || value == 0)
      return KvFormat::kF16;
    if (value == 8)
      return KvFormat::kInt8;
    if (value == 2)
      return KvFormat::kInt2;
  }
  if (const char* kv8 = std::getenv("GUFO_FAST_KV_INT8");
      kv8 != nullptr && *kv8 != '\0') {
    if (kv8[0] == '0')
      return KvFormat::kF16;
    return KvFormat::kInt8;
  }
  return KvFormat::kInt2;
}

}  // namespace gufo::models::qwen4exp

#endif
