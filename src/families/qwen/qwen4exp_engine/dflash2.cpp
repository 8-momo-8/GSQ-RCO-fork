#include "src/families/qwen/qwen4exp_engine/dflash2.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/dflash2_metadata.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/dflash2_kernels.hpp"
#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h"
#include "src/runtime/hip/buffer_sink.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::models::qwen4exp {
namespace {

d2::RowFormat EmbdFormat(const Dflash2::Target& t) {
  return t.embd_bf16 ? d2::RowFormat::kBF16 : d2::RowFormat::kQ8_0;
}
d2::RowFormat HeadFormat(const Dflash2::Target& t) {
  return t.head_q6k ? d2::RowFormat::kQ6_K : d2::RowFormat::kQ8_0;
}
void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("dflash2: ") + what + ": " +
                             hipGetErrorString(e));
}

using core::GgmlType;
using core::GgufReader;
using core::GgufTensorInfo;

constexpr int B = d2::kBlock;
constexpr int S = Dflash2::kMaxSessions;
// Rows per context GEMV pass. The GEMVs pick kernels by row count (Q4_K
// rounds differently above 16 rows, Q2_K above 8), and a position's row comes
// from a prompt pass, a decode commit (1..8 rows) or a restored window: the
// context launches are row-invariant (GemvK's `row_invariant`), so every row
// rounds as a commit does and the context, and a seeded request's drafts, do
// not depend on how its rows arrived. 512 rows per pass (groups of 64 along
// the GEMV grid, each row as in a 64-row pass) take a 2,112-row window in five
// passes instead of 33: one launch each instead of a chain of 128-block ones.
constexpr int kInjectRows = d2::kMaxGemvRows;
// one session's attention split workspace (floats)
std::size_t AttnWs(const d2::Shape& sh) {
  return static_cast<std::size_t>(sh.heads) * d2::kAttnSplits * B *
         (d2::kHead + 2);
}
static_assert(d2::kTableRows == static_cast<int>(Dflash2::kTableRows));
static_assert(d2::kFeatures == 5);

/// A K-quant weight matrix of the Q4_K_M recipe (Q4_K or Q6_K).
struct Mat {
  const void* w = nullptr;
  int type = 0;  // ggml type
};

struct PackTensor {
  const void* data = nullptr;
  std::size_t bytes = 0;
  std::uint64_t elements = 0;
  GgmlType type{};
};

struct DflashPack {
  std::unique_ptr<::gufo::platform::ReadOnlyMappedFile> mapping;
  core::GgufMappedRegion region{};
  std::unordered_map<std::string, std::string> config;
  std::unordered_map<std::string, PackTensor> tensors;
};

std::uint32_t ReadLe32(const std::uint8_t* p) {
  return std::uint32_t{p[0]} | (std::uint32_t{p[1]} << 8) |
         (std::uint32_t{p[2]} << 16) | (std::uint32_t{p[3]} << 24);
}

DflashPack OpenDflashPack(const std::string& path) {
  DflashPack out;
  out.mapping = std::make_unique<::gufo::platform::ReadOnlyMappedFile>(
      ::gufo::platform::ReadOnlyMappedFile::Open(path));
  const auto* bytes = out.mapping->data();
  const std::size_t size = out.mapping->size();
  if (!out.mapping->valid() || size < 12 || std::memcmp(bytes, "DF2P", 4) ||
      ReadLe32(bytes + 4) != 1)
    throw std::runtime_error("invalid DFlash2 pack header");
  const std::size_t header_size = ReadLe32(bytes + 8);
  if (header_size > size - 12)
    throw std::runtime_error("DFlash2 pack header exceeds file size");
  const std::size_t data_offset = 12 + header_size;
  const std::string_view header(reinterpret_cast<const char*>(bytes + 12),
                                header_size);
  std::istringstream lines{std::string(header)};
  std::string line;
  while (std::getline(lines, line)) {
    std::istringstream fields(line);
    std::string tag, name, type;
    fields >> tag >> name;
    if (tag == "cfg") {
      std::string value;
      std::getline(fields >> std::ws, value);
      if (!name.empty())
        out.config.emplace(std::move(name), std::move(value));
    } else if (tag == "t") {
      std::uint64_t d0 = 0, d1 = 0, offset = 0, tensor_bytes = 0;
      if (!(fields >> type >> d0 >> d1 >> offset >> tensor_bytes) || d0 == 0 ||
          d1 == 0 || offset > size - data_offset ||
          tensor_bytes > size - data_offset - offset)
        throw std::runtime_error("invalid DFlash2 pack tensor record");
      GgmlType ggml_type;
      if (type == "q4_0")
        ggml_type = GgmlType::kQ4_0;
      else if (type == "f32")
        ggml_type = GgmlType::kF32;
      else
        throw std::runtime_error("unsupported DFlash2 pack tensor type " +
                                 type);
      const std::uint64_t elements = d0 * d1;
      const std::uint64_t expected = ggml_type == GgmlType::kQ4_0
                                         ? (elements / 32) * 18
                                         : elements * sizeof(float);
      if (elements / d0 != d1 || expected != tensor_bytes ||
          (ggml_type == GgmlType::kQ4_0 && elements % 32 != 0))
        throw std::runtime_error("DFlash2 pack tensor size mismatch: " + name);
      PackTensor tensor{bytes + data_offset + offset,
                        static_cast<std::size_t>(tensor_bytes), elements,
                        ggml_type};
      if (!out.tensors.emplace(std::move(name), tensor).second)
        throw std::runtime_error("duplicate DFlash2 pack tensor");
    } else if (tag == "end") {
      break;
    } else if (!line.empty() &&
               line.find_first_not_of(" \t\r") != std::string::npos) {
      throw std::runtime_error("unknown DFlash2 pack header record");
    }
  }
  out.region = {.data = bytes,
                .size = size,
                .file_descriptor = out.mapping->PlatformHandle(),
                .source_path = path};
  return out;
}

}  // namespace

struct Dflash2::Impl {
  std::unique_ptr<GgufReader> reader;
  std::unique_ptr<::gufo::platform::ReadOnlyMappedFile> pack_mapping;
  core::GgufMappedRegion pack_region{};
  std::unique_ptr<::gufo::hip::WeightUpload> upload;
  Target target{};
  d2::Shape sh{};  // the drafter's widths (a d2::kShapes entry)
  std::vector<void*> allocs;
  std::size_t held_bytes = 0;  // of allocs, with the runtime's rounding
  ::gufo::hip::CountingSink* counter = nullptr;
  float theta = 1e4f, eps = 1e-6f, softcap = 0.f;
  bool causal = false;  // dflash.attention.causal: block-causal attention
  int mask_id = 0;
  int top_k = d2::kTopK;
  int head_rows = 0;
  void* head2 = nullptr;         // draft-only Q2_K copy of the target head, or
  const void* sketch = nullptr;  // the target head's sketch in its place
  void* sketch_scratch = nullptr;

  struct Layer {
    const float *attn_norm, *ffn_norm, *q_norm, *k_norm, *aconv_base,
        *fconv_base;
    Mat wq, wk, wv, wo, wg, wu, wd, aconv, fconv;
  };
  std::array<Layer, kLayers> layer{};
  Mat fc, sel_hidden, pcb, scb;
  const float *enc_norm = nullptr, *out_norm = nullptr;

  // block scratch: kMaxSessions blocks of 8 rows
  float *x, *h, *q, *k, *v, *y, *g, *u, *coef, *hid, *logits, *wsa, *tk_ws,
      *tk_vals, *mask;
  int* tk_ids;
  _Float16 *h16, *hc16, *a16, *o16;
  float *cand_v, *cand_x, *tab_x;
  int* cand_i;
  float *succ_f, *pred_f, *panc_f;
  void* qa = nullptr;
  float *qs = nullptr, *xs = nullptr, *xs16 = nullptr;
  // injection scratch
  _Float16* c16;
  float *c, *kraw, *vraw;
  // pinned transfers
  int* h_in = nullptr;
  char* h_out = nullptr;
  std::size_t h_out_bytes = 0;

  // Single-session Propose() HIP graph cache (Embed through DequantRows256).
  struct ProposeKey {
    std::uint64_t graph_id;
    const void* st_k0;
    const void* st_table;
    int n;
    int first;
    int nsplits;
    int table_count;
    bool subset;
    bool operator==(const ProposeKey&) const = default;
  };
  struct ProposeKeyHash {
    std::size_t operator()(const ProposeKey& k) const noexcept {
      std::size_t h = static_cast<std::size_t>(k.graph_id);
      h ^= reinterpret_cast<std::uintptr_t>(k.st_k0) * 0x9e3779b97f4a7c15ULL;
      h ^= reinterpret_cast<std::uintptr_t>(k.st_table) * 0xbf58476d1ce4e5b9ULL;
      h ^= static_cast<std::size_t>(k.n) << 1;
      h ^= static_cast<std::size_t>(k.first) << 8;
      h ^= static_cast<std::size_t>(k.nsplits) << 20;
      h ^= static_cast<std::size_t>(k.table_count) << 28;
      h ^= static_cast<std::size_t>(k.subset);
      return h;
    }
  };
  mutable std::uint64_t next_state_id = 0;
  std::unordered_map<ProposeKey, hipGraphExec_t, ProposeKeyHash> propose_graphs;
  void ClearGraphs() noexcept {
    for (auto& [k, g] : propose_graphs)
      (void)hipGraphExecDestroy(g);
    propose_graphs.clear();
  }

  /// Bytes of the draft-only Q2_K head.
  [[nodiscard]] std::size_t RoundedHeadBytes() const {
    return static_cast<std::size_t>(head_rows) * (sh.embd / 256) * 84;
  }
  template<class T>
  T* Alloc(std::size_t n) {
    if (counter != nullptr)
      return counter->Take<T>(n);
    void* p = nullptr;
    const std::size_t bytes = std::max<std::size_t>(1, n) * sizeof(T);
    Check(hipMalloc(&p, bytes), "scratch");
    allocs.push_back(p);
    held_bytes += hip::DeviceHeapBytes(bytes);
    return static_cast<T*>(p);
  }
  ~Impl() {
    ClearGraphs();
    if (upload) {
      std::string ignored;
      (void)upload->Finish(&ignored);
    }
    for (void* p : allocs)
      (void)hipFree(p);
    if (h_in)
      (void)hipHostFree(h_in);
    if (h_out)
      (void)hipHostFree(h_out);
  }

  /// y[i] = W[i] x for `n` matrices of one input (F16 rows of `k`
  /// values), the input quantized once; `ready`: its producer already wrote
  /// the int8 copy.
  void Gemv(hipStream_t s, int n, const Mat* w, const int* m, int kdim,
            const _Float16* x16, float* const* y, int rows, bool ready = false,
            bool row_invariant = false) {
    bool quantized = ready;
    for (const int type : {2, 8, 12, 14}) {
      const void* p[d2::kMaxGemvMats] = {};
      int mm[d2::kMaxGemvMats] = {};
      float* yy[d2::kMaxGemvMats] = {};
      int cnt = 0;
      for (int i = 0; i < n; ++i)
        if (w[i].type == type) {
          p[cnt] = w[i].w;
          mm[cnt] = m[i];
          yy[cnt++] = y[i];
        }
      if (cnt == 0)
        continue;
      d2::GemvK(s, type, cnt, p, mm, kdim, x16, yy, rows, qa, qs, xs, xs16,
                quantized, row_invariant);
      quantized = true;
    }
  }
  void Gemv(hipStream_t s, const Mat& w, int m, int kdim, const _Float16* x16,
            float* y, int rows, bool ready = false,
            bool row_invariant = false) {
    Gemv(s, 1, &w, &m, kdim, x16, &y, rows, ready, row_invariant);
  }
  d2::KqOut Kq() { return {.qa = qa, .qs = qs, .xs = xs}; }
};

namespace {
std::string PackTensorName(std::string_view name) {
  if (name == "enc.output_norm.weight")
    return "hidden_norm.weight";
  if (name == "output_norm.weight")
    return "norm.weight";
  if (name == "selector_hidden.weight")
    return "candidate_selector.hidden_projection.weight";
  if (name == "selector_predecessor.weight")
    return "candidate_selector.predecessor_codebook";
  if (name == "selector_successor.weight")
    return "candidate_selector.successor_codebook";
  if (!name.starts_with("blk."))
    return std::string(name);
  const std::size_t split = name.find('.', 4);
  if (split == std::string_view::npos)
    return std::string(name);
  const std::string_view layer = name.substr(4, split - 4);
  const std::string_view tail = name.substr(split + 1);
  static constexpr std::pair<std::string_view, std::string_view> names[] = {
      {"attn_norm.weight", "input_layernorm.weight"},
      {"ffn_norm.weight", "post_attention_layernorm.weight"},
      {"attn_q_norm.weight", "self_attn.q_norm.weight"},
      {"attn_k_norm.weight", "self_attn.k_norm.weight"},
      {"attn_q.weight", "self_attn.q_proj.weight"},
      {"attn_k.weight", "self_attn.k_proj.weight"},
      {"attn_v.weight", "self_attn.v_proj.weight"},
      {"attn_output.weight", "self_attn.o_proj.weight"},
      {"ffn_gate.weight", "mlp.gate_proj.weight"},
      {"ffn_up.weight", "mlp.up_proj.weight"},
      {"ffn_down.weight", "mlp.down_proj.weight"},
      {"attn_conv_base", "attention_conv.base_kernel"},
      {"ffn_conv_base", "mlp_conv.base_kernel"},
      {"attn_conv_proj.weight", "attention_conv.kernel_projection.weight"},
      {"ffn_conv_proj.weight", "mlp_conv.kernel_projection.weight"},
  };
  for (const auto& [from, to] : names)
    if (tail == from)
      return "layers." + std::string(layer) + "." + std::string(to);
  return std::string(name);
}
}  // namespace

Dflash2::Dflash2(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Dflash2::~Dflash2() = default;

std::unique_ptr<Dflash2> Dflash2::Open(const std::string& path,
                                       const Target& target, std::string* error,
                                       ::gufo::hip::CountingSink* counter) {
  try {
    auto ip = std::make_unique<Impl>();
    Impl& D = *ip;
    D.counter = counter;
    std::unordered_map<std::string, PackTensor> pack_tensors;
    std::unordered_map<std::string, std::string> pack_config;
    const bool is_pack = std::string_view(path).ends_with(".pack");
    if (is_pack) {
      DflashPack pack = OpenDflashPack(path);
      pack_tensors = std::move(pack.tensors);
      pack_config = std::move(pack.config);
      D.pack_mapping = std::move(pack.mapping);
      D.pack_region = std::move(pack.region);
    }
    // The drafter's hyperparameters.
    struct Spec {
      int layers = 0, block = 0, conv_kernel = 0, conv_group = 0, rank = 0,
          top_k = 0, window = 0;
      std::vector<std::int64_t> target_layers;
      Feature feature = Feature::kStreamMean;
      int mask = -1;
    } spec;
    if (!is_pack) {
      std::string err;
      D.reader = GgufReader::OpenFile(path, &err);
      if (!D.reader)
        throw std::runtime_error(err);
      const GgufReader& r = *D.reader;
      const std::string arch(
          r.GetMetadataString("general.architecture").value_or(""));
      if (arch != "dflash" && arch != "dflash2" && arch != "qwen3_dflash2")
        throw std::runtime_error("not a DFlash2 GGUF (general.architecture='" +
                                 arch + "', expected 'dflash')");
      if (r.FindTensor("selector_hidden.weight") == nullptr)
        throw std::runtime_error("not a DFlash2 GGUF (no candidate selector)");
      auto dim = [&](const char* k) {
        return static_cast<int>(r.GetMetadataUint32(k).value_or(0));
      };
      D.sh = {.embd = dim("dflash.embedding_length"),
              .heads = dim("dflash.attention.head_count"),
              .kv_heads = dim("dflash.attention.head_count_kv"),
              .ff = dim("dflash.feed_forward_length")};
      spec.layers = dim("dflash.block_count");
      spec.block = dim("dflash.block_size");
      spec.conv_kernel = dim("dflash.conv_kernel_size");
      spec.conv_group = dim("dflash.conv_group_size");
      spec.rank = dim("dflash.selector_rank");
      spec.top_k = dim("dflash.selector_top_k");
      spec.window = dim("dflash.attention.sliding_window");
      // llama.cpp's convention: the target layers whose inputs follow the
      // checkpoint's target layers (incoai's completed layers 5..45,
      // RadixArk's 19..35, plus one)
      if (const auto* m = r.FindMetadata("dflash.target_layers")) {
        if (const auto* v = std::get_if<std::vector<std::uint64_t>>(&m->value))
          spec.target_layers.assign(v->begin(), v->end());
        else if (const auto* vi =
                     std::get_if<std::vector<std::int64_t>>(&m->value))
          spec.target_layers = *vi;
      }
      const std::string_view tap =
          r.GetMetadataString("dflash.target_feature_tap").value_or("");
      const std::string_view f =
          r.GetMetadataString("dflash.target_feature").value_or("");
      auto map_feature = [](std::string_view value) -> std::optional<Feature> {
        if (value.empty())
          return std::nullopt;
        if (value == "hc_mixed" || value == "attn_mix" || value == "attn_input")
          return Feature::kMixedRead;
        if (value == "stream_mean" || value == "hc_mean" ||
            value == "layer_input")
          return Feature::kStreamMean;
        throw std::runtime_error("unsupported DFlash2 target feature " +
                                 std::string(value));
      };
      if (const auto tf = map_feature(tap))
        spec.feature = *tf;
      if (const auto tf = map_feature(f)) {
        if (!tap.empty() && spec.feature != *tf)
          throw std::runtime_error("conflicting DFlash2 target feature taps");
        spec.feature = *tf;
      }
      if (tap.empty() && f.empty()) {
        if (path.find("attn_mix") != std::string::npos)
          spec.feature = Feature::kMixedRead;
        else if (path.find("hc_mean") == std::string::npos &&
                 path.find("stream_mean") == std::string::npos &&
                 D.sh.embd == d2::kQwen4Shape.embd)
          // Published Qwen4 drafters (RadixArk, incoai and their quants)
          // train on the attention input; only dymoo's explicit hc_mean
          // track uses the stream mean without recording the tap.
          spec.feature = Feature::kMixedRead;
      }
      D.theta = r.GetMetadataFloat32("dflash.rope.freq_base").value_or(1e4f);
      D.eps = r.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon")
                  .value_or(1e-6f);
      D.softcap =
          r.GetMetadataFloat32("dflash.final_logit_softcapping").value_or(0.f);
      D.causal = r.GetMetadataBool("dflash.attention.causal").value_or(false);
      if (const auto mask = r.GetMetadataUint32("tokenizer.ggml.mask_token_id"))
        spec.mask = static_cast<int>(*mask);
    } else {
      auto cfg = [&](const char* key) -> const std::string& {
        const auto it = pack_config.find(key);
        if (it == pack_config.end())
          throw std::runtime_error(std::string("missing DFlash2 pack config ") +
                                   key);
        return it->second;
      };
      auto dim = [&](const char* key) { return std::stoi(cfg(key)); };
      D.sh = {.embd = dim("hidden"),
              .heads = dim("heads"),
              .kv_heads = dim("kv_heads"),
              .ff = dim("inter")};
      spec.layers = dim("layers");
      spec.block = dim("block");
      spec.conv_kernel = dim("conv_kernel");
      spec.conv_group = dim("conv_group");
      spec.rank = dim("rank");
      spec.top_k = dim("top_k");
      spec.window = dim("window");
      spec.mask = dim("mask_token");
      D.theta = std::stof(cfg("rope_theta"));
      D.eps = std::stof(cfg("eps"));
      // This RadixArk pack was trained on the target's mixed HC reads and
      // uses causal block attention, matching its BF16/GGUF checkpoint.
      spec.feature = Feature::kMixedRead;
      D.causal = true;
      std::istringstream taps(cfg("taps"));
      std::string tap;
      while (std::getline(taps, tap, ','))
        spec.target_layers.push_back(std::stoll(tap) + 1);
      if (dim("head_dim") != d2::kHead)
        throw std::runtime_error("unsupported DFlash2 pack head dimension");
      if (dim("vocab") != target.vocab)
        throw std::runtime_error(
            "DFlash2 pack vocabulary does not match target");
    }
    const d2::Shape& sh = D.sh;
    const int E = sh.embd;
    // A causal block-16 drafter (dymoo) runs up to 7 drafts here: the first
    // 8 rows of its causal block have the same attention and convolution
    // context as a block-8 draft.
    const bool block_ok = spec.block == B || (spec.block == 16 && D.causal);
    if (spec.layers != kLayers || !d2::KnownShape(sh) || !block_ok ||
        spec.conv_kernel != 2 || spec.conv_group != 16 ||
        spec.rank != d2::kRank ||
        (spec.top_k != d2::kTopK && spec.top_k != d2::kMaxTopK) ||
        spec.window != static_cast<int>(kWindow))
      throw std::runtime_error("unsupported DFlash2 hyperparameters");
    D.top_k = spec.top_k;
    if (E != target.width)
      throw std::runtime_error("DFlash2 width " + std::to_string(E) +
                               " is not the target's hidden size " +
                               std::to_string(target.width));
    std::array<std::uint32_t, 5> layers{};
    {
      const auto& ids = spec.target_layers;
      bool ok = ids.size() == layers.size();
      for (std::size_t i = 0; ok && i < ids.size(); ++i) {
        ok = ids[i] >= 1 && ids[i] < target.layers &&
             (i == 0 || ids[i] > ids[i - 1]);
        layers[i] = ok ? static_cast<std::uint32_t>(ids[i]) : 0;
      }
      if (!ok)
        throw std::runtime_error("unsupported DFlash2 target layers");
    }
    const Feature feature = spec.feature;
    if (spec.mask < 0 || spec.mask >= target.vocab)
      throw std::runtime_error("DFlash2 mask token outside the vocabulary");
    D.mask_id = spec.mask;
    if (target.vocab % 16 != 0)
      throw std::runtime_error("target vocabulary not a multiple of 16");

    D.target = target;
    D.head_rows = target.vocab;
    std::size_t total = 0;
    const auto regions =
        D.reader ? D.reader->GetMappedRegions()
                 : std::span<const core::GgufMappedRegion>(&D.pack_region, 1);
    auto copy = [&](const void* src, std::size_t bytes, void* dst) {
      std::string e;
      if (!D.upload)
        D.upload = ::gufo::hip::WeightUpload::Create(regions, &e);
      if (!D.upload || !D.upload->CopyMapped(src, bytes, dst, &e))
        throw std::runtime_error("weight upload: " + e);
    };
    struct WeightInfo {
      const void* data;
      std::size_t bytes;
      std::uint64_t elements;
      GgmlType type;
    };
    auto find = [&](std::string_view n) -> std::optional<WeightInfo> {
      if (D.reader) {
        const GgufTensorInfo* t = D.reader->FindTensor(n);
        if (t == nullptr)
          return std::nullopt;
        return WeightInfo{t->data, t->size_bytes, t->ElementCount(), t->type};
      }
      const auto it = pack_tensors.find(PackTensorName(n));
      if (it == pack_tensors.end())
        return std::nullopt;
      const PackTensor& t = it->second;
      return WeightInfo{t.data, t.bytes, t.elements, t.type};
    };
    auto upload = [&](const WeightInfo& t) -> const void* {
      void* p = D.Alloc<char>(t.bytes);
      if (counter == nullptr)
        copy(t.data, t.bytes, p);
      total += t.bytes;
      return p;
    };
    auto f32 = [&](std::string_view n, std::uint64_t e) -> const float* {
      const auto t = find(n);
      if (!t || t->type != GgmlType::kF32 || t->elements != e)
        throw std::runtime_error("unexpected tensor " + std::string(n));
      return static_cast<const float*>(upload(*t));
    };
    auto mat = [&](std::string_view n, std::uint64_t rows, std::uint64_t cols) {
      const auto t = find(n);
      if (!t)
        throw std::runtime_error("missing tensor " + std::string(n));
      if ((t->type != GgmlType::kQ4_0 && t->type != GgmlType::kQ4_K &&
           t->type != GgmlType::kQ6_K && t->type != GgmlType::kQ8_0) ||
          t->elements != rows * cols)
        throw std::runtime_error("unexpected tensor " + std::string(n) +
                                 " (Q4_0, Q4_K, Q6_K or Q8_0 rows)");
      return Mat{upload(*t), static_cast<int>(t->type)};
    };
    const std::uint64_t V = static_cast<std::uint64_t>(target.vocab);
    D.fc = mat("fc.weight", E, sh.feat());
    D.enc_norm = f32("enc.output_norm.weight", E);
    D.out_norm = f32("output_norm.weight", E);
    const float* custom_mask = find("mask_embedding.weight")
                                   ? f32("mask_embedding.weight", E)
                                   : nullptr;
    D.sel_hidden = mat("selector_hidden.weight", d2::kRank, E);
    D.pcb = mat("selector_predecessor.weight", V, d2::kRank);
    D.scb = mat("selector_successor.weight", V, d2::kRank);
    for (int l = 0; l < kLayers; ++l) {
      const std::string b = "blk." + std::to_string(l) + ".";
      auto& Y = D.layer[l];
      Y.attn_norm = f32(b + "attn_norm.weight", E);
      Y.ffn_norm = f32(b + "ffn_norm.weight", E);
      Y.q_norm = f32(b + "attn_q_norm.weight", d2::kHead);
      Y.k_norm = f32(b + "attn_k_norm.weight", d2::kHead);
      Y.wq = mat(b + "attn_q.weight", sh.q(), E);
      Y.wk = mat(b + "attn_k.weight", sh.kv(), E);
      Y.wv = mat(b + "attn_v.weight", sh.kv(), E);
      Y.wo = mat(b + "attn_output.weight", E, sh.q());
      Y.wg = mat(b + "ffn_gate.weight", sh.ff, E);
      Y.wu = mat(b + "ffn_up.weight", sh.ff, E);
      Y.wd = mat(b + "ffn_down.weight", E, sh.ff);
      Y.aconv_base = f32(b + "attn_conv_base", 4ull * E);
      Y.fconv_base = f32(b + "ffn_conv_base", 4ull * E);
      Y.aconv = mat(b + "attn_conv_proj.weight", sh.conv_coef(), E);
      Y.fconv = mat(b + "ffn_conv_proj.weight", sh.conv_coef(), E);
    }
    if (D.upload) {
      std::string e;
      const bool ok = D.upload->Finish(&e);
      D.upload.reset();
      if (!ok)
        throw std::runtime_error("weight upload: " + e);
    }
    constexpr std::size_t R = static_cast<std::size_t>(S) * B;
    D.x = D.Alloc<float>(R * E);
    D.h = D.Alloc<float>(R * E);
    D.y = D.Alloc<float>(R * E);
    D.h16 = D.Alloc<_Float16>(R * E);
    D.hc16 = D.Alloc<_Float16>(R * E);
    D.a16 = D.Alloc<_Float16>(R * sh.ff);
    D.q = D.Alloc<float>(R * sh.q());
    D.o16 = D.Alloc<_Float16>(R * sh.q());
    D.succ_f = D.Alloc<float>(R * D.top_k * d2::kRank);
    D.pred_f = D.Alloc<float>(R * D.top_k * d2::kRank);
    D.panc_f = D.Alloc<float>(static_cast<std::size_t>(S) * d2::kRank);
    D.k = D.Alloc<float>(R * sh.kv());
    D.v = D.Alloc<float>(R * sh.kv());
    D.g = D.Alloc<float>(R * sh.ff);
    D.u = D.Alloc<float>(R * sh.ff);
    D.coef = D.Alloc<float>(R * sh.conv_coef());
    D.hid = D.Alloc<float>(R * d2::kRank);
    D.logits = D.Alloc<float>(R * static_cast<std::size_t>(D.head_rows));
    if (counter != nullptr && target.head_sketch)
      (void)D.Alloc<char>(qwen4exp_mmq_head_sketch_estimate_scratch_bytes());
    else
      D.head2 = D.Alloc<char>(D.RoundedHeadBytes());
    if (counter == nullptr)
      d2::HeadToQ2K(nullptr, target.output, HeadFormat(target), D.head_rows, E,
                    D.head2);
    D.cand_v = D.Alloc<float>(R * d2::kShortlist);
    D.cand_x = D.Alloc<float>(R * d2::kShortlist);
    D.cand_i = D.Alloc<int>(R * d2::kShortlist);
    D.tab_x = D.Alloc<float>(R * d2::kTableRows);
    D.wsa = D.Alloc<float>(static_cast<std::size_t>(S) * AttnWs(sh));
    D.tk_ws =
        D.Alloc<float>(d2::TopKWorkspace(static_cast<int>(R), D.head_rows));
    D.tk_vals = D.Alloc<float>(R * D.top_k);
    D.tk_ids = D.Alloc<int>(R * D.top_k);
    D.mask = custom_mask != nullptr ? const_cast<float*>(custom_mask)
                                    : D.Alloc<float>(E);
    // GEMV activation scratch: kInjectRows rows of up to feat() inputs
    const std::size_t qrows = kInjectRows;
    D.qa = D.Alloc<char>(qrows * sh.feat());
    D.qs = D.Alloc<float>(qrows * (sh.feat() / 32));
    D.xs = D.Alloc<float>(qrows * (sh.feat() / 32));
    D.xs16 = D.Alloc<float>(qrows * (sh.feat() / 16));
    D.c16 = D.Alloc<_Float16>(static_cast<std::size_t>(kInjectRows) * E);
    D.c = D.Alloc<float>(static_cast<std::size_t>(kInjectRows) * E);
    D.kraw = D.Alloc<float>(static_cast<std::size_t>(kLayers) * kInjectRows *
                            sh.kv());
    D.vraw = D.Alloc<float>(static_cast<std::size_t>(kLayers) * kInjectRows *
                            sh.kv());
    constexpr unsigned kShared = hipHostMallocMapped | hipHostMallocCoherent;
    D.h_out_bytes = R * (3 * sizeof(int) + D.top_k * 2 * sizeof(int));
    if (counter != nullptr) {
      void* unused = nullptr;
      if (!counter->Pinned(&unused, 2 * S * sizeof(int) + D.h_out_bytes,
                           "pinned", kShared))
        throw std::runtime_error("pinned");
    } else {
      Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_in),
                          2 * S * sizeof(int), kShared),
            "pinned");
      Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_out), D.h_out_bytes,
                          kShared),
            "pinned");
      // The mask row: the drafter's learned mask embedding when supplied,
      // otherwise the target's embedding of the mask token.
      if (custom_mask == nullptr) {
        D.h_in[0] = D.mask_id;
        d2::EmbedRow(nullptr, sh, target.token_embd, EmbdFormat(target),
                     D.h_in, D.mask);
        Check(hipDeviceSynchronize(), "mask");
      }
      if (D.reader) {
        for (const auto& region : D.reader->GetMappedRegions())
          ::gufo::platform::ReleaseMappedPages(region.data, region.size);
      }
    }
    std::unique_ptr<Dflash2> out(new Dflash2(std::move(ip)));
    out->weight_bytes_ = total;
    out->width_ = static_cast<std::size_t>(E);
    out->feature_ = feature;
    out->top_k_ = D.top_k;
    out->target_layers_ = layers;
    return out;
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("DFlash2 draft ") + path + ": " + e.what();
    return nullptr;
  }
}

std::size_t Dflash2::StateBytes() const noexcept {
  return static_cast<std::size_t>(kLayers) * 2 * kRingRows * impl_->sh.kv() *
             sizeof(_Float16) +
         (kRingRows + kWindow) * WindowRowBytes() +
         kTableRows * sizeof(std::int32_t);
}

void Dflash2::UseHeadSketch(const void* sketch) {
  Impl& D = *impl_;
  if (sketch == nullptr)
    return;
  D.sketch_scratch =
      D.Alloc<char>(qwen4exp_mmq_head_sketch_estimate_scratch_bytes());
  D.sketch = sketch;
  std::erase(D.allocs, D.head2);
  D.held_bytes -= hip::DeviceHeapBytes(D.RoundedHeadBytes());
  (void)hipFree(std::exchange(D.head2, nullptr));
}

std::size_t Dflash2::HeldBytes() const noexcept {
  return impl_->held_bytes;
}

std::size_t Dflash2::HostBytes() const noexcept {
  return 2 * S * sizeof(int) + impl_->h_out_bytes;
}

bool Dflash2::HasSubset() const noexcept {
  return impl_->target.prefix > 0;
}

void Dflash2::SetTable(hipStream_t s, State& st, std::size_t at,
                       std::span<const std::int32_t> ids) {
  if (at + ids.size() > kTableRows)
    throw std::runtime_error("dflash2: table overflow");
  if (!ids.empty()) {
    std::copy(ids.begin(), ids.end(), st.host_table + at);
    Check(hipMemcpyAsync(st.table + at, st.host_table + at, ids.size() * 4,
                         hipMemcpyHostToDevice, s),
          "table");
  }
  st.table_count = at + ids.size();
}

bool Dflash2::NewState(State* st, std::string* error) const {
  void* p = nullptr;
  if (hipMalloc(&p, StateBytes()) != hipSuccess) {
    if (error)
      *error = "DFlash2 session state allocation failed";
    return false;
  }
  auto* base = static_cast<_Float16*>(p);
  const std::size_t ring = kRingRows * impl_->sh.kv();
  for (int l = 0; l < kLayers; ++l) {
    st->k[l] = base + (2 * l) * ring;
    st->v[l] = base + (2 * l + 1) * ring;
  }
  st->width = width_;
  st->ctx = base + 2 * kLayers * ring;
  st->restore = st->ctx + kRingRows * width_;
  st->table = reinterpret_cast<std::int32_t*>(st->restore + kWindow * width_);
  if (hipHostMalloc(reinterpret_cast<void**>(&st->host_table),
                    kTableRows * sizeof(std::int32_t)) != hipSuccess) {
    (void)hipFree(p);
    if (error)
      *error = "DFlash2 session table allocation failed";
    return false;
  }
  if (hipEventCreateWithFlags(&st->stored, hipEventDisableTiming) !=
      hipSuccess) {
    (void)hipHostFree(st->host_table);
    (void)hipFree(p);
    *st = {};
    if (error)
      *error = "DFlash2 session event creation failed";
    return false;
  }
  st->table_count = 0;
  st->memory = p;
  st->first = st->valid = st->pending = st->pending_end = 0;
  st->graph_id = ++impl_->next_state_id;
  return true;
}

void Dflash2::FreeState(State& st) noexcept {
  if (st.memory)
    (void)hipFree(st.memory);
  if (st.host_table)
    (void)hipHostFree(st.host_table);
  if (st.stored)
    (void)hipEventDestroy(st.stored);
  st = {};
}

void Dflash2::Truncate(State& st, std::size_t pos) noexcept {
  if (pos >= st.valid)
    return;
  st.valid = pos;
  st.first = std::min(st.first, pos);
}

Dflash2::Window Dflash2::LiveWindow(const State& st) noexcept {
  Window w;
  const std::size_t lo =
      std::max(st.first, st.valid > kWindow ? st.valid - kWindow : 0);
  const std::size_t rows = st.valid - lo;
  w.header.rows = static_cast<std::uint32_t>(rows);
  w.header.end = st.valid;
  const std::size_t r0 = lo % kRingRows;
  const std::size_t head = std::min(rows, kRingRows - r0);
  w.data[0] = st.ctx + r0 * st.width;
  w.bytes[0] = head * st.width * sizeof(_Float16);
  w.data[1] = st.ctx;
  w.bytes[1] = (rows - head) * st.width * sizeof(_Float16);
  return w;
}

void Dflash2::AwaitStored(const State& st) {
  if (st.stored != nullptr)
    Check(hipEventSynchronize(st.stored), "context wait");
}

void Dflash2::StoreContext(hipStream_t s, State& st, const _Float16* c16,
                           std::size_t pos0, int n, bool quantized) {
  Impl& D = *impl_;
  const d2::Shape& sh = D.sh;
  const int E = sh.embd;
  Mat w[2 * kLayers];
  int mm[2 * kLayers];
  float* y[2 * kLayers];
  const std::size_t kv = static_cast<std::size_t>(kInjectRows) * sh.kv();
  for (int l = 0; l < kLayers; ++l) {
    w[2 * l] = D.layer[l].wk;
    w[2 * l + 1] = D.layer[l].wv;
    mm[2 * l] = mm[2 * l + 1] = sh.kv();
    y[2 * l] = D.kraw + l * kv;
    y[2 * l + 1] = D.vraw + l * kv;
  }
  for (int done = 0; done < n; done += kInjectRows) {
    const int m = std::min(n - done, kInjectRows);
    const _Float16* c = c16 + static_cast<std::size_t>(done) * E;
    const int p = static_cast<int>(pos0 + static_cast<std::size_t>(done));
    // every layer's K and V of the same rows, quantized once
    D.Gemv(s, 2 * kLayers, w, mm, E, c, y, m, quantized && n <= kInjectRows,
           true);
    d2::KvStore5Args ka{};
    for (int l = 0; l < kLayers; ++l) {
      ka.k[l] = D.kraw + l * kv;
      ka.v[l] = D.vraw + l * kv;
      ka.knorm[l] = D.layer[l].k_norm;
      ka.kc[l] = st.k[l];
      ka.vc[l] = st.v[l];
      ka.cap[l] = static_cast<int>(kRingRows);
    }
    ka.ld = sh.kv();
    ka.pos0 = p;
    ka.n = m;
    ka.theta = D.theta;
    ka.eps = D.eps;
    d2::KvStore5(s, sh, ka);
    d2::StoreRing(s, sh, c, st.ctx, static_cast<int>(kRingRows), p, m);
  }
  // Context rows are queued between passes, never inside a graph capture.
  if (n > 0)
    Check(hipEventRecord(st.stored, s), "context stored");
}

void Dflash2::Inject(hipStream_t s, State& st, const _Float16* feats,
                     std::size_t pos0, int n) {
  Impl& D = *impl_;
  const d2::Shape& sh = D.sh;
  const int E = sh.embd;
  if (n <= 0)
    return;
  // a gap (or a rewrite reaching back past the ring's slack): the context
  // before pos0 is missing
  if (pos0 > st.valid || pos0 < st.first ||
      st.valid - pos0 > kRingRows - kWindow)
    st.first = pos0;
  // The ring keeps the last kRingRows positions: earlier rows of a longer
  // injection would be overwritten before this call returns, so a long
  // prompt pass encodes only its tail and leaves the same ring.
  const int skip =
      n > static_cast<int>(kRingRows) ? n - static_cast<int>(kRingRows) : 0;
  for (int done = skip; done < n; done += kInjectRows) {
    const int m = std::min(n - done, kInjectRows);
    D.Gemv(s, D.fc, E, sh.feat(),
           feats + static_cast<std::size_t>(done) * sh.feat(), D.c, m, false,
           true);
    // the encoded rows, and their int8 copy for the K/V projections
    d2::RmsNorm(s, sh, D.c, D.enc_norm, nullptr, D.c16, m, D.eps, D.Kq());
    StoreContext(s, st, D.c16, pos0 + static_cast<std::size_t>(done), m, true);
  }
  st.valid = pos0 + static_cast<std::size_t>(n);
}

void Dflash2::Encode(hipStream_t s, const _Float16* feats, int n,
                     _Float16* out) {
  Impl& D = *impl_;
  const d2::Shape& sh = D.sh;
  const int E = sh.embd;
  for (int done = 0; done < n; done += kInjectRows) {
    const int m = std::min(n - done, kInjectRows);
    D.Gemv(s, D.fc, E, sh.feat(),
           feats + static_cast<std::size_t>(done) * sh.feat(), D.c, m, false,
           true);
    d2::RmsNorm(s, sh, D.c, D.enc_norm, nullptr,
                out + static_cast<std::size_t>(done) * E, m, D.eps);
  }
}

void Dflash2::Rebuild(hipStream_t s, State& st) {
  if (st.pending == 0)
    return;
  const std::size_t n = std::min(st.pending, kWindow);
  const std::size_t pos0 = st.pending_end - n;
  st.pending = 0;
  StoreContext(s, st, st.restore, pos0, static_cast<int>(n), false);
  st.first = pos0;
  st.valid = st.pending_end;
}

void Dflash2::Propose(hipStream_t s, std::span<Request> req,
                      const std::function<void()>& queued) {
  Impl& D = *impl_;
  const d2::Shape& sh = D.sh;
  const int E = sh.embd;
  const int ns = static_cast<int>(req.size());
  if (ns < 1 || ns > kMaxSessions)
    throw std::runtime_error("dflash2: bad proposal batch");
  int nmax = 0;
  // A sampled session's drafts decide its text: with one in the batch every
  // row rounds as when its session drafts alone.
  bool invariant = false;
  for (int g = 0; g < ns; ++g) {
    req[g].n = std::clamp(req[g].n, 0, kMaxDraft);
    req[g].top_k = D.top_k;
    nmax = std::max(nmax, req[g].n);
    invariant = invariant || (ns > 1 && req[g].sampled);
    D.h_in[g] = req[g].anchor;
    D.h_in[S + g] = static_cast<int>(req[g].pos);
  }
  if (nmax == 0)
    return;
  // The kernels read the anchors and positions, and write the proposals, in
  // host memory: every copy cost a launch of its own.
  const int* anchor = D.h_in;
  const int* position = D.h_in + S;
  const auto row = [](int g) { return static_cast<std::size_t>(g) * B; };
  const int rows = B * ns;
  // The head and the selector read only the rows proposals come from:
  // proposal j of session g comes from block row j + 1 (compacted).
  int off[S] = {};
  int hrows = 0;
  for (int g = 0; g < ns; ++g) {
    off[g] = hrows;
    hrows += req[g].n;
  }
  bool subset = D.target.prefix > 0;
  for (int g = 0; g < ns; ++g)
    subset = subset && (req[g].n == 0 || req[g].subset);

  const auto run_body = [&]() {
    // Every matrix is a K-quant: each producer writes the int8 copy its
    // consumer reads, no F16 copies.
    d2::Embed(s, sh, D.target.token_embd, EmbdFormat(D.target), anchor, D.mask,
              D.layer[0].attn_norm, D.x, D.h, nullptr, ns, D.eps, D.Kq());
    for (int l = 0; l < kLayers; ++l) {
      const auto& Y = D.layer[l];
      // attention, wrapped in the attention convolution
      D.Gemv(s, Y.aconv, sh.conv_coef(), E, D.h16, D.coef, rows, true,
             invariant);
      d2::DynConv(s, sh, D.h, D.coef, Y.aconv_base, 0, nullptr, nullptr, rows,
                  D.Kq());
      {
        const Mat w[3] = {Y.wq, Y.wk, Y.wv};
        const int m[3] = {sh.q(), sh.kv(), sh.kv()};
        float* y[3] = {D.q, D.k, D.v};
        D.Gemv(s, 3, w, m, E, D.a16, y, rows, true, invariant);
      }
      d2::QkNormRope(s, sh, D.q, D.k, Y.q_norm, Y.k_norm, position, D.theta,
                     D.eps, ns);
      d2::AttnBatch ab{};
      ab.count = ns;
      for (int g = 0; g < ns; ++g) {
        const State& st = *req[g].st;
        d2::AttnArgs& aa = ab.a[g];
        aa.q = D.q + row(g) * sh.q();
        aa.k = D.k + row(g) * sh.kv();
        aa.v = D.v + row(g) * sh.kv();
        aa.kc = st.k[l];
        aa.vc = st.v[l];
        aa.cap = static_cast<int>(kRingRows);
        aa.pos = position + g;
        // block row 0 sees keys within kWindow - 1 positions
        aa.window = static_cast<int>(kWindow) - 1;
        aa.first = static_cast<int>(st.first);
        aa.ws = D.wsa + static_cast<std::size_t>(g) * AttnWs(sh);
        aa.out16 = nullptr;
        aa.kq = D.Kq();  // the wo input's int8 copy (session g's rows)
        const int pos_i = static_cast<int>(req[g].pos);
        const int lo = std::max(aa.first, std::max(0, pos_i - aa.window));
        aa.nsplits = d2::AttnSplits(std::max(0, pos_i - lo) + B, ns);
        aa.row0 = static_cast<int>(row(g));
        aa.causal = D.causal;
      }
      d2::Attn(s, sh, ab);
      D.Gemv(s, Y.wo, E, sh.q(), D.o16, D.y, rows, true, invariant);
      d2::ConvAddNorm(s, sh, D.y, D.coef, Y.aconv_base, D.x, Y.ffn_norm, D.h,
                      nullptr, rows, D.eps, D.Kq());
      // MLP, wrapped in the MLP convolution
      D.Gemv(s, Y.fconv, sh.conv_coef(), E, D.h16, D.coef, rows, true,
             invariant);
      d2::DynConv(s, sh, D.h, D.coef, Y.fconv_base, 0, nullptr, nullptr, rows,
                  D.Kq());
      {
        const Mat w[2] = {Y.wg, Y.wu};
        const int m[2] = {sh.ff, sh.ff};
        float* y[2] = {D.g, D.u};
        D.Gemv(s, 2, w, m, E, D.a16, y, rows, true, invariant);
      }
      d2::Swiglu(s, sh, D.g, D.u, nullptr, rows * sh.ff, D.Kq());
      D.Gemv(s, Y.wd, E, sh.ff, D.a16, D.y, rows, true, invariant);
      // the last norm writes F16 rows for the head (compacted below)
      const bool last = l + 1 == kLayers;
      d2::ConvAddNorm(s, sh, D.y, D.coef, Y.fconv_base, D.x,
                      last ? D.out_norm : D.layer[l + 1].attn_norm, D.h,
                      last ? D.h16 : nullptr, rows, D.eps,
                      last ? d2::KqOut{} : D.Kq());
    }
    const _Float16* hh = D.h16 + E;  // one session: rows 1..n of its block
    if (ns > 1) {
      for (int g = 0; g < ns; ++g)
        if (req[g].n > 0)
          Check(hipMemcpyAsync(D.hc16 + static_cast<std::size_t>(off[g]) * E,
                               D.h16 + (row(g) + 1) * E,
                               static_cast<std::size_t>(req[g].n) * E * 2,
                               hipMemcpyDeviceToDevice, s),
                "head rows");
      hh = D.hc16;
    }
    // a shortlist from the head's sketch (or the draft-only Q2_K copy), its
    // exact head-row logits, the best 16. The draft vocabulary shortlists the
    // head's leading rows and adds its table's rows, exactly scored.
    {
      const int m = subset ? D.target.prefix : D.head_rows;
      const int n = subset ? D.target.prefix : D.target.vocab;
      if (D.sketch != nullptr) {
        if (qwen4exp_mmq_head_sketch_estimate(
                D.sketch, D.head_rows, E, hh, hrows, n, D.logits, m,
                reinterpret_cast<std::uint32_t*>(D.tk_ws), D.sketch_scratch,
                s) != 0)
          throw std::runtime_error("dflash2: head sketch");
      } else {
        const void* w = D.head2;
        float* y = D.logits;
        d2::GemvK(s, 10, 1, &w, &m, E, hh, &y, hrows, D.qa, D.qs, D.xs, D.xs16,
                  false, invariant);
      }
      d2::TopK(s, D.logits, m, n, hrows, D.tk_ws, D.cand_v, D.cand_i,
               d2::kShortlist, D.sketch != nullptr);
      d2::Rescore(s, sh, D.target.output, HeadFormat(D.target),
                  D.target.output_planar, hh, D.cand_i, hrows, D.cand_x);
      if (subset) {
        d2::TableBatch tb{};
        for (int g = 0; g < ns; ++g)
          if (req[g].n > 0)
            tb.seq[tb.count++] = {
                .ids = req[g].st->table,
                .count = static_cast<int>(req[g].st->table_count),
                .row0 = off[g],
                .rows = req[g].n};
        d2::RescoreTable(s, sh, D.target.output, HeadFormat(D.target),
                         D.target.output_planar, hh, tb, D.tab_x);
        d2::Top16OfListTable(s, D.cand_x, D.cand_i, D.tab_x, tb, hrows,
                             D.tk_vals, D.tk_ids, D.top_k);
      } else {
        d2::Top16OfList(s, D.cand_x, D.cand_i, hrows, D.tk_vals, D.tk_ids,
                        D.top_k);
      }
    }
    // the selector's GEMV reads the Q2_K head's int8 copy of the rows
    D.Gemv(s, D.sel_hidden, d2::kRank, E, hh, D.hid, hrows, D.sketch == nullptr,
           invariant);
    d2::DequantRows256(s, D.scb.type, D.scb.w, D.tk_ids, hrows * D.top_k,
                       D.succ_f);
    d2::DequantRows256(s, D.pcb.type, D.pcb.w, D.tk_ids, hrows * D.top_k,
                       D.pred_f);
    d2::DequantRows256(s, D.pcb.type, D.pcb.w, anchor, ns, D.panc_f);
  };

  if (ns == 1) {
    const State& st = *req[0].st;
    const int pos_i = static_cast<int>(req[0].pos);
    const int first_i = static_cast<int>(st.first);
    const int lo =
        std::max(first_i, std::max(0, pos_i - (static_cast<int>(kWindow) - 1)));
    const int nsplits = d2::AttnSplits(std::max(0, pos_i - lo) + B, 1);
    const Impl::ProposeKey key{st.graph_id,
                               st.k[0],
                               subset ? st.table : nullptr,
                               req[0].n,
                               first_i,
                               nsplits,
                               subset ? static_cast<int>(st.table_count) : -1,
                               subset};
    auto it = D.propose_graphs.find(key);
    if (it == D.propose_graphs.end()) {
      if (D.propose_graphs.size() >= 32)
        D.ClearGraphs();
      hipGraph_t graph = nullptr;
      if (hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal) ==
          hipSuccess) {
        try {
          run_body();
        } catch (...) {
          (void)hipStreamEndCapture(s, &graph);
          if (graph != nullptr)
            (void)hipGraphDestroy(graph);
          throw;
        }
        if (hipStreamEndCapture(s, &graph) == hipSuccess && graph != nullptr) {
          hipGraphExec_t exec = nullptr;
          if (gufo::hip::InstantiateGraph(&exec, graph) == hipSuccess &&
              exec != nullptr) {
            it = D.propose_graphs.emplace(key, exec).first;
          }
          (void)hipGraphDestroy(graph);
        }
      }
    }
    if (it != D.propose_graphs.end()) {
      Check(hipGraphLaunch(it->second, s), "propose graph launch");
    } else {
      run_body();
    }
  } else {
    run_body();
  }
  const std::size_t hr = static_cast<std::size_t>(hrows);
  int* out_tok = reinterpret_cast<int*>(D.h_out);
  float* out_conf = reinterpret_cast<float*>(out_tok + hr);
  float* out_head = out_conf + hr;
  int* out_ids = reinterpret_cast<int*>(out_head + hr);
  unsigned* out_mass =
      reinterpret_cast<unsigned*>(out_ids + hr * D.top_k);
  d2::SelectBatch sb{};
  sb.count = 0;
  sb.top_k = D.top_k;
  for (int g = 0; g < ns; ++g) {
    if (req[g].n == 0)
      continue;
    d2::SelectSeq& q = sb.seq[sb.count++];
    const std::size_t o = static_cast<std::size_t>(off[g]);
    q.vals = D.tk_vals + o * D.top_k;
    q.ids = D.tk_ids + o * D.top_k;
    q.hid = D.hid + o * d2::kRank;
    q.sf = D.succ_f + o * D.top_k * d2::kRank;
    q.pf = D.pred_f + o * D.top_k * d2::kRank;
    q.pa = D.panc_f + static_cast<std::size_t>(g) * d2::kRank;
    q.tokens = out_tok + o;
    q.conf = out_conf + o;
    q.head = out_head + o;
    q.candidates = out_ids + o * D.top_k;
    q.mass = out_mass + o * D.top_k;
    q.n = req[g].n;
    q.temperature = req[g].sampled ? std::max(req[g].temperature, 1e-3f) : 0.f;
    q.top_p = req[g].top_p;
    q.min_p = req[g].min_p;
    std::memcpy(q.u, req[g].u.data(), sizeof q.u);
  }
  d2::Select(s, D.softcap, sb);
  (void)hr;
  if (queued)
    queued();
  Check(hipStreamSynchronize(s), "propose sync");
  for (int g = 0; g < ns; ++g) {
    Request& rq = req[g];
    const std::size_t o = static_cast<std::size_t>(off[g]);
    for (int j = 0; j < rq.n; ++j) {
      rq.tokens[j] = out_tok[o + j];
      rq.confidence[j] = out_conf[o + j];
      rq.top[j] = out_head[o + j];
      static const bool tree_candidates = [] {
        const char* v = std::getenv("GUFO_D2_TREE");
        return v != nullptr && std::atoi(v) != 0;
      }();
      if (rq.sampled || rq.constrained || tree_candidates) {
        std::memcpy(rq.ids[j].data(), out_ids + (o + j) * D.top_k,
                    D.top_k * 4);
        std::memcpy(rq.mass[j].data(), out_mass + (o + j) * D.top_k,
                    D.top_k * 4);
      }
    }
  }
}

}  // namespace gufo::models::qwen4exp
