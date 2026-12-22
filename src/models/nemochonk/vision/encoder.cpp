#include "src/models/nemochonk/vision/encoder.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/models/nemochonk/runtime/kernels.hpp"

namespace gufo::models::nemochonk::native_vision {
namespace {

constexpr std::uint32_t kVisionHidden = 2048;
constexpr std::uint32_t kVisionLayers = 30;
constexpr std::uint32_t kVisionHeads = 16;
constexpr std::uint32_t kVisionHeadDim = 128;
constexpr std::uint32_t kVisionFF = 6144;
constexpr std::uint32_t kVisionProjector = 3072;
constexpr std::uint32_t kPatch = 14;
constexpr std::uint32_t kMerge = 2;
constexpr std::uint32_t kPatchCols = 3 * kPatch * kPatch;  // 588
constexpr std::uint32_t kPatchPadded = 608;
constexpr float kVisionEps = 1e-5f;
constexpr std::uint32_t kImgBreakToken = 12;
constexpr std::uint32_t kTextHidden = 3072;

float Bf16ToF32(std::uint16_t bits) {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &u, sizeof(value));
  return value;
}

bool CheckHip(hipError_t status, const char* what, std::string* error) {
  if (status == hipSuccess)
    return true;
  if (error != nullptr)
    *error = std::string("vision: ") + what + ": " + hipGetErrorString(status);
  return false;
}

bool ShapeIs(const SourceTensor& tensor,
             std::initializer_list<std::uint64_t> shape) {
  if (tensor.shape.size() != shape.size())
    return false;
  std::size_t i = 0;
  for (const auto dim : shape) {
    if (tensor.shape[i++] != dim)
      return false;
  }
  return true;
}

const SourceTensor* Require(const SourceIndex& source, const std::string& name,
                            safetensors::Dtype dtype,
                            std::initializer_list<std::uint64_t> shape,
                            std::string* error) {
  const SourceTensor* tensor = source.Find(name);
  if (tensor == nullptr) {
    if (error != nullptr)
      *error = "vision: missing tensor " + name;
    return nullptr;
  }
  if (tensor->dtype != dtype || !ShapeIs(*tensor, shape)) {
    if (error != nullptr)
      *error = "vision: unexpected tensor shape or dtype for " + name;
    return nullptr;
  }
  return tensor;
}

std::vector<float> ReadBf16Vector(const SourceTensor& tensor) {
  const std::size_t count = tensor.bytes / 2;
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    std::uint16_t bits;
    std::memcpy(&bits, tensor.data + i * 2, sizeof(bits));
    out[i] = Bf16ToF32(bits);
  }
  return out;
}

struct DeviceScratch {
  std::vector<void*> pointers;
  ~DeviceScratch() {
    for (void* pointer : pointers) {
      if (pointer != nullptr)
        (void)hipFree(pointer);
    }
  }
  float* AllocFloats(std::size_t count, std::string* error) {
    void* pointer = nullptr;
    const std::size_t bytes = std::max<std::size_t>(count, 1) * sizeof(float);
    const hipError_t status = hipMalloc(&pointer, bytes);
    if (status != hipSuccess || pointer == nullptr) {
      if (error != nullptr)
        *error = std::string("vision: scratch allocation failed: ") +
                 hipGetErrorString(status);
      return nullptr;
    }
    pointers.push_back(pointer);
    return static_cast<float*>(pointer);
  }
};

}  // namespace

VisionEncoder::~VisionEncoder() {
  if (hipDeviceSynchronize() != hipSuccess) {
  }
  if (weight_device_ != nullptr)
    (void)hipFree(weight_device_);
}

std::unique_ptr<VisionEncoder> VisionEncoder::Load(const SourceIndex& source,
                                                   std::string* error) {
  const auto fail = [&](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
    return std::unique_ptr<VisionEncoder>();
  };
  const auto* ln_pre =
      Require(source, "vision_encoder.ln_pre.weight", safetensors::Dtype::kBF16,
              {kVisionHidden}, error);
  const auto* pre_norm =
      Require(source, "pre_mm_projector_norm.weight", safetensors::Dtype::kBF16,
              {kVisionHidden}, error);
  const auto* patch_conv = Require(source, "vision_encoder.patch_conv.weight",
                                   safetensors::Dtype::kBF16,
                                   {kVisionHidden, 3, kPatch, kPatch}, error);
  const auto* patch_merger = Require(
      source, "patch_merger.merging_layer.weight", safetensors::Dtype::kBF16,
      {kVisionHidden, kVisionHidden * kMerge * kMerge}, error);
  const auto* adapter_in = Require(
      source, "vision_language_adapter.w_in.weight", safetensors::Dtype::kBF16,
      {kVisionProjector, kVisionHidden}, error);
  const auto* adapter_out = Require(
      source, "vision_language_adapter.w_out.weight", safetensors::Dtype::kBF16,
      {kVisionProjector, kVisionProjector}, error);
  const auto* token_embd =
      Require(source, "tok_embeddings.weight", safetensors::Dtype::kBF16,
              {262144, 3072}, error);
  if (ln_pre == nullptr || pre_norm == nullptr || patch_conv == nullptr ||
      patch_merger == nullptr || adapter_in == nullptr ||
      adapter_out == nullptr || token_embd == nullptr)
    return nullptr;

  struct RawItem {
    const std::uint8_t* source;
    std::size_t bytes;
    std::size_t offset;
  };
  struct HostItem {
    std::vector<std::uint8_t> bytes;
    std::size_t offset;
  };
  std::vector<RawItem> raw;
  std::vector<HostItem> host;
  std::size_t cursor = 0;
  const auto reserve = [&](std::size_t size) {
    cursor = (cursor + 255u) & ~std::size_t{255};
    const std::size_t offset = cursor;
    cursor += size;
    return offset;
  };
  const auto add_raw = [&](const SourceTensor* tensor) {
    const std::size_t offset = reserve(tensor->bytes);
    raw.push_back({tensor->data, tensor->bytes, offset});
    return offset;
  };
  const auto add_host = [&](std::vector<std::uint8_t> bytes) {
    const std::size_t offset = reserve(bytes.size());
    const std::size_t size = bytes.size();
    host.push_back({std::move(bytes), offset});
    return offset;
  };
  const auto add_f32_vec = [&](const SourceTensor* tensor) {
    const auto values = ReadBf16Vector(*tensor);
    std::vector<std::uint8_t> bytes(values.size() * sizeof(float));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return add_host(std::move(bytes));
  };

  const std::size_t ln_pre_off = add_f32_vec(ln_pre);
  const std::size_t pre_norm_off = add_f32_vec(pre_norm);
  // Break embedding row from the source BF16 token table.
  std::vector<std::uint8_t> break_bytes(kTextHidden * sizeof(float));
  {
    const auto* row = token_embd->data + std::size_t{kImgBreakToken} * 3072 * 2;
    auto* dst = reinterpret_cast<float*>(break_bytes.data());
    for (std::uint32_t i = 0; i < kTextHidden; ++i) {
      std::uint16_t bits;
      std::memcpy(&bits, row + std::size_t{i} * 2, sizeof(bits));
      dst[i] = Bf16ToF32(bits);
    }
  }
  const std::size_t break_off = add_host(std::move(break_bytes));

  // Patch convolution weights padded from 588 to 608 columns.
  std::vector<std::uint16_t> patch_padded(
      std::size_t{kVisionHidden} * kPatchPadded, 0);
  for (std::uint32_t r = 0; r < kVisionHidden; ++r) {
    std::memcpy(patch_padded.data() + std::size_t{r} * kPatchPadded,
                patch_conv->data + std::size_t{r} * kPatchCols * 2,
                kPatchCols * 2);
  }
  std::vector<std::uint8_t> patch_bytes(patch_padded.size() * 2);
  std::memcpy(patch_bytes.data(), patch_padded.data(), patch_bytes.size());
  const std::size_t patch_conv_off = add_host(std::move(patch_bytes));

  const std::size_t patch_merger_off = add_raw(patch_merger);
  const std::size_t adapter_in_off = add_raw(adapter_in);
  const std::size_t adapter_out_off = add_raw(adapter_out);

  struct LayerOffsets {
    std::size_t wq, wk, wv, wo, w1, w2, w3, attn_norm, ffn_norm;
  };
  std::array<LayerOffsets, kVisionLayers> layer_offsets{};
  for (std::uint32_t il = 0; il < kVisionLayers; ++il) {
    const std::string p =
        "vision_encoder.transformer.layers." + std::to_string(il) + ".";
    const auto* attn_norm =
        Require(source, p + "attention_norm.weight", safetensors::Dtype::kBF16,
                {kVisionHidden}, error);
    const auto* ffn_norm =
        Require(source, p + "ffn_norm.weight", safetensors::Dtype::kBF16,
                {kVisionHidden}, error);
    const auto* wq =
        Require(source, p + "attention.wq.weight", safetensors::Dtype::kBF16,
                {kVisionHidden, kVisionHidden}, error);
    const auto* wk =
        Require(source, p + "attention.wk.weight", safetensors::Dtype::kBF16,
                {kVisionHidden, kVisionHidden}, error);
    const auto* wv =
        Require(source, p + "attention.wv.weight", safetensors::Dtype::kBF16,
                {kVisionHidden, kVisionHidden}, error);
    const auto* wo =
        Require(source, p + "attention.wo.weight", safetensors::Dtype::kBF16,
                {kVisionHidden, kVisionHidden}, error);
    const auto* w1 =
        Require(source, p + "feed_forward.w1.weight", safetensors::Dtype::kBF16,
                {kVisionFF, kVisionHidden}, error);
    const auto* w2 =
        Require(source, p + "feed_forward.w2.weight", safetensors::Dtype::kBF16,
                {kVisionHidden, kVisionFF}, error);
    const auto* w3 =
        Require(source, p + "feed_forward.w3.weight", safetensors::Dtype::kBF16,
                {kVisionFF, kVisionHidden}, error);
    if (attn_norm == nullptr || ffn_norm == nullptr || wq == nullptr ||
        wk == nullptr || wv == nullptr || wo == nullptr || w1 == nullptr ||
        w2 == nullptr || w3 == nullptr)
      return nullptr;
    layer_offsets[il] = {
        add_raw(wq),          add_raw(wk), add_raw(wv), add_raw(wo),
        add_raw(w1),          add_raw(w2), add_raw(w3), add_f32_vec(attn_norm),
        add_f32_vec(ffn_norm)};
  }

  auto encoder = std::unique_ptr<VisionEncoder>(new VisionEncoder());
  encoder->weight_bytes_ = cursor;
  if (!CheckHip(hipMalloc(&encoder->weight_device_, cursor),
                "weight allocation", error))
    return nullptr;
  auto* base = static_cast<char*>(encoder->weight_device_);
  std::string upload_error;
  auto uploader =
      gufo::hip::WeightUpload::Create(source.regions, &upload_error);
  if (!uploader)
    return fail("vision: weight uploader: " + upload_error);
  for (const auto& item : raw) {
    if (!uploader->CopyMapped(item.source, item.bytes, base + item.offset,
                              &upload_error))
      return fail("vision: weight upload: " + upload_error);
  }
  if (!uploader->Finish(&upload_error))
    return fail("vision: weight upload: " + upload_error);
  uploader.reset();
  for (const auto& item : host) {
    if (!CheckHip(hipMemcpy(base + item.offset, item.bytes.data(),
                            item.bytes.size(), hipMemcpyHostToDevice),
                  "converted weight upload", error))
      return nullptr;
  }
  if (!CheckHip(hipDeviceSynchronize(), "weight sync", error))
    return nullptr;

  const auto ptr_u16 = [&](std::size_t offset) {
    return reinterpret_cast<const std::uint16_t*>(base + offset);
  };
  const auto ptr_f32 = [&](std::size_t offset) {
    return reinterpret_cast<const float*>(base + offset);
  };
  encoder->ln_pre_ = ptr_f32(ln_pre_off);
  encoder->pre_norm_ = ptr_f32(pre_norm_off);
  encoder->patch_conv_ = ptr_u16(patch_conv_off);
  encoder->patch_merger_ = ptr_u16(patch_merger_off);
  encoder->adapter_in_ = ptr_u16(adapter_in_off);
  encoder->adapter_out_ = ptr_u16(adapter_out_off);
  encoder->img_break_host_.assign(ptr_f32(break_off),
                                  ptr_f32(break_off) + kTextHidden);
  for (std::uint32_t il = 0; il < kVisionLayers; ++il) {
    const auto& o = layer_offsets[il];
    auto& l = encoder->layers_[il];
    l.wq = ptr_u16(o.wq);
    l.wk = ptr_u16(o.wk);
    l.wv = ptr_u16(o.wv);
    l.wo = ptr_u16(o.wo);
    l.w1 = ptr_u16(o.w1);
    l.w2 = ptr_u16(o.w2);
    l.w3 = ptr_u16(o.w3);
    l.attn_norm = ptr_f32(o.attn_norm);
    l.ffn_norm = ptr_f32(o.ffn_norm);
  }
  return encoder;
}

bool VisionEncoder::Encode(const PreparedImage& image, std::vector<float>* rows,
                           std::string* error) const {
  if (rows == nullptr)
    return false;
  if (image.width <= 0 || image.height <= 0 || image.grid_w <= 0 ||
      image.grid_h <= 0 || image.tok_w <= 0 || image.tok_h <= 0 ||
      image.grid_w != image.width / static_cast<int>(kPatch) ||
      image.grid_h != image.height / static_cast<int>(kPatch) ||
      image.tok_w * static_cast<int>(kMerge) != image.grid_w ||
      image.tok_h * static_cast<int>(kMerge) != image.grid_h ||
      image.pixels.size() !=
          static_cast<std::size_t>(image.width) * image.height * 3) {
    if (error != nullptr)
      *error = "vision: invalid prepared image";
    return false;
  }
  std::lock_guard lock(encode_mutex_);
  const std::uint32_t n_raw = static_cast<std::uint32_t>(image.grid_w) *
                              static_cast<std::uint32_t>(image.grid_h);
  const std::uint32_t p_total = static_cast<std::uint32_t>(image.tok_w) *
                                static_cast<std::uint32_t>(image.tok_h);

  DeviceScratch scratch;
  float* pixels = scratch.AllocFloats(
      static_cast<std::size_t>(image.width) * image.height * 3, error);
  float* patches = scratch.AllocFloats(
      static_cast<std::size_t>(n_raw) * kPatchPadded, error);
  float* buf_a = scratch.AllocFloats(std::size_t{n_raw} * kVisionHidden, error);
  float* buf_b = scratch.AllocFloats(std::size_t{n_raw} * kVisionHidden, error);
  float* q = scratch.AllocFloats(std::size_t{n_raw} * kVisionHidden, error);
  float* k = scratch.AllocFloats(std::size_t{n_raw} * kVisionHidden, error);
  float* v = scratch.AllocFloats(std::size_t{n_raw} * kVisionHidden, error);
  float* attn = scratch.AllocFloats(std::size_t{n_raw} * kVisionHidden, error);
  float* gate = scratch.AllocFloats(std::size_t{n_raw} * kVisionFF, error);
  float* up = scratch.AllocFloats(std::size_t{n_raw} * kVisionFF, error);
  float* merge_in = scratch.AllocFloats(
      std::size_t{p_total} * kVisionHidden * kMerge * kMerge, error);
  float* merged =
      scratch.AllocFloats(std::size_t{p_total} * kVisionHidden, error);
  float* mid =
      scratch.AllocFloats(std::size_t{p_total} * kVisionProjector, error);
  float* out =
      scratch.AllocFloats(std::size_t{p_total} * kVisionProjector, error);
  if (pixels == nullptr || patches == nullptr || buf_a == nullptr ||
      buf_b == nullptr || q == nullptr || k == nullptr || v == nullptr ||
      attn == nullptr || gate == nullptr || up == nullptr ||
      merge_in == nullptr || merged == nullptr || mid == nullptr ||
      out == nullptr)
    return false;
  if (!CheckHip(
          hipMemcpy(pixels, image.pixels.data(),
                    image.pixels.size() * sizeof(float), hipMemcpyHostToDevice),
          "pixel upload", error))
    return false;

  if (nemo_vision_im2col(pixels, patches,
                         static_cast<std::uint32_t>(image.height),
                         static_cast<std::uint32_t>(image.width),
                         static_cast<std::uint32_t>(image.grid_w),
                         static_cast<std::uint32_t>(image.grid_h)) != 0)
    return false;
  if (nemo_matmul_bf16(patch_conv_, patches, buf_a, kVisionHidden, kPatchPadded,
                       n_raw) != 0)
    return false;

  // Pre-layer norm.
  if (nemo_rms_norm(buf_a, ln_pre_, buf_b, n_raw, kVisionHidden, kVisionEps) !=
      0)
    return false;
  float* cur = buf_b;
  float* tmp = buf_a;
  for (const auto& l : layers_) {
    if (nemo_rms_norm(cur, l.attn_norm, tmp, n_raw, kVisionHidden,
                      kVisionEps) != 0)
      return false;
    if (nemo_matmul_bf16(l.wq, tmp, q, kVisionHidden, kVisionHidden, n_raw) !=
            0 ||
        nemo_matmul_bf16(l.wk, tmp, k, kVisionHidden, kVisionHidden, n_raw) !=
            0 ||
        nemo_matmul_bf16(l.wv, tmp, v, kVisionHidden, kVisionHidden, n_raw) !=
            0)
      return false;
    if (nemo_vision_rope2d(q, k, static_cast<std::uint32_t>(image.grid_w),
                           n_raw, kVisionHeads, kVisionHeadDim) != 0)
      return false;
    if (nemo_vision_attention(q, k, v, attn, n_raw, kVisionHeads,
                              kVisionHeadDim) != 0)
      return false;
    if (nemo_matmul_bf16(l.wo, attn, tmp, kVisionHidden, kVisionHidden,
                         n_raw) != 0)
      return false;
    if (nemo_add_inplace(tmp, cur, std::uint64_t{n_raw} * kVisionHidden) != 0)
      return false;
    // tmp now holds the post-attention residual.
    if (nemo_rms_norm(tmp, l.ffn_norm, cur, n_raw, kVisionHidden, kVisionEps) !=
        0)
      return false;
    if (nemo_matmul_bf16(l.w1, cur, gate, kVisionFF, kVisionHidden, n_raw) !=
            0 ||
        nemo_matmul_bf16(l.w3, cur, up, kVisionFF, kVisionHidden, n_raw) != 0)
      return false;
    if (nemo_vision_swiglu(gate, up, std::uint64_t{n_raw} * kVisionFF) != 0)
      return false;
    if (nemo_matmul_bf16(l.w2, gate, v, kVisionHidden, kVisionFF, n_raw) != 0)
      return false;
    if (nemo_add_inplace(v, tmp, std::uint64_t{n_raw} * kVisionHidden) != 0)
      return false;
    std::swap(cur, v);
  }

  // Projector: pre-norm -> 2x2 patch merge -> linear1 -> GELU(tanh) -> linear2.
  if (nemo_rms_norm(cur, pre_norm_, tmp, n_raw, kVisionHidden, kVisionEps) != 0)
    return false;
  if (nemo_vision_patch_merge(tmp, merge_in,
                              static_cast<std::uint32_t>(image.grid_w),
                              static_cast<std::uint32_t>(image.tok_w),
                              static_cast<std::uint32_t>(image.tok_h)) != 0)
    return false;
  if (nemo_matmul_bf16(patch_merger_, merge_in, merged, kVisionHidden,
                       kVisionHidden * kMerge * kMerge, p_total) != 0)
    return false;
  if (nemo_matmul_bf16(adapter_in_, merged, mid, kVisionProjector,
                       kVisionHidden, p_total) != 0)
    return false;
  if (nemo_vision_gelu_tanh(mid, std::uint64_t{p_total} * kVisionProjector) !=
      0)
    return false;
  if (nemo_matmul_bf16(adapter_out_, mid, out, kVisionProjector,
                       kVisionProjector, p_total) != 0)
    return false;
  if (!CheckHip(hipDeviceSynchronize(), "encode sync", error))
    return false;

  std::vector<float> host(std::size_t{p_total} * kVisionProjector);
  if (!CheckHip(hipMemcpy(host.data(), out, host.size() * sizeof(float),
                          hipMemcpyDeviceToHost),
                "embedding readback", error))
    return false;
  const std::uint32_t tok_w = static_cast<std::uint32_t>(image.tok_w);
  const std::uint32_t tok_h = static_cast<std::uint32_t>(image.tok_h);
  const std::size_t total_rows =
      static_cast<std::size_t>(p_total) + (tok_h > 0 ? tok_h - 1 : 0);
  rows->assign(total_rows * kVisionProjector, 0.0f);
  std::size_t dst_row = 0;
  for (std::uint32_t ty = 0; ty < tok_h; ++ty) {
    std::memcpy(rows->data() + dst_row * kVisionProjector,
                host.data() + std::size_t{ty} * tok_w * kVisionProjector,
                std::size_t{tok_w} * kVisionProjector * sizeof(float));
    dst_row += tok_w;
    if (ty + 1 < tok_h) {
      std::memcpy(rows->data() + dst_row * kVisionProjector,
                  img_break_host_.data(), kVisionProjector * sizeof(float));
      ++dst_row;
    }
  }
  return true;
}

}  // namespace gufo::models::nemochonk::native_vision
