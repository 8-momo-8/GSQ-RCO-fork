// NemoChonk native decode and prefill kernels.
//
// All activations are row-major FP32 [tokens][width] unless noted. Weight
// tensors use their GGUF row-major layout ([rows][cols], cast to BF16 or
// MXFP4 as stored). Functions return 0 on success.
#pragma once

#include <hip/hip_runtime_api.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Dense BF16 projection: out[t][r] = sum_k W[r][k] * x[t][k]. */
int nemo_matmul_bf16(const uint16_t* w, const float* x, float* out,
                     uint32_t rows, uint32_t k, uint32_t n);

/* F32 weight projection (small vectors/tensors converted on load). */
int nemo_matmul_f32(const float* w, const float* x, float* out, uint32_t rows,
                    uint32_t k, uint32_t n);
/* Same when every F32 weight is exactly representable in F16 (BF16 source):
 * the zero low weight term is skipped; values are unchanged. */
int nemo_matmul_f32_exact(const float* w, const float* x, float* out,
                          uint32_t rows, uint32_t k, uint32_t n);

/* Q8_0 weight projection: blocks of 32 [fp16 scale, 32 int8], row-major. */
int nemo_matmul_q8_0(const uint8_t* w, const float* x, float* out,
                     uint32_t rows, uint32_t k, uint32_t n);
/* GGUF row-major Q8_0 [fp16 scale, 32 int8] blocks of 34 bytes. */
int nemo_matmul_q8_0_gguf(const uint8_t* w, const float* x, float* out,
                          uint32_t rows, uint32_t k, uint32_t n);
/* Packed Q8_0 GGUF: int8 rows [rows][ldq] plus F16 scales [rows][k/32]. */
int nemo_q8_quantize_activation(const float* x, void* y, uint64_t tokens,
                                uint32_t cols);
int nemo_relu_quantize_q8_stream(const float* x, void* y, uint64_t tokens,
                                 uint32_t cols, float limit, void* stream);
int nemo_w8a8_gemm(const void* w, const void* x_tiled, float* out,
                   uint64_t tokens, uint32_t rows, uint32_t cols);
int nemo_q8_quantize_activation_stream(const float* x, void* y, uint64_t tokens,
                                       uint32_t cols, void* stream);
int nemo_w8a8_gemm_stream(const void* w, const void* x_tiled, float* out,
                          uint64_t tokens, uint32_t rows, uint32_t cols,
                          void* stream);
int nemo_dense_f16(int type, const void* w, const void* w_d, uint32_t w_ldq,
                   const void* x, int x_half, void* out, uint32_t rows,
                   uint32_t tokens, uint32_t cols, void* stream);
int nemo_f32_to_f16_rows_stream(const float* in, uint16_t* out, uint64_t count,
                                void* stream);
int nemo_matmul_q8_0_gguf_packed(const uint8_t* qs, const uint16_t* d,
                                 uint32_t ldq, const float* x, float* out,
                                 uint32_t rows, uint32_t k, uint32_t n);
int nemo_matmul_q8_0_gguf_packed_stream(const uint8_t* qs, const uint16_t* d,
                                        uint32_t ldq, const float* x,
                                        float* out, uint32_t rows, uint32_t k,
                                        uint32_t n, void* stream);
int nemo_matmul_q8_0_gguf_packed_f16_stream(const uint8_t* qs,
                                            const uint16_t* d, uint32_t ldq,
                                            const uint16_t* x_half, float* out,
                                            uint32_t rows, uint32_t k,
                                            uint32_t n, void* stream);
int nemo_matmul_q8_attn_fused_tokens(
    const uint8_t* qs0, const uint16_t* d0, float* out0, uint32_t rows0,
    const uint8_t* qs1, const uint16_t* d1, float* out1, uint32_t rows1,
    const uint8_t* qs2, const uint16_t* d2, float* out2, uint32_t rows2,
    const uint8_t* qs3, const uint16_t* d3, float* out3, uint32_t rows3,
    const uint8_t* qs4, const uint16_t* d4, float* out4, uint32_t rows4,
    uint32_t ldq, const float* x, uint32_t n);
int nemo_matmul_q8_gdp_fused_tokens(const uint8_t* qs, const uint16_t* d,
                                    uint32_t ldq, const float* x, uint32_t n,
                                    float* out_q, float* out_k, float* out_v,
                                    float* out_gate, float* out_alpha,
                                    float* out_beta);
int nemo_relu_sqr_clamp_stream(float* x, uint64_t count, float limit,
                               void* stream);
/* Build a 4-bit draft copy of a Q6_K head (packed nibbles + F16 scales). */
int nemo_q6_k_to_q4(const uint8_t* w, uint8_t* qs, uint16_t* d, uint32_t rows,
                    uint32_t k);
int nemo_q8_split_head(const uint8_t* qs, uint32_t ldq, uint32_t rows,
                       uint32_t cols, uint8_t* hi4, uint8_t* lo4);
int nemo_head_greedy_argmax(const uint8_t* hi4, const uint8_t* lo4,
                            const uint8_t* q8_qs, const uint16_t* q8_d,
                            uint32_t ldq, uint32_t rows, uint32_t cols,
                            const float* x, uint32_t n, float* screen,
                            float* stats, uint64_t* best);
int nemo_q8_packed_to_q4(const uint8_t* qs, const uint16_t* d, uint32_t ldq,
                         uint8_t* qs4, uint16_t* d4, uint32_t rows, uint32_t k);
/* Draft-head GEMV over the 4-bit copy. */
int nemo_q4_gemv(const uint8_t* qs, const uint16_t* d, const float* x, float* y,
                 uint32_t rows, uint32_t k);
int nemo_q4_gemv_tokens(const uint8_t* qs, const uint16_t* d, const float* x,
                        float* y, uint32_t rows, uint32_t k, uint32_t n);
int nemo_q5s_gemv_tokens_stream(const uint8_t* qs, const uint16_t* d,
                                const float* x, float* y, uint32_t rows,
                                uint32_t k, uint32_t n, void* stream);
int nemo_q6s_gemv_tokens_stream(const uint8_t* qs, const uint16_t* d,
                                const float* x, float* y, uint32_t rows,
                                uint32_t k, uint32_t n, void* stream);
int nemo_q4_gemv_tokens_stream(const uint8_t* qs, const uint16_t* d,
                               const float* x, float* y, uint32_t rows,
                               uint32_t k, uint32_t n, void* stream);
/* GGUF Q6_K output head projection. */
int nemo_matmul_q6_k(const uint8_t* w, const float* x, float* out,
                     uint32_t rows, uint32_t k, uint32_t n);
/* GGUF Q5_K embedding row gather into the three initial streams. */
int nemo_embed_gather_streams_q5_k(const uint8_t* table, const int32_t* tokens,
                                   float* s0, float* s1, float* s2, uint32_t n,
                                   uint32_t dim);

/* out[r][i] = weight[i] * x[r][i] / sqrt(mean(x[r]^2) + eps). */
int nemo_rms_norm(const float* x, const float* weight, float* out,
                  uint32_t rows, uint32_t n, float eps);

/* LayerNorm over dim 0 with optional weight/bias (both F32). */
int nemo_layer_norm(const float* x, const float* weight, const float* bias,
                    float* out, uint32_t rows, uint32_t n, float eps);

/* out[t][i] = RMSNorm(sum_s read_w[s] * stream_s[t][i], norm_w). */
int nemo_hc_read_norm(const float* s0, const float* s1, const float* s2,
                      const float* read_w, const float* norm_w, float* out,
                      uint32_t n, uint32_t dim, float eps);

/* stream_s[t] = mix_diag[s] * stream_s[t] + write_w[s] * update[t]. */
int nemo_hc_read_norm2(const float* s0, const float* s1, const float* s2,
                       const float* read_w1, const float* norm_w1, float* out1,
                       const float* read_w2, const float* norm_w2, float* out2,
                       uint32_t n, uint32_t dim, float eps);
int nemo_hc_write(float* s0, float* s1, float* s2, const float* mix_diag,
                  const float* write_w, const float* update, uint32_t n,
                  uint32_t dim);
int nemo_hc_write_add(float* s0, float* s1, float* s2, const float* mix_diag,
                      const float* write_w, const float* u, const float* v,
                      uint32_t n, uint32_t dim);
int nemo_hc_write_read_norm(float* s0, float* s1, float* s2,
                            const float* mix_diag, const float* write_w,
                            const float* update, const float* update2,
                            const float* read_w1, const float* norm_w1,
                            float* out1, const float* read_w2,
                            const float* norm_w2, float* out2, uint32_t n,
                            uint32_t dim, float eps);

/* Copy x into three initial streams. */
int nemo_streams_init(const float* x, float* s0, float* s1, float* s2,
                      uint32_t n, uint32_t dim);

/* Embedding gather from BF16 [vocab][dim] into F32 [n][dim] (one or all
 * streams). */
int nemo_embed_gather(const uint16_t* table, const int32_t* tokens, float* out,
                      uint32_t n, uint32_t dim);
int nemo_embed_gather_streams(const uint16_t* table, const int32_t* tokens,
                              float* s0, float* s1, float* s2, uint32_t n,
                              uint32_t dim);
/* Q8_0 embedding row gather into the three initial streams. */
int nemo_embed_gather_streams_q8(const uint8_t* table, const int32_t* tokens,
                                 float* s0, float* s1, float* s2, uint32_t n,
                                 uint32_t dim);

/* Squared ReLU with tanh clamp: relu(limit * tanh(x / limit))^2, in place. */
int nemo_relu_sqr_clamp(float* x, uint64_t count, float limit);

/* In-place dst += src over count floats. */
int nemo_add_inplace(float* dst, const float* src, uint64_t count);

/* Scale in place. */
int nemo_scale_inplace(float* x, uint64_t count, float scale);

/* Pack q [n][q_dim], k [n][k_dim], v [n][v_dim] into [n][channels]. */
int nemo_qkv_pack(const float* q, const float* k, const float* v, float* qkv,
                  uint32_t n);

/* Causal depthwise conv (kernel 4) + SiLU over channels; updates state
 * [kernel-1][channels] (oldest to newest) and writes out [n][channels]. */
int nemo_conv1d_silu_state(const float* qkv, const float* weight, float* state,
                           float* out, uint32_t n, uint32_t channels,
                           uint32_t kernel, float* snapshots,
                           uint64_t snapshot_stride, uint32_t capture_tokens);
/* Fused GDP conv: reads normalized q/k/v directly (no packed qkv buffer). */

int nemo_gdp_prep_fused(const float* q_raw, const float* k_raw,
                        const float* v_raw, const float* conv_weight,
                        float* conv_state, const float* alpha,
                        const float* beta_logits, const float* dt_bias,
                        const float* ssm_a, float* q_buf, float* k_buf,
                        float* v_buf, float* g_buf, float* beta_buf, uint32_t n,
                        float decay_min, int has_decay_min, float* snapshots,
                        uint64_t snapshot_stride, uint32_t capture_tokens);
int nemo_gdp_conv_direct(const float* q, const float* k, const float* v,
                         const float* weight, float* state, float* out,
                         uint32_t n, float* snapshots, uint64_t snapshot_stride,
                         uint32_t capture_tokens);

/* Split convolved q/k/v into normalized prep buffers. */
int nemo_gdp_prep(const float* mixed, const float* alpha,
                  const float* beta_logits, const float* dt_bias,
                  const float* ssm_a, float* q_buf, float* k_buf, float* v_buf,
                  float* g_buf, float* beta_buf, uint32_t n, float decay_min,
                  int has_decay_min);

/* Gated Delta Net recurrence over n tokens for all GDP heads. state is
 * [heads][128][128] F32; out_raw is [n][heads][64] F32. */
int nemo_gdp_recurrence(const float* q_buf, const float* k_buf,
                        const float* v_buf, const float* g_buf,
                        const float* beta_buf, float* state, float* out_raw,
                        uint32_t n, float* snapshots, uint64_t snapshot_stride,
                        uint32_t capture_tokens);

/* out = RMSNorm_per_head(raw * silu(gate), 64) * norm_w. */
int nemo_gdp_gate_epilogue(const float* raw, const float* gate,
                           const float* norm_w, float* out, uint32_t n,
                           float eps);

/* Routed top-k: probs=sigmoid(logits), selection=probs+bias. ids/weights are
 * [n][k]; normalized weights are scaled by route_scale. */
int nemo_route(const float* logits, const float* bias, int32_t* ids,
               float* weights, uint32_t n, uint32_t n_experts, uint32_t k,
               float route_scale, int norm_w);

/* MXFP4 flocked matrix-vector for top-k slots: y[s][r] = W[ids[s]] x_s.
 * sl/per_x slots share one input row of x_slot floats. */
int nemo_mxfp4_gemv_experts(const uint8_t* w, uint64_t expert_bytes,
                            const int32_t* ids, uint32_t slots, const float* x,
                            uint32_t x_slot, uint32_t slots_per_x, float* y,
                            uint32_t m, uint32_t k);

/* Native safetensors MXFP4 experts: packed nibbles (low = even element) in
 * [experts][rows][cols/2] and E8M0 scale bytes in [experts][rows][cols/32]. */
int nemo_mxfp4_gemv_experts_native(const uint8_t* packed, const uint8_t* scales,
                                   uint64_t packed_expert_bytes,
                                   uint64_t scale_expert_bytes,
                                   const int32_t* ids, uint32_t slots,
                                   const float* x, uint32_t x_slot,
                                   uint32_t slots_per_x, float* y, uint32_t m,
                                   uint32_t k);
/* Native-layout MXFP4 experts decoded through a byte-pair table. */
int nemo_mxfp4_gemv_experts_f16(const uint8_t* w, uint64_t expert_bytes,
                                const int32_t* ids, uint32_t slots,
                                const float* x, uint32_t x_slot,
                                uint32_t slots_per_x, float* y, uint32_t m,
                                uint32_t k);
int nemo_mxfp4_gemv_experts_native_f16(
    const uint8_t* packed, const uint8_t* scales, uint64_t packed_expert_bytes,
    uint64_t scale_expert_bytes, const int32_t* ids, uint32_t slots,
    const float* x, uint32_t x_slot, uint32_t slots_per_x, float* y, uint32_t m,
    uint32_t k);
int nemo_mxfp4_experts_wmma_f16(
    const uint8_t* packed, const uint8_t* scales, uint64_t packed_expert_bytes,
    uint64_t scale_expert_bytes, const int32_t* offsets,
    const int32_t* sorted_slots, const int32_t* active_experts,
    const uint32_t* active_count, uint32_t slots, const float* x,
    uint32_t x_slot, uint32_t x_div, float* y, uint32_t m, uint32_t k);

/* Group top-k expert slots by expert: offsets[512], sorted_slots[slots],
 * active_experts and active_count are written on device. */
int nemo_moe_prep_routes(const int32_t* ids, uint32_t slots, uint32_t n_experts,
                         int32_t* offsets, int32_t* sorted_slots,
                         int32_t* active_experts, uint32_t* active_count);

/* Grouped native MXFP4 experts over the sorted slot list. x holds the input
 * row of slot / x_div; token_tile is 1, 2, 4 or 8. */
/* GGUF IQ expert GEMV: type is GGML type 16/17/18 (IQ2_XXS/IQ2_XS/IQ3_XXS). */
int nemo_iq_gemv_experts(int type, const uint8_t* w, uint64_t expert_bytes,
                         const int32_t* ids, uint32_t slots, const float* x,
                         uint32_t x_slot, uint32_t slots_per_x, float* y,
                         uint32_t m, uint32_t k);
/* Grouped GGUF expert GEMV over prep_routes output: reuses each expert's
 * weights across up to four routes per pass. type is 39 (MXFP4) or 16/17/18. */
int nemo_gguf_experts_grouped(int type, const uint8_t* w, uint64_t expert_bytes,
                              const int32_t* offsets,
                              const int32_t* sorted_slots,
                              const int32_t* active_experts,
                              const uint32_t* active_count, uint32_t slots,
                              const float* x, uint32_t x_slot, uint32_t x_div,
                              float* y, uint32_t m, uint32_t k);
/* F16 WMMA prefill for GGUF expert tensors: groups routes per expert and
 * reuses each expert's weights across up to 64 routed tokens per pass.
 * type is 39 (MXFP4) or 16/17/18 (IQ2_XXS/IQ2_XS/IQ3_XXS). */
int nemo_gguf_experts_wmma(int type, const uint8_t* w, uint64_t expert_bytes,
                           const int32_t* offsets, const int32_t* sorted_slots,
                           const int32_t* active_experts,
                           const uint32_t* active_count, uint32_t slots,
                           const float* x, uint32_t x_slot, uint32_t x_div,
                           float* y, uint32_t m, uint32_t k);
int nemo_f32_to_f16_rows(const float* in, uint16_t* out, uint64_t count);
int nemo_f32_to_f16_rows_strided(const float* in, uint16_t* out, uint64_t rows,
                                 uint32_t cols, uint32_t ld);
int nemo_f16_to_f32_rows(const uint16_t* in, float* out, uint64_t count);
int nemo_relu_sqr_clamp_f16(uint16_t* x, uint64_t count, float limit);
int nemo_iq_build_tiles(const int32_t* offsets, const int32_t* active,
                        const uint32_t* active_count, uint32_t* n_tiles,
                        int32_t* tiles, uint32_t tile_slots);
int nemo_iq_experts_gemm(int type, const uint8_t* w, uint64_t expert_bytes,
                         const int32_t* offsets, const int32_t* sorted_slots,
                         const int32_t* tiles, const uint32_t* n_tiles,
                         uint32_t slots, const uint16_t* x, uint32_t x_div,
                         uint16_t* y, uint32_t m, uint32_t k, int relu,
                         uint32_t tile_slots);

int nemo_mxfp4_experts_grouped(
    const uint8_t* packed, const uint8_t* scales, uint64_t packed_expert_bytes,
    uint64_t scale_expert_bytes, const int32_t* offsets,
    const int32_t* sorted_slots, const int32_t* active_experts,
    const uint32_t* active_count, uint32_t slots, const float* x,
    uint32_t x_slot, uint32_t x_div, float* y, uint32_t m, uint32_t k,
    uint32_t rows_per_block, uint32_t token_tile);

/* BF16 WMMA grouped native MXFP4 experts over the sorted slot list, in
 * tiles of 16 slots per expert. x holds the input row of slot / x_div. */
int nemo_mxfp4_experts_wmma(const uint8_t* packed, const uint8_t* scales,
                            uint64_t packed_expert_bytes,
                            uint64_t scale_expert_bytes, const int32_t* offsets,
                            const int32_t* sorted_slots,
                            const int32_t* active_experts,
                            const uint32_t* active_count, uint32_t slots,
                            const float* x, uint32_t x_slot, uint32_t x_div,
                            float* y, uint32_t m, uint32_t k);

/* Element-wise BF16 bit patterns to F32 on the GPU (may read pinned host
 * memory). */
int nemo_bf16_to_f32_rows(const uint16_t* in, float* out, uint64_t count);

/* Weighted sum of k top slots: out[t][d] = sum_j w[t*k+j] down[t*k+j][d]. */
int nemo_moe_reduce(const float* down_slots, const float* weights, float* out,
                    uint32_t n_tokens, uint32_t k, uint32_t width);
int nemo_moe_reduce_f16(const uint16_t* down_slots, const float* weights,
                        float* out, uint32_t n_tokens, uint32_t k,
                        uint32_t width);

/* F16 KV cache stores. k/v are [n][dimlow], cache is [max_ctx][dim]. */
int nemo_kv_store_f16(const float* k, const float* v, uint16_t* k_cache,
                      uint16_t* v_cache, uint32_t pos0, uint32_t n,
                      uint32_t dim);
int nemo_indexer_k_store_f16(const float* ik, uint16_t* cache, uint32_t pos0,
                             uint32_t n, uint32_t dim);

/* Dense causal attention with one KV head. q/out are [n][heads][head_dim]. */
/* F16 matrix-core prefill attention over the contiguous k/v cache arrays,
 * optionally over per-row selected key lists. */
int nemo_attention_prefill(const float* q, const uint16_t* k_cache,
                           const uint16_t* v_cache, float* out, uint32_t pos0,
                           uint32_t n, const int32_t* sel,
                           const uint32_t* count, uint32_t sel_ld);

int nemo_attention_dense(const float* q, const uint16_t* k_cache,
                         const uint16_t* v_cache, float* out, uint32_t pos0,
                         uint32_t n, uint32_t heads, uint32_t head_dim,
                         float scale);

/* Lightning indexer scores for a chunk of tokens, plus top-k selection and
 * sparse causal attention over the selected cells. */
int nemo_indexer_scores(const float* q, const uint16_t* ik_cache,
                        const float* weights, float* scores, uint32_t pos0,
                        uint32_t n, uint32_t stride);
int nemo_indexer_topk(const float* scores, uint32_t pos0, uint32_t n,
                      uint32_t stride, int32_t* indices, uint32_t* counts,
                      uint32_t k);
int nemo_attention_indexed(const float* q, const uint16_t* k_cache,
                           const uint16_t* v_cache, const int32_t* indices,
                           const uint32_t* counts, float* out, uint32_t pos0,
                           uint32_t n, uint32_t heads, uint32_t head_dim,
                           uint32_t k_stride, float scale);

/* Pixtral vision encoder kernels. */
int nemo_vision_im2col(const float* pixels, float* patches, uint32_t height,
                       uint32_t width, uint32_t grid_w, uint32_t grid_h);
int nemo_vision_rope2d(float* q, float* k, uint32_t grid_w, uint32_t tokens,
                       uint32_t heads, uint32_t head_dim);
int nemo_vision_attention(const float* q, const float* k, const float* v,
                          float* out, uint32_t n, uint32_t heads,
                          uint32_t head_dim);
int nemo_vision_gelu_tanh(float* x, uint64_t count);
int nemo_vision_swiglu(float* gate, const float* up, uint64_t count);
int nemo_vision_patch_merge(const float* normed, float* merge_in,
                            uint32_t grid_w, uint32_t tok_w, uint32_t tok_h);

/* Overwrite stream rows where mask[t] != 0 with src[t]. */
int nemo_apply_row_overrides(float* s0, float* s1, float* s2, const float* src,
                             const uint8_t* mask, uint32_t n, uint32_t dim);

/* Copy rows of F32 [n][width] selected by indices (may be null: copy n). */
int nemo_select_rows(const float* x, const int32_t* indices, float* out,
                     uint32_t n, uint32_t width);

/* out[t] = [a[t], b[t]] for two F32 [n][width] matrices. */
int nemo_concat2_rows(const float* a, const float* b, float* out, uint32_t n,
                      uint32_t width);

/* Device-to-host helper used by allocation code: returns the last HIP error
 * string (empty when no error). */
const char* nemo_hip_last_error(void);

#ifdef __cplusplus
}
#endif
