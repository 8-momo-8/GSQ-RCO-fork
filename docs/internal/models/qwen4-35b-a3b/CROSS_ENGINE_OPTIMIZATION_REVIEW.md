# Cross-engine optimization review

Research snapshot: December 14, 2026. Scope: vLLM, SGLang/SpecForge,
TensorRT-LLM, llama.cpp, AMD AITER, and the Qwen4-specific qwen4_fast engine.
The goal is to transfer useful algorithms and tuning methods, not CUDA kernels
or hardware-specific benchmark claims.

## Shortlist for this fork

| Rank | Technique | What other engines do | Fit here | Main cost / caveat |
| --- | --- | --- | --- | --- |
| 1 | Verify a DFlash2 candidate tree, not only one chain | qwen4_fast's DDTree and SGLang DFlash2 selectors retain alternative candidates and verify branches together. | The drafter already returns a top-16 transition lattice; the target currently verifies one greedy chain with `kMaxDraft=7`. Recovering a later correct branch can raise accepted tokens per target pass. | High implementation cost. Tree attention needs branch-private K/V; GDN and PLE state need branch ancestry. Start greedy, then graft exact prompt lookup candidates. |
| 2 | Shape-routed kernel alternatives | vLLM's AMD kernel routes replace an operator chain only for explicitly measured model shapes and row counts; stock code handles everything else. | This matches the fork's custom HIP engine and its existing shape-specific kernels. Add routes only for measured bottlenecks such as QKV projection, MoE down, and indexer. | Requires reproducible per-shape microbenchmarks and correctness parity; a route can win at one row count and lose at another. |
| 3 | Try AMD AITER on gfx1151 as a reference/backend | AITER now lists gfx1151 as experimental and supplies GEMM, fused MoE, attention, RMSNorm, RoPE, and cache operators. | Use it to compare operator families and dispatch choices; it may be a useful backend for supported dense/F16 paths or a source for RDNA HIP/Triton implementations. | It is not a drop-in replacement for this engine's IQ3 expert format or Qwen4 GDN pipeline. Validate exact shape/quant support first. |
| 4 | Adaptive draft depth and candidate-source routing | llama.cpp exposes adaptive DFlash length plus ngram-mod/map-k lookup drafters; vLLM recommends workload-tuned speculators and adaptive verification. | Existing prompt lookup and opt-in SAM already help repeated/code workloads. Choose DFlash vs lookup per request/step based on measured expected accepted tokens divided by proposal/verify time. | Avoid blindly stacking every lookup table: searches cost CPU time and repetitive workloads can already saturate acceptance. |
| 5 | Overlap scheduling and graph the multi-request path | SGLang Spec V2 overlaps draft/verify/scheduling; vLLM uses graphs and continuous batching; TensorRT-LLM captures graph variants by sampling mode. | The single-session forward and DFlash proposal already use HIP graphs. Remaining graph gaps are batch/wide paths; overlap matters most when serving concurrent users. | Lower value for the current single-stream benchmark; must preserve request isolation and sampled semantics. |
| 6 | Native support for the supplied Q4_0 DFlash pack | Other engines load drafter formats directly and dispatch kernels by native quant type. | Implemented: the bundled `.pack` is memory-mapped and its Q4_0 tensors run through native GEMV and selector dequant, without rewriting the weight bytes. | Strix results with 16-wave decode: depth 0 is 2.6% faster than Q4_K_M; at depth 8192 it is ~1.3% slower and DFlash-only acceptance is 69.2% vs 73.1%. Keep both selectable. |

## Evidence from the fork

- The current DFlash2 bench's 97.0% aggregate includes prompt lookup. On the
  latest Strix Halo run, DFlash2 itself accepted 73.1% (19/26) at depth 8192.
  The qwen4_fast README's target-weight top-1 agreement number is a different
  metric and cannot be compared to draft acceptance.
- The fork already has single-session HIP graph capture for decode/verify and
  DFlash proposal graphs. Extending capture indiscriminately is unlikely to
  beat tree verification: the profiled single-session GPU was busy 90.7%, with
  diffuse launch gaps totaling 9.3%; sampled cycles also wait on proposal
  synchronization and host acceptance.
- Decode PMC showed no hot kernel was VALU-saturated. Prior unroll, `__ldg`,
  wave-count, and fused-kernel experiments were mostly flat or slower. Better
  targets are algorithms, accepted tokens per target pass, and exact-shape
  dispatch rather than another generic micro-tweak.
- For prefill, the profile points to MoE down, QKV projection, GDN scan, and
  the indexer. A different engine's attention kernel only matters if it
  supports this model's GDN/full-attention mix and this quantization.

## Engine notes

### qwen4_fast and SGLang / SpecForge

The most direct algorithm transfer is tree verification. qwen4_fast uses
DFlash2's candidate selector to build a bounded tree; SGLang exposes DFlash2
selection and its newer speculative worker paths. SGLang's tree execution
combines graph-captured target verification with branch-aware attention and
commits only the accepted KV path. That last part is essential: merely
building a better host-side tree does not accelerate the target.

Links: [qwen4_fast](https://github.com/chenwainuo/qwen4_fast),
[SGLang DFlash2](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/concepts/DFlash2.md),
[SGLang DFlash worker](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/dflash_worker_v2.py).

### llama.cpp

Its speculative interface includes DFlash with adaptive draft length and
several exact-match lookup modes (`ngram-mod`, `ngram-map-k4v`). These can
complement a neural drafter on code-edit and copy-heavy traffic. The useful
transfer is source selection and adaptive depth driven by observed match/accept
rates, with lookup skipped when the search cost exceeds its expected saved
target work. The fork already has prompt lookup and an opt-in SAM fallback, so
the next experiment should compare a map-k4v style index against those paths,
not stack every method by default.

Link: [llama.cpp speculative decoding](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md).

### vLLM and TensorRT-LLM

vLLM's AMD guide describes fused MoE, skinny GEMM, padded weight layouts, KV
layout choices by concurrency, and explicit attention backend selection. Its
model-specific AMD routes replace fused chains only over measured row ranges
and retain a stock fallback. That is a good tuning discipline for this fork.
TensorRT-LLM keeps speculative logits, candidate selection, acceptance, and
draft generation inside the engine and captures graph variants for distinct
sampling modes. The fork already captures the single-request path; matching
that work for multi-request batches is the relevant part.

Links: [vLLM AMD optimization guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/vllm-v1-optimization.html),
[vLLM AMD kernel routes](https://docs.vllm.ai/en/latest/features/amd_kernels/),
[TensorRT-LLM speculative decoding](https://nvidia.github.io/TensorRT-LLM/advanced/speculative-decoding.html).

### AMD AITER

AITER's current support table labels gfx1151 experimental, but says many HIP,
Triton, and FlyDSL operators run on RDNA while some CK/assembly paths remain
CDNA-only. This makes AITER worth an external same-model comparison and a
source of design ideas, not a kernel library we can assume will serve this
model unchanged. In particular, keep the target's IQ3 MoE and Qwen4 recurrent
state paths in the comparison; a faster dense GEMM alone may not move decode.

Link: [ROCm AITER](https://github.com/ROCm/aiter).

## Recommended implementation order

1. Make tree verification the main generation project. Finish the branch-safe
   KV layout, prove greedy outputs against AR, then measure accepted tokens
   per target call and wall-clock tok/s on code, prose, and repetitive suites.
2. Tune the new direct Q4_0 reader/GEMV on the supplied `.pack`; compare
   acceptance and end-to-end speed against Q4_K_M on the same requests. Keep
   the pack path available without making it the default until it wins.
3. Use an operator/row-count dispatch matrix to compare current HIP kernels
   with AITER-inspired alternatives for MoE, skinny GEMM, norm, and attention.
   Keep only routes that win end-to-end and pass output checks.
4. Add adaptive proposal-source/depth selection after logging per-request
   proposal latency, DFlash-only acceptance, lookup acceptance, and verify
   latency. Do not select a policy from aggregate acceptance alone.
5. Add graph capture/overlap for batch and wide-copy paths if concurrent
   serving benchmarks show scheduler or launch overhead. Single-session
   profiling does not justify prioritizing it ahead of items 1–3.

## Sources

- [vLLM speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/)
- [AMD ROCm vLLM optimization](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/vllm-v1-optimization.html)
- [ROCm AITER](https://github.com/ROCm/aiter)
- [SGLang DFlash2 worker](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/dflash_worker_v2.py)
- [TensorRT-LLM speculative decoding](https://nvidia.github.io/TensorRT-LLM/advanced/speculative-decoding.html)
- [llama.cpp speculative decoding](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
- [qwen4_fast](https://github.com/chenwainuo/qwen4_fast)
