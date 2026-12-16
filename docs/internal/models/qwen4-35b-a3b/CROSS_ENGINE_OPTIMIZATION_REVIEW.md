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

## Fresh Strix Halo cross-check (December 2026)

Two Strix-focused llama.cpp forks provide more useful comparison data than
generic GPU kernel libraries. Their results are not directly comparable to
this engine: they use Vulkan or different ROCm builds, quantizations, and
models. Treat each as a candidate implementation to profile, not a promised
speedup.

| Candidate | Reported evidence | Status here / next action |
| --- | --- | --- |
| Grouped decode matvecs | `halo-box/strix-llama.cpp` batches projections that reuse the same activation (for example gate/up pairs) into one launch. | We already have paired expert gate/up and fused decode mixing, but not every projection pair is grouped. Profile per-token launches and memory traffic; prioritize only a pair that appears in the trace. |
| Fused MoE decode | The same fork fuses routing, weighted expert reduction, and the shared-expert gate on gfx1151. | Our expert dispatch and decode mixer already fuse parts of this path. Compare kernel boundaries and whether the shared branch causes a synchronization or extra activation read before attempting a larger fusion. |
| Fused GDN decode | The fork fuses convolution, norm, gate, recurrence, and state copy for decode. | This engine already has `GdnDecodeFusedKernel`; compare its stage boundaries and register/occupancy behavior, rather than porting the feature wholesale. |
| Adaptive speculative draft size | A Strix-focused fork reports adaptive DFlash2/MTP draft sizing; its Qwen3.8 dense DFlash2 example rises from 14.0 to 65.6 tok/s with a ROCmFPx FP4 sidecar, while its MoE MTP case is at parity with upstream. | This fork already adapts verification width and draft length. The remaining opportunity is a tree verifier that can recover alternate candidates, not another independent confidence threshold. Keep draft-format quantization separate from decoder scheduling when attributing any gain. |
| RDNA3.5 Vulkan prefill kernels | A separate 8060S Vulkan fork reports +5–13% stock-K prefill in tested Qwen models, with generation within roughly 1.5% of upstream. It also reports long-context QSA/indexer work, but that is for a different model and its sparse-attention runtime. | Our measured 35B-A3B profile says the indexer is about 0.1% of decode kernel time, so that QSA path is not a decode target here. Vulkan prefill is worth a controlled backend comparison only if this engine's custom kernels can run on that backend. |
| XDNA2 multi-column NPU | An independent NPU backend reports 35–51% prefill improvement over its one-column NPU configuration, but its own table shows Vulkan far faster for the 8B case and NPU decode at 0.65–1.40 tok/s. | Our NPU already partitions prefill work across available columns and its whole-projection route is gated by local measurements. The external result supports keeping the NPU on sufficiently large prefill work, not routing decode or small prompts to it. |

The practical order is therefore: finish exact tree verification; then profile
whether any ungrouped decode projection pair or MoE reduction remains material;
then run a paired Vulkan-versus-HIP prefill test if the same model and kernel
path are available on both. Do not spend time on generic AITER activation,
NPU decode, or QSA/indexer rewrites without evidence from this model's trace.

## Loom prefill diagnosis

The local Ciru MASTERCLASS/Loom package is a useful same-SoC reference, but
its results are not a pure backend A/B: its Qwen4 weights are repacked and
calibrated into Wave32 G4/G3 layouts. Its reported 0-ULP claim is speculative
output parity against its own AR path, not bit-identical quantization versus
the original BF16 checkpoint. The package reports 94.01% top-1 agreement and
mean KL 0.0494 against BF16 for its earlier tested release.

| Loom choice | Evidence / comparison | What to test in qwen4exp |
| --- | --- | --- |
| Larger prefill chunks and shape specialization | Loom's `vision-dflash-1m-c8` uses 16,384-token chunks. Its `wide_prefill_capacity=4096` flips on `wide_stage` for a long prefill; that recording is constrained to one span and at least 128 rows, allowing compile-time removal of multi-span and small-row routes. Its context sweep reports about 3.75–3.99k tok/s from 2K through 16K rows. qwen4exp's recorded baseline prefers 4,096-token GGUF chunks, can take an isolated wide pass up to 14,208 rows, and has an NPU two-bank path from 8,192 rows. | Compare 4K, 8K, and 14K chunks for the same model, cold prompt, cache state, and concurrency. The fork already measured 32,640-row chunks as no faster and much larger in scratch memory, so the useful Loom idea is a single-span/large-row specialized recording as well as a wider chunk. |
| G4/G3 Wave32 matrix layouts | Loom's custom G4/G3 tensors are packed for its gfx1151 Wave32 WMMA kernels. Its projection path publishes F16 activation rows directly and fuses QKV projection with convolution; the wide path overlaps Z projection with GDN scan work. | The closest port is a same-weight/shape matrix-kernel comparison, not a wholesale Loom program port. Current HIP routes already have F16 WMMA and a fused QKV/GDN prefill kernel, so first profile weight decode, activation conversion, and idle gaps in those paths. |
| Chunked GDN | Loom uses `gdn_chunk_card` and `gdn_recur_window`, with fused convolution and concurrent Z projection. The package credits this chunked GDN path and 16K prefill tuning for its ~3.9k tok/s band. | This fork already has `GdnPrefillKernel`, fused QKV projection/convolution, and launches Z projection on a side stream while the main stream computes convolution, alpha/beta, and recurrence. Prior WY chunking and row-split rewrites regressed here. Compare per-stage timings on matched 8K/16K prompts; the remaining candidate is Loom's wide-stage shape specialization and scan scheduling, not basic Z overlap. |
| Routed-expert prefill | Loom dispatches a dedicated F16 prefill route above 64 rows: grouped gate/up with SwiGLU, then routed down, using prebuilt expert task records and compacted token rows. The kernel supports the package's Q4_K/Q5_K expert tensors and a separate route for smaller row counts. | qwen4exp already compacts expert rows, pairs gate/up for IQ3, and has wide routes for Q4_K/Q5_K/Q8_0. A Loom-style 128-slot IQ3 gate/up tile was tested on the current GGUF with NPU two-bank prefill: 3327 vs 3498 tok/s at pp8192 (−4.9%) despite passing a 256-token logit check, so it was reverted. Keep the 64-slot IQ3 route. The current-layout IQ3 decode and WMMA scheduling remain the kernel-level target; a packed-format port would change the model artifact. |
| NPU use | Loom's current native package runs the ~3.9k tok/s prefill on GPU. Its NPU port note says provider/device plumbing exists but its GPU Wave32 kernels do not lower to XDNA AIE2P. | The speed report is not evidence that Loom is using the NPU. qwen4exp's measured NPU prefill wins remain a separate GPU+NPU route. |

The strongest follow-up is a stage-by-stage paired profile at 8K and 16K
between qwen4exp's Q4_K route and the Loom package on the same host. The
recorded 4,357/4,627 tok/s Loom rows versus qwen4exp's 3,706/3,760 rows show a
gap worth investigating, but the model packages use different packed weight
layouts and calibrations, so those totals do not identify which kernel caused
it. Inspect GDN, expert gate/up and down, dense projections, and per-chunk
setup separately before porting code. Re-test single-span specialization
first: unlike the 16K chunk itself, it can alter many dispatches without
increasing the scratch arena beyond the current 14,208-row pass.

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
- [Strix-Halo/strix-llama.cpp](https://github.com/Strix-Halo/strix-llama.cpp)
- [halo-box/strix-llama.cpp](https://github.com/halo-box/strix-llama.cpp)
- [Qwen3.8 Strix Halo Vulkan fork discussion](https://github.com/ggml-org/llama.cpp/discussions/30282)
- [AMD Quark Qwen3.6-35B-A3B Strix Halo report](https://rocm.blogs.amd.com/artificial-intelligence/quark-strix-halo/README.html)
- [OllamaAMDNPU XDNA2 backend](https://github.com/Ian-Pratt/OllamaAMDNPU)
