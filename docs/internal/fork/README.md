# GSQ-RCO fork of Gufo

Downstream fork of [gufo-org/gufo](https://github.com/gufo-org/gufo) tuned for AMD Strix Halo unified-memory systems (`gfx1151`, 40 CU, 128 GiB). This fork adds NPU prefill offload, native low-bit expert/head decode, adaptive speculative decoding, and the opt-in `--qwen4-fast` mode.

All measurements below are on **Ryzen AI MAX+ 395 + Radeon 8060S (`gfx1151`)**, ROCm 10.2 / HIP 7.17, `RelWithDebInfo`, model **Plato-v5-Heretic UD-Q4_K_M** unless noted otherwise.

## Models

<!-- BEGIN GENERATED README MODELS -->
| Model | Class | Memory | What it does | Weights license |
| --- | --- | ---: | --- | --- |
| [DeepSeek V4.1 Flash](../../models/deepseek-v4.1-flash.md) | Frontier | 123 GiB | Text and images, experts streamed from SSD | MIT |
| [Qwen3.8 Flash-Next](../../models/qwen3.8-flash-next.md) | Large MoE | 91-96 GiB | Text and images | [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) |
| [NemoChonk Nano 95B-A7B](../../models/nemochonk-nano.md) | Large MoE | 61-70 GiB | Text and images | [Mistral 5 Ecosystem Open Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md); model-as-a-service providers and companies over $1B in revenue need a separate license |
| [Qwen3.8 27B](../../models/qwen3.8-27b.md) | Medium dense | 35-38 GiB | Text and images | Apache 2.0 |
| [Qwen4 35B-A3B](../../models/qwen4-35b-a3b.md) | Medium MoE | 35-39 GiB | Text and images | Apache 2.0 |
| [Inkling 2 Mini](../../models/inkling-2-mini.md) | Medium MoE | 32-34 GiB | Text and images | Apache 2.0 |
| [EmbeddingGemma 2](../../models/embeddinggemma-2.md) | Embedding | 1.1 GiB | Embeddings for text, images, audio and video | Apache 2.0 |
| [Qwen3-Reranker 0.6B](../../models/qwen3-reranker-0.6b.md) | Reranking | 3.0 GiB | Reranking search results | Apache 2.0 |
| [Qwen3-ASR 1.7B](../../models/qwen3-asr.md) | Speech to text | 5.1 GiB | Speech to text | Apache 2.0 |
| [Qwen3-TTS 1.7B](../../models/qwen3-tts.md) | Text to speech | 6.5 GiB | Text to speech and voice cloning | Apache 2.0 |
| Work in progress | Decision | | Typed answers about text and media | |
| [Qwen-Image-2.1](../../models/qwen-image-2.1.md) | Image | 30-35 GiB | Image generation and editing | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE), non-commercial |
| [Qwen-Image-2.1-Turbo](../../models/qwen-image-2.1.md#qwen-image-21-turbo) | Image | 30-35 GiB | Eight-step image generation and editing | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE), non-commercial |
| [MiniMax H3](../../models/minimax-h3.md) | Video | Not measured | Video with sound | [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) |
| [YuE2 3B](../../models/yue2.md) | Music | Not measured | Songs from a style and lyrics | CC BY-NC 4.0, non-commercial |
| Work in progress | 3D | | 3D objects from text or images | |
<!-- END GENERATED README MODELS -->

---

## Fast-mode defaults, packed int2 KV and 20 x 1M memory (2026-12-29)

`--qwen4-fast` defaults to the quality preset with a packed KV cache: all 8
routed experts, exact artifact dense and expert weights (`GUFO_FAST_LOWBIT`
unset or 0), the exact indexer (`GUFO_FAST_INDEX_INT8=0`,
`GUFO_FAST_BLOCK_INT8=0`), Lloyd-Max 2-bit KV rows (136 B per 2x256-wide K or V
row), WHT-128 rotation for K, Q and V with the inverse WHT on the attention
output, an F16 side cache with a 16,384-token sink and 32,768-token recent
window, StrideKV 1 (fresh selection every pass) and a 4,096-token MTP ring.
The side cache keeps every context up to 49,152 tokens on the exact F16 path;
longer contexts keep the sink and recent tokens in F16 and pack the middle in
int2. `GUFO_FAST_KV_BITS=16|8|2` selects F16/int8/int2 (`GUFO_FAST_KV_INT8=0/1`
stays as the compatibility selector), `GUFO_FAST_KV_SIDE_SINK`,
`GUFO_FAST_KV_SIDE_RECENT`, `GUFO_FAST_KV_STRIDE` and
`GUFO_FAST_MTP_WINDOW` override the defaults. The older fast4 campaign below
is still reachable with `GUFO_FAST_EXPERTS=4 GUFO_FAST_DENSE=1
GUFO_FAST_LOWBIT=1`. Exact mode keeps FP16 KV and stride 1 unchanged.

**Quality against exact GPU (full-vocabulary logit dumps; gfx1151):**

| Task (prompt tokens) | Top-1 vs exact | KL mean | KL median | KL p95 |
| --- | ---: | ---: | ---: | ---: |
| All probes <= 49,152 tokens: short factual (215), math (494), JSON (408), Italian (1,662), reasoning (4,560), code (8,137), needle16 (11,378), needle32 (22,735), needle44 early fact (43,840), needle64 (45,532), reasoning 44K (40,980), Italian 44K (43,358), JSON 44K (45,126), math 44K (46,896) | **100.00%** | **0** | **0** | **0** |
| code_44k (57,771) | 95.90% | 0.007455 | 0.001388 | 0.0360 |
| needle64_early (65,158) | 97.93% | 0.003334 | 0.000424 | 0.0165 |
| needle96_mid (98,022) | 95.45% | 0.014535 | 0.003310 | 0.0666 |

Contexts at or below 49,152 tokens take the native side path and are bitwise
identical to exact mode; the 344-token exact/fast logit dump SHA-256 is
`5217c83696e9d9509a80851009064792c95debcabca60fa4bfb874b10bc62de5`, and
`cmp` of the 43,840-token needle44_early exact and fast dumps is byte-exact
(`cmp_exact:0`).

**Old 64-token sink versus the retained 16K sink (same probe corpus):**

| Task (prompt tokens) | 64-token sink top-1 / KL | 16K sink top-1 / KL |
| --- | ---: | ---: |
| reasoning_44k (40,980) | 89.01% / 0.06790 | **100.00% / 0** |
| Italian 44K (43,358) | 95.48% / 0.04503 | **100.00% / 0** |
| needle44_early (43,840) | 95.87% / 0.01603 | **100.00% / 0** (bitwise) |
| needle64 (45,532) | 96.28% / 0.00744 | **100.00% / 0** |
| code_44k (57,771) | 93.72% / 0.02557 | 95.90% / 0.00746 |
| needle64_early (65,158) | 95.87% / 0.01845 | 97.93% / 0.00333 |
| needle96_mid (98,022) | 95.45% / 0.01690 | 95.45% / 0.01454 |

The 8K sink gave reasoning_44k 97.76% / 0.00661 and Italian 44K 98.74% /
0.00669 but did not help code_44k (92.62% / 0.02692); 16K covers every task
up to 46,896 tokens bitwise. A full-context rotated-F16-side diagnostic (no
packed rows) measured 97.09% / 0.01015 on reasoning_44k, 95.36% / 0.00876 on
code_44k and 99.17% / 0.00698 on needle44_early; pure int2 without the side
window measured 86.10% / 0.13878, 89.62% / 0.06661 and 90.50% / 0.06003.
Rotating the basis is necessary: native-basis int2 lowered needle44_early to
95.04% / 0.02826, and a K/Q-rotated V-native variant gave 95.87% / 0.02451
against rotated K/V 95.87% / 0.01603.

**Memory for 20 concurrent speculative sessions at 1,048,576 context
(measured through `Model::Load`/`AnnouncedNeed`, fast mode, including the
0.90 GB vision projector):**

| Config | 20 x 1M session state | Weights + buffers + host | Total | Headroom below 124.94 GiB MemTotal |
| --- | ---: | ---: | ---: | ---: |
| 64-token sink + 32K recent | 84.60 GiB | 25.18 GiB | 109.79 GiB | 15.15 GiB |
| **16K sink + 32K recent (default)** | **90.84 GiB** | **25.18 GiB** | **116.02 GiB** | **8.91 GiB** |

Packed K+V rows cost 2.66 GiB/session; the F16 side cache costs 0.94
GiB/session (18.75 GiB across 20); F16 pooled indexer block keys cost 0.625
GiB/session (12.5 GiB across 20); the 4,096-token MTP ring replaces the
predictor indexer cache (~7 GiB across 20 saved). Each extra 8,192-token side
row set costs 3.10 GiB across 20, so a 49,152-token exact prefix is the
largest practical window on this machine.

**Speed (single-run `gufo bench -p 8192 -n 128`, depth 0, greedy; MTP/DFlash2
depth-0 tokens/s, pp8192 tokens/s):**

| Mode | pp8192 | tg128 | Draft acceptance |
| --- | ---: | ---: | ---: |
| Exact MTP (GPU) | 4141 t/s | 104.21 t/s | 68/120 |
| **Fast MTP (GPU)** | **4131 t/s** | **93.05 t/s** | 60/124 |
| **Fast DFlash2 (GPU)** | **4340 t/s** | **95.73 t/s** | 64/121 |
| Fast AR (GPU) | 4350 t/s | 70.74 t/s | — |
| Fast MTP (NPU prefill) | 4305 t/s | 93.74 t/s | 60/124 |

The 16K sink change did not cost speed: the pre-sink quality default measured
pp8192 4343 t/s and tg128 93.54 t/s, within run noise of 4131/93.05 here
(DFlash2 4546/96.09 then versus 4340/95.73 now). The 5,000 t/s prefill and
200 t/s single-stream targets remain unmet under the exact-weight 8-expert
preset; the legacy faster presets are lower quality.

Verification: fast mode is bitwise identical to exact within the side window;
AR, MTP and DFlash2 produce the same greedy `output_sha256` (`3e5cb0fd…` on
`-p 128 -n 64 --temperature 0`) in both exact and fast modes; GPU fast at
12,351 tokens matches exact GPU (the NPU two-bank prefill probe remains
96.85% top-1 / KL 0.012805 versus exact GPU, its activation-precision cap);
the `qwen4exp` unit/regression suite passes (continuation layout, attention
ops/tree, projection, select, wide verification with fast+int8 index+MTP
window flags, image context, snapshot copy); the vision smoke prompt with
`mmproj-BF16.gguf` answered correctly.

## Historical results — fast4 campaign (2026-12-21)

### Headline performance

| Mode | Prefill pp8192 | Prefill pp16384 | Prefill pp32768 | MTP depth-0 greedy | MTP depth-0 sampled |
|---|---:|---:|---:|---:|---:|
| Exact default | 4211 t/s | 4267 t/s | — | 91.4 t/s | — |
| **`--qwen4-fast` (4 experts)** | **4828 t/s** | **4916 t/s** | **4800 t/s** | **133.7 t/s** | **107.0 t/s** |
| `--qwen4-fast` + `GUFO_FAST_EXPERTS=3` | 4962 t/s | **5088 t/s** | — | 117.5 t/s | — |
| `--qwen4-fast` + `GUFO_FAST_EXPERTS=2` | 4995 t/s* | 5048 t/s* | — | — | — |

\* fast2 measured with `GUFO_NPU_SHEXP=1`. Sampled decode: `--temperature 1 --top-k 20 --top-p 0.95 --seed 0`.

### Prefill scaling

```text
Prefill tokens/s (higher is better)
Exact   pp8192   ██████████████████████           4211
Fast    pp8192   ██████████████████████████       4828
Fast    pp16384  ███████████████████████████      4916
Fast    pp32768  ██████████████████████████       4800
Fast3   pp16384  █████████████████████████████    5088
```

### Decode speed

```text
Depth-0 MTP greedy tokens/s
Exact            ██████████████████                91.4
Fast (Q8 head)   ██████████████████████████       133.7

Depth-0 MTP sampled tokens/s (temp 1, top-k 20, top-p 0.95)
Fast (Q8 head)   █████████████████████            107.0

Long-context depth 32768 tokens/s
Exact DFlash2    ███████████████████████████████  208.6–220.5
Fast MTP         ███████████████████████████████████████████ 329.5
Fast DFlash2     ███████████████████████████████████████████ 326–329
```

### Quality tradeoff

Prefill NLL over 2,888 positions of local documentation text:

| Config | Prefill NLL | ΔNLL | PPL | PPL change | Decode KL* | Top-1* |
|---|---:|---:|---:|---:|---:|---:|
| Exact | 1.338459 | — | 3.8132 | — | — | — |
| Fast6 (`GUFO_FAST_EXPERTS=6`) | 1.350718 | +0.0123 | 3.8602 | +1.2% | — | — |
| **Fast4 (default)** | 1.373215 | +0.0348 | 3.9480 | +3.5% | 0.1117 | 80.7% |
| Fast3 | 1.409955 | +0.0715 | 4.0958 | +7.4% | — | — |
| Fast2 | 1.504467 | +0.1660 | 4.5018 | +18.1% | — | — |

\* Current fast4 with Q8 target head on the 306-position matched decode probe. Replacing the Q8 head with Q4 raised KL to `0.1274` and lowered top-1 to `77.8%`, so fast mode keeps the Q8 head.

```text
Prefill PPL increase vs exact (lower is better)
Exact       ▏                                       0.0%
Fast6       ███                                     1.2%
Fast4       █████████                               3.5%
Fast3       ███████████████████                     7.4%
Fast2       ██████████████████████████████████████ 18.1%
```

### Full exact vs fast4 validation (2026-12-21)

Full campaign: `gufo bench` in-process, the [Strix Halo benchmark suite](https://strix.jreb.nl/) (matched HTTP speed, C2/C4/C8/C16 concurrency, long-context C8, complete-task trials, and KLD v1), HumanEval/GSM8K/MATH-500/MMLU, and real OpenCode tool-use tasks. Fast mode here means the legacy fast4 preset (`--qwen4-fast` with 4 routed experts and Q4_K dense copies, now `GUFO_FAST_EXPERTS=4 GUFO_FAST_DENSE=1`). NPU prefill was enabled (whole two-bank).

**In-process `gufo bench` (NPU on; pp AR / tg MTP, tok/s):**

| Metric | Exact | Fast4 | Δ |
|---|---:|---:|---:|
| pp2048 | 3751 | 4143 | +10.4% |
| pp4096 | 3843 | 4282 | +11.4% |
| pp8192 | 4205 | 4733 | +12.6% |
| pp16384 | 4294 | 4856 | +13.1% |
| pp32768 | 4183 | 4624 | +10.5% |
| pp65536 | 4068 | 4491 | +10.4% |
| AR tg depth 0 | 60.9 | 76.2 | +25.1% |
| AR tg depth 64K | 57.9 | 71.3 | +23.2% |
| MTP tg depth 0 | 91.5 | 133.7 | +46.1% |
| MTP tg depth 4K | 131.7 | 159.1 | +20.8% |
| MTP tg depth 8K | 123.2 | 121.8 | −1.1% |
| MTP tg depth 16K | 162.7 | 198.8 | +22.2% |
| MTP tg depth 32K | 161.9 | 200.7 | +24.0% |
| MTP tg depth 64K | 201.8 | 279.2 | +38.4% |

**Strix matched HTTP speed (3 fresh launches, MTP, tok/s):**

| Fixture | Exact pp | Fast4 pp | Δ pp | Exact tg | Fast4 tg | Δ tg |
|---|---:|---:|---:|---:|---:|---:|
| prose_4k (3669 tok) | 3630 | 4057 | +11.8% | 70.3 | 100.5 | +43.0% |
| code_4k (5079 tok) | 3710 | 4162 | +12.2% | 157.7 | 194.0 | +23.0% |
| prose_32k (31269 tok) | 3686 | 4134 | +12.1% | 105.6 | 109.7 | +3.9% |
| code_32k (43441 tok) | 3845 | 4361 | +13.4% | 92.6 | 99.0 | +7.0% |
| prose_128k (126126 tok) | 3562 | 4041 | +13.4% | 101.4 | 199.9 | +97.2% |
| code_128k (175533 tok) | 3462 | 3922 | +13.3% | 91.4 | 195.2 | +113.6% |

**Strix concurrency (C2/C4/C8/C16, MTP; decode / end-to-end tok/s and median TTFT):**

| Clients | Exact tg | Fast4 tg | Exact e2e | Fast4 e2e | Exact TTFT | Fast4 TTFT |
|---:|---:|---:|---:|---:|---:|---:|
| C2 | 132.4 | 163.5 | 119.0 | 145.4 | 1.39 s | 1.25 s |
| C4 | 158.7 | 196.2 | 148.8 | 182.7 | 2.45 s | 2.16 s |
| C8 | 175.1 | 212.8 | 168.9 | 204.6 | 4.70 s | 4.10 s |
| C16 | 182.5 | 217.5 | 179.2 | 213.3 | 9.49 s | 8.23 s |

**Strix long-context C8 (8× 32,768-token input, natural EOS stop before 2,048 output, MTP):**

| Mode | Completed | Total out tok | Wall | Median TTFT | Aggregate completion tok/s |
|---|---:|---:|---:|---:|---:|
| Exact | 8/8 | 3,136 | 93.6 s | 55.2 s | 33.5 |
| Fast4 | 8/8 | 3,328 | 82.8 s | 48.9 s | 40.2 (+20%) |

**Intelligence and complete-task suite (greedy, reasoning_effort low for code/math, none for MMLU):**

| Suite | Exact | Fast4 | Exact avg task | Fast4 avg task |
|---|---:|---:|---:|---:|
| HumanEval (40) | 38/40 (95.0%) | 34/40 (85.0%) | 1.10 s | 1.34 s |
| GSM8K (50) | 50/50 (100%) | 50/50 (100%) | 0.90 s | 0.88 s |
| MATH-500 (40) | 35/40 (87.5%) | 32/40 (80.0%) | 2.91 s | 3.72 s |
| MMLU (60) | 48/60 (80.0%) | 43/60 (71.7%) | 0.64 s | 0.50 s |
| Strix coding C1 | 3/8 passed | 4/8 passed | 0.49 s median | 0.43 s median |
| Strix coding C8 | 5/8 passed, 2.97 s | 4/8 passed, 2.69 s | 71.4 e2e tok/s | 86.2 e2e tok/s |

Real OpenCode v2.6.6 tool-use tasks (`tools`, `edit`, `mcp`): exact passed all three in 6.0 s / 4.0 s / 5.5 s. Fast4 completed the tasks in 6.0 s / 5.0 s / 15.5 s; only `mcp` passed the strict recorder validation on the first pass because the client reset its first-turn connection on `tools` and `edit` (`tools` passed on retry; `edit` left the correct file but hit the same proxy reset).

**Quality vs exact (large matched probes):**

| Probe | Exact | Fast4 |
|---|---:|---:|
| Exact-vs-fast4 KL, 18,852 positions (20 windows, top-128 + tail) | 0 (control) | 0.1976 mean, 0.0806 median, 0.7566 p95 |
| Top-1 agreement on same 18,852 positions | 100% | 81.58% |
| NLL / PPL on same positions | 1.9419 / 6.97 | 2.0311 / 7.62 |
| Strix KLD v1, 1,179 canonical positions (symmetric top-20) | 0.2186, top-1 75.06% | 0.5976, top-1 61.07% |
| Strix decided flips (teacher lp1−lp2 ≥2 nats) | 17/368 (4.62%) | 50/368 (13.59%) |

Fast4 is a clear throughput win across prefill, single-stream decode, long context and concurrency, with a measurable quality cost that is larger on the broad 18.8K-position and Strix KLD probes than on the smaller local NLL probe; use exact mode when quality is critical.

### Served chat measurements

Short-prompt fast-mode request (37 prompt tokens, 128 generated, temp 1): **104.5 t/s decode**, 43.6% acceptance. Longer fast-mode chat requests measured ~**129 t/s** decode; long uncached prompts (~80k new tokens) prefilled at ~**3931 t/s** over HTTP.

---

## Fast mode (`--qwen4-fast`)

Opt-in flag; exact behavior is unchanged when omitted.

What it enables by default (quality preset with compressed KV):
- All routed experts from the artifact (currently 8 for Qwen4; no routing loss)
- Exact artifact dense weights (the optional Q4_K/Q6_K dense decode copy is off by default)
- Exact routed-expert gate/up/down weights; `GUFO_FAST_LOWBIT=1` opts into the lossy Q4_K gate/up experiment
- Tuned MTP greedy/sampled gates (`0.50`) and the full Q8 output head
- Lloyd-Max 2-bit KV rows (136 B per 2×256 K or V row) with WHT-128 rotation, exact indexer, F16 side cache (16K sink + 32K recent), StrideKV 1 and a 4,096-token MTP ring

Tuning:
- `GUFO_FAST_EXPERTS=N` — routed experts per token (default: artifact count, 8; set 4 with `GUFO_FAST_DENSE=1` for the legacy fast4 speed preset; 3/2 lower quality further)
- `GUFO_FAST_DENSE=1` — enable Q4_K dense decode copies (`GUFO_FAST_DENSE_TYPE=Q6_K` selects Q6_K; `_INCLUDE`/`_EXCLUDE` filter tensor names); off by default for quality and lower RAM
- `GUFO_FAST_LOWBIT=1` — opt into lossy Q4_K routed gate/up (default off: exact expert weights; `GUFO_FAST_LOWBIT_DOWN=1` additionally requantizes down)
- `GUFO_FAST_KV_BITS=16|8|2` — choose F16, int8 or packed int2 KV rows (default 2); `GUFO_FAST_KV_INT8=0/1` selects F16/int8 when BITS is unset
- `GUFO_FAST_KV_STRIDE=N` — StrideKV reuse cadence for narrow decode (default 1: refresh every pass; >1 reuses masks)
- `GUFO_FAST_KV_SIDE_SINK=N` / `GUFO_FAST_KV_SIDE_RECENT=N` — F16 side window (default 16,384 sink + 32,768 recent; recent must be a power of two; 0 disables side rows)
- `GUFO_FAST_INDEX_INT8=1` / `GUFO_FAST_BLOCK_INT8=1` — opt-in int8 raw/block indexer compression (default both 0: exact indexer)
- `GUFO_FAST_MTP_WINDOW=N` — predictor ring window (default 4,096; 0 restores the full predictor cache)
- `GUFO_FAST_SPARSE_TOPK=N` — override the sparse selection token budget (must be a multiple of compress ratio 4)
- NPU whole-projection two-bank prefill is on by default when the NPU designs are found beside the binary (or `GUFO_NPU_DIR=tools/npu` names them); `GUFO_NPU_DIR=` or `GUFO_NPU_WHOLE=0` keeps prefill on the GPU, `GUFO_TWO_BANK=0` uses the slower, lower-KL one-bank path, and `GUFO_NPU_SHEXP=1` enables optional shared-expert NPU offload

`--qwen4-fast` replaces the earlier `--qwen4-lowbit-dense` option, which has been removed.

---

## Quick start

- **Recommended model:** [Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF) — **UD-Q4_K_M** (both shards) + `mmproj-BF16.gguf`
- **NemoChonk uncensored model:** [8-momo-8/nemochonk-mx4i-uncensored](https://huggingface.co/8-momo-8/nemochonk-mx4i-uncensored)
- **Alternate model:** [Chameleon GSQ](https://huggingface.co/8-momo-8/chameleon)
- **Branch:** `gsq-rco-iq3`
- **Detailed docs:** [`docs/internal/models/qwen4-35b-a3b/`](../models/qwen4-35b-a3b/) · [`docs/internal/models/qwen4-35b-a3b/chameleon-speed-results.md`](../models/qwen4-35b-a3b/chameleon-speed-results.md)

### Build from source

```sh
git clone https://github.com/8-momo-8/GSQ-RCO-fork.git
cd GSQ-RCO-fork && git checkout gsq-rco-iq3

# GPU only
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_HIP_COMPILER=/usr/bin/clang++ \
  -DGPU_TARGETS=gfx1151 -DGUFO_ENABLE_NPU=OFF
ninja -C build/release gufo

# + NPU prefill (needs XRT)
cmake -S . -B build/npu-port -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_HIP_COMPILER=/usr/bin/clang++ \
  -DGPU_TARGETS=gfx1151 -DGUFO_ENABLE_NPU=ON \
  -DGUFO_XRT_INCLUDE_DIR=/usr/include \
  -DGUFO_XRT_LIB_DIR=<dir with libxrt_coreutil.so.2>
make -C build/npu-port gufo -j16

```

### Run fast mode

```sh
cd GSQ-RCO-fork/build/npu-port
# Optional: designs are found beside the binary; GUFO_NPU_DIR= disables NPU.
# export GUFO_NPU_DIR=$PWD/../tools/npu

./gufo serve llm \
  -m /path/to/Qwen4-35B-A3B-Plato-v5-Heretic-UD-Q4_K_M-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --speculative mtp \
  --qwen4-fast \
  --reasoning-effort xhigh \
  --cache-disk ./cache \
  --cache-disk-bytes 100000000000 \
  -j 4 -i 127.0.0.1 -p 8089 \
  --served-model-name PLATO-Q4
```

The default fast mode keeps all 8 routed experts, exact dense and expert
weights, exact indexer, packed int2 KV with a 16K+32K F16 side window and a
4K MTP ring on the GPU path, with NPU whole-projection two-bank prefill on by
default when the designs are found beside the binary. Set `GUFO_NPU_DIR=` or
`GUFO_NPU_WHOLE=0` for GPU-only prefill, `GUFO_FAST_KV_BITS=16` for
uncompressed F16 KV (lower capacity/higher precision on packed tokens),
`GUFO_FAST_EXPERTS=4 GUFO_FAST_DENSE=1` for legacy fast4, or
`GUFO_FAST_EXPERTS=3` to trade quality for prefill speed. Omit `--qwen4-fast`
for exact/default behavior.

---

## Features

- **NPU prefill offload:** whole `ssm_in` / `attn_qkv` XDNA projections and automatic two-bank prefill on by default when the designs are found beside the binary (`GUFO_NPU_DIR=` or `GUFO_NPU_WHOLE=0` opts out, `GUFO_TWO_BANK=0` uses one-bank)
- **Fast mode:** exact dense/expert weights, exact indexer, packed int2 KV with 16K+32K F16 side window, 4K MTP ring, tuned MTP gates, Q8 head retained; bitwise exact ≤49K tokens
- **Speculative decoding:** MTP (built-in or sidecar), DFlash2 GGUF and native `.pack` drafters, adaptive width/cost policy, prompt lookup
- **GSQ-RCO quantization:** IQ3_XXS / IQ3_S / IQ4_XS experts, native IQ4_XS/Q4_K decode copies, stacked dense linear projections
- **Serving:** component/RAM/disk cache, long-context checkpoints, reasoning-loop guard, text and vision inputs
- **Quality tooling:** `qwen4_35b_a3b_gpu_probe` with NLL, KL, logit dumps, MTP/DFlash audits, prefill validation

---

## Test system

- Ryzen AI MAX+ 395 (16 cores / 32 threads), Radeon 8060S (`gfx1151`, 40 CU, 128 GiB unified), XDNA2 NPU
- Linux 7.3.8-1-cachyos, ROCm 10.2.0 / HIP 7.17.0
- GCC 16.2.1 host + clang 23.1.5 HIP, CMake/Ninja, `RelWithDebInfo`

---

## Historical results

- **2026-12-17 — release `.8`:** Plato UD-Q4_K_M NPU two-bank pp8192 `4042 t/s` AR / `60.9 t/s` decode, MTP `3848/99.4`, DFlash2 `4019/91.5`; DFlash2 @32K depth `3274–3277 t/s` prefill / `208.6–220.5 t/s` decode. Fast-mode results above supersede in-process decode numbers.
- **2026-12-15 — Chameleon GSQ:** HumanEval `160/164`, Frontier `19/19`, LCB-25 `13/25`; served warm decode ~`85–193 t/s` depending workload. See [`docs/internal/models/qwen4-35b-a3b/chameleon-speed-results.md`](../models/qwen4-35b-a3b/chameleon-speed-results.md).
- Earlier release and experiment notes: [`docs/internal/models/qwen4-35b-a3b/`](../models/qwen4-35b-a3b/).

## Known limitations

- Fast mode is lossy only beyond its 49,152-token side window: contexts up to 49,152 tokens are bitwise identical to exact, while packed int2 rows beyond it measured 95.90% / KL 0.00746 (code at 57,771 tokens), 97.93% / KL 0.00333 (needle early at 65,158) and 95.45% / KL 0.01454 (needle mid at 98,022). Arbitrary 1M-context retrieval at 98+ top-1 does not fit 128 GiB with 20 sessions: the 100 GiB of 4-bit KV alone plus weights, vision and index state exceeds the machine, and int2 is the memory ceiling. Raising the side window by 8K tokens costs 3.1 GiB across 20 sessions. `GUFO_FAST_EXPERTS=3/2` lowers quality further; NPU two-bank prefill remains capped near 96.85% top-1 versus GPU exact from activation precision.
- NPU two-bank prefill uses block-float activations and differs from GPU exact logits (96.85% top-1 on a 12,351-token probe); `GUFO_TWO_BANK=0` or GPU-only prefill gives stricter parity.
- Depth-0 sampled decode remains ~107 t/s in-process (~105 served on short prompts), below the 200 t/s target; ~329 t/s is reached only at depth 32k with lookup/DFlash-style working sets.
- Two-bank NPU prefill uses block-float activations and can differ slightly from GPU-only logits; use `GUFO_TWO_BANK=0` for strict GPU parity.
- Cold n-gram table reads are storage-IOPS bound; warm page cache is needed for headline prefill rates on large tables.
- Q8_K_XL GGUF gives better baseline quality but is ~25% slower decode and ~10–15% slower prefill than Q4_K_M; fast mode's dense requantization erases much of Q8's decode quality advantage.
