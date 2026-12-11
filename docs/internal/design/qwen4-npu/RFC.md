# RFC: Qwen4-35B-A3B decode on the NPU

Status: draft, December 2026. Owner: mo. No hardware dependency until the
device-test phase; IRON builds in `nix develop`.

## Context

The Ciru card (Qwen4-35B-A3B, 40 hybrid blocks, id24 trunk) decodes on the GPU
through the Loom backend: AR 79.46 tok/s, receipt-protocol pooled 167.5 steady
and 183.23 best on this host (BENCHMARKS.md). The NPU runtime ships with four
IRON designs (`q8gemm`, `bfpgemm`, `qwen3dec`, `qwen3pre`) and opens on this
board through the matched XRT 2.26 pair, but nothing covers qwen4: the qwen4
engines contain no NPU references and the card keeps the NPU idle.

`Qwen3Decoder` is the template: one program, a phase interpreter on all 32
cores, host-packed Q8_0 weight records, dispatch-time scalars, and a model-side
runtime that calls `Start`/`Wait` per token (`qwen3_asr/npu/runtime.cpp`).
This RFC designs the qwen4 analogue, `qwen4dec`.

## Problem

Make one decode token of Qwen4-35B-A3B runnable as NPU dispatches, with the
existing engine supplying prefill, the drafter, PLE and sampling.

Constraints measured on Strix Halo (npu.md) and the card:

| Constraint | Value | Consequence |
| --- | --- | --- |
| Shared LPDDR5x bandwidth | 256 GB/s spec; GPU decode pulls ~189 | NPU cannot raise the ceiling, only fill gaps |
| NPU streaming (qwen3dec) | ~63 GB/s effective (1.9 GB / 30 ms) | 1.5 GB/token ⇒ ~24 ms NPU floor |
| Buffer descriptors | int32 offsets, < 2 GiB each | 34 GB of Q8_0 experts ⇒ many W buffers |
| Dispatch overhead | ~90 µs + host work | 40 dispatches/token ⇒ ~4-6 ms tax |
| Context switch | 2-3 ms | One xclbin serves the whole token |
| Trunk | 18.9 GB (experts ~90%); PLE 11.5 GB NVMe-resident | Experts dominate residency |

Geometry (`kQwen4_35B_A3BGeometry{40, 2048, 256, 16, 32, 256, 8, 512, 128}`):
hidden 2048, 40 blocks (30 GDN `recurrent_layers`, 10 full attention at
interval 4, kv_heads 2 × head_dim 256), MoE 256 experts top-8 ffn 512 plus a
gated shared expert, hyper-connections (4 streams, low-rank 256), PLE at layer
1 only, vocab head 248320 (Q6_K), rope neox 64 dims, qk norm.

Budget math per decode token (active weights, GSQ file): experts 8/256 ⇒
~983 M params, qkv_gate 40 × 25 M, attention/GDN dense ~450 M, head 508 M ⇒
~3 B params ≈ 1.2-1.6 GB depending on the pack. S arena at 32,768 context:
KV 676 MB + GDN state 64.5 MB + blocks/HC/logits ~100 MB ≈ 0.85 GB (< 2 GiB).
1 M context needs 20.6 GB of KV — out of scope for v1 (GPU keeps long
sessions; the receipt workloads are ≤ 20k).

## Measurement gate (run December 10, 2026, this host)

Two gates, in order of how much they constrain the design.

### Gate 1 — GPU↔NPU sharing (`npu_gpu_visibility.hip`, new test)

A HIP kernel dereferencing a mapped `xrt::bo` faults in both memory groups
(`host_only`, `cacheable`) with and without prefetch/advise; the copy engines
do move rows, at **14 GB/s bo→gpu and 28 GB/s gpu→bo** in 16 MB bursts. So
there is no zero-copy row sharing: a hybrid stage pays the copy engines for
every row it moves. The scan's rows are ~96 MB per GDN layer per pass
(qn/kn 32 + conv_out v-slice 32 + raw 32), i.e. ~2.9 GB per prefill pass —
viable only pipelined under the compute-bound GPU phases (sub-chunks: GPU
in-proj ∥ copy-engine ∥ NPU scan), not on the strictly-sequential decode
chain, where 30 × ~90-140 µs dispatches land inside a 12.6 ms token.

### Gate 2 — NPU compute rates (`npu_device_test bench`, new mode)

Single Q8Gemm jobs sit on a ~140 µs overhead floor (the 256×2048 router costs
the same as an 8×-bigger down projection); even a 538 MB head job streams at
45 GB/s; 24 batched expert jobs run at 13.8 GB/s. The fused phase interpreter
is the better instrument — qwen3dec streams ~1.9 GB per 30 ms token =
**63 GB/s** on this platform. A qwen4 token is ~1.6 GB (id24) to ~3.1 GB
(Q8_0), so a monolithic NPU decode floor is ~25-50 ms ⇒ **~20-40 tok/s AR
against the GPU engine's 79.46**.

### The scan-rate arithmetic (resolved by build, December 10)

PERF.md ranks the GatedDeltaNet scan #1: 70 ms/pass at 2.7 TFLOPS = 5% of
peak — one head per 256-thread block, serial token loop, xor-shuffle
reductions. Two answers were tried:

- **The NPU arithmetic**: ~192 GFLOP per pass over 32 cores with a handful
  of f32 lanes each ⇒ ~96 ms at a generous 16 lanes × 2 × 2 GHz, ~750 ms at
  4 — matching the GPU's 70 ms would need ~2.7 TFLOP/s from cores. The
  5%-of-peak headroom is lane count, not scheduling.
- **The GPU row split** (`GUFO_GDN_ROW_GROUPS=2`, built and measured):
  pp2048 3177–3181 against 3282–3300 fused; the scan region grows
  2.04 → 2.87 ms/layer because every split block re-stages the same
  q/k/v/z windows and two blocks per head gain no concurrent residency.
  Even a free epilogue would not recover it.

Both routes say the same thing: **the spread is not capturable by giving
each unit less work.** The scan stays fused, one head per block, and the
headroom either waits for a kernel that changes the recurrence's shape or
belongs to the other ranked items (MoE down, QKV fusion, indexer, combines).

## Architecture

Three candidates were weighed:

- **A. Monolithic (qwen3dec pattern, one dispatch per token).** Blocked by a
  circularity: block l's expert offsets need block l's routing, which the
  dispatch itself computes. Workable only with core-side indirect gather
  (cores DMA expert records at runtime offsets) — a new pattern for this
  codebase; kept as the optimization path.
- **B. Per-block dispatch with host-staged experts.** Host stages the 8
  selected experts per block per token: ~13-26 MB × 40 ≈ 0.5-1 GB of host
  packing/upload per token, serialized behind each block's routing ⇒ host-
  bound at ~25-40 ms/token. Rejected as the primary path.
- **C. Per-block dispatch, resident experts, host-patched offsets (chosen).**
  All expert weights stay resident in W buffers (loaded once). Each block is
  one dispatch; the host reads the routing IDs the block wrote to S, patches
  the next block's expert offsets into the instruction stream (`Generate()`
  already patches A/W/C offsets per dispatch), and dispatches again. Host
  tax per block ≈ tens of µs; no staging, no re-encode.

C's cost model: ~24 ms NPU streaming + ~5 ms dispatch/host tax ⇒ ~30 ms/token
(~33 tok/s) at qwen3dec's measured streaming rate. Whether that beats or
complements the GPU depends on the streaming rate on qwen4's shapes — hence
the measurement gate below. The honest upside cases: (1) qwen4's records are
larger and more contiguous than qwen3dec's 8704-byte REC pattern, possibly
raising effective GB/s; (2) NPU perf/W relieves the ~105 W sustained-power
throttling that separates 167.5 steady from 183.23 best; (3) a later A-style
monolith removes the 40-dispatch tax.

## v1 scope

- **Weights**: host packs the loaded file's tensors into Q8_0 REC records at
  load time (the `SetLayer`/`Pack` pattern). Q8_0 keeps GSQ values to ~0.6%
  (no quality loss vs the GSQ engine, the standing requirement); an id24-tile
  variant (9 buffers instead of ~18, half the FFN stream bytes, ~10% expert
  rel) is the v2 experiment gated on the same 5-prompt comparison.
- **W buffers**: ~18 × 2 GiB (34 GB of Q8_0 experts + dense + head); the
  layout maps (layer, expert, matrix) → (buffer, offset) deterministically.
- **Program**: one xclbin (`qwen4dec`), the qwen3dec phase interpreter
  extended with: GDN scan phases (conv k=4 history, state 128/group, in S),
  attention phases reading the KV stream (≤ 32,768 positions), hyper-connection
  mixes (4 streams) as block I/O, a 248320-row head (logits chunks), and
  router output slots in S. Two host-side phase schedules (GDN block,
  attention block) from one interpreter — the `qwen3dec`/`qwen3dec_p` shared-
  xclbin pattern.
- **Host runtime** (`Qwen4Decoder`): `Start`/`Wait` per block; between blocks
  the host runs the router GEMV (2048×256, ~30 µs) on the hidden row read from
  S, picks top-8, and patches the next dispatch. Router-on-core and PLE are
  later optimizations; PLE (layer 1) stays on the engine's existing path in
  v1 with the quality gate deciding whether the handoff tax is acceptable.
- **Context**: ≤ 32,768 in S; beyond that the engine falls back to GPU decode
  (v1 documents the seam, does not blend).
- **Engine seam**: `qwen4exp_engine`'s `Stages` interface (virtual
  `LinearAttention`, `Attention`, `MoeFfn`, `RoutedExperts`, `MoeEpilogue`,
  HC ops) — an NPU `Stages` implementation dispatches to `Qwen4Decoder`;
  prefill, drafter, PLE, sampling stay as today. The Loom backend is untouched
  (zero qwen4exp references inside it).

## Build plan

1. **Measurement gate**: bench NPU weight streaming on qwen4 decode shapes
   (extend the `npu_bfp_device_test`-style bench or time Q8Gemm jobs at
   512×2048 / 2048×512 / 12288×2048). If effective streaming < ~50 GB/s, the
   monolith (A) and/or GPU-hybrid split become the leading candidates and this
   RFC is revised before the design is written.
2. **Design**: `src/families/qwen/npu/kernels/qwen4dec/` (qwen4dec.py,
   layout.py, qwen4dec.cc) + `gufo_npu_design(qwen4dec ...)` in
   `cmake/GufoNpuDesignList.cmake`; IRON from `nix develop`
   (`GUFO_IRON_PYTHON`, `PEANO_INSTALL_DIR`); outputs land in
   `build/release/npu/qwen4dec` (runtime finds `<exe>/npu`).
3. **Host class**: `src/families/qwen/npu/qwen4_decoder.{hpp,cpp}` mirroring
   `Qwen3Decoder` (multi-buffer W, block schedules, routing handoff), plus
   `npu_plan_test`-style layout checks without hardware.
4. **Device test**: one block's output vs a host reference (double precision
   on small slices), then a full-token golden.
5. **Wiring**: NPU `Stages` in qwen4exp; serve the GSQ file; quality gate
   (5-prompt greedy vs the qwen4exp GPU captures) and bench6 receipt protocol.

## Risks

- **Streaming rate unknown on qwen4 shapes** — the gate in step 1 decides.
- **18 W buffers** — argument count and task-group limits (≤ 8 shim tasks per
  group) may force per-buffer phase splits; layout.py owns the mapping.
- **GDN scan on cores** — sequential recurrence inside the interpreter is new
  ground (qwen3dec's only recurrence is the KV stream); the state fits S
  (64.5 MB) but the scan schedule needs care.
- **Router handoff latency** — 40 host round-trips per token; if the S
  readback costs more than ~100 µs each, move the router on-core (A-path work).
- **Quality parity** — Q8_0 packing is ~lossless vs the GSQ file, but the GDN
  scan and HC mixes are new kernels; the 5-prompt greedy gate is the contract.