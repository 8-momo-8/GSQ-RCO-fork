# NPU port status (GSQ-RCO-fork + Ciru/Loom)

Last updated: 2026-12-11. Engine: `src/families/qwen/qwen4exp_engine/rocm/`
(GGUF models GSQ/UD) and `src/models/loom/` (Ciru MASTERCLASS package).
Reference implementation: `~/ai/gufolab/gufo-npu-ref` (Flash-Next engine).

## TL;DR per model

| Model | GPU-only | Slice (z+shexp) | Whole 1-bank | Two-bank |
|---|---|---|---|---|
| UD-Q4_K_XL (GGUF) pp8192 | 3476 | 3582 | 3564 | **3860** |
| UD pp16384 | 3432 | 3437 | — | **3773** |
| GSQ-RCO IQ3 pp8192 | 3054 | 3239 | 3319 | gated off* |
| Ciru MASTERCLASS (converted GGUF) pp8192 | 3431 | **3549** | 3534 | 3798‡ |
| Ciru MASTERCLASS (converted GGUF) pp16384 | 3441 | 3411 | — | — |
| Ciru MASTERCLASS (Loom program) | live on :8089 | — | — | provider ready, kernels blocker† |

\* GSQ two-bank is numerically wrong (bf8 weight-tile requantization of its
IQ3-derived parts diverges over 40 layers) and is gated off in
`CanForwardPair` via `DeviceModel::stacked_parts()`. Slice/whole are correct.
‡ Two-bank fails `--validate-prefill` at 8192 tokens on *every* model tested
(UD cosine 0.675081, converted Ciru 0.675129; slice/whole/GPU all ≈0.994).
Serve never engages two-bank (prefill is chunked below the 8192-token bank
assembly), so earlier "serve-verified" two-bank results do not exercise it.
Treat two-bank pp numbers as throughput-only until `ForwardPair` logits are
debugged; slice and whole are the verified-correct NPU modes.
† Ciru: XDNA provider + device plumbing built and verified in the release
`.so`; its 30+ GPU wave-32 kernels do not lower to AIE2P yet (see below).

## How to run

```sh
export LD_LIBRARY_PATH=/nix/store/f1sqyi01ryvc9gvmdlmb5m2h01p1c6f6-xrt-amdxdna-2.26-06c43a7/lib
GUFO_NPU_DIR=~/ai/gufolab/GSQ-RCO-fork/tools/npu GUFO_NPU_WHOLE=1 GUFO_TWO_BANK=1 \
  build/npu-port/gufo bench -m <gguf> -p 8192 -n 128 -r 1
```

Prereqs (already held on this machine): fabric clock held
(`tools/npu/fabric-clock.sh status` → `held`), NPU power `on`. The sudo
password on file does not authenticate; it has not been needed.

## Modes (GGUF engine)

1. **Slice (default with `GUFO_NPU_DIR`)** — NPU computes the z rows
   (4096 of 12288) of `ssm_in` on linear layers + shared-expert gate/up.
   GPU computes QKV rows with fused conv. Overlap is within-layer.
   `GUFO_NPU_Z=0` / `GUFO_NPU_SHEXP=0` disable parts.
2. **Whole 1-bank** (`GUFO_NPU_WHOLE=1`, <8192 tokens or pair-ineligible) —
   token groups alternate GPU/NPU for whole `ssm_in`/`attn_qkv`; GDN
   convolves from `qkvz` (`convolved=false`).
3. **Two-bank** (`GUFO_TWO_BANK=1`, needs whole) — ≥8192-token prefill chunks
   split into two token banks advanced layer-by-layer (`ForwardPair` in
   `executor_passes.cpp`). Each bank's whole projection is prefetched
   (HcMix + encode + submit) while the GPU runs the other bank's layer.
   Linear layers convolve straight from staged NPU streams
   (`SsmConv4Streams` V1/V2 in `kernels.hip.cpp`); attn decodes to `qg`.
   Partial last groups use runtime-M programs (`PlanNpuGroups`).
   Diagnostics: `GUFO_NPU_TB_ATTN=0`, `GUFO_NPU_TB_STREAMS=0`,
   `GUFO_NPU_TB_HILO=1` (hi+lo residual encodes; slower, off by default).

## Key correctness traps found (do not regress)

- **Per-bank executor state**: bank switching must save/restore the same
  member set `RunLayerHook` parks (`xn_half_`, inject state, deferred
  residual, activation caches `half_src_`/`q8t_src_`, routed-tile caches).
  `UseScratch` resets some of these; alpha-beta correctness depends on the
  mixer epilogue's `x_half` cache-hit (epilogue `x_half` ≠ `Narrow(mixed)`).
- **`res16_live_` must be assigned per bank at `ForwardBody` entry**
  (`res16_io`): a stale live flag makes bank B's first mixer expand bank
  A's BF16 residual over B's embedding.
- **Res16/normed carry across ranges** via `normed_io`/`res16_io` out-params.
- **Checkpoint relativization**: `ForwardBody(token_offset)` filters the
  chunk's `PrefillCheckpoint`s to the in-range subset; boundary checkpoint
  belongs to the previous bank. Streams conv requires no checkpoints in
  bank (falls back to decode-all).
- **Post-upload stacking only**: parts upload asynchronously; stacking in
  `Layer()` reads not-yet-landed buffers. `StackDeviceParts` runs in
  `UploadShards` after conversions drain, before NPU staging.
- **PLE staging is single-buffered**: sync after each bank's prefix range
  (`ForwardPair::run`), and `PleFetch` per bank.

## Files changed (this port)

- `rocm/npu_gemm.{cpp,hpp}` + stub — XRT GEMM executor (from REF).
- `rocm/device_model.cpp` — z/shexp/whole staging (Q8_0 + F16 + F32 + BF16
  encoders), `StackDeviceParts` for mixed-quant parts, post-upload stacking.
- `rocm/executor_layers.cpp` — z offload, whole token-split, shexp offload.
- `rocm/executor_passes.cpp` — `ForwardPair`, prepared consumption,
  streams table, checkpoint relativization, per-bank state.
- `rocm/executor.hpp`, `executor_internal.hpp`, `executor.cpp` — decls,
  `PreparedNpu`, bank-B members/allocations, `PlanNpuGroups` (shared).
- `rocm/kernels.hip.cpp` — `NpuDecodeOutput`, `SsmConv4Streams` V1/V2,
  `NpuDecodeStreamRows`, F16/F32/BF16 weight encoders, `ConvertRowsTo`.
- `rocm/kernels_gemm.hip.cpp` — `gpu_rows` tail-elsewhere for z split.
- `src/models/loom/embed/loom_text_embed.{c,cmake}` — xdna provider [1] +
  `loom::binding::c::target::amd::xdna::iree_hal` link (verified).
- `src/models/loom/runtime.cmake` — `IREE_HAL_DRIVER_AMD_XDNA=ON`,
  `LOOM_TARGET_ALL_AMD_GPU=ON` + `LOOM_TARGET_ALL_AMD_NPU=ON` (the preset
  resolver recomputes `LOOM_ARCH_AIE2P`; the preset is the real switch).
- `src/models/loom/loom_model.hpp` — `GUFO_LOOM_DEVICE_URI` env → device_uri.

## Ciru MASTERCLASS (Loom) status

Done and verified in release (`build/release/loom/b/libloom_text_embed.so`,
resolves `aie2p;amdgpu;vm`, service smoke-tested on :8089):
- xdna iree_hal target provider registered; `GUFO_LOOM_DEVICE_URI=xdna://0`
  selects the NPU device (probe, preset, pool all pass).
- Opening Ciru with `xdna://0` reaches AIE2P lowering and fails per-kernel:
  `LOWERING/051: command-program preparation requires workgroup-count
  dimension 0 ... exact unsigned 32-bit value` (embedding/dflash/ple kernels)
  and `XDNA/051: AIE2P resident worker realization ...` (propose.loom).
- Remaining work: rewrite Ciru's program for the AIE2P pipeline model.
  Measured scope (2026-12-11): 371 `kernel.launch.config` sites, 73 files
  using `kernel.workgroup.id`/`workitem.id` intrinsics inside template
  bodies, 72 templates, and **zero** `pipeline.def`/`pipeline.strand`
  programs — the epoch command program itself is GPU-grid structured, so
  this is a whole-program rewrite (strands/channels/tile pools per Loom's
  `gate_up_quadratic_bf16_xdna.loom`), not per-kernel tweaks. The GGUF-engine
  route is closed: Ciru parameter
  shards use Loom-native storage (`output.weight` I8) and are rejected by
  the GGUF loader (`Invalid GGUF tensor shape or unsupported storage type`).
- Progress (branch `npu-wip` in ~/ai/ciru-uncensored, on top of baseline
  `60f3205`; working tree stays on master/GPU):
  1. `37ddc46`: launch configs specialized to `workgroups(1,1,1)` +
     amdgpu target bindings stripped (359 sites / 320 bindings). Clears
     command-program preparation (`LOWERING/051` counts, `TARGET/052`
     records).
  2. `1992dfe`: kernel configuration arguments stripped (317 kernels:
     index→32768 / i1→true constants, decls param-free, launch brackets
     dropped with type lists fixed). Clears `XDNA/051` config-args.
  Next blockers (realization): buffer-only invocation arguments (scalar
  launch args must specialize), statically bounded typed-view footprints,
  and tile-SRAM staging limits — most kernels need streaming
  (pipeline-strand/channel) rewrites rather than whole-buffer staging,
  plus template bodies rewritten without workgroup intrinsics as plain
  loops, then dual-target definitions so one tree serves GPU+NPU.
  Warning: oversized constant grids (e.g. 32768) break GPU range proofs
  (SUBRANGE) — the (1,1,1) form is compile-safe but GPU-slow; do not
  restart the :8089 service from the npu-wip tree.
- Scratch-verified XDNA `.so` copy kept at `~/ai/gufolab/loom-scratch-xdna/`;
  pre-change release `.so` backup at `/tmp/opencode/libloom_text_embed.so.bak`.
- Working route (2026-12-11): Ciru's G4-vperm packs converted to a standard
  GGUF the engine above already accelerates. `convert_ciru_g4.py` (this
  directory; copy beside the output) decodes the 201 I8 pack tensors
  (32-row groups; per-256-tile code words + packed tier indices; NF4-like
  codebook × tier gain 2^(−t/4) × f32 row scale; inverse H256 per 256-block),
  requantizes them to Q8_0, copies all other tensors raw, and writes UD
  metadata patched to 40 layers (compress_ratios/recurrent_layers truncated,
  no split/MTP keys). Output:
  `~/ai/ciru-masterclass-gguf/Qwen4-35B-A3B-Ciru-MASTERCLASS.gguf`
  (882 tensors, 59 GB, ~10 min to convert). Decode validated against UD
  references at corr 0.992–0.996 per row (residual is GPTQ-4bit vs Q8_0
  quantization). GPU serve outputs match the Loom Ciru service closely
  (haiku line 1 identical; small wording drift from Q8_0 requant + UD chat
  template). NPU slice serve outputs are byte-identical to GPU serve.
  `--validate-prefill 8192`: GPU cosine 0.9949, slice 0.9946, whole 0.9939.
  Measured with the :8089 service running (contention ±2–3%): pp8192 GPU
  3431 · slice 3549 · whole 3534 t/s; pp16384 GPU 3441 · slice 3411 t/s.
  tg32 ≈ 53 t/s in all modes (NPU offload is prefill-only).

## Bench record (interleaved, this machine)

UD pp8192: GPU 3476 · slice 3582 · whole 3564 · two-bank 3855–3872 ·
two-bank+hi+lo 3055 (hi+lo not worth it on UD).
UD pp16384: GPU 3432 · slice 3437 · two-bank 3773.
GSQ pp8192: GPU 3054 · slice 3239 · whole 3319 · two-bank 3637 but
numerically wrong (gated off; see TL;DR).
Machine noise is ±2–3% when the :8089 Ciru service is active.

## Next steps (if continuing)

1. Attn streams conv (skip attn decode in pair; ~+1–2% UD) and/or z-stream
   GDN epilogue (skip z decode; ~+2%). REF references:
   `PrepareAttentionKernel<kStreams>` and `GdnEpilogueBody(z_streams)` in
   gufo-npu-ref `kernels.hip.cpp`.
2. F16 conv rows + chunked GDN (REF whole mode): quality tradeoff
   (perplexity +0.5% in REF), only if the extra ~2–4% is wanted.
3. Ciru Loom-program kernel rewrites for AIE2P (optional now that the
   converted-GGUF route runs Masterclass on the NPU; the Loom route remains
   blocked on pipeline-strand rewrites, see the Ciru section above).
4. Two-bank logits: debug why `ForwardPair` batched logits diverge from the
   sequential reference at ≥8192 tokens (all models); until then keep
   `GUFO_TWO_BANK` opt-in and unadvertised.
4. GSQ two-bank: needs bf8-tolerant path — e.g. per-part exact F16 tiles
   are already exact; the loss is in the *weights'* bf8 tiles vs GPU
   dequantized IQ3 values. Investigate per-layer KL before re-enabling.
