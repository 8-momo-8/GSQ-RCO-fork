# NPU port status (GSQ-RCO-fork + Ciru/Loom)

Last updated: 2026-12-12. Engine: `src/families/qwen/qwen4exp_engine/rocm/`
(GGUF models GSQ/UD) and `src/models/loom/` (Ciru MASTERCLASS package).
Reference implementation: `~/ai/gufolab/gufo-npu-ref` (Flash-Next engine).

> **Model integrity (2026-12-12):** Native storage only. No converted or
> requantized GGUFs. The 2026-12-11 converted Ciru GGUFs were deleted; do not
> recreate them. See the deprecated route below.

## TL;DR per model

| Model | GPU-only | Slice (z+shexp) | Whole 1-bank | Two-bank |
|---|---|---|---|---|
| UD-Q4_K_XL (GGUF) pp8192 | 3476 | 3582 | 3564 | **3783** |
| UD pp16384 | 3432 | 3437 | — | **3773** |
| GSQ-RCO IQ3 pp8192 | 3054 | 3239 | 3319 | **3456** |
| Ciru MASTERCLASS (native Loom program, GPU) | 4072 pp / 252 tg | — | — | provider ready, NPU kernels blocker† |

> **Warning:** The former "converted GGUF" Ciru rows and files were deleted on
> 2026-12-12. They requantized native I8 G4-vperm packs to Q8_0 (0.56–0.68 %
> relative RMS loss) and are not evidence for the native model. Native storage
> support is the only accepted route.

> Matched native-package GPU baseline (2026-12-12, `vision-dflash-256k`):
> pp2048 3779.79 · pp8192 3757.95 · tg128 415.09 @2048 · 265.81 @8192 t/s.
> The older 4072/252 note is from a different build/preset.

GSQ two-bank is ungated (2026-12-12). The old gate assumed its IQ3-derived
part stacks would stage weight tiles that diverge over the 40 layers, but the
stack is exact — every part widens to F16/F32 rows — and the tiles then carry
only the block-float rounding every Q8_0 stage has too (the
`qwen4exp.npu_weight_staging` test checks the tiles themselves: identical
values stage identically from F16, F32, BF16 or Q8_0 rows). Measured on
the original GSQ IQ3_XXS shard 1 with `--validate-prefill 8192`: cosine
0.988584, rank 1, rmse 0.690965, max_error 3.65 at pp8192 3456 t/s. Whole
1-bank measures cosine 0.994842 at 3165 t/s: it stages half the token groups on
the GPU (odd groups only), so it hides half of the same bf8 exposure. UD on
the same build measures 0.982197 / 3615 t/s. Slice/whole stay as they were.
Files: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (with its `-00002`
ngram shard) and `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`.

Two-bank is fixed and now passes `--validate-prefill 8192` (UD cosine
0.9869, rank 1; 0.982197 re-measured on the build below) at the speeds in the
table. The old converted-Ciru 0.9876 result is retired with the deleted lossy
fixture.
Three bugs were found and fixed in `executor_passes.cpp`/`executor.hpp`
(uncommitted in this fork's working tree, on top of the earlier WIP):
1. Logits race: `ForwardPair` queued bank B's final logits download
   asynchronously and `Forward()` copied `logits_host_` unsynchronized,
   usually reading the previous layer's intermediate logits. It also
   downloaded at every layer. Now only the last layer downloads and
   `ForwardPair` synchronizes before returning.
2. Streams z offset: the prepared streams path decoded Z rows to
   `dst + channels` while also passing absolute `col0 = i*n`, shifting Z
   a full slice-group late and corrupting following rows.
3. Bank A buffer sharing: bank A prefetches used the shared
   `npu_a_`/`npu_c_` buffers, which the shared-expert NPU path reuses
   between bank A's prefetch submit and its consumption wait — a race
   the worker-thread XRT queue usually lost. Bank A now has private
   buffers (`npu_pair_*`), like bank B already had.
With a healthy NPU loaded from `GUFO_NPU_DIR`, whole-projection offload and
two-bank prefill are enabled automatically. Set `GUFO_NPU_WHOLE=0` or
`GUFO_TWO_BANK=0` to disable either path. Two-bank mode widens the model's
narrow prefill capacity to the 8192-token bank assembly
(`Model::PrefillCapacity`), which is also the scheduler's pass width, so a
serving chunk reaches `CanForwardPair`'s gate. The planner still rejects
unsupported shapes and short chunks. Bench `--validate-prefill` remains the
two-bank correctness evidence.
† Ciru: XDNA provider + device plumbing built and verified in the release
`.so`; its 30+ GPU wave-32 kernels do not lower to AIE2P yet (see below).

## How to run

```sh
export LD_LIBRARY_PATH=/nix/store/f1sqyi01ryvc9gvmdlmb5m2h01p1c6f6-xrt-amdxdna-2.26-06c43a7/lib
GUFO_NPU_DIR=~/ai/gufolab/GSQ-RCO-fork/tools/npu \
  build/npu-port/gufo bench -m <gguf> -p 8192 -n 128 -r 1
```

Prereqs (already held on this machine): fabric clock held
(`tools/npu/fabric-clock.sh status` → `held`), NPU power `on`. The sudo
password on file does not authenticate; it has not been needed.

## Modes (GGUF engine)

1. **Slice** — NPU computes the z rows
   (4096 of 12288) of `ssm_in` on linear layers + shared-expert gate/up.
   GPU computes QKV rows with fused conv. Overlap is within-layer.
   `GUFO_NPU_Z=0` / `GUFO_NPU_SHEXP=0` disable parts.
2. **Whole 1-bank** (default with a healthy NPU in `GUFO_NPU_DIR`, unless
   `GUFO_NPU_WHOLE=0`; used below 8192 tokens or for pair-ineligible shapes) —
   token groups alternate GPU/NPU for whole `ssm_in`/`attn_qkv`; GDN
   convolves from `qkvz` (`convolved=false`).
3. **Two-bank** (default with whole mode; `GUFO_TWO_BANK=0` opts out) —
   ≥8192-token prefill chunks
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

### Native integration: Loom provider, not a GGUF tensor type (2026-12-12)

The integration checklist, the XDNA program-set mechanism and its merge gate
are in [INTEGRATION.md](INTEGRATION.md). That page is current; the census table
below records the `116cd1e` snapshot it came from.

The correct native integration is the **Loom model provider**
(`src/models/loom/`, provider key `manifest:loom`), not a new GGUF tensor
type. The package directory (`model.json`, `program/`, `parameter/`) is
claimed by `ProbeLoomText` and opened by Loom's own loader; the 201 native
I8 `G4-vperm` packs (`output.weight`, dense `attn_output`, …) are decoded by
the package's own kernels. Adding I8 to `qwen4exp`/`GgufReader` would not
make the file servable: `ModelWeights::Bind` accepts only standard formats
per tensor, and the pack's 32-row groups, per-256-tile code words, tier
gains, row scales and inverse H256 layout exist only in the Loom programs.
Any GGUF-engine route would therefore have to decode-and-requantize the
packs again — the deleted lossy route (0.56–0.68 % relative RMS) that model
integrity forbids. The generic reader already has the right gate:
`GgufOpenOptions::allow_unsized_tensors` plus each provider's
`accepts_unsized_tensors`, so providers that cannot size I8 never claim the
shard. No loader change is needed.

Verified native GPU run (original shards, no conversion; clean `master`
program, because the `npu-wip` working tree has xdna-only target records):

```sh
rm -rf /tmp/opencode/ciru-native-gpu && mkdir -p /tmp/opencode/ciru-native-gpu
git -C ~/ai/ciru-uncensored archive master | tar -x -C /tmp/opencode/ciru-native-gpu
ln -sfn ~/ai/ciru-uncensored/parameter /tmp/opencode/ciru-native-gpu/parameter
ln -sfn ~/ai/ciru-uncensored/tokenizer.json /tmp/opencode/ciru-native-gpu/tokenizer.json
./build/release/gufo prompt -m /tmp/opencode/ciru-native-gpu -p "What is 2+2?" -n 8 -t 0 -c 4096
```

Observed: `loom: preset chat for gfx1151`, 23.3 GiB device memory, 4096-token
KV pool, model loaded in 15.4 s, generated tokens. With the package installed
at its card paths the same model runs as `gufo serve --model
~/ai/ciru-uncensored`, but the working tree must be `master` (`60f3205`) or a
clean archive of it; the current `npu-wip` tree fails gfx1151 lowering with
`TARGET/052` (xdna target records) and `LOWERING/050`.

`GUFO_LOOM_PRESET` (new) names the package preset to serve, so an NPU-sized
preset can be selected without changing the GPU default; the named preset's
variant also selects its parameter files (e.g. `he-fast-c32` uses the MTP
drafter, `chat` the DFlash2 one). `GUFO_LOOM_DEVICE_URI=xdna://0` remains the
NPU switch. The native NPU command, once the kernel blockers below are fixed,
is:

```sh
export LD_LIBRARY_PATH=/nix/store/f1sqyi01ryvc9gvmdlmb5m2h01p1c6f6-xrt-amdxdna-2.26-06c43a7/lib
GUFO_LOOM_DEVICE_URI=xdna://0 GUFO_LOOM_PRESET=vision-dflash-256k \
  ./build/release/gufo prompt -m <npu-capable-ciru-tree> -p "What is 2+2?" -n 8 -t 0 -c 4096
```

### Exact XDNA blockers at `116cd1e` (clean-snapshot census)

17 unique failing `(file:line)` locations: 408 diagnostics collapsed to 16
pending kernel ports plus `gdn_beta_alpha_q8`:

| # | Kernel | Location at `116cd1e` | Class |
|---|---|---|---|
| 1 | `g4_gdn_fused_projection_f16` | `program/kernel/g4_gdn_fusion.loom:59` | XDNA/051 bounded typed-view footprints |
| 2 | `g4_dec_qkvz` | `program/kernel/g4g3_vperm_tier.loom:1825` | same |
| 3 | `g4_dec_qkvz_m16` | `program/kernel/g4g3_vperm_tier.loom:1874` | same |
| 4 | `g4_dense_prefill_f16` | `program/kernel/g4g3_vperm_tier.loom:5406` | same |
| 5 | `g4_moe_gate_up_prefill_f16_h256` | `program/kernel/g4g3_vperm_tier.loom:5566` | same |
| 6 | `g4_moe_down_prefill_f16` | `program/kernel/g4g3_vperm_tier.loom:6020` | same |
| 7 | `gdn_recur_window` | `program/kernel/gdn_window.loom:385` | same |
| 8 | `gdn_chunk_card` | `program/kernel/gdn_window.loom:401` | same |
| 9 | `hc_down_ss_le4_g4_8w_p3` | `program/kernel/hyperconnection.loom:6596` | same |
| 10 | `hc_down_ss_m8_g4_8w` | `program/kernel/hyperconnection.loom:6713` | same |
| 11 | `hc_down_sk8_regw_9w_fused_ss` | `program/kernel/hyperconnection_matrix.loom:2850` | same |
| 12 | `flash_next_q8_matrix_256` | `program/kernel/q8_projection.loom:82` | same |
| 13 | `flash_next_mtp_ids` | `program/kernel/mtp_state.loom:393` | same (converted by `4e7467d` after the snapshot) |
| 14 | `q4_expert_routes` | `program/kernel/qwen4_moe_prefill.loom:1500` | XDNA/051 tile memory `STAGEDBYTES=1855508` |
| 15 | `q4_fast_routes_le16` | `program/kernel/qwen4_moe_s4_0ulp.loom:405` | same |
| 16 | `q4_shared_bf16_64x128` | `program/kernel/qwen4_shared_bf16_exact.loom:388` | XDNA/051 root-preserving refinements |
| 17 | `gdn_ba_q8_impl` | `program/kernel/gdn_beta_alpha_q8.loom:211` | XDNA/058 `@__aie2p_worker_helper_52`: 75462 code bytes > 16384 |

At current `npu-wip` HEAD (`d9537f0`) 15 of the 16 are still `kernel.def`
(GPU-grid) definitions; `flash_next_mtp_ids` is a `pipeline.def`.
`gdn_ba_q8_impl` is already a streaming pipeline but exceeds the 16 KiB core.
The full-program census after the later kernels remains blocked by
`SYMBOL/002` (`@qwen38.packet_capacity`, `qsa_indexer.loom:1790`) and, in the
current dirty tree, `PARSE/001` (`%c7`, `head.loom`), so re-run the census
only after those parse/symbol fixes land. `/dev/accel/accel0` was held by
other agents' device tests during this audit; NPU validation was therefore
compile-only.

### Completion plan for the remaining kernel ports

1. Convert the 13 bounded-footprint kernels with the proven streaming
   pattern: `pipeline.def<kernel> public retain target(@flash_next_xdna_*)`,
   DMA strand + streamed header record for runtime counts, compute strand on
   its own adjacent tile (`[0,3]` pool, strands on rows 2/3/4), static
   `index.assume` ranges on every DMA offset, scalarized reductions
   (`vector.reduce<addf>` expands to tens of KiB), rolled loops from streamed
   bounds, ≤ ~7 channels per pipeline. Validate each standalone with
   `loom-compile --root=@<kernel> --config=...` before a full census.
2. `q4_expert_routes`/`q4_fast_routes_le16`: the kernels stage 1.77 MiB of
   bindings into tile SRAM. Split the route record stream from the expert
   weight stream (per-expert child pipelines or task-record DMA), cap the
   staged tile views to the 64 KiB tile, and keep the runtime expert count in
   the streamed bound.
3. `q4_shared_bf16_64x128`: rewrite buffer arguments to reach typed views
   only through root-preserving `buffer.view` refinements (no re-rooting or
   computed roots).
4. `gdn_ba_q8_impl`: split the 75 KB helper into a Q8 decode pipeline plus a
   beta/alpha apply pipeline (or scalarize/roll the unrolled decode loops
   until each tile program is < 16384 B), then validate both roots.
5. Only after all 17 pass per-kernel: fix `SYMBOL/002`/`PARSE/001`, run one
   full-program xdna census, then device-load with
   `GUFO_LOOM_DEVICE_URI=xdna://0` and `GUFO_LOOM_PRESET=vision-dflash-256k`.
   Merge/GPU-serve verification on `master` follows; do not restart :8089
   from `npu-wip`.
- Progress (branch `npu-wip` in ~/ai/ciru-uncensored, on top of baseline
  `60f3205`; working tree stays on master/GPU):
  1. `37ddc46`: launch configs specialized to `workgroups(1,1,1)` +
     amdgpu target bindings stripped (359 sites / 320 bindings). Clears
     command-program preparation (`LOWERING/051` counts, `TARGET/052`
     records).
  2. `1992dfe`: kernel configuration arguments stripped (317 kernels:
     index→32768 / i1→true constants, decls param-free, launch brackets
     dropped with type lists fixed). Clears `XDNA/051` config-args.
  3. `ce522c8`: kernel exports stripped and the last offset config params
     specialized. `57928f4`: scalar launch arguments specialized across
     163 kernels (assume-range maxima; decls and launch sites updated).
  Census after these (2026-12-12, same harness): 677 diagnostics —
  buffer-only **0** (was 402), exports 0, config args 0; remaining are
  structural: statically bounded footprints 490, tile-SRAM staging 155,
  observable-access 8, non-atomic 5, root-refinements 5, XDNA/037 14.
  The footprint/tile classes have no mechanical fix: realization stages
  whole bindings into 64KB of tile SRAM and rejects views at dynamic
  offsets, while Ciru kernels loop over runtime token/span counts with
  scattered stores. Every failing template needs a streaming pipeline
  rewrite (DMA strand + compute strand + channels, tile-sized views).
  Warning: oversized constant grids (e.g. 32768) break GPU range proofs
  (SUBRANGE) — the (1,1,1) form is compile-safe but GPU-slow; do not
  restart the :8089 service from the npu-wip tree.
- Per-kernel pipeline rewrites (2026-12-12, same branch): the NOT_FOUND
  decision regression is fixed (`1123802`: q8 schedule geometry constants
  restored to provider values; pass-2's `32768` broke `eq(%tile_rows,128)`
  provider clauses). Working pattern, proven per kernel against the
  harness: replace `kernel.def` with
  `pipeline.def<kernel> public retain target(@flash_next_xdna*)`, change
  the decl to `pipeline.decl<kernel>`, keep `kernel.launch` sites
  (buffer-only run args; runtime scalars become wrapper clones or
  child-pipeline args). Converted and clean (full harness or standalone
  `loom-compile` per kernel): `dflash_tap_hc_mean` (5 slot wrappers),
  `g4_dense_dec`/`g4_dense_m16` (streaming GEMM, le4 math, 3 shape
  wrappers each: 8192x2048, 4096x2048, 2048x4096), the q8 decode family
  (15 kernels x 2 shapes over split-scale and raw-34B impls), draft
  `dflash_linear_q8`/`matrix_q8`/`matrix_q8_wide` (12 wrappers over the
  raw impl), H256 pack quantizers (`g4_h256_q8_pack` 2048/4096,
  `pack_routes`, `pack_cap`, `f16_pack` 2048/4096; scalar private-array
  butterfly), `hc_normalize`, `hc_combine`, `hc_combine_normalize`
  (+_wide), `hc_combine_invrms_wide`, `hc_normalize_invrms_wide`,
  `dflash_rmsnorm_bf16/f32`, `dflash_embed_q8`,
  `flash_next_embedding_q8_0`, `gdn_gate`, `experts_combine` (scalarized;
  was a 54-minute compile ending in `mr27_select`), `g4_moe_gate_up_dec`,
  `g4_moe_down_dec`, `g4_moe_gate_up_s4`, `g4_moe_down_s4`,
  `flash_next_ple_lookup_stream`, `dflash_qk_prep` (h16/h2),
  `dflash_warm_plan`, `dflash_extract_masked`, `flash_next_prefetch`,
  `dflash_warm_gather` (standalone artifact only: cross-file func),
  `flash_next_map_tokens`, `flash_next_select_output_rows`,
  `flash_next_ple_cache_begin`, `flash_next_mtp_compact`,
  `flash_next_ple_publish_history` (+_commit), `flash_next_capture_ids`,
  `flash_next_prepare_q8_channels` (weights_prepare TB=2 block-pair
  streaming pipeline, 4B DMA granularity), the `qsa_publish_tail` family
  (6 wrappers: tail/tail_commit + coordinates text/mixed/remapped/commit),
  `qsa_pool_prepare_blocks` (text clone; mixed/remapped below),
  the `qsa_prepare_queries` family (6 wrappers over idx+main impls, in
  text/mixed/remapped and w256 clones; mixed/remapped were clean first
  and the text clones ran 122-138B over the 16KB code budget until DMA
  precomputed rotary positions (bind slots 12..14) brought their
  compute helpers to 14858/14874B, identical to mixed, passing
  XDNA/058), and `qsa_index_dot_s128`/`s512`/`s8192` (BF16 per-stride
  impls, scalar K-loop; dispatch chunking note below).
  Converted but still blocked: `g4_head_dec`/`g4_head_m32`/
  `g4_head_m32_short` (impl written; egress hits the 4 GiB native DMA
  offset bound — logits buffers exceed one DMA root, needs
  dispatch-level row chunking with per-chunk buffer roots),
  `dflash_conv_b0` (XDNA/058; b1 is clean), `dflash_ring_kv_store`
  (ingress completion semaphore: compute strand self-ingests k/v rows;
  needs DMA-strand restructure), `dflash_prepare_blocks` (ingress
  completion semaphore on compute tile; needs channel-count reduction),
  `qsa_pool_prepare_blocks_mixed`/`_remapped` (DMA-in helper XDNA/058:
  16868/17012 code bytes against a 16384-byte core, 484-628B over;
  scheduler-unroll sensitive, revisit with a strand split). Authored
  after census4 (below) and awaiting a complete census: the fourth
  BF16 stride impl `qsa_index_dot_s2048` (same scalar-K template as
  the clean s128/s512/s8192 impls, no separate clean log retained)
  and dispatch column chunking in `program/qsa_attention.loom`, which
  launches the per-stride `qsa_bf16_gemm_impl_s*` impls behind the
  `qsa_index_dot_s128`/`s512`/`s2048`/`s8192` wrappers in 128-wide
  column chunks (replacing `qsa_index_dot`/`qsa_index_dot_coal_dyn`/
  `qsa_index_matrix`). Strand layout fixed 2026-12-12 throughout:
  egress strand `[0,4]`, pool `[0,3]`.
  Rules learned: runtime counts must be loaded from a streamed header
  record (entry loads are illegal; DMA strand loads its own slot);
  each instruction-executing strand needs its own tile and the channel
  pool must be adjacent to every strand (`[0,3]` pool with strands on
  rows 2/3/4); one FIFO has one consumer engine (split header channels
  per consumer); DMA copy offsets need `index.assume` range proofs on
  every loaded index; constant-bound DMA loops need 64-record blocking
  (descriptor exhaustion above that); native DMA destinations must be
  channel records (plain workgroup buffers fail transport), and compute
  tiles have only 16 locks — keep channel count ≤ ~7 per pipeline on
  the pool tile (locks ≈ 2×slots + copy semaphores + completion) and
  move gathers into the DMA strand; `vector.divf`/`vector.expf` are
  illegal on aie2p (`scalar.divf<arcp>` is the legal division;
  `vector.exp2f<afn>` with ×log2(e) is the legal exp path;
  `scalar.floorf` is illegal — use trunc-adjust); pool usage counts
  `alloca` sizes, not slot views (`hc_combine_normalize` overflowed by
  exactly its 32 B injection channel: 65568 > 65536 — shrink the
  allocation, not just the view). Two scheduler traps dominate the
  remaining work: `vector.reduce<addf>` expands to tens of KB per
  instance on aie2p (XDNA/058 — scalarize reductions: scalar loops or
  extract chains), and `mr27_select` has budget 1 (fp-op special-value
  predicates; pipelined vector/scalar fp loops exceed it — serialize
  with loop-carried dependence chains or scalarize). Constant-trip
  loops unroll; streamed bounds (shape channels, or piggybacked header
  words on the DMA's tile copy) keep loops rolled, and `scf.while`
  conversions help only when the bound is genuinely runtime. Fast
  validation loop: per-kernel standalone `loom-compile --root=@<kernel>
  --config=...` runs in seconds (parallelize across cores; the compiler
  is single-threaded per invocation and the full-program harness is
  dominated by the slowest kernel). Census at last full run
  (census4, 2026-12-12): 104 unique failing locations from 408
  XDNA/051 diagnostics, one per kernel by nearest preceding def (down
  from 112 in census3 and 144 at session start; largest file groups:
  qsa_indexer.loom 12, hyperconnection.loom 6, then 5 each in
  dflash_ops.loom, dflash_selector.loom, g4g3_vperm_tier.loom,
  qsa_score_fused.loom and qwen4_shared_bf16_exact.loom). A later
  full-program attempt (census5) produced no count: its output file
  (249 bytes) stops at program open (rc=2, SYMBOL/002:
  `@qwen38.packet_capacity` referenced but not defined,
  qsa_indexer.loom:1790), so 104 remains the last complete count and
  no delta from census4 is measured yet. The publish_tail,
  pool_prepare-text, prepare_queries, weights_prepare and BF16
  conversions above are standalone-verified kernels, not a new
  full-program census. Remaining:
  fix that SYMBOL/002 blocker and rerun a complete census, the
  qsa_pool_prepare mixed/remapped clones above, g4g3 MoE/head GEMMs,
  remaining QSA score/select/attention kernels, unconverted
  hyperconnection/GDN/lookup/PLE kernels, head sampling, dual-target
  definitions, then GPU-serve verification before any merge to
  master. The pass-1/2 scalar specializations are
  maxima-based and semantically wrong wherever the original argument
  varied per site (e.g. tap_slot, heads, conv branch) — each converted
  kernel restores its true per-site values via wrappers; unconverted
  kernels still carry the wrong constants.
- Scratch-verified XDNA `.so` copy kept at `~/ai/gufolab/loom-scratch-xdna/`;
  pre-change release `.so` backup at `/tmp/opencode/libloom_text_embed.so.bak`.
- **Deprecated lossy test route** (2026-12-11, deleted 2026-12-12): the native
  G4-vperm packs were decoded and requantized to a standard GGUF only because
  the GGUF loader rejects the native I8 `output.weight` storage.
  `convert_ciru_g4.py` (this directory) decoded the 201 I8 pack tensors
  (32-row groups; per-256-tile code words + packed tier indices; NF4-like
  codebook × tier gain 2^(−t/4) × f32 row scale; inverse H256 per 256-block),
  requantized them to Q8_0, copied all other tensors raw, and wrote UD metadata
  patched to 40 layers. Requantization loss measured directly (exact pack
  values vs Q8_0 dequantized, 4096-row samples): relative RMS error 0.56–0.68%
  across attn_qkv_gate/ssm_out/experts/output.
  `~/ai/ciru-masterclass-gguf/Qwen4-35B-A3B-Ciru-MASTERCLASS.gguf` (882
  tensors, 59 GB) and its F16 sibling were deleted. This route is not evidence
  for the native model and must not be recreated. The old measurements are
  retained only as historical context: GPU cosine 0.9949, slice 0.9946, whole
  0.9939; pp8192 GPU 3431 · slice 3549 · whole 3534 · two-bank 3753 t/s;
  pp16384 GPU 3441 · slice 3411 t/s; tg32 ≈ 53 t/s. The native Loom GPU program
  measures pp8192 4072 t/s and tg32 252 t/s (dflash2 speculative), so the
  :8089 Loom service remains the right daily driver for the native model.
- **Removed F16 test fixture** (2026-12-11, deleted 2026-12-12): `CONV_F16=1`
  wrote the same packs as F16 (`...-F16.gguf`, 91 GB; storage rounding only,
  ~0.02% RMS vs exact pack values) so the engine's F16 routed-expert path could
  be exercised. It was a test fixture, not a model, and must not be regenerated.
  The engine gained a type-gated F16 routed-expert path (binder + probe accept
  kF16 experts; `MoeExpertsHalf` runs grouped F16 gate/up+down kernels over
  RoutedCompact tiles), validated at pp512 (cosine 0.99) on that fixture.
- F16 WMMA tile loaders (branch `wmma-f16-wip`, on top of the above):
  the routed WMMA kernels gained native-F16 loaders — `RoutedF16GEMMKernel`
  stages stored halves in 16-byte chunks (narrow 16/48 tiles),
  `RoutedPairNativeF16Kernel` is the paired 128-token gate/up (Q8 pair
  layout, stored halves as the fragment), and `RoutedDownF16Kernel` loads
  each lane's K16 half directly (128 tiles). `WmmaExperts` accepts all-F16
  experts at matrix widths and `MoeExperts` routes them there (exact
  stored values, no requantization); narrower passes keep the grouped
  fallback. The mmq vec decode route was not extended: it has no F16
  `vec_dot` trait and quantizes activations to Q8_1, so decode stays on
  the grouped kernels (~9-10 t/s tg). Measured on this worktree build
  (idle machine, single rep): `--validate-prefill 256` cosine 0.99 /
  rank 1 vs the sequential grouped reference, pp8192 2078 t/s (grouped:
  1077 t/s). These numbers were measured on the deleted F16 test fixture and
  are not evidence for the native model. GSQ/UD paths are untouched (dispatch
  is kF16-gated; GSQ two-bank is ungated, see the TL;DR).

## Bench record (interleaved, this machine)

UD pp8192: GPU 3476 · slice 3582 · whole 3564 · two-bank 3855–3872 ·
two-bank+hi+lo 3055 (hi+lo not worth it on UD).
UD pp16384: GPU 3432 · slice 3437 · two-bank 3773.
GSQ pp8192: GPU 3054 · slice 3239 · whole 3165 · two-bank 3456
(`--validate-prefill 8192` cosine 0.988584, rank 1, rmse 0.690965).
Machine noise is ±2–3% when the :8089 Ciru service is active.

## Next steps (if continuing)

1. Attn streams conv (skip attn decode in pair; ~+1–2% UD) and/or z-stream
   GDN epilogue (skip z decode; ~+2%). REF references:
   `PrepareAttentionKernel<kStreams>` and `GdnEpilogueBody(z_streams)` in
   gufo-npu-ref `kernels.hip.cpp`.
2. F16 conv rows + chunked GDN (REF whole mode): quality tradeoff
   (perplexity +0.5% in REF), only if the extra ~2–4% is wanted.
3. Ciru Loom-program kernel rewrites for AIE2P (required: native storage is
   the only accepted route; the converted-GGUF shortcut is deleted, see the
   Ciru section above).
4. ~~Two-bank logits~~ Done (see the three fixes above).
5. ~~GSQ two-bank~~ Done: the IQ3-derived parts already stage exact F16/F32
   rows, the tiles only carry the shared bf8 rounding, and the validator
   passes at cosine 0.988584 / rank 1 (`qwen4exp.npu_weight_staging` keeps
   the staging source-independent). Remaining headroom, if wanted later: a
   weight hi+lo tile pair (two NPU submits per slice) would cut the bf8
   rounding roughly in half at twice the NPU GEMM time and weight memory; it
   is not needed for the quality gate.
