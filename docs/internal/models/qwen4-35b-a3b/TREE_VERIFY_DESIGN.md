# Tree verification and whole-step graph capture — design spike

Status: spike (December 2026). Step 1 (host tree builder) implemented and
tested; verification kernels not yet built. Motivated by the
`chenwainuo/qwen4_fast` CUDA engine's Wave-24 Lattice-DDTree selector and
static verify graphs, measured against this fork on Strix Halo (gfx1151).

Progress since first draft:
- `src/runtime/speculative/tree_builder.hpp`: best-first builder over
  per-position candidate probs, DFS output with ancestor masks;
  `qwen4exp.tree_builder` test passes. Synthetic decaying-confidence
  lattice: chain expected accepted 2.79 vs tree 3.34 (+20%).
- Whole-step graph capture blocker identified: decode positions are
  kernel arguments, so a captured graph replays stale positions unless
  node parameters are updated per step (the reference CUDA graphs do
  this; no HIP equivalent is built here). Capture also cannot cross
  the side-stream fork in the prefill SSM convolution path.
- HC-output activation quantize fusion assessed: 40 launches/token
  (~3% of decode) but the epilogue-variant × consumer matrix
  (inject/HcMix variants × GEMV/GDN/F16 consumers, both models) makes
  it a multi-day change; deferred.
- NPU constraint: two-bank NPU prefill programs are compiled for the
  GGUF routed count. Tree verification and graph capture touch only
  the GPU decode/verify forward; prefill (including NPU two-bank and
  the DFlash2 captures through it) is unaffected. `GUFO_EXPERTS_USED`
  is inert while GUFO_NPU_WHOLE/GUFO_TWO_BANK is set (config.cpp).

## Baseline facts (this host, December 2026)

- Decode step (GSQ-RCO IQ3_XXS, AR): ~470–690 kernel launches/token,
  GPU-busy fraction 90.7% in the decode window (rocprofv3 kernel trace);
  launch gaps diffuse (9.3% idle, no gap > 0.13 ms).
- PMC (SQ_INSTS_VALU): no kernel is ALU-saturated. Densest is the IQ3_S
  MoE vec-dot at ~32% of VALU issue; HC mix and dense GEMVs run at
  2–3% — latency/memory-bound per launch. Kernel-internal micro-tuning
  therefore has little headroom (consistent with EXPERIMENTS.md's
  rejected unroll/__ldg/launch_bounds trials).
- DFlash2 verification is a linear chain: `kMaxDraft=7`, top-16
  candidates per position exist in the selector lattice
  (`d2::Select` already computes succ/pred transition factors), but one
  token per position is proposed. A wrong position-3 token discards
  positions 4–7 although the correct candidate was in the top-16.
- The adaptive width policy is not the bottleneck: API canonical bench
  (Swift UD-Q4_K_XL, c1) adaptive 81.8 tok/s vs forced width 3 at 83.7,
  width 7 at 69.4 (acceptance 0.60 adaptive vs 0.24 at width 7).

## Tree verification (the acceptance lever)

Reference design (qwen4_fast `k_dflash2_selector_tree`): an 8-node
best-first tree over the 16×7 candidate lattice using the trained
bilinear pred/succ transitions; `TreeSpec` carries per-node parent,
DFS order, ancestor masks for attention, and `gdn_anc[3]`/`ple_anc[3]`
ancestor indices because the recurrent layers need the state along
each node's branch. Suffix-lookup tokens are grafted into tree slots
(Wave 24C) rather than appended after a chain.

Fork adaptation, in dependency order:

1. **Host tree builder.** `Dflash2::Propose` already copies tokens,
   confidences, and (for sampled/constrained) top-16 ids/masses to the
   host. Greedy tree mode needs the candidate ids copied too
   (extend the `any_candidates` condition). Build the tree host-side
   from the same conditional lattice the GPU selector uses: expected
   acceptance of a path is the product of per-position conditional
   estimates; expand best-first until the 8-node budget is spent.
   Unit-test against a synthetic walk (no GPU).
2. **Greedy tree verify, single session.** Executor forward over nodes
   in DFS order. Attention already takes ancestor masks for wide/copy
   rows (`ForwardWide`); extend to tree masks. GDN: snapshot the
   recurrent state per node (32 v-heads × 128 × 128 × f32 ≈ 2 MB per
   node; ×8 nodes ≈ 16 MB scratch) and restore along the DFS path —
   `RollbackRows`/`ApplyGdnChains` provide the primitives, but branch
   state management is new. PLE conv state per node is small
   (`ple_anc`). Verify walk on host picks the longest accepted path;
   commit truncates states to that path (existing chain rollback
   machinery, generalized to a path).
3. **Suffix graft.** When SAM/PromptLookup has a candidate continuation,
   insert its first tokens as tree branches (or replace the
   lowest-expected-value leaves), instead of only appending after the
   chain (`D2Append` today).
4. **Sampled tree rejection sampling.** Deferred: correct tree
   rejection sampling needs the conditional proposal distribution over
   paths; the chain policy's exactness argument does not transfer
   trivially. Greedy first.

Expected gain: literature and the reference engine suggest +10–30%
accepted length at equal node budget on uncertain text; near zero on
repetitive text (chain acceptance already saturates — tg128 bench text
vs bench6 spread here is 224 vs 145 tok/s). Gate: greedy 0-diff against
`--mode nospec` via `test_speculative_verification` before any speed
claim (Gate A discipline).

## Whole-step graph capture (the launch lever)

Ceiling from measurement: ~9% of decode wall is diffuse launch gaps on
IQ3 (less on Q4_K_XL, whose kernels are longer). Fork precedents:
`Dflash2::Propose` captures per-session graphs keyed by shape
(graph cache ≤ 32 entries, `dflash2.cpp`); the verify/AR forward in
`rocm/batch.cpp` ends in `hipStreamSynchronize` (capture boundary),
allocates nothing per step (hipMalloc only at init), but
`executor_layers.cpp` forks a side stream in one path — capture needs
event fork/join or the global capture mode, plus per-(session, width,
mode) keying like the propose cache and invalidation on scratch
reallocation. Plan: capture the single-session AR forward first
(fixed 1-row buffers), A/B `gufo bench` tg128, then DFlash2 verify
rows by width. Fall back to direct launches on any capture failure;
never capture across the host sampling sync.

## Non-goals

- Porting their CUDA/Metal kernels (wrong ISA), their weight packs
  (NVFP4/.q4iq/stile repacks are weight transforms; the fork's rule is
  original packages on disk only), or their `df_conf=0` default
  (on a 256 GB/s unified bus, verify rows are not free — the measured
  width curve above is the evidence).
