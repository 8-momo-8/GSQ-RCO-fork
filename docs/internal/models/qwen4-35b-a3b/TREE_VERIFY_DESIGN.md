# Tree verification and whole-step graph capture — design spike

Status: spike (December 2026). Step 1 (host tree builder) implemented and
tested; verification kernels not yet built. Motivated by the
`chenwainuo/qwen4_fast` CUDA engine's Wave-24 Lattice-DDTree selector and
static verify graphs, measured against this fork on Strix Halo (gfx1151).

Progress since first draft:
- The December 14 tree-headroom measurement is invalid and must be rerun:
  the greedy diagnostic copied candidate IDs/masses back from the GPU but
  failed to copy them into the request consumed by the tree builder. The
  chain-vs-tree numbers below that measurement reported are not evidence.
  The diagnostic copy is fixed in `dflash2.cpp`.
- `src/runtime/speculative/tree_builder.hpp`: best-first builder over
  per-position candidate probs, DFS output with ancestor masks;
  `qwen4exp.tree_builder` test passes. Synthetic decaying-confidence
  lattice: chain expected accepted 2.79 vs tree 3.34 (+20%).
- The builder's best-first selection order was not itself DFS order. It now
  reorders the selected nodes into DFS order and rebuilds parent ids and
  ancestor masks before returning the tree. This fixes the input contract
  needed by branch-state replay; target verification is still not wired.
- Correction (measured later the same day): single-session decode/
  verify forwards already capture HIP graphs (`Executor::Run` in
  `executor_passes.cpp`, keyed by shape/mode/sparse/chain, positions
  read from the device control block). The earlier "kernarg position"
  blocker does not apply to this path. Remaining gaps: the batched
  `ForwardBatchImpl` and wide-copy paths do not capture, and sampled
  decode still idles ~27% GPU-busy between speculative cycles
  (propose sync + host acceptance walk), which graphs cannot remove —
  only fewer cycles (tree verification) or device-side acceptance can.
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
- Restored TreeBuilder + greedy candidate diagnostic measured on the local
  Plato v5 Heretic UD-Q4_K_M + dymoo DFlash2 `attn_mix` drafter,
  `pp2048` 3662 tok/s and `tg128` 79.02 tok/s (56/125 accepted): over 71
  greedy cycles, expected accepted drafts with an 8-node chain was 88.68
  versus 117.48 for the best-first tree (**+32.5%** at the same node
  budget; median per-cycle ratio 1.31). This is model/drafter-specific
  headroom; tree-aware verification kernels are still required.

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
   machinery, generalized to a path). Kernel hooks verified against
   the current code: the GDN scan's `keep` path already reconstructs a
   state from the full snapshot at `rows[0]` plus per-token operand
   rows, which is exactly branch reconstruction over ancestor operands;
   conv snapshots give per-node windows the same way. Attention is
   the hard blocker: K/V appends land at absolute position slots, so
   siblings at one depth would overwrite each other — tree rows need
   per-node KV scratch plus ancestor-only visibility.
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

Correction: this already exists for the single-session forward.
`Executor::Run` (`executor_passes.cpp`) captures decode/verify passes
per session keyed by (rows, n_logits, speculative, sparse, chain),
with positions/blocks read from the device control block and tokens
from pinned host buffers updated before each replay; propose graphs
are the parallel mechanism in `dflash2.cpp`. Measured propose-graph
misses: 6 per 256-token sampled run — no capture thrash. Remaining
uncaptured paths: `ForwardBatchImpl` (multi-session batches, wide
copies via `ForwardWide`). Extending capture there follows the same
key/fallback pattern; expected gain is bounded by the measured
diffuse launch gaps (~9% greedy), while sampled decode's ~27% idle
is per-cycle host synchronization (propose sync + acceptance walk),
which capture does not address — see tree verification.

## Non-goals

- Porting their CUDA/Metal kernels (wrong ISA), their weight packs
  (NVFP4/.q4iq/stile repacks are weight transforms; the fork's rule is
  original packages on disk only), or their `df_conf=0` default
  (on a 256 GB/s unified bus, verify rows are not free — the measured
  width curve above is the evidence).
