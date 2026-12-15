# Detailed benchmark report — GSQ-RCO fork (Dec 14–15, 2026)

Machine: Ryzen AI MAX+ 395, Radeon 8060S (gfx1151, 40 CU), 128 GB unified,
XDNA NPU present. Models: UD-Q4_K_XL native GGUF
(`Qwen4-35B-A3B-UD-Q4_K_XL`, Unsloth base + abliteration patches, 33.75 GiB),
GSQ-RCO IQ3_XXS GGUF (fork-only), Ciru MASTERCLASS v6.0 Loom package.
Binary: fork `build/release` (GPU) and `build/npu-port` (NPU, clang 23 unless
noted). Upstream comparison binary built from gufo-org `e03442d9`.
No converted/requantized weights anywhere; native storage only.

## 1. In-process bench (`gufo bench -p 2048 -n 128 -d 0`, coherent corpus)

| Config (UD) | pp2048 | tg128 |
|---|--:|--:|
| AR | 3453–3544 | 61.5 |
| MTP (built-in) | 3315–3439 | **87.4** |
| DFlash2 `.pack` (Q4_0) | 3492 | 83.8 (64.0% acc) |
| DFlash2 GGUF Q4_K_M | 3380 | 83.9 (60.9% acc) |
| `--speculative auto` (new) | 3519 | 85.2 |

Prefill scaling (AR): pp4096 3655 · pp8192 3789 · pp16384 3742 · pp32768 3835 (GPU-only); pp32768 3984 with NPU two-bank.
Deep-context decode (lookup active): mtp tg256 @d8192 **145.0**, @d32768
**156.83** tok/s (lookup 132/132, 146/146 accepted; re-measured after the continuation-frontier fix). Validate-prefill 2048:
RMSE 0.5697, cosine 0.989383 (clang 23); 0.6527 under ROCm clang 24.

Upstream in-process numbers are **not** tg-comparable (its bench still
tiles a ~20-token pattern: mtp tg128 78.7 there vs 87.4 here on the
fork's coherent corpus; upstream dflash2 @d8192 reads 292.8 inflated).

## 2. API bench (3 fixed prompts, temp 0, 256 tok, wall incl. prefill)

| Config | Explain | Code | Prose | Pooled |
|---|--:|--:|--:|--:|
| UD mtp think-on | 79.7 | 98.0 | 84.0 | 86.6 |
| UD mtp think-off | 96.4 | 104.1 | 89.8 | 97.5 |
| UD pack think-on | 94.1 | 135.1 | 88.4 | 102.2 |
| UD pack think-off | 104.0 | 132.5 | 95.0 | 109.3 |
| UD auto think-off (new) | 97.5 | 135.0 | 95.1 | 107.3 |
| UD GGUF-dflash2 think-off (fork) | 110.3 | 139.9 | 102.4 | 117.5 |
| UD GGUF-dflash2 think-off (upstream) | 110.4 | 151.1 | 97.8 | 118.1 |
| UD mtp think-off (upstream) | 93.8 | 109.5 | 91.4 | 98.3 |
| Ciru Loom dflash preset | 137.9 | 161.4 | 159.3* | 150.2 |
| Ciru Loom mtp preset | 134.6 | 154.0 | 131.5* | 141.6 |

*Cir prose completion stopped at 95 tokens. AR step speed fork vs
upstream identical (61.7 vs 61.5 tok/s API). Draft acceptance identical
fork-vs-upstream on GGUF drafter; residual pooled gap ~0.5%.

## 3. Official serving bench (`tools/gufo/serving_bench.py`, c4, 38,371-tok prompt)

Synchronized rounds, `-j 4`, think-off, warmup discarded:

| Config | agg_total | Prefill med | Decode med/req | Acceptance | Plan |
|---|--:|--:|--:|--:|---|
| Fork UD pack | **3038** | 3250 | 102.8 | 77.7% | serial-fallback |
| Fork UD mtp | 3010 | 3256 | 91.7 | 70.3% | serial-fallback |
| Fork UD auto | **3116** | 3302 | 102.4 | 78.5% | serial-fallback |
| Fork GSQ pack | 2743 | 2896 | 105.6 | 68.4% | serial-fallback |
| Upstream UD gguf-dflash2 | 2938 | 3093 | 111.5 | 77.6% | serial-fallback |
| Upstream UD mtp | 2722 | 2922 | 94.0 | 74.8% | serial-fallback |

Decode sum-of-rates (arithmetic; phases serialize): upstream ggufdf
438.8, fork GSQ pack 415.3, fork UD pack 400.5, upstream mtp 388.7,
fork UD mtp 372.7 tok/s. My earlier hand-rolled aggregate (10,513
tok/s) was cache-inflated and is superseded by this table.

## 4. NPU prefill sweep (UD, pp8192 + validate-8192)

| Config | pp8192 | Validate RMSE/cosine |
|---|--:|--:|
| GPU-only (clang 23) | 3789 | 0.1987 / 0.99874 |
| NPU whole+two-bank (default) | **3966–4018** | 0.2432 / 0.99837 |
| + shexp staging | 4018 | 0.3584 / 0.99730 |
| shexp only | 3796 | 0.2501 / 0.99837 |
| whole single-bank (no two-bank) | 3674 | 0.1937 / 0.99874 |
| + TB_HILO | 3106 | 0.3396 / 0.99771 |
| + TB_ATTN=0 | 3819 | 0.3070 / 0.99826 |
| + TB_STREAMS=0 | 3834 | 0.3147 / 0.99783 |
| + ISOLATE | ~3627 (contended) | — |
| FIXED_M | — | unusable: xclbin not shipped |

pp2048 unaffected (whole gated ≥4096); pp16384 GPU 3742 → NPU 3903.
z-projection and shexp staging are opt-in (`GUFO_NPU_Z=1`,
`GUFO_NPU_SHEXP=1`): measured no gain at divergence cost. NPU programs:
`tools/npu/runtime_mk/` via `GUFO_NPU_DIR=$PWD/tools/npu`.

## 5. Compiler A/B (fork, same source)

| | clang 23 (system) | ROCm clang 24 |
|---|---|---|
| validate-2048 RMSE | **0.5697** | 0.6527 |
| pp8192 GPU / NPU | **3789 / 3966–4018** | 3429 / 3747 |
| API dflash2 pooled | 115.9 | 112.5 |
| Upstream (clang24) API pooled | — | 118.3 |

Both build dirs currently carry system clang 23 (fastest measured).

## 6. Speculative host paths (removed after measurement)

SAM (`GUFO_SAM_LOOKUP`), K4V (`GUFO_LOOKUP_K4V`), tree builder
(`GUFO_D2_TREE`): matrix over {mtp, pack} × {base, SAM, K4V, both} ×
{d0, d32768} showed **identical drafted/accepted/lookup counts and
output hashes in every cell**; SAM adds overhead at depth. Removed.
`GUFO_STAGE_TIMES=1`: tg −18% (diagnostic). `GUFO_D2_WIDTH=3/7`:
−5%/−26% vs adaptive. `GUFO_EXPERTS_USED=6`: +4% tg at RMSE
0.570→0.588 (model change, diagnostic only).

## 7. Real-life OpenCode subagent tests (server-log exact)

Single long task (read 2105-line file in chunks → ≥1200-word analysis):

| Run | Requests | Generated | Wall | Decode median | Draft acc | Big-prefill |
|---|---|---|---|---|---|---|
| Fork UD auto+NPU, think-off | 18 | 6,194 | 64s | 108.8 | 63.4% | 3287–3535 |
| Loom Ciru, think-on | 13 | 11,468 | 79s | 149.0 | 18.8% | 3526–3833 |
| Loom Ciru, think-off | 13 | 9,832 | 71s | 157.2 | 17.8% | 2932–3905 |

4× parallel hard tasks (analysis / dedup+equivalence / test suite /
migration guide; ~29k-token files):

| Run | Requests | Generated | Wall | Decode median/req | Draft acc |
|---|---|---|---|---|---|
| Fork x4 think-off | 85 | 32,716 | 207s | 56.4 | 64.9% |
| Fork x4 think-on | 58 ok + 5 failed | 105,655 | 625s | 59.5 | 70.6% |
| Loom x4 think-on (`-j 4 -c 262144`) | 57 | 109,412 | 557s | 62.7 | 12.2% |

Fork think-on hit `invalid qwen4exp continuation frontier` at ~85k
context under auto backend switching (5 failed requests, one agent
stopped; its outputs independently verified 0 mismatches) — bug to
fix. Loom needs `-c 262144` to load at `-j 4` (1M rows exhaust pool).
GSQ+mtp serving 500s in fork (`unsupported embedding format`); GSQ
runs via pack. Upstream cannot load GSQ. Loom UD package fails
kernel compilation on the bundled runtime (`TARGET/034`); Ciru
package works through the same provider.

## 8. Published comparison (strix.jreb.nl, 13 Dec 2026)

Matched suite (6 prompts, 128 out tok): Ciru DFlash2 decode 163.2 /
prefill 3870 / KLD 0.1834; Ciru MTP-3 162.6 / 3694; Loom UD DFlash2
147.3 / 3915 / KLD 0.1022; Gufo UD DFlash2 119.1 / 3382 / KLD 0.1158;
Gufo UD MTP 118.7 / 3270; Gufo UD AR 56.8 / 3394. Our same-protocol
re-runs reproduce the Gufo rows' ranking (fork ≈ upstream within
~2–6% decode, fork ahead on prefill with NPU).

## Best known configurations

- **Serving (general):** npu-port binary + `GUFO_NPU_DIR=$PWD/tools/npu`
  + `--speculative auto --dflash-model <pack>` — best c4 aggregate
  (3116), best code decode with pack fallback, NPU prefill ≥8192.
- **Single-user decode:** mtp (bench) / pack (API code) / auto.
- **GSQ:** pack only (mtp serving broken).
- **Loom/Ciru:** fastest per-token decode; use for single-user work.

## 9. Update 2026-12-15: 32k prefill, backends at depth, think-on agents

Single-pass prefill at 32,768 tokens (bench, UD, clang 23):
GPU-only **3835 tok/s**, NPU two-bank **3969-3984 tok/s** (two-bank
engages per Forward call ≥4096 tok; ≥8192 for bank overlap — bench
depth-fill in <4096 chunks does not engage it, and decode never
uses the NPU).

Backends at 32k depth (`bench -p 2048 -n 256 -d 32768`, GPU-only):

| Backend | pp2048 @d32768 | tg256 @d32768 |
|---|--:|--:|
| mtp | 3213 | **161.3** (re-measured 156.83–161.5 across runs) |
| pack | 3337 | 157.5 |
| auto | 3174 | 154.1 (picked pack path) |

Agent runs with thinking on (xhigh): fork x4 hard tasks generated
105,655 tokens (58 ok requests, median decode 59.5/req shared,
draft acc 70.6%) but hit `invalid qwen4exp continuation frontier`
at ~85k context under auto backend switching — fixed in
`05bd5b1a`/`ac3e187c` (feed predictor after DFlash2 rounds; clamp
draft frontier to kept hidden rows on catch-up). Verified: long
sampled/greedy 4096-token generations and multi-turn follow-ups to
89k context complete with zero frontier errors; bench hashes and
speeds unchanged. Loom single think-off: decode median 157.2
(vs 149.0 think-on), 9832 tokens in 71s. Loom x4 at `-j 4` requires
`-c 262144` (full 1M rows exhaust the pool at load).

GSQ IQ3_S (Swift, uncensored) at 32k single-pass prefill, NPU on
(`bench -p 32768 -n 128 -d 0`, npu-port binary): AR pp 3657 tok/s;
mtp pp 3118 (incl. MTP prompt priming) / tg128 93.1; pack pp 3660 /
tg128 79.9 (49/81); auto pp 3092 / tg128 83.4. GSQ mtp crash fixed
by IQ4_NL row decode + fallible embedding-type mapping (d8e5a98b);
all three GSQ backends share one greedy hash on this bench.

GSQ IQ3_S (Swift) after lazy-NPU + frontier fixes, NPU on
(`bench`, npu-port binary, `GUFO_NPU_DIR` set; whole-projection is
the default NPU path, two-bank opt-in):

| Mode | Value |
|---|---|
| AR prefill pp2048 / pp8192 / pp32768 | 3313 / 3466 / 3412 tok/s |
| AR decode tg128 | 60.3 tok/s |
| mtp decode tg128 (d0) | 102.4 tok/s (69/105) |
| pack decode tg128 (d0) | 91.9 tok/s (59/91) |
| auto decode tg128 (d0) | 96.0 tok/s (64/101) |
| mtp tg256 @d32768 (lookup 148/148) | 140.2 tok/s |
| pack tg256 @d32768 (lookup 156/156) | 160.8 tok/s |
| auto tg256 @d32768 (lookup 149/149) | 140.6 tok/s |

All backends share one greedy hash per workload (d0 `ddf44b9f…`,
@d32768 `6089acb7…`). Validate-prefill 2048: RMSE 0.2993, cosine
0.995343. Back-to-back bench variance on this APU is ±10–25% on
tg256 @d32768 (clock/thermal state); ranges across repeats:
mtp 140–164, pack 130–177 tok/s.

Automatic two-bank selection (2026-12-15): two-bank prefill now
defaults on for IQ-expert (GSQ-RCO) builds and off for UD builds,
detected from routed-expert storage types; `GUFO_TWO_BANK=0/1`
overrides either way. Verified with only `GUFO_NPU_DIR` set: GSQ
pp8192 3744.76 tok/s with two-bank engaged, UD pp8192 3854.88
whole-projection (no engagement), GSQ with `GUFO_TWO_BANK=0`
3484.82. No env var is needed for the per-model defaults.

Draft-width sweep (GSQ pack @32k, two-bank): forced width 5
measured 173.7-177.7 tok/s interleaved vs adaptive 168.6-172.8,
same output hash. But width 5 also measured GSQ fresh decode
75.2 vs 91.9 adaptive (-18%), GSQ whole @32k 143.8 vs 160.9,
GSQ GPU-only @32k 159.5 vs 177.5, UD whole @32k 114.7 vs 157.3,
UD fresh 70.8 vs 83.8. A fixed width cap is rejected; the
confidence-adaptive policy stays.

MTP + two-bank coexistence (2026-12-15): CanForwardPair no longer
rejects mtp_enabled_ sessions; the predictor catches up kv-only
from kept hidden rows after a pair pass (same mechanism as
DFlash2 round-end feeding). Verified in serving: GSQ auto with a
23,140-token prompt engages two-bank (n=8192 banks=4096+4096),
prefill 2926 tok/s over 3 chunks with 6 checkpoint captures,
decode acceptance 77.2%, no frontier errors; following GSQ
single agent run clean (19 requests incl. the API probe, decode
median 99.7, 0 failures). Short bench aggregate after the patch:
GSQ auto pp8192 3360.58 tok/s (two-bank) / tg128 93.99; UD auto
pp8192 3651.15 (whole) / tg128 84.19 — warm-machine numbers,
below fresh-clock peaks (3745 / 3855).

Pack-only aggregate (2026-12-15, `--speculative dflash2` with the
sel4 `.pack`, NPU on with automatic per-model two-bank):

| Model | pp8192 | tg128 (after 8192 prompt) | tg256 @d32768 (lookup) |
|---|--:|--:|--:|
| GSQ IQ3_S | 3751.89 | 80.24 (49/81) | 172.77 (176/176) |
| UD-Q4_K_XL | 3863.64 | 83.92 (55/86) | 157.41 (146/167) |

Pack prefill matches `--speculative none` peaks (GSQ 3748.57,
UD 3851.82 same session) — no priming penalty. UD hashes
unchanged (fresh `57609799…`, @32k `6da8febe…` whole-projection
parity); GSQ @32k hash `bf2e9f7c…` (two-bank path).
