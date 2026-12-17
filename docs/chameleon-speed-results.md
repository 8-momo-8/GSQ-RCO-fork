# Chameleon — Speed Results (Strix Halo, Gufo fork)

Measured results for **Chameleon**, a LoRA-merged quantized finetune of
Qwen4-35B-A3B (GSQ IQ3_S-family experts and UD-Q4 variants), served with this
fork (`gsq-rco-iq3` branch). Sections 1–4 are the 2026-12-15 comparison run
(tags `.1`–`.4`); section 0 records the 2026-12-17 `.5` update. All comparisons
are against the corresponding stock base model on the identical engine build,
draft pack, and commands.

Model files: <https://huggingface.co/8-momo-8/chameleon>

## Environment & method

| Item | Value |
|---|---|
| SoC / GPU | AMD Ryzen AI MAX+ 395, Radeon 8060S (`gfx1151`), ROCm/HIP |
| Memory | 128 GiB unified |
| OS / toolchain | CachyOS Linux, system Clang 23, `build/npu-port` binary |
| Prefill | NPU+GPU: whole-projection XDNA offload (`GUFO_NPU_DIR=tools/npu`); GSQ two-bank at ≥8192 |
| Draft | DFlash2 `dflash2-q4_0-sel4.pack` (`--speculative dflash2`) |
| Bench command (A/B cells) | `./gufo bench -m <model> -p <2048\|8192> -n 128 -r 1` |
| Bench command (C cell) | `./gufo bench -m <model> -p 2048 -n 256 -d 32768 -r 1` |
| Bench command (long) | `./gufo bench -m <model> -p <16384\|32768> -n 128 -r 1` |
| Serve sampling | temperature 0 unless a row says otherwise |
| Context (serve) | `-c 65536 -j 2` |

> Speeds are specific to this NPU+GPU engine build on Strix Halo. The GGUF
> files themselves run in other GGUF engines/GPUs; the numbers do not transfer.

---

## 0 · v0.42.0-gsq-rco.5 update (2026-12-17)

Engine commit `9695d6e5`, GPU-only unless noted, temperature 0.

| Chameleon GSQ six-prompt suite | Prefill t/s | Decode t/s |
|---|---:|---:|
| prose_4k | 3254 | 84.7 |
| code_4k | 3293 | 181.8 |
| prose_32k | 3274 | 89.1 |
| code_32k | 3258 | 168.8 |
| prose_128k | 3111 | 86.5 |
| code_128k | 3015 | 166.1 |
| **Mean** | **3201** | **129.5** |

- Warm quick 3-case (`prose_4k`/`code_4k`/`code_32k`): prefill **3254 / 3293 / 3258**, decode **85 / 182 / 176** t/s.
- With NPU two-bank (`GUFO_NPU_DIR`): `code_32k` prefill **~3.4–3.51k t/s**. IQ prompts below 8192 tokens stay GPU-only without NPU staging.
- UD-Q4_K_XL quick suite: prefill **3433–3743**, decode **85.2 / 119.2 / 152.2** t/s.
- Matched A/B vs previous engine commit `66bf9cc5`: prefill **+2.6–3.5%**, quick outputs exact, decode neutral within noise.
- Cold 41 GB PLE/ngram page cache: ~1.8–2.5k prefill until the table's random-read pages are warm (~10k IOPS floor); no resident RAM loading is enabled by default.

---

## 1 · Headline bench comparison (rerun cells A/B/C + first runs)

### Prefill — tokens/s (higher is better)

| Cell | Chameleon GSQ | Stock Swift GSQ | Δ Chameleon |
|---|---:|---:|---:|
| pp2048 (rerun A) | **3,301.80** | 3,251.66 | **+1.5%** |
| pp8192 (first run) | 3,746.30 | ≈3,749–3,751 | ≈ −0.1% (tie) |
| pp8192 (rerun B) | **3,696.23** | 3,576.44 | **+3.3%** |
| pp2048 @ d32768 (C) | **3,074.56** | 3,038.05 | **+1.2%** |
| pp16384 | 3,607.01 | — not measured | — |
| pp32768 | **3,618.96** | 3,617.77 | **+0.0% (tie)** |

| Cell | Chameleon UD | Stock UD | Δ Chameleon |
|---|---:|---:|---:|
| pp8192 (first run) | **3,873.08** | ≈3,863–3,877 | within ±0.3% (tie) |
| pp32768 | 3,795.96 | — not measured | — |

### Decode — tokens/s (higher is better)

| Cell | Chameleon GSQ | Stock Swift GSQ | Δ Chameleon |
|---|---:|---:|---:|
| tg128 (first run) | **87.99** | ≈80.2 | **+9.7%** |
| tg128 (rerun A) | 90.00 | 91.40 | −1.5% |
| tg128 (rerun B) | 88.46 | 75.70 | +16.9% ⚠ |
| tg256 @ d32768 (C) | **173.38** | 171.21 | **+1.3%** | |
| tg256 @ d32768 (**GPU-only**, C cell, no NPU) | **191.33** | — not measured | — |

| Cell | Chameleon UD | Stock UD | Δ Chameleon |
|---|---:|---:|---:|
| tg128 (first run) | 81.36 | ≈83.9 | −3.0% |
| tg128 (pp32768 run) | 85.13 | — | — |

> ⚠ tg128 is a single 128-token synthetic cell: small-sample variance is large
> (stock rerun A→B swings 91.40 → 75.70 on the identical cell because draft
> hits differ). Treat first-run A/B pairs as indicative; the C cell
> (tg256 @ 32k depth, lookup-assisted) and the live serve medians in §3 are
> the more stable decode measures.
>
> UD rows use the internal `chameleon-ud` build logged by the bench; the
> published UD-Q4 file (`chameleon-ud/chameleon-ud-Q4.gguf`) was not
> separately benched — see the HF card hash list.

### Draft acceptance behind those numbers

| Run | Chameleon GSQ | Stock Swift GSQ | Chameleon UD |
|---|---:|---:|---:|
| pp2048 / tg128 (A) | 60/91 (65.9%) | 59/91 comb. (64.8%), DFlash 59/82 (72.0%) | — |
| pp8192 / tg128 (B) | 62/97 (63.9%) | 49/81 (60.5%) | — |
| pp16384 / tg128 | 62/97 (63.9%) | — | — |
| pp32768 / tg128 | 62/97 (63.9%) | 49/81 (60.5%) | 58/96 (60.4%) |
| tg256 @ d32768 (C) | 217/230 comb. (94.3%), DFlash 34/47 (72.3%) | 214/227 comb. (94.3%), DFlash 38/51 (74.5%) | — |
| tg256 @ d32768 (**GPU-only**) | 221/224 comb. (98.7%), DFlash 39/42 (92.9%) | — | — |

> **GPU-only note:** C cell with `GUFO_NPU_DIR` unset: pp2048 @ d32768
> **3,029.74 t/s** (vs 3,074.56 NPU+GPU) and tg256 @ d32768 **191.33 t/s**
> (vs 173.38; decode is GPU-side either way — acceptance/sample variance).

---

## 2 · Long-context prefill scaling

Sustained ~3.6k tok/s (GSQ) / ~3.8k tok/s (UD) out to 32k — **no cliff**:

| Prompt tokens | Chameleon GSQ pp | Chameleon UD pp | Stock Swift GSQ pp |
|---:|---:|---:|---:|
| 2,048 | 3,301.80 | — | 3,251.66 |
| 8,192 | 3,746.30 / 3,696.23 (rerun) | 3,873.08 | ≈3,750 / 3,576.44 (rerun) |
| 16,384 | 3,607.01 | — | — |
| 32,768 | 3,618.96 | 3,795.96 | 3,617.77 |

---

## 3 · Live serve speeds (per-request medians from serve logs)

Short-prompt prefill here is overhead-bound (prompts of a few hundred
tokens); the headline prefill rates are the bench cells in §1–§2.

| Workload (serve `-c 65536`, DFlash2 pack) | n | Chameleon decode med | Stock decode med | Chameleon prefill med | Stock prefill med | Accept med (Cham / Stock) |
|---|---:|---:|---:|---:|---:|---|
| Intelligence, thinking off (BFCL/MATH/IFEval) | 150 ea. | **150.1** | 146.3 | 1,659 | 1,802 | 79.0% / 77.9% |
| Intelligence, xhigh | 150 ea. | **140.4** | 133.8 | 1,808 | 1,727 | 75.9% / 74.9% |
| Coding xhigh/8k (HumanEval 164 + LCB-40, first run) | 204 ea. | **193.0** (p90 240.2, max 275.0) | 183.8 (p90 225.0, max 260.3) | 1,532 | 1,633 | 88.4% / 86.2% |
| LiveCodeBench-25, xhigh/32k/temp0 | 25 ea. | **176.0** | 153.1 | 2,222 | 2,530 | 86.2% / 79.1% |
| LiveCodeBench-25, low/8k/temp0 | 25 ea. | 138.5 | **142.8** | 2,339 | 2,457 | 77.0% / 74.6% |
| Frontier xhigh (19 probes) | 19 ea. | 137.1 | **144.0** | 585 | 670 | 80.4% / 77.8% |

### LiveCodeBench-25 condition totals

| Condition | Model | Score | Reasoning tok (total) | Wall |
|---|---|---:|---:|---:|
| xhigh / 32k / temp0 | Chameleon GSQ | 13/25 | 330,040 | 2,078s |
| xhigh / 32k / temp0 | Stock Swift GSQ | 13/25 | 317,029 | 2,212s |
| low / 8k / temp0 | Chameleon GSQ | 11/25 | **72,304** | **617s** |
| low / 8k / temp0 | Stock Swift GSQ | 11/25 | 94,452 | 792s |

---

## 4 · Per-task speeds — Chameleon GSQ, LiveCodeBench-25 (low/8k/temp0)

From the serve log (`decode_tps`/`prefill_tps` per request), item order =
bench order. Full machine-readable records:
`results/per-task/bench-cham-gsq-lcb25-low8k.per-task.jsonl` on HF
(<https://huggingface.co/8-momo-8/chameleon>).

| Item | Result | Prompt tok | Gen tok | Duration | Prefill t/s | Decode t/s | Draft accept |
|---|---|---:|---:|---:|---:|---:|---:|
| abc389_f | FAIL | 1154 | 8192 | 68.4s | 2198 | 120.7 | 74% |
| abc394_e | FAIL | 785 | 7179 | 57.0s | 2283 | 126.7 | 75% |
| abc392_a | PASS | 308 | 53 | 0.5s | 1934 | 171.0 | 83% |
| abc389_e | FAIL | 382 | 8192 | 72.5s | 2101 | 113.3 | 71% |
| abc387_f | FAIL | 398 | 5665 | 44.9s | 1933 | 126.9 | 77% |
| abc388_f | FAIL | 559 | 8192 | 73.1s | 2398 | 112.4 | 67% |
| abc391_a | PASS | 257 | 71 | 0.6s | 1598 | 180.4 | 87% |
| abc399_c | PASS | 410 | 190 | 1.2s | 2219 | 188.7 | 89% |
| abc395_e | FAIL | 935 | 536 | 3.6s | 2718 | 164.5 | 87% |
| abc400_g | FAIL | 1024 | 227 | 1.8s | 2672 | 165.3 | 87% |
| arc191_d | FAIL | 666 | 8192 | 74.3s | 2474 | 110.6 | 71% |
| abc399_b | PASS | 705 | 89 | 0.9s | 2403 | 138.5 | 64% |
| arc194_a | FAIL | 618 | 8192 | 74.4s | 2652 | 110.5 | 65% |
| arc190_d | FAIL | 859 | 1865 | 15.5s | 2520 | 123.4 | 73% |
| abc392_b | PASS | 450 | 105 | 0.7s | 2339 | 203.4 | 98% |
| abc396_b | PASS | 660 | 130 | 1.0s | 2464 | 189.3 | 87% |
| abc400_b | PASS | 364 | 94 | 0.7s | 2210 | 188.2 | 94% |
| abc388_a | PASS | 248 | 25 | 0.3s | 1868 | 197.5 | 95% |
| abc395_f | FAIL | 864 | 8192 | 64.1s | 2755 | 128.5 | 75% |
| abc394_c | FAIL | 563 | 271 | 2.4s | 2253 | 127.7 | 70% |
| abc397_d | PASS | 354 | 495 | 3.8s | 2157 | 137.3 | 69% |
| abc396_a | PASS | 468 | 93 | 0.6s | 2484 | 209.2 | 94% |
| arc195_d | FAIL | 601 | 8192 | 37.7s | 2604 | 218.5 | 89% |
| abc398_b | FAIL | 396 | 94 | 0.8s | 1990 | 160.4 | 92% |
| abc398_g | PASS | 637 | 1938 | 15.8s | 2578 | 125.0 | 73% |

Summary: **decode median 138.5 t/s** (mean 153.5, range 110.5–218.5) ·
**prefill median 2,339 t/s** (range 1,598–2,755, short-prompt overhead-bound).
Decode speed tracks draft acceptance: ~65–77% acceptance → 110–128 t/s;
87–98% → 165–209 t/s. Passing items are mostly sub-second to ~4s; nearly all
wall time is the capped failures.

---

## 5 · Usual run command (4 sessions, 100 GB disk cache) — Chameleon, improved params

The author's usual long-context serve setup (recovered from chat history:
4 parallel sessions `-j 4`, 100 GB component disk cache, `xhigh` effort,
port 8089), adapted for Chameleon with the improved parameters — **NPU
prefill on** and the **DFlash2 `.pack`** drafter:

```sh
cd /home/mo/ai/gufolab/GSQ-RCO-fork/build/npu-port
export GUFO_NPU_DIR=/home/mo/ai/gufolab/GSQ-RCO-fork/tools/npu

./gufo serve llm \
  -m /home/mo/ai/chameleon/chameleon-gsq/chameleon-gsq.gguf \
  --mmproj /home/mo/ai/chameleon/chameleon-gsq/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --speculative dflash2 \
  --dflash-model /home/mo/ai/gufolab/models/gsq-rco-iq3/dflash2-q4_0-sel4.pack \
  --reasoning-effort xhigh \
  --cache-disk /home/mo/ai/gufolab/models/ud-gufo-cache \
  --cache-disk-bytes 100000000000 \
  -j 4 -i 127.0.0.1 -p 8089 \
  --served-model-name CHAM-GSQ
```

UD-Q4 variant — swap three args:

```sh
  -m /home/mo/ai/chameleon/chameleon-ud/chameleon-ud-Q4.gguf \
  --mmproj /home/mo/ai/chameleon/chameleon-ud/mmproj-F16.gguf \
  --served-model-name CHAM-UD
```

Notes: `-j 4` = 4 parallel sessions; `--cache-disk-bytes 100000000000` =
100 GB on-disk component cache (long-context checkpoint reuse; the cache is
content-addressed, so the existing `ud-gufo-cache` directory is kept).
Sampling stays `temperature 0` for reproducible quality (see §6);
`--reasoning-effort xhigh` sets the server default, clients can still
override per request. For the measured bench configuration used in §1–§4
(single-session `-j 2 -c 65536`, no disk cache), see the serving example on
the HF card instead.

---

## 6 · Findings

- **Prefill parity at scale, small Chameleon edge on reruns.** The merged
  files recover the runtime-LoRA prefill tax measured earlier (−17–22% with
  `--lora`): pp8192 within ±0.1% on first runs, +3.3% on the rerun pair;
  pp32768 a dead tie (3,618.96 vs 3,617.77). No long-context cliff to 32k.
- **Decode: synthetic tg128 is noisy; live decode is not.** Single-cell
  tg128 swings ±15% run-to-run on identical commands. In live serve medians
  Chameleon is equal or ahead in most workloads (coding 193.0 vs 183.8;
  LCB-25 xhigh 176.0 vs 153.1; intelligence-off 150.1 vs 146.3; xhigh
  140.4 vs 133.8), behind on low/8k LCB (138.5 vs 142.8) and frontier
  (137.1 vs 144.0). The tg256 @ 32k-depth cell is +1.3% (173.38 vs 171.21)
  with both models at 94.3% combined (lookup-assisted) acceptance.
- **Short-prompt serve prefill (1.5–2.5k t/s medians) is overhead-bound** and
  must not be confused with the bench prefill rates (3.0–3.9k t/s on
  2k–32k prompts) — per-request fixed costs dominate at a few hundred tokens.
- **Acceptance predicts decode speed.** Across serve logs, median draft
  acceptance of 89% (coding) vs 77% (low/8k LCB) tracks the decode-median
  drop (193 → 138 t/s for Chameleon). Repetitive/boilerplate stretches spike
  to 246–252 t/s at ~95% acceptance.
- **Known failure mode:** at xhigh effort some hard items loop in reasoning
  to the token cap with no code (captured `abc389_f` text: 98.4% unique
  8-grams in the first third, 23.9% in the last, paragraphs repeating 9×).
  Mitigation: finite caps (8k low / 32k xhigh). Temp 0.3/0.6 subsets did not
  rescue always-capped items; **keep temperature 0**, ~20k reasoning
  allowance at xhigh (hardest pass needed 17,621; median pass 35).

## 6 · Raw artifacts

- Bench logs: `speed-*.log`, `*-bench-p8192.log` (local eval archive)
- Serve logs + per-task JSONL: HF repo `results/`
  (<https://huggingface.co/8-momo-8/chameleon>)
- Full publication record: `results/PUBLICATION_RECORD.md` on HF,
  canonical copy at `~/ai/freehand-merged/PUBLICATION_RECORD.md`

*Branch: `gsq-rco-iq3` · Engine tag: `v0.42.0-gsq-rco.1` · This document was
added to the branch after the tag; engine code is unchanged.*
