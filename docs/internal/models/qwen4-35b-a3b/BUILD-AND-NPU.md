# Qwen4-35B-A3B builds: GPU-only vs XDNA NPU prefill

Two build directories, same source. You pick at runtime which binary to run.

| Build dir | Binary | GPU path | NPU path |
|---|---|---|---|
| `build/release` | `build/release/gufo` | yes | compiled out (stub) |
| `build/npu-port` | `build/npu-port/gufo` | yes | compiled in; on by default when designs are found (opt out with `GUFO_NPU_DIR=` or `GUFO_NPU_WHOLE=0`) |

Numerics: with the same HIP compiler (below), both binaries produce
**identical** logits on the GPU path (validate-prefill RMSE
0.569711 / cosine 0.989383 on UD-Q4_K_XL, `--validate-prefill 2048`).

## Test system snapshot (2026-12-15)

| Component | Detail |
|---|---|
| Kernel | Linux `7.3.8-1-cachyos` (`#1 SMP PREEMPT_DYNAMIC`, built 2026-12-06 with clang/LLD 23.1.5) |
| CPU | AMD Ryzen AI MAX+ 395, 16 cores / 32 threads, 5,188 MHz max, AVX-512 (F/DQ/IFMA/CD) |
| Memory | 124 GiB visible (128 GiB LPDDR5X unified, minus carveouts) |
| GPU | Radeon 8060S, `gfx1151`, 40 CU, 2,900 MHz max (PCI `c5:00.0` rev c1) |
| GPU driver | in-tree `amdgpu` (`amdgpu.ko.zst`, srcversion `F467A87F3021ED5E90310A5`) |
| NPU | AMD XDNA2, Strix Halo rev 11 (PCI `c6:00.1`), device `/dev/accel/accel0` |
| NPU driver | in-tree `amdxdna` (GPL, srcversion `E27BC72D97A6CD774D5612F`) |
| ROCm | Platform 10.2.0, HIP 7.17.0 (`/opt/rocm`) |
| Compilers | This build (`build/npu-port`): host `/usr/bin/c++` = GCC 16.2.1, HIP `/usr/bin/clang++` = clang 23.1.5. ROCm AMD clang 24.0.0git (`bdc35841`) at `/opt/rocm/lib/llvm/bin/clang++` is installed but was not used for this build dir |
| Gufo build | `build/npu-port/gufo`, RelWithDebInfo, `GPU_TARGETS=gfx1151`, `GUFO_ENABLE_NPU=ON`, commit `34b6e56d`, Extension API 0.3.97, discovery selection, version string `development (unknown)` |
| NPU runtime | `GUFO_NPU_DIR=tools/npu`: `runtime_mk` (runtime-M), `final_4096x2560x1024_128x64x128.xclbin`, `fabric-clock.sh`. Serve log engages it as prefill offload: whole `ssm_in` of 30 layers + whole `attn_qkv` of 10 layers, two-bank at `n=8192`; decode stays on GPU |

## Build commands (Strix Halo, gfx1151)

GPU-only (Ninja):

```sh
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  -DCMAKE_HIP_COMPILER=/usr/bin/clang++ \
  -DGPU_TARGETS=gfx1151 \
  -DGUFO_ENABLE_NPU=OFF
ninja -C build/release gufo
```

NPU-capable (Makefiles or Ninja; generator does not matter, compiler does):

```sh
cmake -S . -B build/npu-port -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  -DCMAKE_HIP_COMPILER=/usr/bin/clang++ \
  -DGPU_TARGETS=gfx1151 \
  -DGUFO_ENABLE_NPU=ON \
  -DGUFO_XRT_INCLUDE_DIR=/usr/include \
  -DGUFO_XRT_LIB_DIR=/nix/store/f1sqyi01ryvc9gvmdlmb5m2h01p1c6f6-xrt-amdxdna-2.26-06c43a7/lib
make -C build/npu-port gufo -j16
```

Requirements for the NPU build: XRT headers (`xrt/xrt_bo.h`, here
`/usr/include`) and `libxrt_coreutil.so.2` / `libxrt_core.so.2` in
`GUFO_XRT_LIB_DIR` (here the nix `xrt-amdxdna` store path; check with
`ls /nix/store/*xrt-amdxdna*/lib/libxrt_coreutil.so.2`).

**Use the same HIP compiler for both builds** (`/usr/bin/clang++`, clang
23.1.5 on this machine). Building one with ROCm's bundled clang
(`/opt/rocm/lib/llvm/bin/clang++`, AMD clang 24) changes `-ffast-math`
reassociation in the wide kernels: validate RMSE drifted 0.570 → 0.653
and prefill slowed ~7% with *no NPU involved*. That was the entire
"NPU quality loss" — a compiler-version artifact, verified by rebuilding
npu-port with `/usr/bin/clang++` (RMSE back to 0.569711, object code for
`executor_passes.cpp` bit-identical between builds).

## Runtime: engaging the NPU

```sh
export GUFO_NPU_DIR=$PWD/tools/npu   # optional override: designs are found by default
./build/npu-port/gufo serve llm ...  # same flags as GPU serve
```

- NPU prefill is on by default whenever the designs are found beside the
  binary (`tools/npu`, as in this checkout). Set `GUFO_NPU_DIR=` or
  `GUFO_NPU_WHOLE=0` for GPU-only prefill; an explicit `GUFO_NPU_DIR`
  overrides the design path. Program files live in `tools/npu/runtime_mk/`
  (`final_4096xKx1024_128x64x128.xclbin`, `insts_<rows>x2048x1024_*.txt`).
- Engaged by default when configured: whole-projection ssm_in/attn_qkv
  offload + two-bank prefill for prompts ≥4096 tokens (alternating
  GPU/NPU token groups). Decode never touches the NPU.
- Opt-in only (measured: no speed gain, added logit divergence):
  `GUFO_NPU_Z=1` (z-projection staging), `GUFO_NPU_SHEXP=1`
  (shared-expert staging). Opt-outs: `GUFO_NPU_WHOLE=0`,
  `GUFO_TWO_BANK=0`.
- Without `GUFO_NPU_DIR` the npu-port binary is a plain GPU binary when its designs cannot be found beside it; explicitly empty `GUFO_NPU_DIR=` opts out even in a checkout.

## Measured results (UD-Q4_K_XL native GGUF, gfx1151, 2026-12-14)

Prefill (`gufo bench`, AR, d0). Validate = batched vs 1-token sequential
divergence at 8192 tokens (both run on GPU; lower is closer).

| Config | pp2048 | pp4096 | pp8192 | pp16384 | validate-8192 RMSE / cosine |
|---|---|---|---|---|---|
| GPU only | 3462–3544 | 3655 | 3789 | 3742 | 0.1987 / 0.99874 |
| NPU whole+two-bank (default) | 3510 | ~3970* | 3966–4018 | 3903 | 0.2432 / 0.99837 |
| NPU + shexp (`GUFO_NPU_SHEXP=1`) | — | — | 4018 | — | 0.3584 / 0.99730 |
| shexp only (`GUFO_NPU_WHOLE=0`) | — | — | 3796 | — | 0.2501 / 0.99837 |

\*pp4096 from the two-bank run; not directly comparable to AR pp4096.

Decode is unaffected (tg32 ≈ 60–61 tok/s, MTP tg128 ≈ 88 tok/s with or
without NPU). NPU gain is prefill-only, ≈ +5% at 8192 tokens, with a
small logit-divergence increase (cosine 0.99874 → 0.99837). Top-1
(`scalar_winner_rank=1`) unchanged everywhere.

## DFlash2 drafters: `.pack` (DF2P) vs GGUF — quality check

Speculative verification is exact by construction; the drafter only
affects acceptance/speed. Measured on UD-Q4_K_XL, release binary:

| Drafter | tg128 d0 | acceptance d0 | tg128 @d8192 | acceptance @d8192 |
|---|---|---|---|---|
| `dflash2-q4_0-sel4.pack` | 83.8 | 55/86 (64.0%) | 89.7 | 68/86 (79.1%) |
| `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | 83.9 | 56/92 (60.9%) | 90.1 | 67/91 (73.6%) |

No pack-specific quality loss: equal speed, higher acceptance. Greedy
outputs differ between AR / GGUF-drafter / pack-drafter at near-tie
tokens (~token 15–30) — that is the fork-wide wide-verify rounding issue
(`qwen4exp.wide_verification` fails pre-existing at `51fc2966`), not a
pack defect; text stays coherent and correct. Note the bundled Loom
`Qwen4-35B-A3B-DFlash2-Q8_0.gguf` (arch `qwen3_dflash2`) is a different
file from the `.pack` and is rejected by the GGUF loader path.

## Full combination sweep (2026-12-14, UD-Q4_K_XL)

Everything measured against the best-known config; "best" = highest
speed at the lowest validate divergence (batched vs sequential,
8192 tokens; GPU-only baseline RMSE 0.1987 / cosine 0.99874,
pp8192 3789 tok/s).

| Toggle | pp8192 | validate RMSE | Verdict |
|---|---|---|---|
| NPU whole+two-bank (default w/ `GUFO_NPU_DIR`) | 3966–4018 (+5–6%) | 0.2432 | **default on** |
| + `GUFO_NPU_SHEXP=1` | 4018 | 0.3584 | opt-in only (no gain alone) |
| + `GUFO_NPU_Z=1` (with shexp) | 3444* | — | opt-in only; slower than best config |
| + `GUFO_NPU_TB_HILO=1` | 3106 (−22%) | 0.3396 | reject |
| + `GUFO_NPU_TB_ATTN=0` | 3819 | 0.3070 | reject |
| + `GUFO_NPU_TB_STREAMS=0` | 3834 | 0.3147 | reject |
| + `GUFO_NPU_ISOLATE=1` | 3627* | — | no gain |
| `GUFO_NPU_FIXED_M=1` | — | — | unusable: `final_4096x2048x1024_*.xclbin` not shipped (only runtime-K/M variants in `tools/npu/`) |
| whole without two-bank (`GUFO_TWO_BANK=0`) | 3674 | 0.1937 | slower than GPU; overlap is the win |
| `GUFO_DISPATCH_TELEMETRY=1` | tg within noise | — | diagnostic only, no measurable overhead |
| `GUFO_STAGE_TIMES=1` | tg −18% | unchanged | diagnostic only, never in service |
| Release (`-O3` host) vs RelWithDebInfo | within noise (tg128 85.3 vs 87.4) | — | neutral; keep RelWithDebInfo |

\*contended runs (background build); relative order unchanged.

Speculative host-side paths (restored in a test build from
`51fc2966`, matrix over {mtp, dflash2-pack} × {base, SAM, K4V,
SAM+K4V} × {d0, d32768} plus `GUFO_D2_TREE`): **identical drafted/
accepted/lookup counts and identical output hashes in every cell**.
SAM only adds overhead where lookup already hits (d32768 tg
147.7 → 146.4 mtp, 143.4 → 140.9 pack). K4V is a no-op without a
win; D2_TREE is log-only. All three stay removed.

Speculative backends on the current tree (release binary):
mtp tg128 87.4, dflash2-pack 83.8 (acceptance 64.0% d0 / 79.1%
@d8192), dflash2-GGUF 83.9 (60.9% / 73.6%). Best decode config is
mtp where the built-in draft block is wanted, pack otherwise;
both are exact-verification schemes (see pack section above for
the fork-wide wide-verify rounding caveat).

**Recommended serving combo:** `build/npu-port/gufo` with
`GUFO_NPU_DIR=$PWD/tools/npu`, speculative `mtp` or
`dflash2`+`.pack`, no other GUFO_* env. Prefill ≥4096 tokens gets
the NPU overlap; everything else is the merged upstream GPU path.

## Ciru MASTERCLASS vs UD on this machine (2026-12-14)

The Ciru package (`~/ai/ciru-masterclass`, HF `ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS`)
is a **Loom package**: its GGUFs use custom G4 storage (`output.weight`
rejected by the qwen4exp loader: "Invalid GGUF tensor shape or
unsupported storage type"). It runs in GUFO only through the Loom
provider (`--model ~/ai/ciru-masterclass`, preset via
`GUFO_LOOM_PRESET`); no conversion was attempted. UD below is the
native `UD-Q4_K_XL` GGUF on the qwen4exp engine.

Identical API prompts (explain/code/prose, temp 0, 256 output tokens,
wall-clock decode incl. prefill, this machine):

| Config | explain | code | prose | pooled |
|---|---|---|---|---|
| Ciru Loom, `vision-dflash-1m-c8` | 137.9 | 161.4 | 159.3 | **150.2** |
| Ciru Loom, `vision-mtp-1m-c8` | 134.6 | 154.0 | 131.5 | 141.6 |
| UD GUFO, dflash2 `.pack` | 94.1 | 135.1 | 88.4 | 102.2 |
| UD GUFO, mtp | 79.7 | 98.0 | 84.0 | 86.6 |

(Ciru prose stopped at 95 tokens; UD answers spend tokens on
reasoning, so treat pooled gaps as directional, ±10%.)

Published matched-suite numbers (strix.jreb.nl, 13 Dec 2026, mean of
six prompts, 128 output tokens, HTTP):

| Engine/config | Decode | Prefill | KLD vs BF16 |
|---|---|---|---|
| Ciru MASTERCLASS DFlash2 (Loom) | 163.2 | 3870 | 0.1834+ |
| Ciru MASTERCLASS MTP-3 (Loom) | 162.6 | 3694 | 0.1834+ |
| Loom UD-Q4_K_XL DFlash2 | 147.3 | 3915 | 0.1022+ |
| Gufo UD-Q4_K_XL DFlash2 | 119.1 | 3382 | 0.1158 |
| Gufo UD-Q4_K_XL MTP | 118.7 | 3270 | 0.1158 |
| Gufo UD-Q4_K_XL AR | 56.8 | 3394 | 0.1158 |

Verdict: on decode we trail Ciru-on-Loom by ~1.4× on their suite
(119 vs 163) and ~1.5× on ours (102 pack vs 150), consistent across
both workloads. The gap is engine+package (Loom kernels, Ciru G4
weights, its burst-gated drafter), not our flags: our UD numbers
here match the published Gufo rows' ranking. On prefill we are
competitive: GPU-only pp8192 3789 and NPU two-bank 3966–4018
(bench corpus) vs published Gufo 3270–3394 and Ciru-Loom 3870–4020
(their prompts prefill ≤4500 tok, so compare loosely). On quality
(KLD vs canonical BF16) Gufo UD (0.1158) sits between Loom UD
(0.1022+) and Ciru (0.1834+): Ciru's 0-ULP claim is parity against
its own AR, not against BF16.

## Same-clang A/B (2026-12-14, ROCm AMD clang 24 vs system clang 23)

Both build dirs rebuilt with ROCm clang (`/opt/rocm/lib/llvm/bin/clang++`,
24.0.0git) — the same compiler as the upstream binary built for
comparison — to isolate the fork-vs-upstream decode gap. API bench
(3 prompts, think-off, GGUF drafter, warmup-discarded, 2 alternating
rounds); AR step speed identical (61.7 vs 61.5 tok/s).

| Binary | Pooled decode | explain/code/prose |
|---|---|---|
| Upstream + clang24 | 118.3 | 110.5 / 150.8 / 98.6 |
| Fork + clang24 | 112.5 | 104.0 / 142.6 / 95.3 |
| Fork + clang23 (earlier) | 115.9 | 110.5 / 142.2 / 95.6 |

Draft acceptance and rounds are identical fork-vs-upstream, so the
residual ~5% pooled gap is per-round step time in fork-specific
executor paths, not acceptance and not explained by the grouped
Q8_0 kernel rounding form (reverting that hunk changed nothing).
Prefill under clang24: GPU pp8192 3429, NPU two-bank 3747 (+9.3%)
vs clang23 GPU 3789 / NPU 3966–4018. Validate-2048 RMSE: clang23
0.5697, clang24 0.6527 (upstream clang24: 0.6746) — divergence
metric only; AR greedy outputs are compiler-specific but coherent
either way.

Practical guidance: clang23 builds are faster on prefill (+10%)
and decode in this fork; clang24 matches upstream's toolchain.
Pick per the table above; both build dirs currently carry system clang 23 (the faster configuration, re-verified: validate-2048 RMSE 0.569711, NPU pp8192 3940).
NPU active command: `GUFO_NPU_DIR=$PWD/tools/npu ./build/npu-port/gufo serve llm ...`

## Aggregate c4 @ ~44k prompt, prompt lookup (2026-12-14)

Four concurrent clients (`-j 4` sessions), identical 43,841-token
repetitive prompt (shared-prefix cache active), 256 output tokens,
temp 0, think off. Wall includes queueing; agg_total = (prompt +
completion tokens)/wall.

| Config | Wall | agg_total | agg_decode | Plan | Draft acc |
|---|---|---|---|---|---|
| Fork UD mtp | 50.4s | 3500 | 20.3 | serial-fallback | 214/252 (85%) |
| Fork UD pack | 16.8s | 10513 | 61.0 | batched-w4 | ~88–99% |
| Fork GSQ pack | 19.6s | 8997 | 45.1 | batched-w4 | 65–99% |
| Fork GSQ mtp | — | — | — | — | HTTP 500: unsupported embedding format |
| Upstream UD mtp | 53.3s | 3307 | 19.2 | serial | 211/259 (81%) |
| Upstream UD gguf-dflash2 | 62.1s | 2839 | 16.5 | serial | ~76% |
| Upstream GSQ | — | — | — | — | model rejected (no provider) |
| Loom UD (GUFO provider) | — | — | — | — | package kernel compile fails (TARGET/034 in head_q6_k.loom vs bundled runtime) |

Notes: mtp serving is serial-fallback in both GUFOs at c4 (users
queue); fork dflash2 (pack) batches (`batched-w4`) and reuses the
full prefix cache, hence the aggregate lead. Prompt lookup at this
depth is what makes mtp acceptance 81–85% here vs 64% at d0.
GSQ+mtp serving 500 is a fork bug (embedding format on the MTP
path); GSQ+pack works. Loom UD package needs a runtime matching
its program revision; the Ciru package (same provider) works.

## Aggregate c4 re-measured with the official serving bench (2026-12-14)

The hand-rolled aggregate above is superseded by
`tools/gufo/serving_bench.py` (the tool behind the canonical
artifacts): `--prompt-file long.txt --prompt-repeat 2` (38,371-token
prompt), `--concurrency 4 --warmup 1 --repetitions 1
--max-tokens 256 --temperature 0`, servers `-j 4`, think off.
All plans serial-fallback under synchronized rounds.

| Config | agg_total tok/s | prefill (median) | decode (median/req) | acceptance |
|---|--:|--:|--:|--:|
| Fork UD pack | 3038 | 3250 | 102.8 | 77.7% |
| Fork UD mtp | 3010 | 3256 | 91.7 | 70.3% |
| Fork GSQ pack | 2743 | 2896 | 105.6 | 68.4% |
| Upstream UD gguf-dflash2 | 2938 | 3093 | 111.5 | 77.6% |
| Upstream UD mtp | 2722 | 2922 | 94.0 | 74.8% |

Fork prefill is ahead here (+11% mtp, +5% dflash2 vs upstream on the
identical prompt); upstream decode per request leads pack by ~8%.
GSQ+mtp serving still 500s in fork (above); upstream cannot load
GSQ. Loom UD package still fails kernel compilation on the bundled
runtime (TARGET/034); no Loom-engine aggregate number exists here.

## Real-life agent test (OpenCode subagents, 2026-12-14)

Actual OpenCode subagents (general agent, tools enabled) against
local servers; exact per-request prefill/decode from server logs.

**Fork single** (UD, auto+NPU, LRU task then long analysis task):
LRU task 5 requests, 1422 tok, decode median 133.9, draft acc
74.8%, ~6.5k cached tok/turn. Long task (read 2105-line file in
chunks, write 1435-word analysis): 18 requests, 6194 tok, big-chunk
prefill 3287–3535 tok/s, decode median 108.8 (max 172.4 on
lookup-heavy writes), draft acc 63.4%, cache grew to 38.5k tokens.

**Fork 4x parallel long** (big2 analysis, big3 duplicates, big4 API
catalog, big1 tests; loop tail of one agent excluded): 67 requests,
23,291 tok generated in 167s wall, per-request decode median 69.1
(4 sharing), draft acc 66.4%, big prefills 3100–3400 tok/s each,
plans mostly batched-w2/w3/w4. One agent looped 165 requests
(12,474 tok) re-verifying a finished file until nudged — greedy
tool-call repetition self-sustained by lookup copies; not caught
by the reasoning-loop guard (which watches reasoning tokens only).

**Loom single** (Ciru package, dflash preset, same long task shape):
13 requests, 11,468 tok (2339-word analysis — more verbose),
big-chunk prefill 3526–3833 tok/s, decode median 149.0 / mean 152.0
(max 216.7), draft acc 18.8% (8461/45105 — wide proposals, low
acceptance, fast rounds), cache to 39.9k tokens. No loop.

Reading: on long agent tasks Loom/Ciru decodes ~35% faster per
request than fork UD (149 vs 109 median) with ~8% faster chunk
prefill; fork UD compensates under 4-way parallelism via batched
plans (aggregate generated 23.3k tok in 167s wall incl. tool gaps)
and far higher draft acceptance (63–75% vs 19%).

## Hard long tasks x4 parallel: fork vs Loom (2026-12-14)

Same four tasks (read a ~29k-token generated module in chunks, then
analysis / dedup-generator / test-suite / migration-guide with
programmatic verification) run as 4 concurrent OpenCode subagents
on each engine. Exact server-log numbers:

| | Fork x4 (UD auto+NPU) | Loom x4 (Ciru, dflash preset) |
|---|---|---|
| Requests | 85 | 65 |
| Tokens generated | 32,716 | 89,007 (more verbose) |
| Wall (first→last request) | 207s | 636s |
| Generated rate (wall) | ~158 tok/s | ~140 tok/s |
| Per-request decode (median) | 56.4 | 148.3 |
| Draft acceptance | 64.9% | 17.8% |
| Big-chunk prefill (median) | 3245 tok/s | 3561 tok/s |
| Plans | batched-w2/w3/w4 (85/85) | serial-c1 (65/65) |

Caveats: Loom subagents generated 2.7x more tokens (longer reports,
extra verification scripts), so wall times are not identical work.
Loom via GUFO runs sessions=1 (the c8 preset exhausts resources at
-j 4), so its four subagents serialize despite the preset's internal
rows; fork batches them genuinely. Standalone loom-serve was not
tested here. Per-token decode speed still favors Loom/Ciru by ~2.6x
at equal concurrency of one; at four concurrent agents fork's
batching closes the wall-clock gap (158 vs 140 tok/s generated).

## Fork x4 with thinking on vs off, and Loom x4 (2026-12-15)

Same four hard tasks (big6 analysis, big7 dedup, big8 tests, big9
migration), 4 parallel OpenCode subagents each, server-log exact:

| Run | Requests | Generated | Wall | Decode median/req | Draft acc | Big-prefill median |
|---|---|---|---|---|---|---|
| Fork x4 think-off | 85 | 32,716 | 207s | 56.4 | 64.9% | 3245 |
| Fork x4 think-on | 58 ok + 5 failed | 105,655 | 625s | 59.5 | 70.6% | 3112 |
| Loom x4 think-on (sessions=4, -c 262144) | 57 | 109,412 | 557s | 62.7 | 12.2% | 3588 |
| Loom single think-on | 13 | 11,468 | 79s | 149.0 | 18.8% | ~3600-3830 |
| Loom single think-off | 13 | 9,832 | 71s | 157.2 | 17.8% | 2932-3905 |
| Fork single think-off (long) | 18 | 6,194 | 64s | 108.8 | 63.4% | 3287-3535 |

Notes: think-on runs generate ~3x tokens (reasoning), so wall
times are not identical work. Fork think-on x4 hit a server bug:
`invalid qwen4exp continuation frontier` stream errors at ~85k
context under auto backend switching (5 failed requests, dedup
agent stopped; its generator/compact outputs were already valid,
0 mismatches verified independently). Loom at sessions=4 needs
`-c 262144` (full 1M context commits exhaust the pool at -j 4);
its decode phases then batch (batched-w4) like fork.

Lazy NPU open (05bd5b1a follow-up): the XRT device is no longer opened
or staged at load. Opening it at load (and stacking GSQ part tensors)
depressed subsequent GPU decode by ~20-27% in-process (GSQ pack
tg256 d0: 82.9 with eager staging vs 106.6 without; @d32768: 129.8
vs 177.4). EnsureNpuStaged() now runs at the first qualifying prefill
chunk (>=4096 tokens; two-bank >=8192), stacking included. Measured
after: decode-only with GUFO_NPU_DIR set tg256 106.2 (recovered),
UD pp8192 two-bank 4075 tok/s, GSQ @d32768 pack tg256 172.1.

Known issue (accepted): any NPU prefill path (whole or two-bank) uses
block-float tiles whose rounding differs from the GPU F16 WMMA path, so
greedy continuations can flip near-tie tokens vs GPU-only. On
repetitive corpora that paraphrase can also lose prompt-lookup hits
(UD pack @d32768: lookup 167->0, tg 157.5->109.8, while mtp under the
same engaged prefill kept lookup 146/146 and its exact hash). Lookup
itself is healthy (GSQ pack @d32768 NPU: 152/152). For bit-exact
parity with GPU-only serving, run without GUFO_NPU_DIR.
