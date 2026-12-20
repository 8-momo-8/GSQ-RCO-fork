# GSQ-RCO fork of Gufo

Downstream fork of [gufo-org/gufo](https://github.com/gufo-org/gufo) optimized for AMD Strix Halo unified-memory systems. This fork adds NPU prefill offload, GSQ expert quantization support, and DFlash2 speculative decoding. All measurements below are on Ryzen AI MAX+ 395 + Radeon 8060S (`gfx1151`, 40 CU), 128 GiB unified memory.

## Quick start

- **Recommended model:** [Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF) — **UD-Q4_K_M** (both shards) + `mmproj-BF16.gguf`
- **NemoChonk uncensored model:** [8-momo-8/nemochonk-mx4i-uncensored](https://huggingface.co/8-momo-8/nemochonk-mx4i-uncensored) — NemoChonk Nano 95B-A7B MX4I uncensored, run on `gfx1151` / `gfx1150` with this fork
- **Alternate model:** [Chameleon GSQ](https://huggingface.co/8-momo-8/chameleon)
- **Engine branch:** `gsq-rco-iq3` (tag `v0.42.0-gsq-rco.8`; engine commit `b45be14d`)
- **Latest results:** [release update below](#latest-release-update-v0420-gsq-rco8-2026-12-17) · [`docs/chameleon-speed-results.md`](docs/chameleon-speed-results.md)

### Build from source

You need to build the engine first (GPU-only or NPU-enabled):

```sh
git clone https://github.com/8-momo-8/GSQ-RCO-fork.git
cd GSQ-RCO-fork && git checkout gsq-rco-iq3

# GPU only (no XRT required)
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_HIP_COMPILER=/usr/bin/clang++ \
  -DGPU_TARGETS=gfx1151 -DGUFO_ENABLE_NPU=OFF
ninja -C build/release gufo

# + NPU (needs XRT headers and libxrt_coreutil.so.2)
cmake -S . -B build/npu-port -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_HIP_COMPILER=/usr/bin/clang++ \
  -DGPU_TARGETS=gfx1151 -DGUFO_ENABLE_NPU=ON \
  -DGUFO_XRT_INCLUDE_DIR=/usr/include \
  -DGUFO_XRT_LIB_DIR=<dir with libxrt_coreutil.so.2>
make -C build/npu-port gufo -j16
```

### Run (after building)

```sh
cd GSQ-RCO-fork/build/npu-port
export GUFO_NPU_DIR=$PWD/../tools/npu

./gufo serve llm \
  -m /path/to/Qwen4-35B-A3B-Plato-v5-Heretic-UD-Q4_K_M-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --speculative dflash2 \
  --dflash-model /path/to/dymoo-attn-Q4_K_M.gguf \
  --reasoning-effort xhigh \
  --cache-disk ./cache \
  --cache-disk-bytes 100000000000 \
  -j 4 -i 127.0.0.1 -p 8089 \
  --served-model-name PLATO-Q4
```

Download the two Plato-v5-Heretic UD-Q4_K_M shards and `mmproj-BF16.gguf` from the recommended model link above. Pass shard `00001` to `-m` and keep both shards in the same directory. `dymoo-attn-Q4_K_M.gguf` was the best measured drafter on Plato; `RadixArk/Qwen4-35B-A3B-Dflash2` is an alternative. To serve Chameleon GSQ instead, download from the alternate model link and use `-m chameleon-gsq.gguf --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf --dflash-model dflash2-q4_0-sel4.pack --served-model-name CHAM-GSQ`.

### Test system (2026-12-17)

- **Machine:** Ryzen AI MAX+ 395 (16 cores / 32 threads), Radeon 8060S (`gfx1151`, 40 CU, 128 GiB unified memory), XDNA2 NPU (`/dev/accel/accel0`)
- **Kernel:** Linux 7.3.8-1-cachyos (PREEMPT_DYNAMIC, built with clang/LLD 23.1.5); in-tree `amdgpu` and `amdxdna` drivers
- **ROCm:** 10.2.0, HIP 7.17.0
- **Compiler:** system GCC 16.2.1 (host) + clang 23.1.5 (HIP) for this build; ROCm AMD clang 24.0.0 also installed
- **Gufo:** RelWithDebInfo, `gfx1151` + NPU on (`build/npu-port`), commit `b45be14d`, Extension API 0.3.106

## Latest release update (v0.42.0-gsq-rco.8, 2026-12-17)

Engine code unchanged from `.6` (`b45be14d`). Documentation release filling all previously missing pp8192 default NPU two-bank, GPU-only, DFlash2 @32K and corpus measurements. Recommended model: **Plato-v5-Heretic UD-Q4_K_M** with the DFlash2 `dymoo-attn-Q4_K_M` drafter. Measurements below use temp 0 on Strix Halo; NPU runs set `GUFO_NPU_DIR`.

### Performance (pp8192, temp 0)

| Model / config | Speculation | Prefill | Decode |
|---|---|---:|---:|
| Plato UD-Q4_K_M, default NPU two-bank | AR | **4,042 ± 2 t/s** | **60.9 ± 0.3 t/s** |
| Plato UD-Q4_K_M, default NPU two-bank | MTP | **3,848 ± 13 t/s** | **99.4 ± 0.2 t/s** |
| Plato UD-Q4_K_M, default NPU two-bank | DFlash2 `dymoo_q4` | **4,019 ± 8 t/s** | **91.5 ± 0.2 t/s** (62.6% acc) |
| Swift UD-Q4_K_XL, default NPU two-bank | AR | **4,125 ± 5 t/s** | **62.5 ± 0.1 t/s** |
| Swift UD-Q4_K_XL, default NPU two-bank | MTP | **3,933 ± 7 t/s** | **100.1 ± 0.4 t/s** |
| Swift UD-Q4_K_XL, default NPU two-bank | DFlash2 `dymoo_q4` | **4,109 ± 4 t/s** | **112.0 ± 0.2 t/s** (68.4% acc) |
| Plato UD-Q4_K_M, GPU-only | AR | 3,746 ± 1 t/s | 60.7 ± 0.3 t/s |
| Plato UD-Q4_K_M, GPU-only | MTP | 3,583 ± 8 t/s | 99.5 ± 0.8 t/s |
| Plato UD-Q4_K_M, GPU-only | DFlash2 `dymoo_q4` | 3,744 ± 2 t/s | 90.9 ± 0.5 t/s (62.6% acc) |

Earlier single-run pp8192 headline values (Plato 4,040 ± 7, Swift 4,131 ± 6, GPU-only 3,779 ± 3) match these AR measurements within run/thermal noise.

| Additional measurement | Prefill | Decode |
|---|---:|---:|
| Plato DFlash2 @32K depth (`dymoo_q4`, `-p 2048 -n 256 -d 32768`) | **3,274–3,277 t/s** | **208.6–220.5 t/s** |
| Swift DFlash2 @32K depth (`dymoo_q4`, `-p 2048 -n 256 -d 32768`) | **3,341 t/s** | **166.1 t/s** |
| Plato DFlash2 11-prompt corpus mean (`dymoo_q4`, HTTP short prompts) | 406.6 t/s (TTFT-based, includes request overhead) | **134.4 t/s** (61.5% acceptance; median 101.2 t/s) |
| Plato single-stream AR (pp8192) | **4,042 ± 2 t/s** | **60.9 ± 0.3 t/s** |

- **qwen4exp:** stream staged NPU attention Q/gate/K/V rows directly into `PrepareAttentionStreams` and GDN Z rows directly into `GdnPrefillKernel`, avoiding the F32 decode/re-read round trip. Both paths are bit-identical to the decoded path.
- **qwen4exp:** add native IQ4_XS routed-expert prefill (`Format<23>` F16 WMMA) for Plato UD-Q4_K_M layers 0–7.
- **qwen4exp:** enable two-bank prefill by default whenever the NPU is configured (UD and GSQ builds); `GUFO_TWO_BANK=0` opts out.
- **qwen4exp:** keep the adaptive DFlash2 width policy; the width sweep measured adaptive 111.1 t/s against fixed widths 3–7 at 81.2–95.7 t/s.

### NPU build decode (NPU prefill + GPU decode)

`build/npu-port/gufo` with `GUFO_NPU_DIR` set; two-bank prefill is active and decode runs on the GPU path.

| Mode (`-p 2048 -n 128`) | Plato UD-Q4_K_M | Swift UD-Q4_K_XL |
|---|---:|---:|
| AR pp2048 / tg128 | 3,612 / **60.1 t/s** | 3,673 / **62.5 t/s** |
| MTP pp2048 / tg128 | 3,481 / **99.4 t/s** | 3,513 / **99.9 t/s** |
| DFlash2 `dymoo_q4` pp2048 / tg128 | 3,584 / **91.2 t/s** (62.6% acc) | 3,651 / **112.3 t/s** (68.4% acc) |
| DFlash2 @32K depth, `-p 2048 -n 256 -d 32768` | **3,274–3,277** / **208.6–220.5 t/s** | **3,341** / **166.1 t/s** |

- Decode is always executed by the GPU kernels; the NPU serves prefill projections only. Offloading decode to XDNA was tested and rejected: its ~63 GB/s streaming path caps AR decode at roughly 20–40 t/s versus ~60 t/s on the GPU.
- Two-bank prefill uses the NPU's block-float activations; validation at 8192 tokens against sequential GPU gave rank 1, rmse 0.278 (Plato) / 0.246 (Swift), with matching greedy hashes on tested prompts. Use `GUFO_TWO_BANK=0` for strict GPU-path parity.

### Bug fixes

- **qwen4exp:** make the non-Yarn RoPE paths use the same explicit FMA rounding as `PrepareAttention` in `RopeKernel`, the fused indexer and pooled block keys. Fixes a 1-ulp path mismatch caught by `attention_ops_test`.
- **qwen4exp:** fuse the Q4_K split multi-token gate/up accumulation into the same two FMA scale steps as `AccumulateLoaded`, so a row's result no longer depends on batch width or group split. Fixes `routed_wmma_ops_test`.

### Tests and quality

- Added bit-identical operator tests for `PrepareAttentionStreams` and streamed GDN Z rows; attention, GDN, routed WMMA, select and DFlash2 operator tests pass.
- `--validate-prefill 8192` against sequential GPU: Plato `scalar_winner_rank=1`, rmse 0.278, cosine 0.9979; Swift `scalar_winner_rank=1`, rmse 0.246, cosine 0.9981.
- Greedy output hashes match across GPU, NPU two-bank, AR, MTP and DFlash2 on tested p2048/p8192 prompts for both Plato and Swift.
- Existing Chameleon results in the sections below are retained as historical measurements from earlier releases.

## Previous release update (v0.42.0-gsq-rco.5, 2026-12-17)

Engine code at `9695d6e5`. The 2026-12-15 tables below are retained as historical results from the `.4` build.

### Current measurements (temp 0, Strix Halo, GPU-only unless noted)

| Measurement | Prefill | Decode |
|---|---:|---:|
| Chameleon GSQ six-prompt suite, mean (latest run) | 3,201 t/s | 129.5 t/s |
| Chameleon GSQ warm quick suite (`prose_4k` / `code_4k` / `code_32k`) | 3,254 / 3,293 / 3,258 t/s | 85 / 182 / 176 t/s |
| Chameleon GSQ `code_32k` with NPU two-bank (`GUFO_NPU_DIR`) | 3.4–3.51k t/s | — |
| UD-Q4_K_XL warm quick suite (same three cases) | 3,433–3,743 t/s | 85 / 119 / 152 t/s |

- Matched A/B against the previous engine commit (`66bf9cc5`): prefill **+2.6–3.5%**, quick outputs **exact**, decode neutral within run noise.
- IQ3_S prefill LUT/realign changes were verified bit-identical by standalone kernel hash; `StackDenseNative` decode outputs exact on the quick suite.
- **Cold n-gram cache:** the first prompt after the 41 GB BF16 PLE table is evicted from page cache can prefill at only ~1.8–2.5k t/s because the table requires ~10k random 4 KiB reads/s on this SSD. The table is **not** loaded into RAM; warm page cache gives the rates above.
- NPU note: for IQ builds, `4096–8191`-token prompts now stay GPU-only (no NPU open/staging); NPU whole/two-bank engages at `n >= 8192`.

## Measured performance (temp 0, Strix Halo, re-measured 2026-12-15)

### Speed vs stock Swift GSQ

| Metric | Chameleon GSQ (NPU+GPU) | GPU-only | Stock Swift GSQ | Δ |
|---|---:|---:|---:|---:|
| **Prefill pp8192** | 3,715 t/s | — | 3,576 t/s | **+3.9%** |
| **Prefill pp2048 @ 32k depth** | 3,084 t/s | **3,030 t/s** | 3,038 t/s | +1.5% |
| **Decode tg128** | 86–90 t/s | — | 76–91 t/s | ±15% variance |
| **Decode tg256 @ 32k** | **180.0 t/s** | **191.3 t/s** | 171.2 t/s | **+5.1%** |
| **Draft acceptance @ 32k** | 94.3% | **98.7%** | 94.3% | tie / +4.4% |

**Peak served decode sum (2026-12-15 logs):** 567 t/s summed over 3 concurrent requests (instantaneous sum of per-request `decode_tps` over overlapping decode intervals); sustained 60 s aggregate peak 180.2 t/s.

### Live serve medians (per-request from logs)

Short-prompt serve prefill (1.5–2.5k t/s) is overhead-bound; headline rates apply to 2k–32k prompts.

| Workload | Chameleon decode | Stock decode | Chameleon prefill | Acceptance |
|---|---:|---:|---:|---:|
| Intelligence xhigh (150 req) | **140.4 t/s** | 133.8 t/s | 1,808 t/s | 75.9% |
| Coding xhigh/8k (204 req) | **193.0 t/s** | 183.8 t/s | 1,532 t/s | 88.4% |
| LCB-25 xhigh/32k (25 req) | **176.0 t/s** | 153.1 t/s | 2,222 t/s | 86.2% |

### Coding quality (temp 0)

| Benchmark | Chameleon GSQ | Stock Swift GSQ | Notes |
|---|---:|---:|---|
| **HumanEval** | **160/164** | 158/164 | +2 pass |
| **LCB-25 xhigh/32k** | 13/25 | 13/25 | Tie; Chameleon wall 2,078s vs 2,212s |
| **LCB-25 low/8k** | 11/25 | 11/25 | Tie; Chameleon 72k reasoning vs 94k stock |
| **Frontier xhigh** | 19/19 | 18/19 script (19/19 effective) | Chameleon +1 |

**Best results:** HumanEval 160/164, Frontier 19/19. LCB ties at equal scores with lower reasoning-token cost and faster wall time.

Full tables: [`docs/chameleon-speed-results.md`](docs/chameleon-speed-results.md) · Raw logs: HF repo `results/`

## Key features

- **NPU prefill offload:** whole-projection XDNA offload by default (`GUFO_NPU_DIR=tools/npu`). GSQ IQ builds keep `4096–8191`-token prompts on the GPU and only open/stage the NPU at `>= 8192`, where lock-step two-bank prefill runs automatically. The device opens lazily at the first qualifying chunk.
- **GSQ-RCO IQ3_XXS / IQ3_S / IQ4_XS experts:** native mixed-quant support including IQ4_NL row decode, native dense IQ4_XS/Q4_K decode copies, and `StackDenseNative` for linear `ssm_in`.
- **Exact decode and prefill kernels:** grouped IQ MoE decode, DFlash2-optimized widths, IQ3_S sign LUT/realign prefill path, and native Q6_K output head routes.
- **DFlash2 `.pack` drafter:** native memory-mapped pack reader + Q4_0 GEMV, exact greedy verification, adaptive width/cost policy.
- **Reasoning-loop guard:** exact repeating cycles end the reasoning phase (inactive without budget).
- **Cache-aware serving:** on-disk component cache enables long-context checkpoint reuse across sessions.

## Build

Toolchain: clang 23.1.5 (HIP, **pin this**), GCC 16.2.1, CMake 4.5.1, Ninja 1.13.2.

```sh
# GPU only
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_HIP_COMPILER=/usr/bin/clang++ \
  -DGPU_TARGETS=gfx1151 -DGUFO_ENABLE_NPU=OFF
ninja -C build/release gufo

# + NPU (needs XRT headers and libxrt_coreutil)
cmake -S . -B build/npu-port -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_HIP_COMPILER=/usr/bin/clang++ \
  -DGPU_TARGETS=gfx1151 -DGUFO_ENABLE_NPU=ON \
  -DGUFO_XRT_INCLUDE_DIR=/usr/include \
  -DGUFO_XRT_LIB_DIR=<dir with libxrt_coreutil.so.2>
make -C build/npu-port gufo -j16
```

## Known limitations

- Two-bank prefill uses the NPU's block-float activations and can differ slightly from GPU-only logits (validated at 8192 tokens: rank 1, rmse 0.28 Plato / 0.25 Swift; greedy hashes matched on tested prompts). Set `GUFO_TWO_BANK=0` for strict GPU-path parity at lower prefill speed.
- Cold n-gram table reads are random 4 KiB I/O; without page-cache warmth, prefill is limited by the table's ~10k IOPS storage floor. Do not expect 3.3k+ on an uncached 41 GB table without warming or allowing residency.
- Short-prompt serve prefill (1.5–2.5k t/s medians) is overhead-bound; headline rates apply to 2k–32k prompts.
- At xhigh effort some hard items loop in reasoning to token cap with no code. Mitigation: finite caps (8k low / 32k xhigh), keep temperature 0.

## Release

Branch `gsq-rco-iq3`, latest tag `v0.42.0-gsq-rco.8` (engine code `b45be14d`).

Since `.5` the engine adds streamed NPU attention and GDN Z outputs, native IQ4_XS prefill, default two-bank prefill for UD builds, RoPE rounding consistency, batch-invariant Q4_K split MoE accumulation, and bit-identical operator tests for the new streams. It recommends Plato-v5-Heretic UD-Q4_K_M and reaches 4,042 tok/s prefill / 60.9 tok/s AR decode, 3,848/99.4 MTP, 4,019/91.5 DFlash2 at pp8192, and 208.6–220.5 tok/s at 32K depth on Plato. Earlier `.1`–`.7` tags retained their previous documentation and engine changes.

```sh
git push origin gsq-rco-iq3
git tag v0.42.0-gsq-rco.8 && git push origin v0.42.0-gsq-rco.8
```

