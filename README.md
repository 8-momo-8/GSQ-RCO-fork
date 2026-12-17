# GSQ-RCO fork of Gufo

Downstream fork of [gufo-org/gufo](https://github.com/gufo-org/gufo) optimized for AMD Strix Halo unified-memory systems. This fork adds NPU prefill offload, GSQ expert quantization support, and DFlash2 speculative decoding. All measurements below are on Ryzen AI MAX+ 395 + Radeon 8060S (`gfx1151`, 40 CU), 128 GiB unified memory.

## Quick start

**Model files:** <https://huggingface.co/8-momo-8/chameleon>  
**Engine branch:** `gsq-rco-iq3` (tag `v0.42.0-gsq-rco.5`; engine commit `9695d6e5`)  
**Latest results:** [`docs/chameleon-speed-results.md`](docs/chameleon-speed-results.md)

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
  -m chameleon-gsq.gguf \
  --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf \
  --speculative dflash2 \
  --dflash-model dflash2-q4_0-sel4.pack \
  --reasoning-effort xhigh \
  --cache-disk ./cache \
  --cache-disk-bytes 100000000000 \
  -j 4 -i 127.0.0.1 -p 8089 \
  --served-model-name CHAM-GSQ
```

Download model files from the HF repo link above. UD-Q4 variant: swap `-m` to `chameleon-ud-Q4.gguf`, `--mmproj` to `mmproj-F16.gguf`, and `--served-model-name` to `CHAM-UD`.

### Test system (2026-12-17)

- **Machine:** Ryzen AI MAX+ 395 (16 cores / 32 threads), Radeon 8060S (`gfx1151`, 40 CU, 128 GiB unified memory), XDNA2 NPU (`/dev/accel/accel0`)
- **Kernel:** Linux 7.3.8-1-cachyos (PREEMPT_DYNAMIC, built with clang/LLD 23.1.5); in-tree `amdgpu` and `amdxdna` drivers
- **ROCm:** 10.2.0, HIP 7.17.0
- **Compiler:** system GCC 16.2.1 (host) + clang 23.1.5 (HIP) for this build; ROCm AMD clang 24.0.0 also installed
- **Gufo:** RelWithDebInfo, `gfx1151` + NPU on (`build/npu-port`), commit `9695d6e5`, Extension API 0.3.106

## Latest release update (v0.42.0-gsq-rco.5, 2026-12-17)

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

- Two-bank prefill rounding can flip near-tie greedy tokens vs GPU-only path on `>= 8192`-token prompts in GSQ IQ builds. `4096–8191`-token prompts stay on the GPU path; UD builds default two-bank off (bit-identical to GPU-only).
- Cold n-gram table reads are random 4 KiB I/O; without page-cache warmth, prefill is limited by the table's ~10k IOPS storage floor. Do not expect 3.3k+ on an uncached 41 GB table without warming or allowing residency.
- Short-prompt serve prefill (1.5–2.5k t/s medians) is overhead-bound; headline rates apply to 2k–32k prompts.
- At xhigh effort some hard items loop in reasoning to token cap with no code. Mitigation: finite caps (8k low / 32k xhigh), keep temperature 0.

## Release

Branch `gsq-rco-iq3`, latest tag `v0.42.0-gsq-rco.5` (engine code `9695d6e5`).

Since `.4` this release includes an upstream sync, loop-guard/parity fixes, exact grouped decode kernels, DFlash2 deep-context tuning and quality-safe widths, stacked dense Q4_K/IQ4_XS decode with an IQ3_S prefill LUT/realign fast path, and the IQ NPU staging threshold fix. Earlier `.1`–`.4` tags changed documentation only after `.1`.

```sh
git push origin gsq-rco-iq3
git tag v0.42.0-gsq-rco.5 && git push origin v0.42.0-gsq-rco.5
```
