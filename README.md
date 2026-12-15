# GSQ-RCO fork of Gufo

Downstream fork of [gufo-org/gufo](https://github.com/gufo-org/gufo) optimized for AMD Strix Halo unified-memory systems. This fork adds NPU prefill offload, GSQ expert quantization support, and DFlash2 speculative decoding. All measurements below are on Ryzen AI MAX+ 395 + Radeon 8060S (`gfx1151`, 40 CU), 128 GiB unified memory.

## Quick start

**Model files:** <https://huggingface.co/8-momo-8/chameleon>  
**Engine branch:** `gsq-rco-iq3` (tag `v0.42.0-gsq-rco.4`)  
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

### Test system (2026-12-15)

- **Machine:** Ryzen AI MAX+ 395 (16 cores / 32 threads), Radeon 8060S (`gfx1151`, 40 CU, 128 GiB unified memory), XDNA2 NPU (`/dev/accel/accel0`)
- **Kernel:** Linux 7.3.8-1-cachyos (PREEMPT_DYNAMIC, built with clang/LLD 23.1.5); in-tree `amdgpu` and `amdxdna` drivers
- **ROCm:** 10.2.0, HIP 7.17.0
- **Compiler:** system GCC 16.2.1 (host) + clang 23.1.5 (HIP) for this build; ROCm AMD clang 24.0.0 also installed
- **Gufo:** RelWithDebInfo, `gfx1151` + NPU on (`build/npu-port`), commit `34b6e56d`, Extension API 0.3.97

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

- **NPU prefill offload:** whole-projection XDNA offload by default (`GUFO_NPU_DIR=tools/npu`). Two-bank lock-step prefill automatic for GSQ IQ builds at ≥8192 tokens. Device opens lazily at first qualifying chunk.
- **GSQ-RCO IQ3_XXS / IQ3_S / IQ4_XS experts:** full Qwen4 engine support including IQ4_NL row decode.
- **DFlash2 `.pack` drafter:** pack reader + Q4_0 GEMV, 98.7% acceptance at 32k depth.
- **Reasoning-loop guard:** exact repeating cycles end the reasoning phase (inactive without budget).
- **Cache-aware serving:** 100 GB on-disk component cache enables long-context checkpoint reuse across sessions.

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

- Two-bank prefill rounding can flip near-tie greedy tokens vs GPU-only path. Defaults off for UD builds (bit-identical to GPU-only), on for GSQ IQ builds (no measured lookup loss).
- Short-prompt serve prefill (1.5–2.5k t/s medians) is overhead-bound; headline rates apply to 2k–32k prompts.
- At xhigh effort some hard items loop in reasoning to token cap with no code. Mitigation: finite caps (8k low / 32k xhigh), keep temperature 0.

## Release

Branch `gsq-rco-iq3`, latest tag `v0.42.0-gsq-rco.4`. Engine code unchanged since tag `.1`; releases `.2`–`.4` added documentation and run-command improvements.

```sh
git push origin gsq-rco-iq3
git tag v0.42.0-gsq-rco.4 && git push origin v0.42.0-gsq-rco.4
```
