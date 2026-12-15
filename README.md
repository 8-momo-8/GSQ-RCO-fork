# GSQ-RCO fork of Gufo (Strix Halo)

A downstream fork of [gufo-org/gufo](https://github.com/gufo-org/gufo) —
the open-source AI engine for AMD Strix Halo (Ryzen AI MAX+ 395, Radeon
8060S `gfx1151`). Upstream documentation: <https://gufo.blog/docs>.
This fork tracks upstream and adds Qwen4-specific work described below.
License: MIT (see `LICENSE`).

## What this fork adds

- **XDNA NPU prefill** for Qwen4-35B-A3B GGUF models: whole-projection
  offload + two-bank overlap (`GUFO_NPU_DIR`), runtime-M programs in
  `tools/npu/runtime_mk/`.
- **`--speculative auto`**: MTP and DFlash2 drafters attached together;
  per-request selection by committed tokens/sec (sampled requests stay
  on DFlash2).
- **DF2P `.pack` DFlash2 drafter** support (Q4_0 GEMV) alongside GGUF drafters.
- **GSQ-RCO IQ3_XXS / IQ4_XS** expert support in the Qwen4 engine.
- **Loom XDNA census tooling** (`tools/loom/xdna.py` card/gate/merge
  workflow for `program-xdna` ports; the Loom provider itself is upstream).
- Reasoning-loop guard in the sampler (exact repeating cycles in the
  reasoning tail end the reasoning phase).

Everything else is upstream Gufo, including its serving-benchmark tool
(`tools/gufo/serving_bench.py`), cache, extensions, and model support.

## Build

Requires ROCm (HIP), CMake 3.21+, Ninja, Python 3.12. **Pin the HIP
compiler**: `-ffast-math` reassociation differs between clang builds and
changes both speed and rounding. This fork is built and measured with
system clang (`/usr/bin/clang++`); ROCm's bundled clang 24 measured
slower on prefill with worse validate divergence. Keep both build dirs
on the same compiler if you compare them.

GPU-only binary:

```sh
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  -DCMAKE_HIP_COMPILER=/usr/bin/clang++ \
  -DGPU_TARGETS=gfx1151 \
  -DGUFO_ENABLE_NPU=OFF
ninja -C build/release gufo
```

NPU-capable binary (needs XRT headers + `libxrt_coreutil`):

```sh
cmake -S . -B build/npu-port -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  -DCMAKE_HIP_COMPILER=/usr/bin/clang++ \
  -DGPU_TARGETS=gfx1151 \
  -DGUFO_ENABLE_NPU=ON \
  -DGUFO_XRT_INCLUDE_DIR=/usr/include \
  -DGUFO_XRT_LIB_DIR=<dir holding libxrt_coreutil.so.2>
make -C build/npu-port gufo -j16
```

## Run

```sh
# GPU only
./build/release/gufo serve llm -m <model.gguf> --speculative mtp

# GPU + NPU prefill (prompts >= 4096 tokens; decode stays on GPU)
GUFO_NPU_DIR=$PWD/tools/npu ./build/npu-port/gufo serve llm \
  -m <model.gguf> --speculative auto --dflash-model <drafter.pack>

# Loom package (e.g. Ciru MASTERCLASS)
GUFO_LOOM_PRESET=vision-dflash-1m-c8 ./build/release/gufo serve llm \
  --model <package-dir> -c 262144 -j 4
```

Useful flags (all measured; see benchmark notes):

| Flag | Effect |
|---|---|
| `--speculative auto` | MTP+DFlash2, per-request EMA selection (sampled → DFlash2) |
| `GUFO_NPU_DIR=<tools/npu>` | Engage NPU whole-projection + two-bank prefill |
| `GUFO_NPU_Z=1`, `GUFO_NPU_SHEXP=1` | Opt-in extra NPU staging (no measured gain; off by default) |
| `GUFO_LOOM_PRESET=<name>` | Loom package preset (GPU presets on amdgpu) |
| `GUFO_LOOM_DEVICE_URI=xdna://0` | Loom on NPU — requires a `program-xdna` port; fails census today |

## Verified benchmarks (measured on Ryzen AI MAX+ 395, 2026-12)

Only numbers measured on this machine with the stated workload are
listed. Full methodology and raw artifacts:
`docs/internal/models/qwen4-35b-a3b/DETAILED-BENCHMARKS.md`.

In-process bench, UD-Q4_K_XL (`gufo bench -p 2048 -n 128 -d 0`):

| Config | Prefill | Decode |
|---|--:|--:|
| AR | 3544 tok/s | 61.5 tok/s |
| MTP | ~3440 | **87.4 tok/s** |
| DFlash2 `.pack` | ~3490 | 83.8 tok/s (64% accept) |
| `auto` | 3519 | 85.2 tok/s |

Prefill scaling: pp8192 3789 GPU-only → **3966–4018 tok/s** with NPU
two-bank (+5–6%); pp16384 3742 → 3903. Validate-prefill (2048):
RMSE 0.5697, cosine 0.989383, top-1 exact.

Official serving bench c4, 38k prompt (`tools/gufo/serving_bench.py`):

| Config | Aggregate | Prefill med | Decode med/req |
|---|--:|--:|--:|
| Fork UD auto | **3116 tok/s** | 3302 | 102.4 |
| Fork UD pack | 3038 | 3250 | 102.8 |
| Fork UD mtp | 3010 | 3256 | 91.7 |
| Fork GSQ pack | 2743 | 2896 | 105.6 |

Real agent work (OpenCode subagents, server-log exact): fork single
long task decode median 108.8 tok/s (63% draft acceptance, cache to
38.5k tokens); fork 4× parallel hard tasks 32,716 tokens in 207s wall
(think-off) with batched plans and 64.9% acceptance. Ciru/Loom on the
same tasks decodes faster per request (149–157 median single-user)
with ~10% faster chunk prefill; fork leads on draft acceptance and
matches on aggregate wall-clock throughput when batching.


## System used for measurements

| Component | Detail |
|---|---|
| CPU/APU | AMD Ryzen AI MAX+ 395 (16 cores / 32 threads) + Radeon 8060S (`gfx1151`, 40 CU) |
| Memory | 128 GiB LPDDR5X unified (134,143,856,640 bytes reported) |
| Kernel | `7.3.8-1-cachyos` x86_64 |
| HIP / ROCm | HIP 7.17.0 (`hipconfig`), ROCm libraries under `/opt/rocm` |
| XRT (NPU build) | `xrt-amdxdna 2.26` (nix store), headers `/usr/include/xrt` |
| NPU | XDNA2 present (`/dev/accel0`, `amdxdna` driver loaded) |

## Toolchain used to build

| Tool | Version |
|---|---|
| HIP compiler | clang 23.1.5 (`/usr/bin/clang++`) — pinned for both build dirs |
| Host C++ | GCC 16.2.1 |
| CMake | 4.5.1 |
| Ninja | 1.13.2 (release build); Unix Makefiles (npu-port build) |
| Python | 3.14.10 |
| Rust / Cargo | 1.100.1 (CLI dispatch) |
| Build type | RelWithDebInfo, `GPU_TARGETS=gfx1151` |

ROCm's bundled AMD clang 24.0.0git (`/opt/rocm/lib/llvm/bin/clang++`) is
installed but **not** used: measured slower prefill and worse
validate divergence on this fork (see Detailed benchmarks §5).

## Fork additions in detail

- **NPU prefill (GGUF engine):** runtime-M whole-projection offload +
  two-bank lock-step prefill for prompts ≥4096 tokens
  (`GUFO_NPU_DIR=tools/npu`); z-projection and shared-expert staging
  opt-in (`GUFO_NPU_Z=1`, `GUFO_NPU_SHEXP=1`, no measured gain).
- **`--speculative auto`:** MTP and DFlash2 drafters combined;
  per-request selection by committed tokens/sec EMA (sampled
  requests stay on DFlash2).
- **DF2P `.pack` drafter:** memory-mapped pack reader + native Q4_0
  GEMV for `dflash2-q4_0-sel4.pack`-style drafters (GGUF drafters
  unchanged).
- **GSQ-RCO models:** IQ3_XXS/IQ4_XS expert support in the Qwen4
  engine (`gsq_iq_prefill`, `gsq_iq_dense` kernels).
- **Loom provider tweaks** (the provider itself is upstream):
  `GUFO_LOOM_PRESET` preset selection by env, pack-drafter
  fingerprinting by content hash, per-request candidate copies.
- **Sampler:** reasoning-loop guard (exact repeating cycles in the
  reasoning tail force reasoning end; inactive without a budget).
- **Bench:** coherent-corpus workload (replaces the tiled pattern that
  inflated speculative numbers) + acceptance accounting.
- Fixes landed from upstream: #2002, #2018, #2029, #2034, #2035, #2045,
  cache #2000/#2025, serve #1974/#2021, ext #2016, qwen #2023,
  expert_stream #1961 (see `DETAILED-BENCHMARKS.md`).

## Release / push

Branch `gsq-rco-iq3` tracks `origin` (8-momo-8/GSQ-RCO-fork). Tags use
`v<upstream-version>-gsq-rco.N` (e.g. `v0.41.0-gsq-rco.1`).

```sh
git push origin gsq-rco-iq3
git tag v0.42.0-gsq-rco.1
git push origin v0.42.0-gsq-rco.1
# Then create the GitHub release from the tag with the highlights above.
```

## Known issues

- GSQ + `--speculative mtp` serving returns HTTP 500
  (`unsupported qwen4exp embedding format`); use the `.pack` drafter.
- Greedy speculative output can differ from AR at near-tie tokens on
  wide verification paths (pre-existing fork issue; text remains
  coherent, verification is exact).
- Loom UD package does not compile on the bundled runtime
  (`TARGET/034`); Ciru package works. Loom XDNA needs a
  `program-xdna` port (see `tools/loom/xdna.py` census).

## Layout of fork additions

- `src/families/qwen/qwen4exp_engine/` — engine, NPU two-bank
  (`rocm/npu_gemm.*`, `rocm/executor_passes.cpp`), DF2P pack reader
- `src/families/qwen/qwen4exp_mmq/` — GSQ IQ kernels
- `src/models/loom/` — Loom provider; `tools/loom/xdna.py` census tooling
- `tools/npu/` — XDNA runtime-M programs (`runtime_mk/`)
- `docs/internal/models/qwen4-35b-a3b/` — benchmarks and build notes
