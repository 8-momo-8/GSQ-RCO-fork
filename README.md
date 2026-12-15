# GSQ-RCO fork of Gufo

Downstream fork of [gufo-org/gufo](https://github.com/gufo-org/gufo)
(upstream docs: <https://gufo.blog/docs>). Only the differences from
upstream are listed here. License: MIT.

## Fork additions

- **NPU prefill offload** (Qwen4 GGUF): whole-projection XDNA offload
  by default (`GUFO_NPU_DIR=tools/npu`, chunks ≥4096 tokens); two-bank
  lock-step prefill (≥8192 tokens) is automatic for GSQ-RCO IQ-expert
  builds and off for UD builds — measured decode loss there, none on
  GSQ. `GUFO_TWO_BANK=0/1` overrides either way. The device opens
  lazily at the first qualifying chunk, so decode-only sessions never
  open it (eager open + part stacking cost ~20–27% in-process
  decode). Programs in `tools/npu/runtime_mk/`. Z/shexp staging
  opt-in, no measured gain.
- **`--speculative auto`**: MTP + DFlash2 attached together, per-request
  selection by committed tok/s EMA (sampled requests stay on DFlash2).
- **DF2P `.pack` DFlash2 drafter**: pack reader + Q4_0 GEMV.
- **GSQ-RCO IQ3_XXS / IQ3_S / IQ4_XS** expert support in the Qwen4
  engine, including IQ4_NL row decode so GSQ MTP runs instead of
  failing on the embedding format.
- **Loom tweaks** (provider is upstream): `GUFO_LOOM_PRESET` env
  selection, pack-drafter content-hash fingerprinting, per-request
  candidate copies; `tools/loom/xdna.py` XDNA census tooling.
- **Sampler:** reasoning-loop guard (exact repeating cycles end the
  reasoning phase; inactive without a reasoning budget).
- **Bench:** coherent-corpus workload + acceptance accounting
  (upstream's tiled pattern inflates speculative numbers).
- **Chameleon speed results:** measured prefill/decode comparison tables for
  the LoRA-merged Chameleon GSQ/UD models vs stock bases on Strix Halo —
  [`docs/chameleon-speed-results.md`](docs/chameleon-speed-results.md).
- **Merged from upstream:** #2002, #2018, #2029, #2034, #2035, #2045,
  cache #2000/#2025, serve #1974/#2021, ext #2016, qwen #2023.

Removed after measurement (inert or harmful): SAM lookup, K4V voting,
D2_TREE builder, `GUFO_DENSE_WIDENED`, NPU z/shexx defaults.

## Chameleon usual run command

Four sessions (`-j 4`) with a 100 GB on-disk component cache, NPU prefill
on, and the DFlash2 `.pack` drafter. Model files:
<https://huggingface.co/8-momo-8/chameleon>. Full measured tables:
[`docs/chameleon-speed-results.md`](docs/chameleon-speed-results.md).

```sh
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

UD-Q4 variant: replace `-m` with
`/home/mo/ai/chameleon/chameleon-ud/chameleon-ud-Q4.gguf`, `--mmproj` with
`/home/mo/ai/chameleon/chameleon-ud/mmproj-F16.gguf`, and
`--served-model-name` with `CHAM-UD`.

## Build

Machine used for all numbers: Ryzen AI MAX+ 395 + Radeon 8060S
(`gfx1151`, 40 CU), 128 GiB unified, kernel `7.3.8-1-cachyos`,
HIP 7.17. Toolchain: clang 23.1.5 (HIP, **pin this** — ROCm clang 24
measured slower with worse rounding), GCC 16.2.1, CMake 4.5.1,
Ninja 1.13.2, Python 3.14.10, Rust 1.100.1.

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

## Run

```sh
./build/release/gufo serve llm -m <model.gguf> --speculative mtp
GUFO_NPU_DIR=$PWD/tools/npu ./build/npu-port/gufo serve llm -m <model.gguf> \
  --speculative auto --dflash-model <drafter.pack>
GUFO_LOOM_PRESET=vision-dflash-1m-c8 ./build/release/gufo serve llm \
  --model <loom-package-dir> -c 262144 -j 4
```

## Verified benchmarks (this machine only)

UD-Q4_K_XL, `gufo bench -p 2048 -n 128 -d 0`: AR 61.5 tok/s decode,
mtp **87.4**, `.pack` 83.8 (64% accept), auto 85.2. Prefill pp32768: 3835 GPU-only → **3984 tok/s** with NPU two-bank. Prefill pp8192:
3789 GPU-only → 3857 whole-projection → **3966–4066** with NPU
two-bank. Validate-2048: RMSE 0.5697, cosine 0.989383.

GSQ Swift IQ3_S (53.62 GiB, same bench): prefill pp8192 3466 tok/s
whole-NPU (**3749** two-bank), pp32768 3412 (**3672** two-bank);
fresh decode tg128 mtp **102.4**, pack 91.9, auto 96.0. At 32k
depth (`-p 2048 -n 256 -d 32768`, prompt lookup active): pack
**177.5** tok/s GPU-only, 172.9 with two-bank, 160.9 with the
whole-projection default (lookup 152–176 accepted across runs).

Official serving bench (`tools/gufo/serving_bench.py`, c4, 38k prompt):
fork auto aggregate **3116 tok/s** (prefill med 3302, decode med 102.4),
fork pack 3038, fork mtp 3010, upstream gguf-dflash2 2938, upstream
mtp 2722.

API (explain/code/prose, think-off): pack pooled 109.3 (code 132.5),
auto 107.3 (code 135.0), mtp 97.5. Deep context: mtp 145.0 @8192,
156.83 @32768 (prompt-lookup copies, post-frontier-fix).

Real agent work (OpenCode subagents, server-log exact): fork single
long task decode median 108.8 tok/s, 63% draft acceptance, cache to
38.5k tokens; fork 4× parallel hard tasks 32,716 tokens in 207s wall
(think-off). Ciru/Loom on the same tasks: decode median 149–157
single-user, ~10% faster chunk prefill, 12–19% draft acceptance.

Full tables and methods: `DETAILED-BENCHMARKS.md` in
`docs/internal/models/qwen4-35b-a3b/`.

## Known issues

- Two-bank prefill rounding can flip near-tie greedy tokens vs the
  GPU-only path, and on repetitive corpora that paraphrase can lose
  prompt-lookup hits (UD pack @32k tg 157 → 110 in one run). That is
  why two-bank defaults off for UD builds (whole-projection measured
  bit-identical to GPU-only there) and on only for GSQ IQ builds,
  where no lookup loss was measured. Run without `GUFO_NPU_DIR` for
  exact GPU-only parity.
- Greedy speculative output can differ from AR at near-tie tokens on
  wide verify paths (pre-existing; verification stays exact).
- Loom UD package fails kernel compilation on the bundled runtime;
  Ciru package works. Loom XDNA needs a `program-xdna` port.

## Release

Branch `gsq-rco-iq3`, tags `v<upstream>-gsq-rco.N`:

```sh
git push origin gsq-rco-iq3
git tag v0.42.0-gsq-rco.1 && git push origin v0.42.0-gsq-rco.1
```
