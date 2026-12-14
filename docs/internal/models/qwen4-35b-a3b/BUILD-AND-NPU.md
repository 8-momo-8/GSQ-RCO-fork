# Qwen4-35B-A3B builds: GPU-only vs XDNA NPU prefill

Two build directories, same source. You pick at runtime which binary to run.

| Build dir | Binary | GPU path | NPU path |
|---|---|---|---|
| `build/release` | `build/release/gufo` | yes | compiled out (stub) |
| `build/npu-port` | `build/npu-port/gufo` | yes | compiled in; engaged only with `GUFO_NPU_DIR` set |

Numerics: with the same HIP compiler (below), both binaries produce
**identical** logits on the GPU path (validate-prefill RMSE
0.569711 / cosine 0.989383 on UD-Q4_K_XL, `--validate-prefill 2048`).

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
export GUFO_NPU_DIR=$PWD/tools/npu   # contains runtime_mk/*.xclbin + insts_*.txt
./build/npu-port/gufo serve llm ...  # same flags as GPU serve
```

- Startup prints `NPU prefill offload: on (runtime-M)` and the staged
  layer counts. Program files live in `tools/npu/runtime_mk/`
  (`final_4096xKx1024_128x64x128.xclbin`, `insts_<rows>x2048x1024_*.txt`).
- Engaged by default when configured: whole-projection ssm_in/attn_qkv
  offload + two-bank prefill for prompts ≥4096 tokens (alternating
  GPU/NPU token groups). Decode never touches the NPU.
- Opt-in only (measured: no speed gain, added logit divergence):
  `GUFO_NPU_Z=1` (z-projection staging), `GUFO_NPU_SHEXP=1`
  (shared-expert staging). Opt-outs: `GUFO_NPU_WHOLE=0`,
  `GUFO_TWO_BANK=0`.
- Without `GUFO_NPU_DIR` the npu-port binary is a plain GPU binary.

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
