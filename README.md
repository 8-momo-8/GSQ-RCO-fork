# GSQ-RCO fork of Gufo

Downstream fork of [gufo-org/gufo](https://github.com/gufo-org/gufo) tuned for AMD Strix Halo unified-memory systems (`gfx1151`, 40 CU, 128 GiB). This fork adds NPU prefill offload, native low-bit expert/head decode, adaptive speculative decoding, and the opt-in `--qwen4-fast` mode.

All measurements below are on **Ryzen AI MAX+ 395 + Radeon 8060S (`gfx1151`)**, ROCm 10.2 / HIP 7.17, `RelWithDebInfo`, model **Plato-v5-Heretic UD-Q4_K_M** unless noted otherwise.

---

## Latest results — fast mode (2026-12-21)

### Headline performance

| Mode | Prefill pp8192 | Prefill pp16384 | Prefill pp32768 | MTP depth-0 greedy | MTP depth-0 sampled |
|---|---:|---:|---:|---:|---:|
| Exact default | 4211 t/s | 4267 t/s | — | 91.4 t/s | — |
| **`--qwen4-fast` (4 experts)** | **4828 t/s** | **4916 t/s** | **4800 t/s** | **133.7 t/s** | **107.0 t/s** |
| `--qwen4-fast` + `GUFO_FAST_EXPERTS=3` | 4962 t/s | **5088 t/s** | — | 117.5 t/s | — |
| `--qwen4-fast` + `GUFO_FAST_EXPERTS=2` | 4995 t/s* | 5048 t/s* | — | — | — |

\* fast2 measured with `GUFO_NPU_SHEXP=1`. Sampled decode: `--temperature 1 --top-k 20 --top-p 0.95 --seed 0`.

### Prefill scaling

```text
Prefill tokens/s (higher is better)
Exact   pp8192   ██████████████████████           4211
Fast    pp8192   ██████████████████████████       4828
Fast    pp16384  ███████████████████████████      4916
Fast    pp32768  ██████████████████████████       4800
Fast3   pp16384  █████████████████████████████    5088
```

### Decode speed

```text
Depth-0 MTP greedy tokens/s
Exact            ██████████████████                91.4
Fast (Q8 head)   ██████████████████████████       133.7

Depth-0 MTP sampled tokens/s (temp 1, top-k 20, top-p 0.95)
Fast (Q8 head)   █████████████████████            107.0

Long-context depth 32768 tokens/s
Exact DFlash2    ███████████████████████████████  208.6–220.5
Fast MTP         ███████████████████████████████████████████ 329.5
Fast DFlash2     ███████████████████████████████████████████ 326–329
```

### Quality tradeoff

Prefill NLL over 2,888 positions of local documentation text:

| Config | Prefill NLL | ΔNLL | PPL | PPL change | Decode KL* | Top-1* |
|---|---:|---:|---:|---:|---:|---:|
| Exact | 1.338459 | — | 3.8132 | — | — | — |
| Fast6 (`GUFO_FAST_EXPERTS=6`) | 1.350718 | +0.0123 | 3.8602 | +1.2% | — | — |
| **Fast4 (default)** | 1.373215 | +0.0348 | 3.9480 | +3.5% | 0.1117 | 80.7% |
| Fast3 | 1.409955 | +0.0715 | 4.0958 | +7.4% | — | — |
| Fast2 | 1.504467 | +0.1660 | 4.5018 | +18.1% | — | — |

\* Current fast4 with Q8 target head on the 306-position matched decode probe. Replacing the Q8 head with Q4 raised KL to `0.1274` and lowered top-1 to `77.8%`, so fast mode keeps the Q8 head.

```text
Prefill PPL increase vs exact (lower is better)
Exact       ▏                                       0.0%
Fast6       ███                                     1.2%
Fast4       █████████                               3.5%
Fast3       ███████████████████                     7.4%
Fast2       ██████████████████████████████████████ 18.1%
```

### Served chat measurements

Short-prompt fast-mode request (37 prompt tokens, 128 generated, temp 1): **104.5 t/s decode**, 43.6% acceptance. Longer fast-mode chat requests measured ~**129 t/s** decode; long uncached prompts (~80k new tokens) prefilled at ~**3931 t/s** over HTTP.

---

## Fast mode (`--qwen4-fast`)

Opt-in flag; exact behavior is unchanged when omitted.

What it enables:
- Q4_K dense projections for narrow decode/verification rows
- Q4_K routed-expert gate/up re-encodes
- Reduced routed-expert count: default **4** (exact top-8 reference mass preserved)
- MTP greedy and sampled gates lowered to `0.50`
- Keeps the full Q8 output head for better quality

Tuning:
- `GUFO_FAST_EXPERTS=N` — routed experts per token (default 4; 3 trades decode speed/quality for pp16384 >5000; 2 is low quality)
- `GUFO_NPU_SHEXP=1` — optional shared-expert NPU offload (small prefill effect)
- `GUFO_NPU_DIR=tools/npu` — enables NPU whole-projection two-bank prefill

`--qwen4-fast` replaces the earlier `--qwen4-lowbit-dense` option, which has been removed.

---

## Quick start

- **Recommended model:** [Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF) — **UD-Q4_K_M** (both shards) + `mmproj-BF16.gguf`
- **NemoChonk uncensored model:** [8-momo-8/nemochonk-mx4i-uncensored](https://huggingface.co/8-momo-8/nemochonk-mx4i-uncensored)
- **Alternate model:** [Chameleon GSQ](https://huggingface.co/8-momo-8/chameleon)
- **Branch:** `gsq-rco-iq3`
- **Detailed docs:** [`docs/internal/models/qwen4-35b-a3b/`](docs/internal/models/qwen4-35b-a3b/) · [`docs/chameleon-speed-results.md`](docs/chameleon-speed-results.md)

### Build from source

```sh
git clone https://github.com/8-momo-8/GSQ-RCO-fork.git
cd GSQ-RCO-fork && git checkout gsq-rco-iq3

# GPU only
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_HIP_COMPILER=/usr/bin/clang++ \
  -DGPU_TARGETS=gfx1151 -DGUFO_ENABLE_NPU=OFF
ninja -C build/release gufo

# + NPU prefill (needs XRT)
cmake -S . -B build/npu-port -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_HIP_COMPILER=/usr/bin/clang++ \
  -DGPU_TARGETS=gfx1151 -DGUFO_ENABLE_NPU=ON \
  -DGUFO_XRT_INCLUDE_DIR=/usr/include \
  -DGUFO_XRT_LIB_DIR=<dir with libxrt_coreutil.so.2>
make -C build/npu-port gufo -j16
```

### Run fast mode

```sh
cd GSQ-RCO-fork/build/npu-port
export GUFO_NPU_DIR=$PWD/../tools/npu

./gufo serve llm \
  -m /path/to/Qwen4-35B-A3B-Plato-v5-Heretic-UD-Q4_K_M-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --speculative mtp \
  --qwen4-fast \
  --reasoning-effort xhigh \
  --cache-disk ./cache \
  --cache-disk-bytes 100000000000 \
  -j 4 -i 127.0.0.1 -p 8089 \
  --served-model-name PLATO-Q4
```

Export `GUFO_FAST_EXPERTS=3` before starting to trade decode speed/quality for >5000 pp16384 prefill. Omit `--qwen4-fast` for exact/default behavior.

---

## Features

- **NPU prefill offload:** whole `ssm_in` / `attn_qkv` XDNA projections and automatic two-bank prefill (`GUFO_TWO_BANK=0` opts out)
- **Fast mode:** opt-in Q4_K dense decode, reduced routed experts, tuned MTP gates, Q8 head retained; quality measured with NLL/KL probes
- **Speculative decoding:** MTP (built-in or sidecar), DFlash2 GGUF and native `.pack` drafters, adaptive width/cost policy, prompt lookup
- **GSQ-RCO quantization:** IQ3_XXS / IQ3_S / IQ4_XS experts, native IQ4_XS/Q4_K decode copies, stacked dense linear projections
- **Serving:** component/RAM/disk cache, long-context checkpoints, reasoning-loop guard, text and vision inputs
- **Quality tooling:** `qwen4_35b_a3b_gpu_probe` with NLL, KL, logit dumps, MTP/DFlash audits, prefill validation

---

## Test system

- Ryzen AI MAX+ 395 (16 cores / 32 threads), Radeon 8060S (`gfx1151`, 40 CU, 128 GiB unified), XDNA2 NPU
- Linux 7.3.8-1-cachyos, ROCm 10.2.0 / HIP 7.17.0
- GCC 16.2.1 host + clang 23.1.5 HIP, CMake/Ninja, `RelWithDebInfo`

---

## Historical results

- **2026-12-17 — release `.8`:** Plato UD-Q4_K_M NPU two-bank pp8192 `4042 t/s` AR / `60.9 t/s` decode, MTP `3848/99.4`, DFlash2 `4019/91.5`; DFlash2 @32K depth `3274–3277 t/s` prefill / `208.6–220.5 t/s` decode. Fast-mode results above supersede in-process decode numbers.
- **2026-12-15 — Chameleon GSQ:** HumanEval `160/164`, Frontier `19/19`, LCB-25 `13/25`; served warm decode ~`85–193 t/s` depending workload. See [`docs/chameleon-speed-results.md`](docs/chameleon-speed-results.md).
- Earlier release and experiment notes: [`docs/internal/models/qwen4-35b-a3b/`](docs/internal/models/qwen4-35b-a3b/).

## Known limitations

- Fast mode is lossy: 4-expert default costs +3.5% prefill PPL and measurable decode KL; going to 3/2 experts reaches higher prefill but degrades quality more.
- Depth-0 sampled decode remains ~107 t/s in-process (~105 served on short prompts), below the 200 t/s target; ~329 t/s is reached only at depth 32k with lookup/DFlash-style working sets.
- Two-bank NPU prefill uses block-float activations and can differ slightly from GPU-only logits; use `GUFO_TWO_BANK=0` for strict GPU parity.
- Cold n-gram table reads are storage-IOPS bound; warm page cache is needed for headline prefill rates on large tables.
- Q8_K_XL GGUF gives better baseline quality but is ~25% slower decode and ~10–15% slower prefill than Q4_K_M; fast mode's dense requantization erases much of Q8's decode quality advantage.
