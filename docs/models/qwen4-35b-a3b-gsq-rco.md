# Qwen4 35B-A3B GSQ-RCO (uncensored), IQ3_XXS

GSQ-RCO quantized Qwen4-35B-A3B running on the Strix Halo iGPU with the
fork's custom HIP kernels, DFlash2 speculative decoding, and an uncensored
tensor transplant (control vector). Measured end to end on a Windows 11
Strix Halo machine; every number on this page was measured on that device.

## The model

| | |
|---|---|
| Architecture | `qwen4exp`: 40-layer trunk = 30 linear (GatedDeltaNet SSM) + 10 full attention layers (`full_attention_interval = 4`), MoE 256 experts x 512, top-8, hidden 2048, HcDim 8192 (4 streams), low-rank 256, MTP block |
| Quantization | GSQ-RCO IQ3_XXS weights + IQ4_NL n-gram table (11.52 GB, more compact than Q8_0) |
| Uncensoring | Control vector / tensor transplant applied to the GSQ-RCO weights |
| Speculation | DFlash2 drafter pack (`dflash2-q4_0-sel4.pack`) |
| Vision | `mmproj-F16.gguf` projector |
| Expert layout | 40x256 expert profile (`expert-profile-40x256.bin`) |
| Context | 786,432 configured; 262,144 native (YaRN not enabled) |

Catalogue id: `qwen4-35b-a3b-gsq-uncensored` (`alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF`, pinned revision).

## Use

Download the GSQ-RCO model you want — any IQ3_XXS GGUF of this architecture
works (the catalogue also ships a curated uncensored variant,
`qwen4-35b-a3b-gsq-uncensored`: IQ3_XXS weights, IQ4_NL n-gram table,
mmproj-F16, control vector, DFlash2 drafter pack, 40x256 expert profile).
Serve it with gufo:

```powershell
gufo serve llm -m <model.gguf> --speculative dflash2 --dflash-model <drafter>
```

## Kernels added by this fork

| File | What it does |
|---|---|
| `src/families/qwen/qwen4exp_engine/rocm/gsq_iq_prefill.hip.cpp` (657 lines) | IQ3_XXS prefill kernels |
| `src/families/qwen/qwen4exp_mmq/gsq_iq_dense.hip.cpp` (115 lines) | IQ dense kernels |
| `src/families/qwen/qwen4exp_mmq/mmvq.hip.cpp` (+172 lines) | MMQ integration for GSQ-RCO |
| `rocm/executor_layers.cpp` (+318), `rocm/executor_passes.cpp` (+79) | layer/pass execution for the GSQ-RCO layout |
| `rocm/device_model.cpp/hpp`, `rocm/executor.cpp/hpp`, `rocm/kernels.hpp` | engine wiring |
| `rocm/dflash2_policy.hpp` | DFlash2 draft policy for this model |
| `tools/gsq/update.ps1`, `docs/internal/models/qwen4-35b-a3b/PERF.md` | patch update wrapper; kernel attribution notes |

## Measured on the device

**Device**: AMD Ryzen AI Max+ 395 (Strix Halo), Radeon 8060S (gfx1151, 40 CU),
128 GB LPDDR5X-8000 unified (96 GB GPU carve-out via GTT; Windows sees 31.6 GB),
Windows 11 Pro, AMD driver 32.0.32029.2010. Gufo 0.41.0 (GSQ-RCO fork,
development build), DFlash2 speculative decoding on. Measured 2026-12-08/09.
Method: HTTP through the running server, greedy (T=0), thinking off, unique
real-text prompts (no cache reuse), server-side timings.

### Prefill (tok/s)

| Prompt depth | HTTP server, real text | `gufo bench`, no drafter |
|---:|---:|---:|
| 2K | 2,553 | 3,115 (pp2048) |
| 16K | 2,788 (peak) | 3,001 (pp8192) |
| 32K | 2,771 | — |
| 64K | 2,642–2,733 (~24–25 s per prompt) | — |
| 96K | 2,585 | — |
| 128K | 2,500–2,535 (~52–57 s per prompt) | — |

Prefill stays at 2,500-2,790 tok/s across the full 2K-128K depth range.

### Decode (tok/s, DFlash2 on, 384 tokens generated)

| Task | 16K depth | 32K depth | 64K depth |
|---|---:|---:|---:|
| summary (prose) | 63.3 | 93.9 | 90.0 |
| code | 120.4 | 105.1 | 116.9 |
| JSON extraction | 137.2 | 125.1 | 109.9 |
| file listing | 130.7 | 104.9 | 94.2 |

Draft acceptance 65–83% on these tasks. Short prompts, one user: 80–100 tok/s.
Autoregressive without the drafter: ~62 tok/s (tg128, `gufo bench`,
[PERF.md](../internal/models/qwen4-35b-a3b/PERF.md)). Decode speed tracks how predictable the
output is — structured tasks beat prose.

### Concurrency (shared document, one request per user, 3 slots)

| Users | 16K per-user avg | 32K per-user avg | 64K per-user avg |
|---:|---:|---:|---:|
| 1 | 100.0 | 80.7 | 89.4 |
| 2 | 64.0 | 62.0 | 66.8 |
| 3 | 52.6 | 55.9 | 59.3 |
| 4 | 60.4 | 55.4 | 56.7 |

Aggregate decode at 4 users: ~220–240 tok/s. Concurrent requests sharing one
document prefix reuse its KV (observed up to 100% cache reuse), so repeated
questions on the same context are nearly free to re-ask.

### Where prefill time goes (gfx1151, pp2048)

From [PERF.md](../internal/models/qwen4-35b-a3b/PERF.md): a whole prefill pass runs ~11.2 TFLOP
in 660 ms = **17.0 TFLOPS = 29% of the 59.4 TFLOPS peak**. Region split:
linear attention 28.6%, MoE routed+shared 33.3%, full attention 12.7%,
FFN combine 18.3%, HC mixers 7.1%. The best kernel (SSM in-projection) reaches
60% of peak; the GatedDeltaNet scan sits at 5% — that spread is the headroom.

## Windows release build

Windows x86-64 is a native build target ([BUILD-WINDOWS.md](../../BUILD-WINDOWS.md)):
TheRock SDK HIP runtime + clang-cl, MSVC for the standard library and linker,
vcpkg for libraries. Release ZIPs bundle the DLLs, kernels and NPU programs
beside `gufo.exe` (keep `libomp140.x86_64.dll` next to the executable; the
v0.24.0 ZIP omitted it). Gufo's production packages and published
benchmark tables are cut from the Linux build; the numbers on this page are
native Windows measurements on a development build of this fork.

## Caveats

- Decode varies with generated content (speculative acceptance); the tables
  above are single-shot medians of real-task runs, not SLAs.
- The model is uncensored by design (control vector transplant); quality for
  your use case is your own evaluation.
- Numbers are from a development build of the fork; release-build numbers may
  differ.
