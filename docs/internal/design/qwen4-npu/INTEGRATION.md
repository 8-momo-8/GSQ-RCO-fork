# XDNA (NPU) package integration

How a Loom package serves the XDNA2 NPU through Gufo's Loom provider, which
preset selects an NPU program set, and what each of the three native packages
still needs before it can be merged. Status: 2026-12-12.

Scope: integration and compile evidence only. No model weight was generated,
converted, requantized or repacked, and no speed measurement is claimed.

## Target selection

A package card names program sets; a preset names the set it compiles. Set names
carry no target semantics, so the target is chosen by name and Loom compiles the
set for the device Gufo opens:

| card entry | GPU | NPU |
| --- | --- | --- |
| program set | `source`, `vision-source` (files under `program/`) | `source-xdna`, `vision-source-xdna` (redirected files under `program-xdna/`, the rest from `program/`) |
| preset | `chat`, `vision-dflash-256k`, … | `<preset>-xdna` |
| device | unset (amdgpu default) | `GUFO_LOOM_DEVICE_URI=xdna://0` |

`program-xdna/` holds only the files whose XDNA rewrite differs from the GPU
original. Loom rejects one entry as both `kernel.def` and `pipeline.def<kernel>`
and one artifact cannot mix `amdgpu` and `amd.xdna.aie2p` roots, so the split is
the only way to keep every GPU preset byte-identical while the port lands file
by file.

The build needs both target families, already set in `src/models/loom/runtime.cmake`:
`IREE_HAL_DRIVER_AMD_XDNA=ON`, `LOOM_TARGET_ALL_AMD_GPU=ON` and
`LOOM_TARGET_ALL_AMD_NPU=ON`. The preset is the run-time switch.

### Canonical command

```sh
LD_LIBRARY_PATH=/nix/store/f1sqyi01ryvc9gvmdlmb5m2h01p1c6f6-xrt-amdxdna-2.26-06c43a7/lib \
GUFO_LOOM_DEVICE_URI=xdna://0 \
GUFO_LOOM_PRESET=<preset>-xdna \
  ./build/release/gufo prompt -m <package> -p "What is 2+2?" -n 8 -t 0 -c 4096
```

The same binary runs the GPU preset with only `GUFO_LOOM_PRESET=<preset>` (or
nothing), which is how the untouched path is verified. Hold the fabric clock
(`sudo tools/npu/fabric-clock.sh hold`) and check `fuser /dev/accel/accel0`
before a device run; the NPU is shared with other work on this host. During
this audit it was free at the start and at the final checklist run, and held at
other times by another agent's `build/npu-port/gufo bench` (GSQ engine), so an
NPU device run was never needed: every census here stops in compilation.

## Integration checklist

Census = `python3 tools/loom/xdna.py gate <package> --preset <preset>-xdna`.
It opens the package the way the provider does with a 1 MiB error buffer, and a
package is mergeable only when it reports `OPEN OK`. Every entry below is
current, not a target.

| | Ciru MASTERCLASS | UD-Q4_K_XL | GSQ-RCO IQ3_XXS |
| --- | --- | --- | --- |
| storage | native I8 G4-vperm, Loom program | native Q4_K/Q5_K/Q8_0/IQ4_NL | native IQ1_M…IQ4_XS |
| port tree | `~/ai/ciru-uncensored` `npu-wip` | `/tmp/opencode/udloom-port` | `/tmp/opencode/gsq-loom` |
| staging package | `/tmp/opencode/ciru-loom-port` | the port tree itself | the port tree itself |
| XDNA program set | `program-xdna/` 94 files, `vision-source-xdna` | `program-xdna/` 49 files (48 referenced), `vision-source-xdna` | scaffolded, 0 files |
| XDNA presets | 13 (`vision-dflash-256k-xdna`, …) | 6 (`chat-xdna`, `vision-mtp*-xdna`) | 6 (`chat-xdna`, …) |
| census stage | command schedule | command preparation | command preparation |
| census result | 6 loci / 18 diagnostics; 7 `scf.for`, 2 `view.load` | frontier sample: 7 loci / 31 diagnostics (truncated) | frontier sample: 7 loci / 33 diagnostics (truncated) |
| GPU path | `OPEN OK` on the split card | `OPEN OK`, `program/` byte-identical | fails at parameter binding (native IQ extents, no `blk.40`), unrelated to the split |
| merge readiness | no | no | no |

Loom truncates its own error buffer (~37 parts, about 8 KiB), so a blocked
package's printed frontier is a sample, not a kernel count. Only `OPEN OK` is a
pass.

### Ciru MASTERCLASS

Current census (`census-snap-c10aba7`, branch `npu-wip` `c10aba7` plus three
uncommitted kernel edits, re-run 2026-12-12): the open reaches command lowering
and stops with

```text
target/arch/cmd/lower/schedule.c:340: UNIMPLEMENTED; source operation `scf.for`
is not representable in a portable command schedule
```

for 7 `scf.for` and 2 `view.load` operations (the epoch command program is still
GPU-grid structured), and then

| location (program-xdna) | kernel | class |
| --- | --- | --- |
| `kernel/g4g3_vperm_tier.loom:5353` | `g4_dense_prefill_f16` family | XDNA/051 typed-view footprints |
| `kernel/g4g3_vperm_tier.loom:5513` | `g4_moe_gate_up_prefill_f16_h256` | same |
| `kernel/g4g3_vperm_tier.loom:5967` | `g4_moe_down_prefill_f16` | same |
| `kernel/gdn_window.loom:385` | `gdn_recur_window` | same |
| `kernel/gdn_window.loom:401` | `gdn_chunk_card` | same |
| `kernel/hyperconnection_matrix.loom:2833` | `hc_down_sk8_regw_9w_fused_ss` | same |

The 17-locus census at `116cd1e` is down to these 6 unique locations (18
diagnostics) plus the command topology. Remaining: the command-program rewrite
(strands/channels per Loom's `gate_up_quadratic_bf16_xdna.loom`), then the six
footprint kernels.
`program/` on the GPU side is `master` (`60f3205`), which serves on `:8089`.

### UD-Q4_K_XL

`chat-xdna` stops in command preparation. The frontier sample (2026-12-12,
truncated at 31 diagnostics): six `LOWERING/051` workload-derived grids
(`gdn_fused_projection`, `q4_expert_gate_up_q8`, `flash_next_mtp_embedding_matrix`,
`qsa_prepare_queries`, `dflash_warm_gather`, `dflash_conv`), one `XDNA/051`
typed-view locus (`propose.loom:179`), and seven `view.load` command-schedule
gaps. The port tree is being edited concurrently, so the sample moves (the
session-2 report lists 11 loci from an earlier build; two shadow files were
added while this page was written). Previously recorded and still open beside
the sample: `q8_matrix_256_xpad`, the 2-D `mtp_embedding_matrix`, the
`flash_next_ple_hash_ids` / `ple_cache_plan` / `ple_cache_publish` staged paths,
and `TARGET/052` (indirect dispatch, compiler agent). Details and dead ends:
`/tmp/opencode/udloom-port/REPORT.md` sections 4–9.

### GSQ-RCO IQ3_XXS

No `program-xdna` file yet: the native IQ decoders are exact (phase 1) and the
pilot kernels bind real GSQ tensors (phase 2), but the production contraction
kernels, the host stride table and the parameter extents are open. The frontier
sample (33 diagnostics, truncated) is the stock UD program: six `LOWERING/051`
grids (`flash_next_embedding_q8_0`, `hc_normalize`, `flash_next_mtp_normalize_warm`,
`flash_next_ple_cache_publish/plan`, `dflash_embed_iq4_nl`) and a `XDNA/051`
export locus at `propose.loom:179`. Host strides and rows still declare the UD
Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL layouts, so GSQ tensors fail parameter binding
(`blk.1.attn_qkv_gate.weight`: 26,738,688 bytes declared, 13,369,344 present),
and the package has no `blk.40` MTP tensors, so its drafter group needs a
GSQ-compatible DFlash2 file. Details: `/tmp/opencode/gsq-loom/REPORT.md`
sections 3–5.

## Merge procedure

The gate is per package; nothing merges on a partial census.

```sh
# 1. Populate program-xdna from the port tree and generate the card entries.
python3 tools/loom/xdna.py split <package> --port <port tree> --gpu <gpu tree> --write-card
# 2. Gate the XDNA preset. `OPEN OK` is the only pass.
python3 tools/loom/xdna.py gate <package> --preset chat-xdna --log <log>
# 3. Dry run, then merge into the live package.
python3 tools/loom/xdna.py merge --src <package> --dst <live package> --preset chat-xdna
python3 tools/loom/xdna.py merge --src <package> --dst <live package> --preset chat-xdna --apply
# 4. Re-gate the merged package and run the GPU preset once before serving.
```

`merge` refuses unless the source census is `OPEN OK`, every `program/` file is
byte-identical between the two packages (it never overwrites another agent's
tree), and the merged package re-passes the same gate. It backs up the target
card first and restores it if the merged census fails. `card` only adds
`-xdna` entries; the GPU sets, variants and presets are copied verbatim and
checked to be unchanged, so a merged package's GPU artifact is the same compile
input as before.

`card --remove` drops every `-xdna` entry again.

Where each package merges:

| package | source (port) | live target | XDNA preset |
| --- | --- | --- | --- |
| Ciru MASTERCLASS | `/tmp/opencode/ciru-loom-port` (GPU `program/` from `master`, shadow from the `npu-wip` census snapshot) | `~/ai/ciru-uncensored` checked out at `master` | `vision-dflash-256k-xdna` |
| UD-Q4_K_XL | `/tmp/opencode/udloom-port` | `~/ai/UD-uncensored-loom` | `chat-xdna` |
| GSQ-RCO IQ3_XXS | `/tmp/opencode/gsq-loom` | — (a new package; it derives from the UD card) | `chat-xdna` |

The Ciru merge target is the `master` checkout because that is what serves on
`:8089`; the `npu-wip` checkout is the port source and its `program/` is the
port, so the merge's byte-identical `program/` check refuses it by design.
GSQ has no live package to merge into: it is a package in its own right, built
from a copy of the UD card, so its gate is the only merge condition.

## Gufo-side changes

- `src/models/loom/loom_package.hpp`: the cache fingerprint now hashes every
  `program*` directory the package ships, not only `program/`. A rebuilt XDNA
  kernel must not reuse a checkpoint captured with the old one, and `program/`
  stays byte-identical while `program-xdna/` is iterated.
- `src/models/loom/tests/package_test.cpp`: covers the shadow set.
- `tools/loom/xdna.py` and `tools/loom/open_probe.c`: the card generator, the
  census gate and the merge above.

## Evidence

| file | content |
| --- | --- |
| `/tmp/opencode/int_gate_ciru_gpu.txt` | Ciru split card, GPU preset, `OPEN OK` |
| `/tmp/opencode/int_gate_ciru_xdna.txt` | Ciru XDNA preset, command schedule + 6 loci |
| `/tmp/opencode/int_gufo_ciru_gpu_prompt.stdout` | `gufo prompt` GPU answer (`4`, rc 0); `.stderr` has the load lines |
| `/tmp/opencode/int_gufo_ciru_xdna_prompt.txt` | `gufo prompt` NPU open error |
| `/tmp/opencode/int_gate_ud_gpu.txt` | UD GPU control, `OPEN OK` |
| `/tmp/opencode/int_gate_ud_xdna.txt` | UD XDNA frontier |
| `/tmp/opencode/int_gate_gsq_gpu.txt` | GSQ GPU path, parameter-binding failure |
| `/tmp/opencode/int_gate_gsq_xdna.txt` | GSQ XDNA frontier |
| `/tmp/opencode/int_gufo_ud_xdna_prompt.txt` | UD `gufo prompt` NPU open error |
| `/tmp/opencode/int_gufo_gsq_xdna_prompt.txt` | GSQ `gufo prompt` NPU open error |
| `/tmp/opencode/int_status_all.txt` | one `status` run over the three packages |
| `/tmp/opencode/udloom-port/REPORT.md` | UD port and census history |
| `/tmp/opencode/gsq-loom/REPORT.md` | GSQ inventory, decoders, census |
