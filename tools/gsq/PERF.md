# GSQ-RCO prefill: where the time actually goes

Measured on gfx1151 (Strix Halo, 40 CU), Qwen4-35B-A3B GSQ-RCO IQ3_XXS,
pp2048 with 2048-token chunks, no drafter. Reproduce with:

    GUFO_STAGE_TIMES=1 gufo bench -m <gsq model> -p 2048 -n 8 -d 0 -r 1

`GUFO_STAGE_TIMES=1` serializes every region with `hipStreamSynchronize`, so
absolute totals are inflated (~4.4% at prefill: 689 ms instrumented against
660 ms uninstrumented) while the split between regions is what it reports.
It also disables graph capture, so leaving it unset costs nothing.

## Region split

| region | ms/pass | share | lines |
|---|---|---|---|
| linear attention (30 layers) | 198.3 | 28.6% | `attnlin=` |
| MoE, routed + shared (39 layers) | 231.3 | 33.3% | `moe=` |
| full attention (10 layers) | 88.0 | 12.7% | `attn=` |
| FFN combine | 66.8 | 9.6% | `ffcomb=` |
| FFN combine + HC mixer | 60.0 | 8.7% | `ffmix=` |
| attention HC mixer | 49.2 | 7.1% | `mix=` |

Trunk is 40 layers (41 blocks minus the MTP block): 30 linear, 10 full
(`full_attention_interval = 4`). One layer runs attention without a MoE.

## Per-kernel, with the arithmetic it moves

Geometry from the GGUF: hidden 2048, HcDim 8192 (4 streams), low-rank 256,
16 q heads x 256, 2 kv heads x 256, 256 experts x 512, 8 used, SSM 32 value
heads x 128, 16 key heads x 128.

| kernel | ms/layer | GFLOP | TFLOPS | % of peak |
|---|---|---|---|---|
| SSM in-projection (12288x2048) | 2.89 | 103.1 | **35.7** | 60% |
| SSM out-projection (2048x4096) | 1.16 | 34.4 | 29.7 | 50% |
| MoE gate/up (paired, 8 experts) | 2.81 | 68.7 | 24.5 | 41% |
| attn out-projection (2048x4096) | 1.42 | 34.4 | 24.2 | 41% |
| MoE down (8 experts) | 2.16 | 34.4 | 15.9 | 27% |
| QKV projection (9216x2048) | 4.11 | 77.3 | 18.8 | 32% |
| causal attn tiles | 1.94 | 34.4 | 17.7 | 30% |
| indexer proj + select | 1.31 | 6.5 | **5.0** | 8% |
| **GatedDeltaNet scan** | **2.34** | ~6.4 | **2.7** | **5%** |
| HC mixer (2 per layer, low-rank) | 1.23 | 17.2 | 14.0 | 24% |

Whole pass: ~11.2 TFLOP in 660 ms = **17.0 TFLOPS = 29% of the 59.4 peak**.
The best kernel in the model already reaches 60% of peak, so the ceiling is
real and reachable — the spread between kernels is the headroom.

## Negative results (do not retry)

* **Widening the expert slot tile (64 -> 128) gains nothing.** Chunk 4096
  reuses each expert weight twice as much as chunk 2048, yet pp8192
  (chunk 4096) runs at 3001 tok/s against pp2048's 3115. MoE is not
  decode-bound, so slot reuse is not the limiter.
* **Fusing the IQ types into the decode gated-down launch is a wash.**
  tg128 62.10 (fuse off) vs 62.00 (fuse on), pp512 2513 vs 2543. Reverted.
* **Q6_K head row-waving (1/2/4/8 waves per row).** tg128 62.74 / 62.64 /
  62.58 / 61.96. The head is at its bandwidth ceiling: 398 MiB in 1.98 ms =
  211 GB/s.
* **Row-splitting the GDN prefill scan (2 blocks per head, raw rows + a
  separate epilogue kernel; `GUFO_GDN_ROW_GROUPS=2`).** pp2048 3177-3181
  against 3282-3300 fused, alternating runs; the scan region grows 2.04 →
  2.87 ms/layer. Even a free epilogue (~0.5 ms of raw/z/out traffic) would
  not recover it: the split kernel's own recurrence is slower (each block
  re-stages every q/k/v/z window, and two blocks per head do not gain
  concurrent residency). The 5%-of-peak spread is not CU-count-bound.
  Kept behind the env var; the fused route is the default.
* **Bigger prefill chunks.** The chunk is capped at 4096 tokens in practice
  and per-token cost does not fall with length, so weight amortization is
  already irrelevant.

## Ranked remaining work

1. **GatedDeltaNet prefill scan — 70 ms/pass, 2.7 TFLOPS.** *(Tried: the
   row split below lost 3.4 % — the spread is not CU-count-bound.)*
   `GdnPrefillKernel` is one head per block by construction
   (`static_assert(kRowsPerWave * kWaves == d, "one head per block")`), so the
   grid is `dim3(v_heads)` = 32 blocks of 256 threads on 40 CUs. The state's
   v-columns are independent (`delta[c] = v[c] - sum_r k[r] S[r,c]` needs only
   column `c`), so splitting 128 columns over 2-4 blocks is the legal axis;
   the per-token norm epilogue then needs a cross-block reduction and the
   QK^T scores are recomputed per split. Highest value, but it rewrites the
   recurrent state, so it needs a long-context equivalence test (same tokens
   at 32k against the current binary), not just a speed A/B.
2. **MoE down projection — 84 ms/pass, 15.9 TFLOPS**, the weakest of the two
   IQ GEMMs (gate/up reaches 24.5). Same kernel family, so whatever fixes one
   is worth checking on both.
3. **QKV projection — 41 ms/pass, 18.8 TFLOPS** against the SSM in-projection's
   35.7 on an equivalent shape. `AttentionF16Gemm` fuses norm+rope+KV store,
   which costs it; splitting the fusion is the experiment.
4. **Indexer — 13 ms/pass, 5.0 TFLOPS.** Tiny GEMMs plus a selection pass;
   fusing the whole indexer into one launch is the win, not more math.
5. **The two FFN combines — 127 ms/pass combined, ~106 GB/s** against a
   221 GB/s practical ceiling. `HcCombineF16` reads the 8192-wide residual and
   block output and writes F16 plus tiled Q8; the wide path is not fused into
   the next mixer's epilogue the way the decode path is (`HcFusedMix` is
   gated on `!MatrixRows(n)`).

## Why the kernels stall at ~29%

The dense F16 GEMM instantiations carry 235-254 VGPR per thread with zero
spills (read from the `.obj` msgpack), i.e. they sit against the 256-VGPR
ceiling; the routed IQ kernel runs 204 VGPR. On gfx1151 a
`v_wmma_f32_16x16x16_f16` occupies a SIMD for 32 cycles and **cannot
co-execute with VALU**, so IQ unpacking and matrix math strictly serialize,
and one block per SIMD leaves no second block to cover the stalls.
