# Study notes

About a day for the code, half a day for the numbers and questions.

| # | File | What to be able to explain |
|---|---|---|
| 1 | `attnlab/reference.py` | the fp32 reference, why naive attention is O(S^2) memory, how FLOPs are counted |
| 2 | `csrc/attn.cu` `row_per_thread` | online softmax in 20 lines; why D=128 spills |
| 3 | `csrc/attn.cu` `flash_tiled` | tiles, thread mappings, the three `__syncthreads`, padding, causal skip |
| 4 | `attnlab/triton_attn.py` | the same algorithm in 40 lines; what Triton decides for you |
| 5 | `attnlab/triton_rmsnorm.py` | one program per row, why fusion is about bytes |
| 6 | `attnlab/cuda_loader.py` | cubin + driver API: how a kernel gets launched without a C++ extension |
| 7 | `bench/sweep_tiles.py` | the shared-memory model and what the sweep said about it |

## Online softmax (say it without notes)

For one query row, keep a running max `m`, a running sum `l` and an unnormalised output `acc`. For each new block of
scores `s`:

```
m_new = max(m, max(s))
p     = exp(s - m_new)
a     = exp(m - m_new)          # how much the old terms shrink
l     = l * a + sum(p)
acc   = acc * a + p @ V_block
m     = m_new
```

At the end `O = acc / l`. It is exact, not an approximation: every term ends up scaled by `exp(-m_final)`. Subtracting
the max keeps `exp` from overflowing (the large-logit test checks this). The kernels use `exp2` with the scale
pre-multiplied by `log2(e)`, because `exp2` is one MUFU instruction.

## Why FlashAttention is faster (and when it is not)

- Naive attention writes the S x S score matrix to DRAM, reads it for softmax, writes P, reads it for P V. That is
  O(S^2) bytes and O(S^2) memory: at S = 8192 with 8 heads it is 1 GB per fp16 copy.
- Flash keeps a score tile in on-chip memory, so DRAM traffic is O(S * D) per head and memory is O(S).
- On this card the S x S traffic is not what limits the speed at S <= 2048: cuBLAS runs the two GEMMs at high
  efficiency and softmax is a small part. Flash wins on memory (no OOM at 8k) and at long S.

## The tiled kernel, one K/V tile

1. All threads copy K (transposed) and V into shared memory as fp32. `__syncthreads`.
2. Each thread computes an SR x SC block of S = Q K^T from shared memory, applies the causal mask, writes it to `Ps`.
   `__syncthreads`.
3. Softmax update per row (v1: one thread per row; v2: 4 threads per row with warp shuffles). `__syncthreads`.
4. Each thread rescales its OR x OC block of the output by `a` and adds P V.

Causal: a block of query rows `[row0, row0+BM)` only visits key tiles up to `row0+BM`, so half the work is skipped.

Padding `[BN + 1]`: without it, the transposing stores into `Ks[c][r]` hit the same bank for every thread.

## The model (what the tile sweep tested)

Pascal SM per clock: 4 warp-wide FFMA, but only 1 warp-wide 32-bit shared-memory load (32 banks x 4 bytes).
Every FFMA in the inner loops needs operands from shared memory:

- S phase, per d: SR + SC loads for SR x SC FFMAs. v1 (4 x 2): 6 loads for 8 FFMAs.
- O phase, per key: OR + OC loads for OR x OC FFMAs. v1 (4 x 4): 8 loads for 16 FFMAs.

So v1 can reach at most ~40% of FMA peak. Bigger register tiles raise the ceiling but need more registers per thread,
and with ~42 KB of shared memory per block only 2 blocks fit on an SM, so fewer threads per block also means fewer
warps to hide latency. See README for what the sweep measured.

## Things to be careful about in the interview

- Counters: no Nsight Compute on Pascal, and nvprof's events no longer work with this driver. The bottleneck argument
  is a model plus a controlled experiment, not counters. Say that before they ask.
- fp32 math: on the GTX 1050, fp16 arithmetic is 1/64 rate and there are no tensor cores. The kernels read and write
  fp16 but compute in fp32. On an Ampere card the Triton kernel can use fp16 `tl.dot` (`ATTNLAB_TRITON_FP16_DOT=1`),
  but that path was never run on such a card.
- The SDPA baseline on this card is the memory-efficient (xformers/CUTLASS) backend, because the flash backend needs
  sm_80. Say which one when you quote "% of SDPA".
- The laptop GPU throttles (it reaches ~90 C). The benchmark interleaves implementations and reports the spread.

## Numbers to know (GTX 1050, interleaved rounds, always say "on a laptop Pascal card, fp32 math")

- CUDA v3 vs PyTorch SDPA (memory-efficient CUTLASS backend): D=64 82–127% (median ~110%), D=128 57–86%.
- Triton: 28–68% of SDPA; best config ~0.36 TFLOP/s at D=64. Reason: fp32 `tl.dot` lowers to FMAs on Pascal.
- Max error vs fp32 reference: ≤ 1.35e-3 for every fused kernel.
- Tile sweep: v1 0.786 → v3 0.865 TFLOP/s (+10%); model predicted +43%; 4 and 2 warps/SM got slower (0.69, 0.28).
- Parallel softmax (v2): 0.93–1.0× of v1. Not the bottleneck.
- RMSNorm fused: 96–97 GB/s = 98–99% of device copy, 5.8–6.4× eager.
- nsys, 16 tokens: eager 9 kernels, 55 µs busy, 274 µs idle between launches; fused 1 kernel, 4.7 µs.
- Noise control: D=128 v3 and v1 are the same kernel and still differ 0.95–1.43× per shape. Quote medians.

## Likely hard questions

- "Why not tensor cores / fp16?" The card has none and fp16 math is 1/64 rate. Say you know the sm_80 path (mma /
  `tl.dot` on fp16, `ldmatrix`, cp.async pipelining) but have not measured it.
- "How did you profile without Nsight Compute?" Model (LDS vs FFMA issue rate), then change only the variable the model
  names and compare. Be explicit that a counter would have shown it directly (shared-load pipe utilization, stall
  reasons), and that the latency-bound turn was found by the experiment, not predicted.
- "Why is Triton slower than your CUDA?" On Pascal, Triton's FMA dot path; you control smem layout and register tiles
  in CUDA. On Ampere+ the comparison would be very different; do not generalise.
- "Why does naive PyTorch beat SDPA at D=128 non-causal S=512?" cuBLAS GEMMs on a small S×S that fits; SDPA's
  memory-efficient kernel is tuned for memory, not this card.
- "What would you do next?" Run scripts/run_on_gpu.sh on an L4/4090 with ncu; fp16 tensor-core path; paged decode
  kernel; split-K over KV for decode.
