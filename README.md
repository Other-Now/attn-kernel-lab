# attn-kernel-lab

[![ci](https://github.com/Other-Now/attn-kernel-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Other-Now/attn-kernel-lab/actions/workflows/ci.yml)

FlashAttention-style fused attention forward (K/V tiling, online softmax, causal mask) written twice, in **CUDA C++**
and in **Triton**, plus a fused **residual add + RMSNorm** in Triton. Every kernel is checked against an fp32 reference
before it is timed, and compared with naive PyTorch attention and `torch.nn.functional.scaled_dot_product_attention`.

| File | What |
|---|---|
| [csrc/attn.cu](csrc/attn.cu) | v0 one thread per query row; v1 tiled (FlashAttention-style); v2 parallel softmax; v3 bigger register tiles |
| [attnlab/triton_attn.py](attnlab/triton_attn.py) | the same algorithm in Triton |
| [attnlab/triton_rmsnorm.py](attnlab/triton_rmsnorm.py) | fused residual add + RMSNorm |
| [attnlab/cuda_loader.py](attnlab/cuda_loader.py) | nvcc → cubin → CUDA driver API launch (ctypes), on PyTorch's stream |
| [bench/](bench) | benchmarks, the tile sweep, the Triton config sweep |
| [profile/](profile) | Nsight Systems timeline, nvprof/ncu workload |

## Hardware, and what that means for the numbers

Everything was measured on a **laptop GTX 1050** (Pascal, sm_61, 5 SMs, 4 GB, 112 GB/s). On this card fp16 arithmetic
runs at 1/64 rate and there are no tensor cores, so all kernels **read and write fp16 and compute in fp32**. The
denominator for "% of peak" is the measured cuBLAS SGEMM rate (1.59–1.63 TFLOP/s), not the spec sheet.

- The SDPA baseline here is PyTorch's **memory-efficient (CUTLASS) backend**: the flash backend needs sm_80.
- The GPU throttles hard (it reaches 90 °C; one benchmark ended at 911 MHz and its drift check was +57%). So the
  benchmark times all implementations in **interleaved rounds** and the tables below quote **speed relative to SDPA in
  the same rounds**, not absolute TFLOP/s. A built-in control: at D=128, v3 and v1 are the same kernel, and their
  per-shape ratio still ranged 0.95–1.43. Treat single cells as ±25%; trust medians and ranges.
- **No hardware counters.** Nsight Compute does not support Pascal, and nvprof (CUDA 12.6) gets no events from this
  driver, even elevated. The bottleneck analysis below is a model tested by a controlled experiment, not counters.
  [scripts/run_on_gpu.sh](scripts/run_on_gpu.sh) reruns everything with `ncu` on a Turing+ GPU; it has not been run.

## Results

### Attention forward

H = 8, batch so that B·S = 8192 tokens, S = 512…8192. Max error against the fp32 reference ≤ 1.35e-3 for every fused
kernel (naive fp16 PyTorch: 2.8e-3). Full table: [results/attn.md](results/attn.md).

Speed as % of SDPA (memory-efficient backend), range over S = 512…8192:

| | D=64 causal | D=64 | D=128 causal | D=128 |
|---|---|---|---|---|
| naive PyTorch (fp16, S×S scores) | 25–41% | 68–126% | 41–66% | 61–178% |
| CUDA v0, one thread per row | 39–53% | 33–58% | 14–27% | 19–26% |
| CUDA v1, tiled | 51–123% | 85–107% | 64–72% | 48–71% |
| **CUDA v3, register-tiled** | **82–121%** | **104–127%** | **62–84%** | **57–86%** |
| Triton | 35–68% | 58–64% | 28–48% | 42–51% |

- At D=64 the CUDA kernel matches or beats SDPA's CUTLASS kernel (median across shapes ≈ 110%). At D=128 it is at
  57–86%: the 48 KB shared-memory limit forces 32×16 tiles.
- Naive PyTorch wins non-causal D=128 at short S: two cuBLAS GEMMs are very efficient and the S×S matrix still fits.
  Causal it loses (it computes the masked half), and its memory is O(S²): 1 GB per fp16 copy of the scores at S=8192.
- v0 at D=128 needs 255 registers and spills 144 B per thread (ptxas): 14–27% of SDPA.
- Triton reaches 28–68% of SDPA. On Pascal its `tl.dot` with fp32 operands lowers to FMAs; the best of 15 configs
  per head dim ([results/triton_tune.csv](results/triton_tune.csv)) is still ~0.36 TFLOP/s at D=64.

### Finding: the tiled kernel is bound by shared-memory loads, until it runs out of warps

A Pascal SM issues 4 warp-wide FFMAs per clock but only 1 warp-wide 32-bit shared-memory load. v1's inner loops do 6
shared loads per 8 FFMAs (S = QKᵀ) and 8 per 16 (O += PV), which caps it at ~40% of FMA peak; it measured 0.79 TFLOP/s,
48% of SGEMM and ≈ 45% of the 1.73 TFLOP/s FMA peak at 1354 MHz: close to the cap. Two tests:

1. **Parallel softmax (v2)** — 4 threads per row with warp shuffles instead of one thread scanning a row. Median 0.93–1.0×
   of v1: the softmax was not the bottleneck.
2. **Register tile sweep** ([bench/sweep_tiles.py](bench/sweep_tiles.py), D=64, S=2048 causal), only the tile shape changes:

| threads | S tile | O tile | regs | warps/SM | LDS per FFMA | model ceiling | TFLOP/s |
|---|---|---|---|---|---|---|---|
| 256 (v1) | 4×2 | 4×4 | 88 | 16 | 0.62 | 40% | 0.786 |
| **128 (v3)** | 4×4 | 8×4 | 120 | 8 | 0.44 | 57% | **0.865** |
| 64 | 8×4 | 8×8 | 156 | 4 | 0.31 | 80% | 0.692 |
| 32 | 8×8 | 8×16 | 246 | 2 | 0.22 | 100% | 0.277 |

The first step helps (+10% here, median 1.21× over v1 across the full benchmark), but far less than the model's +43%,
and further steps get slower. 42 KB of shared memory per block allows only 2 blocks per SM, so fewer threads per block
means fewer warps to hide shared-memory and FMA latency. Past 8 warps/SM the kernel is latency-bound, not
throughput-bound. At D=128 v1's shape was already the best of four.

### Fused residual add + RMSNorm (Triton)

| M × N | fused | eager PyTorch | speedup | fused GB/s | % of device copy (97.8 GB/s) |
|---|---|---|---|---|---|
| 4096 × 1024 | 349 µs | 2078 µs | 5.95× | 96.1 | 98% |
| 4096 × 4096 | 1384 µs | 8807 µs | 6.36× | 97.0 | 99% |
| 2048 × 8192 | 1385 µs | 8291 µs | 5.99× | 96.9 | 99% |
| 16 × 4096 (decode) | 105 µs | 347 µs | 3.31× | — | launch-bound |

85–87% of the 112 GB/s spec. Max error 2.0e-3 fused vs 6.5e-3 eager (eager rounds h to fp16 before normalising).

### Nsight Systems: where eager loses its time

[profile/nsys.sh](profile/nsys.sh), medians of 30 iterations, [results/nsys/rmsnorm_summary.md](results/nsys/rmsnorm_summary.md):

| | kernels | GPU busy | GPU idle between kernels |
|---|---|---|---|
| eager, 16 tokens | 9 | 54.6 µs | **274.1 µs** |
| fused, 16 tokens | 1 | 4.7 µs | 0 |
| eager, 4096 tokens | 9 | 8741 µs | 27.5 µs |
| fused, 4096 tokens | 1 | 1372 µs | 0 |

At decode size the eager GPU is idle 83% of the time, waiting for the next launch: fusion removes 8 launches. At
prefill size the gaps do not matter, and fusion wins by moving 6× fewer bytes.

## How it runs on Windows

- `nvlink` is blocked by Device Guard on the dev box, so CUDA kernels are compiled with `nvcc -cubin` (no host code)
  and launched with `cuLaunchKernel` through ctypes, in PyTorch's context and stream.
- Smart App Control blocks Triton's freshly compiled launcher DLLs. On Windows,
  [attnlab/triton_driver.py](attnlab/triton_driver.py) lets Triton compile (`warmup=True`) and launches the cubin the
  same way. On Linux Triton's own launcher is used. This Python launch path costs ~100–190 µs per call, which is why the
  16-token RMSNorm row is launch-bound.

## Tests and CI

46 tests on the GPU: every CUDA kernel and the Triton kernel at D=64/128, causal and not, non-power-of-two S, large
logits (the running max must prevent `exp` overflow), heads not leaking into each other, RMSNorm with N not a power of
two. CI (no GPU): the Triton kernels in Triton's CPU interpreter, and `nvcc` for sm_61/75/80/89 failing on any register
spill in the tiled kernels.

```
pip install torch==2.6.0 "triton-windows<3.3" pytest   # Linux: triton==3.2.0
python -m pytest -q tests
python bench/bench_attn.py && python bench/bench_rmsnorm.py && python bench/sweep_tiles.py
bash profile/nsys.sh
```

## Limits

- One laptop GPU, Pascal, fp32 math. No tensor cores, so no claim about fp16/bf16 tensor-core attention. The Triton
  fp16-`tl.dot` path (`ATTNLAB_TRITON_FP16_DOT=1`) is written but has never run on a GPU that supports it.
- Forward only. No backward pass, no dropout, no variable-length batches; S must be a multiple of 64.
- No hardware counters (see above). No paged attention, FP8 or INT4.
