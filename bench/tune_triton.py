"""Tile sizes and warps for the Triton attention kernel on this GPU. -> results/triton_tune.csv"""
import time

import torch

from common import RESULTS, gpu_state, retry, time_ms, write_csv
from attnlab import triton_attn
from attnlab.reference import flops, reference

S, H, causal = 2048, 8, True
B = 8192 // S
rows = []
print("#", gpu_state())
for D in (64, 128):
    torch.manual_seed(0)
    q, k, v = (torch.randn(B, H, S, D, device="cuda", dtype=torch.float16) for _ in range(3))
    ref = reference(q, k, v, causal)
    for BM in (32, 64):
        for BN in (16, 32, 64):
            if BN > BM:
                continue
            for W in (2, 4, 8):
                cfg = dict(BM=BM, BN=BN, num_warps=W)
                row = dict(D=D, **cfg, ms="", tflops="", note="")
                try:
                    o = retry(lambda: triton_attn.attention(q, k, v, causal, **cfg))
                    err = (o.float() - ref).abs().max().item()
                    if err > 4e-3:
                        row["note"] = f"wrong {err:.1e}"
                    else:
                        ms = time_ms(lambda: triton_attn.attention(q, k, v, causal, **cfg), batches=3)
                        row.update(ms=f"{ms:.2f}", tflops=f"{flops(B, H, S, D, causal) / ms / 1e9:.3f}")
                except Exception as e:  # out of shared memory / registers
                    row["note"] = type(e).__name__
                rows.append(row)
                print(row, flush=True)
                write_csv(RESULTS / "triton_tune.csv", rows)
print("#", gpu_state())
write_csv(RESULTS / "triton_tune.csv", rows)
