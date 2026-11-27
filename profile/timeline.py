"""Workload for the Nsight Systems timeline: residual add + RMSNorm, eager vs fused, at decode size (16 tokens) and
prefill size (4096 tokens). Each iteration is one NVTX range that ends with a synchronize, so the GPU work of that
iteration lies inside its range. profile/nsys.sh runs this under nsys and profile/nsys_summary.py reads the result.
"""
import pathlib, sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "bench"))
from common import retry  # noqa: E402
from attnlab import triton_rmsnorm as rn  # noqa: E402

N, ITERS = 4096, 30
for M in (16, 4096):
    x, r = (torch.randn(M, N, device="cuda", dtype=torch.float16) for _ in range(2))
    w = torch.rand(N, device="cuda", dtype=torch.float16)
    for name, fn in (("eager", rn.add_rmsnorm_eager), ("fused", rn.add_rmsnorm)):
        for _ in range(5):
            retry(lambda: fn(x, r, w))
        torch.cuda.synchronize()
        for i in range(ITERS):
            torch.cuda.nvtx.range_push(f"{name} M={M}")
            fn(x, r, w)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
print("done")
