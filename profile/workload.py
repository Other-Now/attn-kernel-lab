"""One call of each kernel inside cudaProfilerStart/Stop, for nvprof --profile-from-start off (or ncu with
--profile-from-start off). Inputs are built and every kernel is compiled and warmed before the profiled region.

python profile/workload.py [--S 2048] [--causal 1] [--impls ...]
"""
import argparse, pathlib, sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "bench"))
from common import retry  # noqa: E402
from bench_attn import IMPLS  # noqa: E402
from attnlab import triton_rmsnorm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--S", type=int, default=2048)
ap.add_argument("--causal", type=int, default=1)
ap.add_argument("--dims", default="64,128")
ap.add_argument("--impls", default="cuda_row_per_thread,cuda_flash_v1,cuda_flash_v2,triton_flash,sdpa")
ap.add_argument("--rmsnorm", type=int, default=1)
a = ap.parse_args()

torch.manual_seed(0)
calls = []
for D in [int(d) for d in a.dims.split(",")]:
    B = max(1, 8192 // a.S)
    q, k, v = (torch.randn(B, 8, a.S, D, device="cuda", dtype=torch.float16) for _ in range(3))
    for name in a.impls.split(","):
        fn = IMPLS[name]
        calls.append((f"{name} D={D}", lambda fn=fn, q=q, k=k, v=v: fn(q, k, v, bool(a.causal))))
if a.rmsnorm:
    x, r = (torch.randn(4096, 4096, device="cuda", dtype=torch.float16) for _ in range(2))
    w = torch.rand(4096, device="cuda", dtype=torch.float16)
    calls.append(("rmsnorm fused", lambda: triton_rmsnorm.add_rmsnorm(x, r, w)))
    calls.append(("rmsnorm eager", lambda: triton_rmsnorm.add_rmsnorm_eager(x, r, w)))

for _, fn in calls:
    retry(fn)
torch.cuda.synchronize()
torch.cuda.profiler.start()
for label, fn in calls:
    torch.cuda.nvtx.range_push(label)
    fn()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
torch.cuda.profiler.stop()
print("profiled:", ", ".join(c[0] for c in calls))
