"""Timing and machine info shared by the benchmarks."""
import csv, statistics, subprocess, sys, time, pathlib

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"


def retry(fn, tries=4):
    """Windows Application Control sometimes blocks a freshly written Triton launcher DLL for a moment."""
    for i in range(tries):
        try:
            return fn()
        except ImportError as e:
            if "Application Control" not in str(e) or i == tries - 1:
                raise
            time.sleep(2)


def time_ms(fn, batch_ms=25.0, batches=7):
    """Median over `batches` of the mean time per call inside a batch of ~batch_ms (CUDA events)."""
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    fn()
    e1.record()
    torch.cuda.synchronize()
    one = max(e0.elapsed_time(e1), 1e-3)
    n = max(1, int(batch_ms / one))
    out = []
    for _ in range(batches):
        e0.record()
        for _ in range(n):
            fn()
        e1.record()
        torch.cuda.synchronize()
        out.append(e0.elapsed_time(e1) / n)
    return statistics.median(out)


def gpu_state():
    q = "name,clocks.sm,clocks.mem,temperature.gpu,power.draw"
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return "?"


def sgemm_tflops():
    """Achievable fp32 FMA rate on this card: cuBLAS SGEMM at 4096^3. The honest denominator for fp32 kernels."""
    a = torch.randn(4096, 4096, device="cuda")
    b = torch.randn_like(a)
    return 2 * 4096 ** 3 / time_ms(lambda: a @ b) / 1e9


def copy_gbps():
    """Achievable DRAM bandwidth: device-to-device copy of 128 MB."""
    x = torch.empty(64 * 2 ** 20, dtype=torch.float16, device="cuda")
    y = torch.empty_like(x)
    return 2 * x.numel() * 2 / time_ms(lambda: y.copy_(x)) / 1e6


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
