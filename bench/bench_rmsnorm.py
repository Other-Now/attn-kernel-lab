"""Fused residual add + RMSNorm (Triton) vs eager PyTorch. Bandwidth-bound, so the metric is GB/s.

Useful bytes = read x, residual, w + write h, y (fp16). Both versions are charged the same useful bytes, so eager's
number is an "effective" bandwidth; its real traffic is higher (fp32 intermediates).
python bench/bench_rmsnorm.py -> results/rmsnorm.csv / .md
"""
import torch

from common import RESULTS, copy_gbps, gpu_state, retry, time_ms, write_csv
from attnlab import triton_rmsnorm as rn

THEORETICAL_GBPS = 112.1  # GTX 1050: 7 Gbps GDDR5 x 128-bit bus


def main():
    state0 = gpu_state()
    copy = copy_gbps()
    print(f"# {state0}\n# device copy {copy:.1f} GB/s (theoretical {THEORETICAL_GBPS})")
    rows = []
    for M, N in [(16, 4096), (4096, 1024), (4096, 2048), (4096, 4096), (2048, 8192)]:
        torch.manual_seed(0)
        x, r = (torch.randn(M, N, device="cuda", dtype=torch.float16) for _ in range(2))
        w = (torch.rand(N, device="cuda") + 0.5).half()
        y, h = retry(lambda: rn.add_rmsnorm(x, r, w))
        ye, he = rn.add_rmsnorm_eager(x, r, w)
        hf = x.float() + r.float()
        yf = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()
        err = (y.float() - yf).abs().max().item()
        err_e = (ye.float() - yf).abs().max().item()
        assert torch.equal(h, he) and err < 1e-2 and err_e < 1e-2, (err, err_e)
        t_f = time_ms(lambda: rn.add_rmsnorm(x, r, w))
        t_e = time_ms(lambda: rn.add_rmsnorm_eager(x, r, w))
        nb = rn.bytes_moved(M, N)
        row = dict(M=M, N=N, MB=f"{nb / 1e6:.1f}", fused_us=f"{1e3 * t_f:.1f}", eager_us=f"{1e3 * t_e:.1f}",
                   speedup=f"{t_e / t_f:.2f}", fused_gbps=f"{nb / t_f / 1e6:.1f}", eager_gbps=f"{nb / t_e / 1e6:.1f}",
                   fused_pct_copy=f"{100 * nb / t_f / 1e6 / copy:.0f}",
                   fused_pct_theoretical=f"{100 * nb / t_f / 1e6 / THEORETICAL_GBPS:.0f}",
                   max_err_fused=f"{err:.1e}", max_err_eager=f"{err_e:.1e}")
        rows.append(row)
        print(row, flush=True)
    state1 = gpu_state()
    write_csv(RESULTS / "rmsnorm.csv", rows)
    with open(RESULTS / "rmsnorm.md", "w") as f:
        f.write(f"GPU at start: {state0}; at end: {state1}. Device copy: {copy:.1f} GB/s; theoretical "
                f"{THEORETICAL_GBPS} GB/s.\n\n| " + " | ".join(rows[0]) + " |\n|" + "---|" * len(rows[0]) + "\n")
        for r_ in rows:
            f.write("| " + " | ".join(str(v) for v in r_.values()) + " |\n")


if __name__ == "__main__":
    main()
