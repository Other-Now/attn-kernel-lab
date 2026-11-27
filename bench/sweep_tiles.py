"""Test the shared-memory model of the tiled CUDA kernel by changing only the register tile shape.

Model (Pascal SM per clock: 4 warp-wide FFMA, 1 warp-wide 32-bit shared load = 128 B):
  per thread per K/V tile   S phase: D*(SR+SC) LDS, D*SR*SC FFMA      O phase: BN*(OR+OC) LDS, BN*OR*OC FFMA
  predicted ceiling = (FFMA/4) / max(FFMA/4, LDS)   as a fraction of FMA peak
If the kernel is shared-load bound, measured TFLOP/s should follow that prediction.

python bench/sweep_tiles.py   -> results/tile_sweep.csv / .md
"""
import math, time

import torch

from common import RESULTS, gpu_state, sgemm_tflops, time_ms, write_csv
from attnlab.cuda_loader import ROOT, Module, arch, build
from attnlab.reference import flops, reference

# (D, BM, BN, NT, SR, SC, OR, OC)
CONFIGS = [
    (64, 64, 32, 256, 4, 2, 4, 4),  # v1
    (64, 64, 32, 128, 4, 4, 8, 4),
    (64, 64, 32, 128, 4, 4, 4, 8),
    (64, 64, 32, 64, 8, 4, 8, 8),
    (64, 64, 32, 64, 4, 8, 8, 8),
    (64, 64, 32, 32, 8, 8, 8, 16),
    (128, 32, 16, 128, 2, 2, 4, 8),  # v1
    (128, 32, 16, 64, 4, 2, 4, 16),
    (128, 32, 16, 64, 2, 4, 4, 16),
    (128, 32, 16, 32, 4, 4, 8, 16),
]


def model(D, BM, BN, NT, SR, SC, OR, OC):
    lds = D * (SR + SC) + BN * (OR + OC)
    ffma = D * SR * SC + BN * OR * OC
    return lds / ffma, (ffma / 4) / max(ffma / 4, lds)


def main():
    S, causal, H = 2048, True, 8
    B = 8192 // S
    state0 = gpu_state()
    peak = sgemm_tflops()
    print("#", state0, f"SGEMM {peak:.3f} TFLOP/s")
    rows = []
    for cfg in CONFIGS:
        D, BM, BN, NT, SR, SC, OR, OC = cfg
        names = ["D", "BM", "BN", "NT", "SR", "SC", "OR", "OC"]
        flags = [f"-DSWEEP_{n}={v}" for n, v in zip(names, cfg)]
        mod = Module(build(ROOT / "csrc" / "attn.cu", arch(), flags))
        at = mod.attrs("flash_sweep")
        torch.manual_seed(0)
        q, k, v = (torch.randn(B, H, S, D, device="cuda", dtype=torch.float16) for _ in range(3))
        sl2 = 1 / math.sqrt(D) * math.log2(math.e)

        def run():
            o = torch.empty_like(q)
            mod.launch("flash_sweep", (S // BM, B * H), (NT,), q, k, v, o, S, sl2, int(causal))
            return o

        err = (run().float() - reference(q, k, v, causal)).abs().max().item()
        assert err < 4e-3, (cfg, err)
        time.sleep(3)  # let the laptop GPU cool a little between configs
        ms = time_ms(run)
        tf = flops(B, H, S, D, causal) / ms / 1e9
        ratio, pred = model(*cfg)
        smem = at["shared_bytes"]
        blocks = min(96 * 1024 // smem, 2048 // NT, 32)
        row = dict(D=D, BM=BM, BN=BN, threads=NT, S_tile=f"{SR}x{SC}", O_tile=f"{OR}x{OC}", regs=at["num_regs"],
                   spill_bytes=at["local_bytes"], smem=smem, warps_per_sm=min(blocks, 65536 // (at["num_regs"] * NT)) * NT // 32,
                   lds_per_ffma=f"{ratio:.2f}", model_ceiling_pct=f"{100 * pred:.0f}", max_err=f"{err:.1e}",
                   ms=f"{ms:.2f}", tflops=f"{tf:.3f}", pct_sgemm=f"{100 * tf / peak:.0f}")
        rows.append(row)
        print(row, flush=True)
    state1 = gpu_state()
    print("#", state1)
    write_csv(RESULTS / "tile_sweep.csv", rows)
    with open(RESULTS / "tile_sweep.md", "w") as f:
        f.write(f"S={S} causal B={B} H={H}. GPU at start: {state0}; at end: {state1}. SGEMM {peak:.3f} TFLOP/s\n\n")
        f.write("| " + " | ".join(rows[0]) + " |\n|" + "---|" * len(rows[0]) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(v) for v in r.values()) + " |\n")


if __name__ == "__main__":
    main()
