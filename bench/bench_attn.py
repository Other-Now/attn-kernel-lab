"""Attention forward: every implementation is checked against the fp32 reference, then timed.

python bench/bench_attn.py [--quick] [--tag NAME]
Shapes: H=8 heads, batch chosen so B*S = 8192 tokens, S = 512..8192, D = 64 and 128, causal and not.
"""
import argparse, gc, statistics, time

import torch

from common import RESULTS, gpu_state, retry, sgemm_tflops, time_ms, write_csv
from attnlab import cuda_attn, triton_attn
from attnlab.reference import flops, naive, reference, sdpa, sdpa_backend

TOL = 4e-3
IMPLS = {
    "torch_naive": naive,
    "sdpa": sdpa,
    "cuda_row_per_thread": lambda q, k, v, c: cuda_attn.attention(q, k, v, c, "naive"),
    "cuda_flash_v1": lambda q, k, v, c: cuda_attn.attention(q, k, v, c, "flash_v1"),
    "cuda_flash_v2": lambda q, k, v, c: cuda_attn.attention(q, k, v, c, "flash_v2"),
    "cuda_flash_v3": lambda q, k, v, c: cuda_attn.attention(q, k, v, c, "flash_v3"),
    "triton_flash": lambda q, k, v, c: triton_attn.attention(q, k, v, c),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="attn")
    ap.add_argument("--seqs", default="512,1024,2048,4096,8192")
    ap.add_argument("--dims", default="64,128")
    ap.add_argument("--causal", default="1,0")
    ap.add_argument("--impls", default=",".join(IMPLS))
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    seqs = [512, 2048] if a.quick else [int(s) for s in a.seqs.split(",")]
    impls = a.impls.split(",")
    torch.manual_seed(0)
    start_state = gpu_state()
    peak = sgemm_tflops()
    print(f"# {start_state}\n# cuBLAS SGEMM 4096^3: {peak:.3f} TFLOP/s (the fp32 denominator)", flush=True)

    rows, first = [], None
    for D in [int(d) for d in a.dims.split(",")]:
        for causal in [bool(int(c)) for c in a.causal.split(",")]:
            for S in seqs:
                H, B = 8, max(1, 8192 // S)
                q, k, v = (torch.randn(B, H, S, D, device="cuda", dtype=torch.float16) for _ in range(3))
                ref = reference(q, k, v, causal)
                backend = sdpa_backend(q, k, v, causal)
                shape_rows, ok = {}, []
                # 1) correctness: anything wrong is not timed
                for name in impls:
                    row = dict(D=D, causal=int(causal), S=S, B=B, H=H, impl=name, max_err="", ms="", ms_range="",
                               tflops="", pct_sgemm="", pct_sdpa="", note=backend if name == "sdpa" else "")
                    try:
                        o = retry(lambda: IMPLS[name](q, k, v, causal))
                        err = (o.float() - ref).abs().max().item()
                        del o
                        row["max_err"] = f"{err:.2e}"
                        if err < TOL:
                            ok.append(name)
                        else:
                            row["note"] = "WRONG, not timed"
                    except torch.cuda.OutOfMemoryError:
                        row["note"] = "OOM"
                    gc.collect()
                    torch.cuda.empty_cache()
                    shape_rows[name] = row
                # 2) timing: rounds in rotating order, so clock drift on the laptop GPU hits every implementation
                times = {n: [] for n in ok}
                for rnd in range(a.reps):
                    order = ok[rnd % max(1, len(ok)):] + ok[:rnd % max(1, len(ok))]
                    for name in order:
                        try:
                            times[name].append(time_ms(lambda: IMPLS[name](q, k, v, causal), batches=3))
                        except torch.cuda.OutOfMemoryError:
                            shape_rows[name]["note"] = "OOM while timing"
                        gc.collect()
                        torch.cuda.empty_cache()
                sdpa_ms = statistics.median(times["sdpa"]) if times.get("sdpa") else None
                for name in impls:
                    row = shape_rows[name]
                    if times.get(name):
                        ms = statistics.median(times[name])
                        tf = flops(B, H, S, D, causal) / ms / 1e9
                        row.update(ms=f"{ms:.3f}", ms_range=f"{min(times[name]):.2f}-{max(times[name]):.2f}",
                                   tflops=f"{tf:.3f}", pct_sgemm=f"{100 * tf / peak:.0f}",
                                   pct_sdpa=f"{100 * sdpa_ms / ms:.0f}" if sdpa_ms else "")
                        if first is None:
                            first = (name, D, causal, S, ms)
                    rows.append(row)
                    print(" ".join(f"{k_}={v_}" for k_, v_ in row.items()), flush=True)
                del q, k, v, ref

    # drift check: the first measurement again, at the end
    name, D, causal, S, ms0 = first
    B = max(1, 8192 // S)
    q, k, v = (torch.randn(B, 8, S, D, device="cuda", dtype=torch.float16) for _ in range(3))
    ms1 = time_ms(lambda: IMPLS[name](q, k, v, causal))
    drift = f"drift check {name} D={D} S={S}: {ms0:.3f} -> {ms1:.3f} ms ({100 * (ms1 / ms0 - 1):+.1f}%)"
    end_state = gpu_state()
    print("# " + drift + "\n# " + end_state)

    write_csv(RESULTS / f"{a.tag}.csv", rows)
    with open(RESULTS / f"{a.tag}.md", "w") as f:
        f.write(f"GPU at start: {start_state}  \nGPU at end: {end_state}  \n")
        f.write(f"cuBLAS SGEMM: {peak:.3f} TFLOP/s  \n{drift}  \n{time.strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(f"{a.reps} interleaved rounds per shape; ms = median, range = min-max over rounds.\n\n")
        f.write("| D | causal | S | impl | max err | ms | range | TFLOP/s | % SGEMM | % of SDPA speed | note |\n"
                "|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['D']} | {r['causal']} | {r['S']} | {r['impl']} | {r['max_err']} | {r['ms']} | {r['ms_range']} "
                    f"| {r['tflops']} | {r['pct_sgemm']} | {r['pct_sdpa']} | {r['note']} |\n")


if __name__ == "__main__":
    main()
