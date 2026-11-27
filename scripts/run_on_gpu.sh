#!/usr/bin/env bash
# Everything, on a rented Linux GPU (Turing or newer for ncu; check `ncu --query-metrics` works first: many container
# hosts block the counters). Not run yet: all published numbers come from the GTX 1050. Usage: bash scripts/run_on_gpu.sh TAG
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=${1:-$(nvidia-smi --query-gpu=name --format=csv,noheader | tr ' ' '_')}
pip install -q torch triton pytest numpy
python -m pytest -q tests
python bench/bench_attn.py --tag "attn_$TAG"
ATTNLAB_TRITON_FP16_DOT=1 python bench/bench_attn.py --tag "attn_${TAG}_fp16dot" --impls sdpa,triton_flash
python bench/bench_rmsnorm.py
mkdir -p results/ncu
ncu --profile-from-start off --set full -o "results/ncu/attn_$TAG" python profile/workload.py --S 2048
ncu --import "results/ncu/attn_$TAG.ncu-rep" --page details --csv > "results/ncu/attn_$TAG.csv"
bash profile/nsys.sh
