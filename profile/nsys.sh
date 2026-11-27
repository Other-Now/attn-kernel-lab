#!/usr/bin/env bash
# Nsight Systems timeline of eager vs fused residual+RMSNorm. Writes results/nsys/rmsnorm.{nsys-rep,sqlite,_summary.md}.
set -euo pipefail
cd "$(dirname "$0")/.."
NSYS=${NSYS:-nsys}
if ! command -v "$NSYS" >/dev/null; then
  NSYS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2024.5.1/target-windows-x64/nsys.exe"
fi
mkdir -p results/nsys
"$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
  -o results/nsys/rmsnorm python profile/timeline.py
"$NSYS" export --type=sqlite --force-overwrite=true -o results/nsys/rmsnorm.sqlite results/nsys/rmsnorm.nsys-rep
python profile/nsys_summary.py results/nsys/rmsnorm.sqlite | tee results/nsys/rmsnorm_summary.md
