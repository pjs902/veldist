#!/bin/bash
set -euo pipefail
source /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/env.sh
exec "$W/.venv/bin/python" "$W/veldist2d_core_ab/bench_b_hst.py" \
  --n-jobs 16 \
  --per-ring 40 \
  --num-warmup 300 \
  --num-samples 1000 \
  --out-dir "$W/veldist2d_core_ab"
