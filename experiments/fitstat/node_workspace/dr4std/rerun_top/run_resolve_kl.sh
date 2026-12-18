#!/usr/bin/env bash
# Task 4 (report 21): re-solve rerun_top + grid top-5 libraries under KL (v3kl, lambda=10, rho=0.3, polish=1e-6).
# Usage: bash run_resolve_kl.sh part1|part2|all [extra args...]
# Footprint: ~65 GB peak RSS, 16 MKL threads, ~3 h wall for part1 or part2 (8 libraries each).
set -euo pipefail
SUBSET="${1:?Usage: $0 part1|part2|all [extra args...]}"
shift
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
env -u KMP_AFFINITY -u OMP_PLACES -u OMP_PROC_BIND \
  GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 \
  MKL_THREADING_LAYER=GNU MKL_ENABLE_INSTRUCTIONS=AVX512_E4 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 \
  $PY -u $W/dr4std/rerun_top/resolve_kl.py --subset "$SUBSET" "$@"
