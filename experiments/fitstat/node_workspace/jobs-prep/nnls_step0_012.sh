#!/usr/bin/env bash
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
SCRIPT=$W/nnls_hillclimb/scripts/step0_baseline_and_cache.py

export MKL_NUM_THREADS=16
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export NUMEXPR_NUM_THREADS=16

for mode in kl10_prod kl10_fix1b ridge003_prod; do
    echo "============================================================"
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Running Step 0 baseline: $mode"
    echo "============================================================"
    "$PY" -u "$SCRIPT" --which "$mode"
done
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Step 0 all modes DONE"
