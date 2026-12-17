#!/usr/bin/env bash
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
E=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl
PY=$E/bin/python
SRC=$W/nnls_hillclimb/src
SCRIPTS=$W/nnls_hillclimb/scripts

export MKL_NUM_THREADS=16
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export MKL_ENABLE_INSTRUCTIONS=AVX512

echo "=== Running Track B Cholesky-Free & Conditioned Gram QP Leaderboard ==="
"$PY" -u "$SCRIPTS/bench_track_b.py" --so "$SRC/libqp_gram.so" --tol 1e-10
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Track B benchmark DONE"
