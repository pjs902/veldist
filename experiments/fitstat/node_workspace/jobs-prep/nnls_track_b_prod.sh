#!/usr/bin/env bash
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
E=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl
PY=$E/bin/python
SRC=$W/nnls_hillclimb/src
SCRIPTS=$W/nnls_hillclimb/scripts
MKL_INC=/opt/intel/oneapi/mkl/latest/include

unset OMP_PROC_BIND OMP_PLACES KMP_AFFINITY || true
export MKL_THREADING_LAYER=GNU
export MKL_NUM_THREADS=16
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export GOMP_SPINCOUNT=0
export MKL_ENABLE_INSTRUCTIONS=AVX512_E4

echo "=== Rebuilding libqp_gram_v2.so (x86-64-v4 AVX-512 + OpenMP + MKL GNU, no core pin) ==="
g++ -O3 -march=x86-64-v4 -mavx512f -mavx512dq -mavx512vl -mavx512bw -mfma \
    -fopenmp -shared -fPIC -std=c++20 -DUSE_MKL \
    -I"$MKL_INC" "$SRC/qp_gram_engine.cpp" \
    -L"$E/lib" -Wl,-rpath,"$E/lib" -lmkl_rt -lm \
    -o "$SRC/libqp_gram_v2.so"

echo "=== Running Track B v7 Inexact-to-Exact WSEQP & DirectPol Leaderboard (fix1b, ridge003, prod) ==="
"$PY" -u "$SCRIPTS/bench_track_b.py" --so "$SRC/libqp_gram_v2.so" \
    --regimes 012_kl10_fix1b 012_ridge003_prod 012_kl10_prod --tol 1e-10 \
    --out "$W/nnls_hillclimb/runs/track_b_v7_leaderboard.json"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Track B v7 DONE"
