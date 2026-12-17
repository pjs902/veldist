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

echo "=== Rebuilding libmf_nnls_v2.so (x86-64-v4 AVX-512 + OpenMP + MKL GNU, no core pin) ==="
g++ -O3 -march=x86-64-v4 -mavx512f -mavx512dq -mavx512vl -mavx512bw -mfma \
    -fopenmp -shared -fPIC -std=c++20 -DUSE_MKL \
    -I"$MKL_INC" "$SRC/mf_nnls_engine.cpp" \
    -L"$E/lib" -Wl,-rpath,"$E/lib" -lmkl_rt -lm \
    -o "$SRC/libmf_nnls_v2.so"

echo "=== Running Track A v9 MF-WSEQP-MP (f32-disc + f64-cert) + Tight-U Benchmark on 012_002 plain .dat ==="
"$PY" -u "$SCRIPTS/bench_track_a.py" --so "$SRC/libmf_nnls_v2.so" --modes fix1b prod --tol 1e-10 \
    --out "$W/nnls_hillclimb/runs/track_a_v9_leaderboard.json"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Track A v9 DONE"
