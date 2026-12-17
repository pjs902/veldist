#!/usr/bin/env bash
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
E=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl
PY=$E/bin/python
SRC=$W/nnls_hillclimb/src
SCRIPTS=$W/nnls_hillclimb/scripts
OUT=$W/nnls_hillclimb/runs/multilib_scaling_results.json
MKL_INC=/opt/intel/oneapi/mkl/latest/include

unset OMP_PROC_BIND OMP_PLACES KMP_AFFINITY || true
export GOMP_SPINCOUNT=0
export MKL_ENABLE_INSTRUCTIONS=AVX512_E4

rm -f "$OUT"

echo "=== 1. Building g++ AVX-512 binary (libmf_nnls_v2.so) ==="
g++ -O3 -march=x86-64-v4 -mavx512f -mavx512dq -mavx512vl -mavx512bw -mfma \
    -fopenmp -shared -fPIC -std=c++20 -DUSE_MKL \
    -I"$MKL_INC" "$SRC/mf_nnls_engine.cpp" \
    -L"$E/lib" -Wl,-rpath,"$E/lib" -lmkl_rt -lm \
    -o "$SRC/libmf_nnls_v2.so"

echo "=== 2. Building Intel icpx Zen4 binary (libmf_nnls_icpx.so) if available ==="
ICPX=/opt/intel/oneapi/compiler/latest/bin/icpx
ICPX_LIB=/opt/intel/oneapi/compiler/latest/lib
HAVE_ICPX=0
if [ -x "$ICPX" ]; then
    if "$ICPX" -O3 -march=znver4 -qopenmp -shared -fPIC -std=c++20 -DUSE_MKL \
        -I"$MKL_INC" "$SRC/mf_nnls_engine.cpp" \
        -L"$E/lib" -L"$ICPX_LIB" -Wl,-rpath,"$E/lib:$ICPX_LIB" -lmkl_rt -lm \
        -o "$SRC/libmf_nnls_icpx.so"; then
        HAVE_ICPX=1
        echo "icpx build SUCCEEDED!"
    else
        echo "icpx build failed (non-fatal), skipping icpx comparison"
    fi
fi

echo "=== 3. Thread scaling on 012_kl10_fix1b plain .dat (8, 16, 24, 32 threads) ==="
for T in 8 16 24 32; do
    METH=mp
    if [ "$T" -eq 16 ] || [ "$T" -eq 32 ]; then
        METH=both
    fi
    MKL_THREADING_LAYER=GNU OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T \
        "$PY" -u "$SCRIPTS/bench_multilib_scaling.py" \
        --task single_scale --so "$SRC/libmf_nnls_v2.so" --label "g++_${T}t" --method "$METH" --out "$OUT"
done

if [ "$HAVE_ICPX" -eq 1 ]; then
    echo "=== 4. Compiler comparison: icpx -march=znver4 + MKL INTEL at 16t ==="
    KMP_BLOCKTIME=0 MKL_THREADING_LAYER=INTEL OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
        "$PY" -u "$SCRIPTS/bench_multilib_scaling.py" \
        --task single_scale --so "$SRC/libmf_nnls_icpx.so" --label "icpx_16t" --method mp --out "$OUT"
fi

echo "=== 5. Multi-Library .bz2 Re-Solve Exact-KKT Validation (007_001 & 001_001) at 16t ==="
MKL_THREADING_LAYER=GNU OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
    "$PY" -u "$SCRIPTS/bench_multilib_scaling.py" \
    --task multilib --so "$SRC/libmf_nnls_v2.so" --out "$OUT"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] MULTILIB + SCALING BENCHMARK DONE"
