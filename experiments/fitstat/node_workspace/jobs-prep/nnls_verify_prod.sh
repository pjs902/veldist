#!/usr/bin/env bash
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
E=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl
PY=$E/bin/python
HC=$W/nnls_hillclimb
VER=$HC/dynamite-verify

unset OMP_PROC_BIND OMP_PLACES KMP_AFFINITY || true
export GOMP_SPINCOUNT=0
export MKL_THREADING_LAYER=GNU
export MKL_NUM_THREADS=16
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export MKL_ENABLE_INSTRUCTIONS=AVX512_E4

echo "=== 1. Syncing feature/nnls-hillclimb into $VER (dynamite-prod untouched) ==="
if [ -d "$VER/.git" ]; then
    git -C "$VER" fetch origin feature/nnls-hillclimb
    git -C "$VER" checkout -B feature/nnls-hillclimb origin/feature/nnls-hillclimb
else
    git clone --branch feature/nnls-hillclimb --single-branch https://github.com/pjs902/dynamite.git "$VER"
fi

echo "=== 2. Building libmf_nnls.so and libqp_gram.so with scripts/build_nnls_engines.sh ==="
MKL_LIB="$E/lib" MKL_INC=/opt/intel/oneapi/mkl/latest/include bash "$VER/scripts/build_nnls_engines.sh"

echo "=== 3. Running unit + lint tests on ENV_mkl ==="
cd "$VER"
PYTHONPATH="$VER" "$PY" -m pytest -v dev_tests/test_nnls_wseqp.py dev_tests/test_admm_polish.py dev_tests/test_ridge_kl.py

echo "=== 4. Running full 45,000-orbit E2E production API verification ==="
"$PY" -u "$HC/scripts/verify_dynamite_prod_integration.py" "$VER"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] PRODUCTION API VERIFICATION DONE"
