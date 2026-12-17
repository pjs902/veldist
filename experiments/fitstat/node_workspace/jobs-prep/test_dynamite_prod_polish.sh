#!/usr/bin/env bash
# Quick test-only verification of $W/dynamite-prod @ 5728c59 (_AdmmPolish hardening).
# No Fortran/C rebuild required (pure Python change in dynamite/weight_solvers.py).
# Footprint: 4 cores, < 2 GB RAM, < 1 min wall time.
set -euo pipefail

W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
DYN="$W/dynamite-prod"

echo "=== git revision ==="
(cd "$DYN" && git rev-parse --abbrev-ref HEAD && git log -n 3 --oneline)

echo "=== verify C/Fortran artifacts intact ==="
test -x "$DYN/legacy_fortran/orblib_new_mirror"
PYTHONPATH="$DYN" "$PY" -c "import dynamite._fast_orblib as fo; assert fo.available(), 'libfast_orblib.so not loaded'; print('libfast_orblib.so OK')"

echo "=== run ADMM polish + ridge KL + intrinsic mass tests ==="
cd "$DYN"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$DYN" "$PY" -m pytest -q \
  dev_tests/test_admm_polish.py \
  dev_tests/test_admm_free_p.py \
  dev_tests/test_admm_mixed_precision.py \
  dev_tests/test_admm_relaxation.py \
  dev_tests/test_ridge_kl.py \
  dev_tests/test_intrinsic_mass_mode.py

echo "=== ALL ADMM POLISH VERIFICATION TESTS PASSED ==="
