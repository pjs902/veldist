#!/usr/bin/env bash
# Build $W/dynamite-prod (feature/production: Fortran + C extension) and run light verification tests
# for dynamite-prod, dynamite_analysis-prod, posterior_kappa, and the fixed Option-B seg_byte_check.
# Footprint: 4 cores, < 4 GB RAM, ~3-5 min wall time.
set -euo pipefail

W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
DYN="$W/dynamite-prod"
DA="$W/dynamite_analysis-prod"

echo "=== git revisions ==="
(cd "$DYN" && git rev-parse --abbrev-ref HEAD && git log -n 2 --oneline)
(cd "$DA" && git rev-parse --abbrev-ref HEAD && git log -n 2 --oneline)

echo "=== 1. Build Fortran executables in $DYN/legacy_fortran ==="
cd "$DYN/legacy_fortran"
make clean
make nogal triaxmass triaxmassbin sbh_probe
ls -lh orbitstart orbitstart_bar orblib_new_mirror orblib_bar triaxmass triaxmassbin sbh_probe

echo "=== 2. Build C/OpenMP extension $DYN/dynamite/libfast_orblib.so ==="
cd "$DYN/dynamite"
gcc -O3 -march=native -fopenmp -shared -fPIC -Wall -Wextra _fast_orblib.c -o libfast_orblib.so -lm
ls -lh libfast_orblib.so
PYTHONPATH="$DYN" "$PY" -c "import dynamite._fast_orblib as fo; assert fo.available(), 'libfast_orblib.so not loaded'; print('libfast_orblib.so OK')"

echo "=== 3. Run light dynamite-prod dev_tests (incl. C-extension and Fortran checks) ==="
cd "$DYN"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$DYN" "$PY" -m pytest -q \
  dev_tests/test_intrinsic_mass_mode.py \
  dev_tests/test_ridge_kl.py \
  dev_tests/test_v2_option_b_ml.py \
  dev_tests/test_admm_polish.py \
  dev_tests/test_admm_free_p.py \
  dev_tests/test_admm_mixed_precision.py \
  dev_tests/test_admm_relaxation.py \
  dev_tests/test_fast_orblib_bounds.py \
  dev_tests/test_orblib_io_speedups.py \
  dev_tests/test_orblib_failure_hygiene.py \
  dev_tests/test_psf_rng_chunk_invariance.py \
  dev_tests/test_zero_error_guard.py \
  dev_tests/test_array_contracts.py \
  dev_tests/test_gram_aperture_groups.py \
  dev_tests/test_combine_mirror_aperture_locality.py \
  dev_tests/test_fit_exclude_sets.py \
  dev_tests/test_hold_across_passes.py \
  dev_tests/test_sbh_fortran.py

echo "=== 4. Run dynamite_analysis-prod escape and diagnostics tests ==="
cd "$DA"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$DYN:$DA" "$PY" -m pytest -q \
  tests/test_escape.py \
  tests/test_escape_chi2.py \
  tests/test_diagnostics.py

echo "=== 5. Run posterior_kappa unit tests ==="
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -m pytest -q \
  "$W/dr4std/inference/test_posterior_kappa.py"

echo "=== 6. Run full Option-B alpha=0 infil byte-identity check (fixed seg_byte_check.py) ==="
TAG="seg_byte_check_prod_$(date -u +%Y%m%dT%H%M%SZ)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" "$W/tmp/dyn_v3/seg_byte_check.py" "$TAG" "$DYN"

echo "=== ALL BUILD AND VERIFICATION CHECKS PASSED ==="
