#!/usr/bin/env bash
# Test O part 2: per-aperture chi2 + model/observed histograms. 2 processes (fin1; fin0), ~3 cores each, <=10 GB each.
set -uo pipefail
T=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/test_O
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
export PYTHONPATH="$W/dynamite-prod:$W/dynamite_analysis-prod" DYNAMITE_PM_FLOAT32=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false
unset DYNAMITE_QGRID_LIGHT_ONLY || true
cd "$T"
"$PY" -u perap_chi2.py 1 100 > perap_fin1.log 2>&1 &
"$PY" -u perap_chi2.py 0 15000 30000 45000 100 > perap_fin0.log 2>&1 &
wait
tail -n 3 perap_fin*.log
