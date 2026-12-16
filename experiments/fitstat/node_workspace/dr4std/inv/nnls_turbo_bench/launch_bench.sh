#!/usr/bin/env bash
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
export PYTHONPATH=$W/dynamite-turbo
export MKL_NUM_THREADS=16
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
exec /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u $W/dr4std/inv/nnls_turbo_bench/run_turbo_nnls.py
