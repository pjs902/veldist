#!/bin/bash
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u "$W/perf_scan/run_fortran_profile.py"
