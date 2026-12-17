#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
exec /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u \
  /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/perf_scan/run_prod_e2e_n13.py
