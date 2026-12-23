#!/usr/bin/env bash
# Doc 24 tests C2/C1. K = 0 (new density) | 1 (current density): 6 orbit libraries (44 cores), then the decomposition
set -euo pipefail
K=${1:?0|1|setup|read}
H=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/bright_tracer
cd "$H"
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
case $K in setup|read) exec "$PY" c2_density.py "$K" ;; esac
export C2T=${C2T:-c2}  # c2b: M/L 2.10, 2.20
BTR_D3=$C2T bash run_bright_tracer.sh d3 "$K"
export PATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:$PATH
export DYNAMITE_PM_FLOAT32=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
"$PY" -u -W ignore c2_density.py post "$K"
