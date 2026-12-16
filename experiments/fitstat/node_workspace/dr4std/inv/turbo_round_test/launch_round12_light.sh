#!/usr/bin/env bash
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-turbo
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export KMP_BLOCKTIME=0
exec $PY -u $W/dr4std/inv/turbo_round_test/run_turbo_round.py \
    --out-dir $W/dr4std/inv/turbo_round_test/run12_full64_f64 \
    --n-models 12 \
    --cores 64 \
    --ncpus-weights 4 \
    --mkl-threads 16 \
    --gram-chunk-rows 8192 \
    --gram-syrk-dtype float64 \
    --admm-precision float64 \
    --admm-tol 1e-10 \
    --qgrid-light-only \
    --keep-uncompressed
