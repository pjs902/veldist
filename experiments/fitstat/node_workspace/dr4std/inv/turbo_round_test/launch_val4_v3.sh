#!/usr/bin/env bash
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-turbo
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export KMP_BLOCKTIME=0
exec $PY -u $W/dr4std/inv/turbo_round_test/run_val4_v3.py \
    --out-dir $W/dr4std/inv/turbo_round_test/val4_v3_n12 \
    --dirs orblib_002_002/ orblib_002_006/ orblib_002_001/ orblib_001_008/ \
    --cores 64 --ncpus-weights 4 --mkl-threads 16 --keep-uncompressed
