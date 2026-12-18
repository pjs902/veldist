#!/usr/bin/env bash
# Part 2 of Multinomial-Floor A/B test: run ab_resolve_mfloor.py for group pair_a or kappa_rest.
# Usage: bash run_ab_resolve.sh pair_a|kappa_rest|all [extra args...]
# Footprint: ~65 GB peak RAM, 16 MKL threads, ~1.5-2.0 h wall per group.
set -euo pipefail
GROUP="${1:?Usage: $0 pair_a|kappa_rest|all [extra args...]}"
shift
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
env -u KMP_AFFINITY -u OMP_PLACES -u OMP_PROC_BIND \
  GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 \
  MKL_THREADING_LAYER=GNU MKL_ENABLE_INSTRUCTIONS=AVX512_E4 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 \
  $PY -u $W/dr4std/multinomial_ab/ab_resolve_mfloor.py --group "$GROUP" "$@"
