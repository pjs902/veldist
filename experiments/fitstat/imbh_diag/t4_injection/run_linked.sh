#!/usr/bin/env bash
# linked_bins.py on the four Test 4 mocks: 4 processes x 4 threads, ~5 GB each
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
source "$W/env.sh"
cd "$W/dr4std/imbh_diag/t4_injection"
export PYTHONPATH="$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$W/dr4std/imbh_diag/t3_pack_nomember:$PWD"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 JAX_PLATFORMS=cpu
P=()
for t in imbh null; do for s in 0 1; do "$PY" -u -W ignore linked_bins.py $t $s & P+=($!); done; done
F=0; for p in "${P[@]}"; do wait "$p" || F=1; done
[ $F = 0 ] && "$PY" linked_bins.py read
exit $F
