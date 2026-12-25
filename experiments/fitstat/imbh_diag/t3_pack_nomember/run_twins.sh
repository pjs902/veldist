#!/usr/bin/env bash
# resolve_twins.py: "run" starts 2 processes x 8 MKL threads (<= 60 GB); "compare".
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
source "$W/env.sh"
cd "$W/dr4std/imbh_diag/t3_pack_nomember"
export PATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:$PATH
export DYNAMITE_PM_FLOAT32=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false KMP_BLOCKTIME=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY || true
[ "$1" = run ] || exec "$PY" -u -W ignore resolve_twins.py "$1"
mkdir -p twins
"$PY" -u -W ignore resolve_twins.py run 0 2 > twins/part_0.log 2>&1 & A=$!
sleep 10
"$PY" -u -W ignore resolve_twins.py run 1 2 > twins/part_1.log 2>&1 & B=$!
FAIL=0; for p in $A $B; do wait $p || FAIL=1; done
exit $FAIL
