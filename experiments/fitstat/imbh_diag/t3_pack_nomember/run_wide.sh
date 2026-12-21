#!/usr/bin/env bash
# resolve_wide.py: "run FIRST NPARTS" starts parts FIRST..FIRST+2 (3 x 16 MKL threads, <= 84 GB); "select"; "compare".
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
source "$W/env.sh"
cd "$W/dr4std/imbh_diag/t3_pack_nomember"
export PATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:$PATH
export DYNAMITE_PM_FLOAT32=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false KMP_BLOCKTIME=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY || true
[ "$1" = run ] || exec "$PY" -u -W ignore resolve_wide.py "$1"
PIDS=()
for k in $2 $(($2 + 1)) $(($2 + 2)); do
  "$PY" -u -W ignore resolve_wide.py run $k $3 > wide/part_$k.log 2>&1 &
  PIDS+=($!)
done
FAIL=0; for p in "${PIDS[@]}"; do wait $p || FAIL=1; done
exit $FAIL
