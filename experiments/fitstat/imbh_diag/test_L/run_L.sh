#!/usr/bin/env bash
# IMBH diagnosis Test L launcher: 4 models x 5 lambdas = 20 weight re-solves on existing Test 2 libraries.
# 4 processes x 16 MKL threads (64 cores), ~25-28 GB peak RSS each (Test 3 solved.json) -> <= 120 GB.
# Each process takes one model per lambda lane (part k = models interleaved), so lambda=0.5 (control) runs early.
# Env = t3_pack_nomember/run_t3.sh resolve (production stack, PM_FLOAT32).
set -uo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/imbh_diag/test_L
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
source "$W/env.sh"
cd "$D"
export PATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:$PATH
export DYNAMITE_PM_FLOAT32=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false KMP_BLOCKTIME=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY || true
PIDS=()
for k in 0 1 2 3; do
  # control lane first, then the rest
  ( nice -n 19 $PY -u -W ignore resolve_L.py --lams 0p5 --part $k --nparts 4 &&
    nice -n 19 $PY -u -W ignore resolve_L.py --lams off,0p05,5,50 --part $k --nparts 4 ) > logs_L_$k.log 2>&1 &
  PIDS+=($!)
  sleep 10
done
FAIL=0; for p in "${PIDS[@]}"; do wait $p || FAIL=1; done
tail -n 3 logs_L_*.log
$PY compare_L.py || FAIL=1
exit $FAIL
