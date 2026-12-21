#!/usr/bin/env bash
# IMBH diagnosis Test 3b: bright18 / bright18_quality HST packs (F814W < 18) and their weight re-solves.
#   pack    : 2 variants in sequence, each 2 shards x 16 workers = 32 cores, <= 20 GB; full rebuild of all 1,406 bins
#   resolve : 6 processes x 16 MKL threads = 96 cores, ~25 GB each; 20 Grid v3 models per variant
#   (the orig and prod-control results of run_t3.sh are reused; compare_t3.py prints the control deviation)
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/imbh_diag/t3_pack_nomember
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
source "$W/env.sh"
cd "$D"
case "${1:?pack|resolve|compare}" in
pack)
  export PYTHONPATH="$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$D"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
  for v in bright18 bright18_quality; do
    nice -n 19 "$PY" -u -W ignore build_t3_pack.py --selection $v --n-jobs 16 --shard 0 --n-shards 2 > logs_${v}_s0.log 2>&1 &
    P0=$!
    nice -n 19 "$PY" -u -W ignore build_t3_pack.py --selection $v --n-jobs 16 --shard 1 --n-shards 2 > logs_${v}_s1.log 2>&1 &
    P1=$!
    wait $P0; wait $P1
    tail -n 2 logs_${v}_s0.log logs_${v}_s1.log
    nice -n 19 "$PY" -u -W ignore build_t3_pack.py --selection $v --assemble-only
  done
  echo "=== T3b PACKS COMPLETE ==="
  ;;
resolve)
  for v in bright18 bright18_quality; do [ -f $v/summary.json ] || { echo "pack $v not built"; exit 2; }; done
  export PATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:$PATH
  export DYNAMITE_PM_FLOAT32=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
  export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false KMP_BLOCKTIME=0
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
  unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY || true
  PIDS=()
  for v in bright18 bright18_quality; do
    for k in 0 1 2; do
      nice -n 19 $PY -u -W ignore resolve_t3.py --variant $v --n 10 --part $k --nparts 3 > logs_resolve_${v}_${k}.log 2>&1 &
      PIDS+=($!)
    done
  done
  FAIL=0; for p in "${PIDS[@]}"; do wait $p || FAIL=1; done
  tail -n 3 logs_resolve_bright18*.log
  $PY compare_t3.py
  exit $FAIL
  ;;
compare) $PY compare_t3.py ;;
esac
