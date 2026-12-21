#!/usr/bin/env bash
# Doc 20 test suite. Steps (each a separate launch, <= 48 cores):
#   data              T1-T3 + pre-registered predictions: 1 core, < 12 GB, ~30-60 min
#   pack VARIANT      2 shards x 16 workers = 32 cores, <= 20 GB, ~20 min (+ parity subsample for faint*: 16 cores)
#   resolve VARIANT   3 parts x 16 MKL threads = 48 cores, ~75 GB, 20 frozen Grid v3 models
#   compare           compare_t3.py (reading only)
# VARIANTs: faint19.5 (T4), nmatch18.5_s1 / nmatch18.5_s2 (T5), rescale (T6)
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/imbh_diag
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
source "$W/env.sh"
export PYTHONPATH="$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$D/t3_pack_nomember:$D/core_tail:$D/hybrid:$D/equipartition"
STEP=${1:?data|pack|resolve|compare}; V=${2:-}
case "$STEP" in
data)
  cd "$D/equipartition"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  MATPLOTLIBRC="$D/equipartition/matplotlibrc" "$PY" -u -W ignore tests_data.py
  ;;
followup)
  cd "$D/equipartition"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  MATPLOTLIBRC="$D/equipartition/matplotlibrc" "$PY" -u -W ignore tests_data.py --followup
  ;;
pack)
  cd "$D/t3_pack_nomember"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
  : "${V:?variant}"
  nice -n 19 "$PY" -u -W ignore build_t3_pack.py --selection $V --n-jobs 16 --shard 0 --n-shards 2 > logs_${V}_s0.log 2>&1 &
  P0=$!
  nice -n 19 "$PY" -u -W ignore build_t3_pack.py --selection $V --n-jobs 16 --shard 1 --n-shards 2 > logs_${V}_s1.log 2>&1 &
  P1=$!
  wait $P0; wait $P1
  tail -n 2 logs_${V}_s0.log logs_${V}_s1.log
  case "$V" in faint*) nice -n 19 "$PY" -u -W ignore parity_subsample.py $V 48 16 > logs_parity_${V}.log 2>&1 ;; esac
  nice -n 19 "$PY" -u -W ignore build_t3_pack.py --selection $V --assemble-only
  echo "=== T3 TEST PACK $V COMPLETE ==="
  ;;
resolve)
  cd "$D/t3_pack_nomember"
  : "${V:?variant}"
  [ -f $V/summary.json ] || { echo "pack $V not built"; exit 2; }
  unset PYTHONPATH  # as run_t3_cut.sh: resolve_t3.py sets its own paths
  export PATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:$PATH
  export DYNAMITE_PM_FLOAT32=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
  export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false KMP_BLOCKTIME=0
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
  unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY || true
  PIDS=()
  for k in 0 1 2; do
    nice -n 19 $PY -u -W ignore resolve_t3.py --variant $V --n 10 --part $k --nparts 3 > logs_resolve_${V}_${k}.log 2>&1 &
    PIDS+=($!)
  done
  FAIL=0; for p in "${PIDS[@]}"; do wait $p || FAIL=1; done
  $PY compare_t3.py
  exit $FAIL
  ;;
compare) cd "$D/t3_pack_nomember"; $PY compare_t3.py ;;
esac
