#!/usr/bin/env bash
# IMBH diagnosis Test 3 driver (main session launches; see README in build_t3_pack.py / resolve_t3.py docstrings).
#   pack     : quality pack (1,406 bins, 2 shards x 16 workers = 32 cores, <= 20 GB, ~30 min) then
#              prod_fast pack (1 changed bin, rest copied from identical production checkpoints, ~2 min)
#   resolve  : orig decomposition (20 models, ~75 s each) + prod control re-solve (2 models) +
#              quality and prod_fast re-solves (20 models each); 6 processes x 16 MKL threads = 96 cores,
#              ~25 GB each (~150 GB), ~45-60 min wall
#   compare  : print / write compare_t3.json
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
  echo "=== veldist commit: $(git -C "$W/veldist" rev-parse --short HEAD) (production pack: e2e51df) ==="
  nice -n 19 "$PY" -u -W ignore build_t3_pack.py --selection quality --n-jobs 16 --shard 0 --n-shards 2 > logs_quality_s0.log 2>&1 &
  P0=$!
  nice -n 19 "$PY" -u -W ignore build_t3_pack.py --selection quality --n-jobs 16 --shard 1 --n-shards 2 > logs_quality_s1.log 2>&1 &
  P1=$!
  wait $P0; wait $P1
  tail -2 logs_quality_s0.log logs_quality_s1.log
  nice -n 19 "$PY" -u -W ignore build_t3_pack.py --selection quality --assemble-only
  nice -n 19 "$PY" -u -W ignore build_t3_pack.py --selection prod_fast --seed-from-prod --n-jobs 4
  echo "=== T3 PACKS COMPLETE ==="
  ;;
resolve)
  [ -f quality/summary.json ] && [ -f prod_fast/summary.json ] || { echo "packs not built"; exit 2; }
  if pgrep -u "$USER" -f "[o]rblib_new_mirror" >/dev/null; then echo "note: orblib job running on $(hostname)"; fi
  export PATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:$PATH
  export DYNAMITE_PM_FLOAT32=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
  export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false KMP_BLOCKTIME=0
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
  unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY || true
  R="nice -n 19 $PY -u -W ignore resolve_t3.py"
  # orig (cheap, decomposition only) then the control re-solve of rows = best IMBH + best no-IMBH, in one lane
  ( $R --variant orig --n 10 && $R --variant prod --rows "$($PY -c 'import resolve_t3 as r; s=r.select_models(10); print(s[0], s[10], sep=",")')" ) > logs_resolve_orig_prod.log 2>&1 &
  PIDS=($!)
  for v in quality prod_fast; do
    for k in 0 1 2; do
      $R --variant $v --n 10 --part $k --nparts 3 > logs_resolve_${v}_${k}.log 2>&1 &
      PIDS+=($!)
    done
  done
  FAIL=0; for p in "${PIDS[@]}"; do wait $p || FAIL=1; done
  tail -n 3 logs_resolve_*.log
  $PY compare_t3.py
  exit $FAIL
  ;;
compare)
  $PY compare_t3.py
  ;;
esac
