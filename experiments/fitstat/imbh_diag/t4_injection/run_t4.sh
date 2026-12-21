#!/usr/bin/env bash
# IMBH diagnosis Test 4 (injection-recovery) driver. Main session launches; one truth per node:
#   printf '%s\n' "bash $W/dr4std/imbh_diag/t4_injection/run_t4.sh veldist imbh" | $W/launch.sh t4_veldist_imbh
#   veldist NAME : truth extraction (skipped if done, ~3 min) -> draw s0,s1 (~15 s each) -> per seed: HST veldist in
#                  2 shards x 16 workers + MUSE veldist (4 chains) concurrently -> pack. 2x(32+4) = 72 cores, <= 50 GB,
#                  ~60 min wall (HST ~17 min/shard as in T3; MUSE ~166 bins x ~18 s ~ 50 min is the long pole)
#   resolve NAME : weight re-solves of 20 Grid v3 models on mock packs NAME_s0, NAME_s1: 2 seeds x 3 parts x 16 MKL
#                  threads = 96 cores, ~25 GB per process (~150 GB), ~35-50 min wall
#   read         : python compare_t4.py (seconds; writes compare_t4.json)
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/imbh_diag/t4_injection
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
source "$W/env.sh"
cd "$D"
mkdir -p logs
export PATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:$PATH
export PYTHONPATH="$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$W/dr4std/imbh_diag/t3_pack_nomember:$D"
export DYNAMITE_PM_FLOAT32=1 GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false KMP_BLOCKTIME=0
T="nice -n 19 $PY -u -W ignore t4.py"
NAME=${2:-}
run_all() { local FAIL=0; for p in "$@"; do wait "$p" || FAIL=1; done; return $FAIL; }
case "${1:?veldist|resolve|read}" in
veldist)
  [ -f "truth/truth_$NAME.npz" ] || $T truth "$NAME" > "logs/truth_$NAME.log" 2>&1
  echo "=== veldist commit: $(git -C "$W/veldist" rev-parse --short HEAD) (production pack: e2e51df) ==="
  PIDS=()
  for s in 0 1; do
    $T draw "$NAME" $s > "logs/draw_${NAME}_s$s.log" 2>&1
    for k in 0 1; do
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
        $T hst "$NAME" $s $k 2 16 > "logs/hst_${NAME}_s${s}_$k.log" 2>&1 &
      PIDS+=($!)
    done
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS="--xla_force_host_platform_device_count=4" \
      $T muse "$NAME" $s > "logs/muse_${NAME}_s$s.log" 2>&1 &
    PIDS+=($!)
  done
  run_all "${PIDS[@]}" || { echo "veldist stage failed: see $D/logs"; exit 1; }
  for s in 0 1; do $T pack "$NAME" $s > "logs/pack_${NAME}_s$s.log" 2>&1; tail -3 "logs/pack_${NAME}_s$s.log"; done
  echo "=== T4 VELDIST $NAME COMPLETE ==="
  ;;
resolve)
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
  unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY XLA_FLAGS || true
  PIDS=()
  for s in 0 1; do
    for k in 0 1 2; do
      $T resolve "${NAME}_s$s" $k 3 > "logs/resolve_${NAME}_s${s}_$k.log" 2>&1 &
      PIDS+=($!)
    done
  done
  FAIL=0; run_all "${PIDS[@]}" || FAIL=1
  tail -n 2 logs/resolve_"${NAME}"_*.log
  $PY compare_t4.py || true
  exit $FAIL
  ;;
read)
  $PY compare_t4.py
  ;;
esac
