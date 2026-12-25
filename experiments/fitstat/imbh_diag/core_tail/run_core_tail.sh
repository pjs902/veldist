#!/usr/bin/env bash
# core_tail (doc 11) launcher. Stages:
#   pack    : veldist fits of the 38 central bins (19 workers) + injection test (1 core, in parallel); assemble the pack
#             (production pack minus the 7 core HST apertures + hst_core set); write the configs   ~15-25 min, 20 cores
#   models  : 8 DYNAMITE models (2 configs x 4 M_BH), 2 processes x 38 cores = 76 cores, then the reader  ~50-60 min
#   read    : reader only (4 workers)
#   all     : pack, then models
set -uo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/imbh_diag/core_tail
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
source "$W/env.sh"
cd "$D"
pack() {
  ( export PYTHONPATH="$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$W/dr4std/imbh_diag/t3_pack_nomember"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    echo "=== veldist commit: $(git -C "$W/veldist" rev-parse --short HEAD) ==="
    [ -f work_avdm10/design.json ] || "$PY" -u -W ignore build_core_tail.py design > logs_design.log 2>&1 || exit 1
    nice -n 10 "$PY" -u -W ignore build_core_tail.py inject --reps 2 > logs_inject.log 2>&1 &
    PI=$!
    nice -n 10 "$PY" -u -W ignore build_core_tail.py fit --n-jobs 19 > logs_fit.log 2>&1 || exit 1
    "$PY" -u -W ignore build_core_tail.py assemble > logs_assemble.log 2>&1 || exit 1
    wait $PI || echo "inject failed (see logs_inject.log)"
  ) || return 1
  PYTHONPATH="$W/dynamite-prod:$W/dynamite_analysis-prod" "$PY" -W ignore make_configs.py --pack "$D/work_avdm10/pack" > logs_configs.log 2>&1 || return 1
  echo "=== PACK DONE ==="
}
read_() {
  PYTHONPATH="$W/dynamite-prod:$W/dynamite_analysis-prod" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PY" -u -W ignore "$D/read_core_tail.py" --workers 4
}
models() {
  export PYTHONPATH="$W/dynamite-prod:$W/dynamite_analysis-prod"
  export DYNAMITE_PM_FLOAT32=1 DYNAMITE_QGRID_LIGHT_ONLY=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
  export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
  unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY
  ( while true; do echo "$(date +%FT%T) $(free -g | awk 'NR==2{print "used_GB="$3" avail_GB="$7}')"; sleep 60; done ) >> "mem_$(hostname -s).log" &
  MEM=$!
  P1=""; P2=""
  "$PY" -u "$D/ct_driver.py" "$D/config_cmc.yaml" > "$D/driver_cmc.log" 2>&1 &
  P1=$!
  sleep 20
  "$PY" -u "$D/ct_driver.py" "$D/config_cored.yaml" > "$D/driver_cored.log" 2>&1 &
  P2=$!
  rc=0
  wait $P1 || rc=1
  wait $P2 || rc=1
  kill $MEM 2>/dev/null
  tail -n 6 "$D"/driver_*.log
  read_ || rc=1
  return $rc
}
case "$1" in
  pack) pack ;;
  models) models ;;
  read) read_ ;;
  all) pack && models ;;
  *) echo "usage: run_core_tail.sh pack|models|read|all"; exit 2 ;;
esac
