#!/usr/bin/env bash
# Doc 21 (bright tracer density). Steps:
#   measure : self-test + measure_bright_density.py + figures   (1 process, 1 core, peak < 12 GB, ~20-40 min)
#   prep    : make_bright_config.py (input dir, DYNAMITE decoupling verification, bright mass_aper; ncpus 12, < 10 GB)
#   resolve : resolve_bright.py, 3 parts x 16 MKL threads (48 cores, ~75 GB), 20 frozen Grid v3 models; then compare
#   compare : compare_bright.py only
# BTR_CUT=18.0|19.0 runs prep/resolve with the sensitivity MGEs (default 18.5).
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/imbh_diag
H=$D/bright_tracer
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
source "$W/env.sh"
cd "$H"
CUT=${BTR_CUT:-18.5}
case "${1:?measure|prep|resolve|compare|refit|refit_sea|d3setup|d3|d3post}" in
measure)
  export PYTHONPATH="$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$D/t3_pack_nomember:$D/core_tail:$D/hybrid:$D/equipartition"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  "$PY" -u -W ignore measure_bright_density.py --self-test
  "$PY" -u -W ignore measure_bright_density.py
  MATPLOTLIBRC="$D/equipartition/matplotlibrc" "$PY" -u plot_bright_tracer.py "$H/figs"
  echo "=== RUN_BRIGHT_TRACER MEASURE COMPLETE ==="
  ;;
prep|resolve)
  export PATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:$PATH
  export DYNAMITE_PM_FLOAT32=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
  export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false KMP_BLOCKTIME=0
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
  unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY || true
  if [ "$1" = prep ]; then
    "$PY" -u -W ignore make_bright_config.py
    echo "=== RUN_BRIGHT_TRACER PREP COMPLETE ==="
    exit 0
  fi
  PIDS=()
  for k in 0 1 2; do
    nice -n 19 "$PY" -u -W ignore resolve_bright.py --n 10 --part $k --nparts 3 > logs_resolve_${CUT}_$k.log 2>&1 &
    PIDS+=($!)
  done
  FAIL=0; for p in "${PIDS[@]}"; do wait $p || FAIL=1; done
  tail -n 3 logs_resolve_${CUT}_*.log
  "$PY" compare_bright.py
  echo "=== RUN_BRIGHT_TRACER RESOLVE COMPLETE (fail=$FAIL) ==="
  exit $FAIL
  ;;
refit)
  export PYTHONPATH="$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$D/t3_pack_nomember:$D/core_tail:$D/hybrid:$D/equipartition"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  "$PY" -u -W ignore refit_mge.py              # needs gaia_dr4_check.json (member counts, c_s) and bright_results.json
  "$PY" -u -W ignore refit_mge.py --kcorr d1   # bracket only
  echo "=== RUN_BRIGHT_TRACER REFIT COMPLETE ==="
  ;;
refit_sea)  # Gaia input incl. SEA sources: counts + checks, then all G limits and the selected one (suffix _sea)
  "$W/popdyn-omegaCen/.venv/bin/python" -u dr4_unique_counts.py
  export PYTHONPATH="$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$D/t3_pack_nomember:$D/core_tail:$D/hybrid:$D/equipartition"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  for g in 17 17.5 18 18.5 19 best; do "$PY" -u -W ignore refit_mge.py --gaia sea --glim $g; done
  echo "=== RUN_BRIGHT_TRACER REFIT_SEA COMPLETE ==="
  ;;
d3setup|d3|d3post)
  export BTR_D3=${BTR_D3:-d3}  # output tree; use d3_sea for the SEA refit
  export PATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:$PATH
  export PYTHONPATH="$W/dynamite-prod:$W/dynamite_analysis-prod"
  export DYNAMITE_PM_FLOAT32=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
  export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=16
  unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY KMP_INIT_AT_FORK KMP_DUPLICATE_LIB_OK KMP_BLOCKTIME DYNAMITE_QGRID_LIGHT_ONLY || true
  case "$1" in
  d3setup) "$PY" -u -W ignore d3_setup.py --cores 44 --tag="${2?refit suffix: '' or _sea}" ;;
  d3) "$PY" -u -W ignore d3_driver.py "${2:?part index 0-3}" > "$BTR_D3/driver_part${2}.log" 2>&1 && rc=0 || rc=$?; tail -n 8 "$BTR_D3/driver_part${2}.log"; exit $rc ;;
  d3post)
    export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
    PIDS=()
    for k in 0 1 2 3; do  # one process per d3/part tree: no two processes share an output dir
      nice -n 19 "$PY" -u -W ignore d3_post.py --part $k > logs_${BTR_D3}post_$k.log 2>&1 &
      PIDS+=($!)
    done
    FAIL=0; for p in "${PIDS[@]}"; do wait $p || FAIL=1; done
    tail -n 3 logs_${BTR_D3}post_*.log
    "$PY" compare_bright.py
    echo "=== RUN_BRIGHT_TRACER D3POST COMPLETE (fail=$FAIL) ==="
    exit $FAIL ;;
  esac
  ;;
compare) "$PY" compare_bright.py ;;
esac
