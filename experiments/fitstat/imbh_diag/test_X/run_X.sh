#!/usr/bin/env bash
# IMBH diagnosis Test X launcher. Usage: run_X.sh [axisym|t400|all]  (default axisym)
#   axisym: config_fin1 (M_BH 100, 15000) + config_fin0 (15000, 30000), p=0.9999 u=0.99995, T=200
#   t400  : config_fin1_t400 (100) + config_fin0_t400 (15000), Test 2 triaxial geometry, T=400 (optional)
# One process per config, 38 cores each (Test 2 settings). Intrinsic moments ON (qgrid_light_only false,
# DYNAMITE_QGRID_LIGHT_ONLY unset). Env = decoupled_sbh/run_decoupled.sh. Reader runs at the end.
set -uo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/imbh_diag/test_X
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
export PYTHONPATH="$W/dynamite-prod:$W/dynamite_analysis-prod"
export DYNAMITE_PM_FLOAT32=1
export MKL_ENABLE_INSTRUCTIONS=AVX512_E4
export MKL_THREADING_LAYER=GNU
export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY KMP_INIT_AT_FORK KMP_DUPLICATE_LIB_OK KMP_BLOCKTIME DYNAMITE_QGRID_LIGHT_ONLY || true
cd "$D"
case "${1:-axisym}" in
  axisym) TAGS="1 0" ;;
  t400) TAGS="1_t400 0_t400" ;;
  all) TAGS="1 0 1_t400 0_t400" ;;
  *) echo "usage: run_X.sh [axisym|t400|all]"; exit 2 ;;
esac
( while true; do echo "$(date +%FT%T) $(free -g | awk 'NR==2{print "used_GB="$3" avail_GB="$7}') $(df -h $W | awk 'NR==2{print "disk_avail="$4}')"; sleep 60; done ) >> "$D/mem_$(hostname -s).log" &
MEM=$!
trap 'kill $MEM 2>/dev/null || true' EXIT
pids=()
for tag in $TAGS; do
  "$PY" -u "$D/x_driver.py" "$D/config_fin$tag.yaml" > "$D/driver_fin$tag.log" 2>&1 &
  pids+=($!)
  sleep 20
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
tail -n 4 "$D"/driver_fin*.log
echo "[$(date -u)] integration rc=$rc; running reader"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -u "$D/read_x.py" --workers 4 || rc=1
exit $rc
