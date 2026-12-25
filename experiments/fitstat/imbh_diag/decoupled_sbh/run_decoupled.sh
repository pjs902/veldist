#!/usr/bin/env bash
# Test 2 launcher: 4 configs (f_in = 0, 0.5, 1, 2) x 4 M_BH, run as 4 concurrent processes of
# 38 cores each (152 total), then the reader. Env = grid_v3/run_grid_v3.sh (production stack).
set -uo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/imbh_diag/decoupled_sbh
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
export PYTHONPATH="$W/dynamite-prod:$W/dynamite_analysis-prod"
export DYNAMITE_PM_FLOAT32=1
export MKL_ENABLE_INSTRUCTIONS=AVX512_E4
export MKL_THREADING_LAYER=GNU
export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY KMP_INIT_AT_FORK KMP_DUPLICATE_LIB_OK KMP_BLOCKTIME DYNAMITE_QGRID_LIGHT_ONLY || true
cd "$D"
( while true; do echo "$(date +%FT%T) $(free -g | awk 'NR==2{print "used_GB="$3" avail_GB="$7}') $(df -h $W | awk 'NR==2{print "disk_avail="$4}')"; sleep 60; done ) >> "$D/mem.log" &
MEM=$!
trap 'kill $MEM 2>/dev/null || true' EXIT
pids=()
for tag in 0 0p5 1 2; do
  "$PY" -u "$D/decoupled_driver.py" "$D/config_fin$tag.yaml" > "$D/driver_fin$tag.log" 2>&1 &
  pids+=($!)
  sleep 20   # stagger config loading / IC prep
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
tail -n 6 "$D"/driver_fin*.log
echo "[$(date -u)] integration rc=$rc; running reader"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -u "$D/read_decoupled.py" --workers 8 || rc=1
exit $rc
