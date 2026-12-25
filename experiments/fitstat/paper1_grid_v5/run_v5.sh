#!/usr/bin/env bash
# Paper 1 Grid v5 launcher (main session only, via $W/launch.sh NAME with this as the stdin script).
#   table  FAMILY              fast-star table (fast_star_table.py, 32 workers, ~10-15 min, < 8 GB)
#   grid   CONFIG [driver args] one family grid (v5_driver.py; cores = config total_cores)
#   score  CONFIG [workers]    per-shell chi2 + exact fast-star per model (score_v5.py; ~75 s/model/worker)
#   post   CONFIG OUTDIR [pocomc args]  one robustness-matrix cell (run_v5_pocomc.py, a few cores, ~10-30 min)
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/imbh_diag/paper1_grid_v5
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
export PYTHONPATH="$W/dynamite-prod:$W/dynamite_analysis-prod:$W/pocomc_pkgs:$D/family_c"  # family_c: pfseq for forkserver workers
export DYNAMITE_PM_FLOAT32=1 DYNAMITE_QGRID_LIGHT_ONLY=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false   # never unset OMP_PROC_BIND (adelie, run_grid_v3.sh)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY || true
cd "$D"
stage=$1; shift
case "$stage" in
  table) "$PY" -u fast_star_table.py --family "$1" --workers "${2:-32}" ;;
  grid)
    cfg=$1; shift
    if pgrep -u "$USER" -f "[v]5_driver.py --config $cfg" >/dev/null; then echo "refusing: $cfg already running"; exit 3; fi
    ( while true; do echo "$(date +%FT%T) $(free -g | awk 'NR==2{print "used_GB="$3" avail_GB="$7}')"; sleep 60; done ) >> "mem_${cfg%.yaml}.log" &
    MEM=$!; trap 'kill $MEM 2>/dev/null || true' EXIT
    "$PY" -u v5_driver.py --config "$cfg" "$@" ;;
  score) MKL_NUM_THREADS=1 "$PY" -u score_v5.py --config "$1" --workers "${2:-8}" ;;
  post) cfg=$1; out=$2; shift 2; MKL_NUM_THREADS=4 "$PY" -u run_v5_pocomc.py --config "$cfg" --out-dir "$out" "$@" ;;
  *) echo "usage: run_v5.sh table|grid|score|post ..."; exit 2 ;;
esac
