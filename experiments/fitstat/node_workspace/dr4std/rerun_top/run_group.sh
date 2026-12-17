#!/usr/bin/env bash
# One seed group of the rerun_top study (prepared 2026-12-16, NOT launched).
# usage: run_group.sh SEED DIR [DIR ...]      (run via $W/launch.sh, see docs/handover-2026-12-16/08-grid-integrity.md)
# Mirrors the BAPE grid subprocess environment (active_gp_inference.py _run_pooled_iteration_subprocess).
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/rerun_top
SEED=$1; shift
OUT=$D/seed$SEED
export PYTHONPATH=$W/dynamite-turbo
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
unset KMP_AFFINITY OMP_PROC_BIND GOMP_CPU_AFFINITY KMP_INIT_AT_FORK KMP_DUPLICATE_LIB_OK KMP_BLOCKTIME GOMP_SPINCOUNT || true
if pgrep -u "$USER" -f "[o]rblib_new_mirror" >/dev/null; then echo "refusing: another orblib job runs on $(hostname)"; exit 1; fi
mkdir -p "$OUT"
# node memory every 60 s (peak RSS per model has never been measured for this config)
( while true; do echo "$(date +%FT%T) $(free -g | awk 'NR==2{print "used_GB="$3" avail_GB="$7}')"; sleep 60; done ) >> "$OUT/mem.log" &
MEM=$!
trap 'kill $MEM 2>/dev/null || true' EXIT
/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u $D/run_rerun.py --seed "$SEED" --out-dir "$OUT" --dirs "$@"
