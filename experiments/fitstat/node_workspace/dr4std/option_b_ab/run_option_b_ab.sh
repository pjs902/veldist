#!/usr/bin/env bash
# Option-B mass-segregation A/B test (18 models: 2 anchors x 3 alpha x 3 ml).
# Launch ONLY via $W/launch.sh after:
#   (1) optb_regen2_n12 finishes and mge_seg_limepy_d017.ecsv is staged in input/,
#   (2) $W/dynamite-prod (feature/production) is built with Fortran executables,
#   (3) astronodes precheck passes (64 cores, >=300 GB free RAM; peak RSS ~75 GB).
# Usage:
#   $W/launch.sh optb_ab_n12 "bash $W/dr4std/option_b_ab/run_option_b_ab.sh [--kl-lambda 10] [--intrinsic-mass-mode legacy] [--input-dir ...]"
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/option_b_ab
export PYTHONPATH=$W/dynamite-prod
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
unset KMP_AFFINITY OMP_PROC_BIND GOMP_CPU_AFFINITY KMP_INIT_AT_FORK KMP_DUPLICATE_LIB_OK KMP_BLOCKTIME GOMP_SPINCOUNT || true
if pgrep -u "$USER" -f "[o]rblib_new_mirror" >/dev/null; then
  echo "refusing: another orblib job runs on $(hostname)"
  exit 3
fi
mkdir -p "$D"
( while true; do echo "$(date +%FT%T) $(free -g | awk 'NR==2{print "used_GB="$3" avail_GB="$7}')"; sleep 60; done ) >> "$D/mem.log" &
MEM=$!
trap 'kill $MEM 2>/dev/null || true' EXIT
/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u "$D/run_option_b_ab.py" --run "$@"
