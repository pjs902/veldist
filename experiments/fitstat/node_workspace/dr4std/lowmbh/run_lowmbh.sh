#!/usr/bin/env bash
# Low-M_BH extension, one batch (prepared 2026-12-17, NOT launched). usage: run_lowmbh.sh A|B
# Launch ONLY via launch.sh after the astronodes precheck (load + free memory), one batch per node at a time:
#   $W/launch.sh lowmbh_A "bash $W/dr4std/lowmbh/run_lowmbh.sh A"
#   $W/launch.sh lowmbh_B "bash $W/dr4std/lowmbh/run_lowmbh.sh B"     (other node, or after A ends)
# Footprint per batch (12 models): 64 cores; ~2.4 h (grid iteration 12: 12 models in 8,692 s on 64 c = 12.9 core-h
# per model; rerun_top seed4243: 5 models in 80.7 min = ~17 core-h per model); disk ~11 GB per model (~130 GB per
# batch); peak RSS not measured for this config (rerun_top estimate ~75 GB; mem.log below records it).
# Env mirrors rerun_top/run_group.sh = the BAPE grid subprocess environment.
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/lowmbh
B=$1
case "$B" in A|B) ;; *) echo "usage: $0 A|B"; exit 2;; esac
export PYTHONPATH=$W/dynamite-turbo
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
unset KMP_AFFINITY OMP_PROC_BIND GOMP_CPU_AFFINITY KMP_INIT_AT_FORK KMP_DUPLICATE_LIB_OK KMP_BLOCKTIME GOMP_SPINCOUNT || true
if pgrep -u "$USER" -f "[o]rblib_new_mirror" >/dev/null; then echo "refusing: another orblib job runs on $(hostname)"; exit 3; fi
mkdir -p "$D/$B"
( while true; do echo "$(date +%FT%T) $(free -g | awk 'NR==2{print "used_GB="$3" avail_GB="$7}')"; sleep 60; done ) >> "$D/$B/mem.log" &
MEM=$!
trap 'kill $MEM 2>/dev/null || true' EXIT
/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u $D/run_lowmbh.py --batch "$B"
