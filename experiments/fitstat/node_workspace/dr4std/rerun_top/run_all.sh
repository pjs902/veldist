#!/usr/bin/env bash
# rerun_top: all four seed groups in sequence on ONE node (prepared 2026-12-16, NOT launched). ~4-5 h on 64 free cores.
# Launch (after checking load/memory):  $W/launch.sh rerun_top "bash $W/dr4std/rerun_top/run_all.sh"
set -euo pipefail
D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/rerun_top
BEST=orblib_012_002/ml02.91/
TOP5="orblib_012_002/ml02.91/ orblib_007_001/ml02.91/ orblib_013_010/ml02.88/ orblib_011_003/ml02.88/ orblib_007_003/ml02.86/"
bash $D/run_group.sh 4242 $BEST      # control: should reproduce the grid kinchi2 of $BEST (553257.75) to <~1
bash $D/run_group.sh 4243 $TOP5
bash $D/run_group.sh 4244 $TOP5
bash $D/run_group.sh 4245 $BEST      # 4th realisation of the best model
echo "rerun_top: all groups done"
