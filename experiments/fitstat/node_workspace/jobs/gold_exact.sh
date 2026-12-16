#!/bin/bash
# Exact per-star check of the gold library solve (orblib_007_012/ml02.76): the model histograms H per aperture that the stretched runs
# already have (stretch/*/exact.npz), for the per-star gold-vs-stretch decomposition (docs/ml-reuse-investigation.md follow-up 2026-12-05).
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; LOG=$W/logs/gold_exact.log
[ -e "$LOG" ] && { echo "exists $LOG"; exit 3; }
{
echo "[$(date +%FT%T)] start"
set -euo pipefail
export MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 PYTHONPATH=$W/dynamite-6aa90a7
cd $W/stretch/gold
nice -n 19 $W/../ENV_mkl/bin/python -u $W/veldist/experiments/fitstat/ml_stretch_exact.py $W/stretch/gold/config.yaml orblib_007_012/ml02.76 $W/stretch/gold/result.npz $W/stretch/gold/exact.npz
echo "[$(date +%FT%T)] exit 0"; echo 0 > $W/logs/gold_exact.exit
} 2>&1 | tee -a $LOG
