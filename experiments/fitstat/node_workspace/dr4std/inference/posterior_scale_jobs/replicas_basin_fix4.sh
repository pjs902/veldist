#!/usr/bin/env bash
# Relaunch of the 4 ps_replicas that failed on 2026-12-17 because argparse read '--perturb -1e-6' as a missing value
# (fixed here and in replicas_basin.sh by '--perturb=$4'). Runs exactly b012_s4244, b012_s4246, m005_s4244,
# m016_s4244 (all perturb -1e-6), two at a time x 24 cores (~35 min each, ~70 min total).
# Read-out: grep -h '=== DONE' -A1 $W/logs/ps_rep_*.log
set -uo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-turbo
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0
OUT=$W/dr4std/inv/posterior_scale
mkdir -p $OUT $W/logs
one() { # name dir_prefix seed perturb
  $PY -u $W/dr4std/inv/fix_interp/run_one_v3.py --out-dir $OUT/$1 --dir-prefix $2 --seed $3 --perturb=$4 --cores 24 > $W/logs/ps_rep_$1.log 2>&1
}
one b012_s4244 orblib_012_002/ 4244 -1e-6 & one b012_s4246 orblib_012_002/ 4246 -1e-6 & wait
one m005_s4244 orblib_005_004/ 4244 -1e-6 & one m016_s4244 orblib_016_010/ 4244 -1e-6 & wait
grep -h '=== DONE' -A1 $W/logs/ps_rep_*.log
