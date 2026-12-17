#!/usr/bin/env bash
# PREPARED, NOT LAUNCHED (2026-12-16, for docs/handover-2026-12-16/09-posterior-scale.md, step C1).
# Library-realisation noise sigma_mc of kinchi2 in the posterior basin, production-equivalent turbo v3 settings
# (inv/fix_interp/run_one_v3.py = config_pooled.yaml + the turbo_v3 overrides; admm_tol 1e-10).
# Each run re-integrates one grid model with a new random_seed and ml*(1+perturb): one fresh realisation.
# Cost: ~8 CPU-h per run (speed/validation_data/run12_v3_summary.json); 3 runs x 24 cores at a time.
# Before launch: astronodes precheck (load + free memory) on the chosen node; RSS per run not measured here.
# Read-out: grep "=== DONE" logs/ps_rep_*.log  (prints kinchi2 and d_kin vs the grid row).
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
# wave 1: best model (iter 12, kinchi2 553,258): seed-4242 re-run (determinism check) + 2 replicas
one b012_s4242 orblib_012_002/ 4242 0.0 & one b012_s4243 orblib_012_002/ 4243 1e-6 & one b012_s4244 orblib_012_002/ 4244 -1e-6 & wait
# wave 2: two more replicas of the best + one of the 5.5k model (low q 0.28, far end)
one b012_s4245 orblib_012_002/ 4245 1e-6 & one b012_s4246 orblib_012_002/ 4246 -1e-6 & one m005_s4243 orblib_005_004/ 4243 1e-6 & wait
# wave 3: distant models (5.5k second replica; 55.8k, dy=+6.6k)
one m005_s4244 orblib_005_004/ 4244 -1e-6 & one m016_s4243 orblib_016_010/ 4243 1e-6 & one m016_s4244 orblib_016_010/ 4244 -1e-6 & wait
grep -h "=== DONE" -A1 $W/logs/ps_rep_*.log
