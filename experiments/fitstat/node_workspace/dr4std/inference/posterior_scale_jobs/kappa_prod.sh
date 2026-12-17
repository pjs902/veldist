#!/usr/bin/env bash
# PREPARED, NOT LAUNCHED (2026-12-16, for docs/handover-2026-12-16/09-posterior-scale.md, step C2).
# Calibration of the diagonal histogram chi2 against the exact per-star likelihood on PRODUCTION solves
# (grid orbit_weights.ecsv, production objective), replacing stage0_baseline.json (grid_v2_bench solves:
# Pareto dataset weights 8/1/8/4/8, uniform-w ridge, ADMM unconverged).
# Output per model and dataset: chi2_unw (diag) and nll_exact_* (= -2 ln L, ab_scorecard.py:69-72).
# kappa_d = slope of Delta chi2_diag,d against Delta(-2lnL_exact,d) over the 15 model pairs.
# Cost: ~46 min and ~60 GB RSS per model (stage0 elapsed_s 2763); node-11 or node-13 only, after precheck.
# UNTESTED: ab_scorecard imports dynamite-v2; run on ONE model first and check its chi2_unw per dataset
# against the grid's chi2_by_tag (e.g. inference/dr4grid_final_N184/best_012_002_fitstats.json) before the rest.
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
M=$W/dr4std/grid/NGC5139_output/models
env -u KMP_AFFINITY -u OMP_WAIT_POLICY OMP_PROC_BIND=false KMP_BLOCKTIME=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=24 \
  /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u $W/dr4std/ab_proto/ab_scorecard.py \
  --config $W/dr4std/grid/config_turbo_v3.yaml \
  --model-dirs $M/orblib_012_002/ml02.91 $M/orblib_007_001/ml02.91 $M/orblib_013_010/ml02.88 \
               $M/orblib_016_010/ml02.86 $M/orblib_005_004/ml02.82 $M/orblib_004_004/ml02.91 \
  --out-json $W/dr4std/inference/posterior_scale_kappa_prod.json > $W/logs/ps_kappa.log 2>&1
