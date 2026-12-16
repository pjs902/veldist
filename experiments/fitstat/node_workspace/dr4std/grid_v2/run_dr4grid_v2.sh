#!/usr/bin/env bash
set -euo pipefail
W="/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
export PYTHONPATH="$W/dynamite-v2:$W/pocomc_pkgs:/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite_analysis:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export KMP_BLOCKTIME=0
export OMP_PROC_BIND=false
unset KMP_AFFINITY OMP_WAIT_POLICY || true
# Note: under Pareto dataset_weights (veldist=8, hst_pm=1, lvm=8, gaia_pm=4, rvs=8),
# all_models.ecsv['kinchi2'] is weighted (~710k), so we use adaptive tempering
# T = max(3000, 1.5*sigma_mc_w), widened linlog basin_cut=80000, and noise floor 400.
exec /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u \
  "$W/dr4std/inference/active_gp_inference_v2.py" \
  --config "$W/dr4std/grid_v2/config_v2.yaml" \
  --out-dir "$W/dr4std/grid_v2/gp_inference" \
  --gp-warp linlog \
  --basin-cut 80000.0 \
  --gp-noise-floor 400.0 \
  --chi2-temp 0.0 \
  --temp-floor 3000.0 \
  --escape-mode prior \
  --tidal-radius-arcsec 2800.0 \
  --n-phase1 60 \
  --batch-size 12 \
  --max-models 180 \
  --n-verify 24 \
  --verify-mode iid \
  --final-ntot 4096 \
  "$@"
