#!/usr/bin/env bash
# Task 2 (report 21): run certified primal-dual active-set audit_reg_fast.py for one model (cf01 or m701).
# Usage: bash run_audit_reg_fast.sh cf01|m701 [extra args...]
# Footprint: ~45-55 GB peak RSS, 16 MKL threads, ~1.2-2.0 h wall for all 12 variants + incremental scorecards.
set -euo pipefail
MODEL="${1:?Usage: $0 cf01|m701 [extra args...]}"
shift
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
OUT=$W/audit_reg/out_cert
mkdir -p "$OUT"
if [[ "$MODEL" == "cf01" ]]; then
  CFG=$W/dr4std/counterfactuals/batch_d5494/config_cf.yaml
  MDIR=$W/dr4std/counterfactuals/batch_d5494/NGC5139_output/models/orblib_000_000/ml02.91
  VAL=$W/audit_reg/saved/cf01_weights.npz
  TAG=cf01_cert
elif [[ "$MODEL" == "m701" ]]; then
  CFG=$W/dr4std/grid/config.yaml
  MDIR=$W/dr4std/grid/NGC5139_output/models/orblib_007_001/ml02.91
  VAL=$W/audit_reg/saved/m701_weights.npz
  TAG=m701_cert
else
  echo "Unknown model: $MODEL (expected cf01 or m701)" >&2
  exit 2
fi
env -u KMP_AFFINITY -u OMP_WAIT_POLICY OMP_PROC_BIND=false KMP_BLOCKTIME=0 \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE \
  $PY -u $W/audit_reg/audit_reg_fast.py \
  --config "$CFG" --model-dir "$MDIR" --tag "$TAG" --out-dir "$OUT" \
  --validate-weights "$VAL" --rho 0.3 --tol 5e-8 --polish-tol 1e-6 --score-every 3 --resume "$@"
