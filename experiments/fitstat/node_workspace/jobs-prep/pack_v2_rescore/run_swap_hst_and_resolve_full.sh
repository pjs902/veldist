#!/bin/bash
# Track-3 + Track-4 Gate 7.8 (3 sequential steps, zero race on $W/dr4std/pack_v2):
#   [1/3] Score already-solved LOS-only Pack v2 model ($W/dr4std/pack_v2_rescore_012) via --score-only (~60-90 s)
#         BEFORE overwriting hst_veldist_* in $W/dr4std/pack_v2.
#   [2/3] Swap elliptical Gaia-DR4 HST pack ($W/dr4std/pack_v2/hst) into Data Pack v2 via build_pack_v2.py --hst-dir
#         and verify all invariants via check_pack_v2.py (preserves $W/dr4std/pack_v2/hst/ staging dir).
#   [3/3] Gate 7.8 Re-solve best model 012_002 (seed 4242) on complete Pack v2 -> $W/dr4std/pack_v2_full_rescore_012
#         and diff per-dataset chi2 vs both production pack (012_002) and LOS-only Pack v2 baseline.
# Footprint (measured from t3_packv2_rescore_n13): 16 cores, peak RAM ~52 GB during ADMM Cholesky, wall time ~65-75 min.
set -euo pipefail

W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
source "$W/env.sh"

SCRIPTS="$W/dr4std/pack_v2_scripts"
PROD="$W/dr4std/grid/input/NGC5139_dr4grid_xeast"
WORK="$W/dr4std/pack_v2_work"
OUT="$W/dr4std/pack_v2"
HST_DIR="$OUT/hst"
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python

echo "=== [1/3] Scoring completed LOS-only Pack v2 model (012_002) ==="
PYTHONPATH="$W/dynamite-turbo:$W/pylib" \
nice -n 19 "$PY" -W ignore "$W/jobs-prep/pack_v2_rescore/resolve_diff_012.py" \
  --pack-dir "$OUT" \
  --out-dir "$W/dr4std/pack_v2_rescore_012" \
  --score-only

echo "=== [2/3] Swapping elliptical DR4 HST pack ($HST_DIR) into Data Pack v2 ==="
PYTHONPATH="$W/pylib:$W/veldist/src:$SCRIPTS" \
nice -n 19 "$PY" -W ignore "$SCRIPTS/build_pack_v2.py" \
  --prod-pack "$PROD" \
  --hst-dir "$HST_DIR" \
  --muse-dir "$WORK/muse_xeast" \
  --rvs-dir "$WORK/rvs_xeast" \
  --mge-file "$SCRIPTS/mge_dr4_floor2.ecsv" \
  --out "$OUT" \
  --overwrite

echo "=== Pack v2 directory & MANIFEST after HST swap ==="
ls -lh "$OUT"
cat "$OUT/MANIFEST.ecsv"

echo "=== [3/3] Gate 7.8 Re-solve & diff 012_002 on complete Pack v2 (with elliptical DR4 HST) ==="
PYTHONPATH="$W/dynamite-turbo:$W/pylib" \
nice -n 19 "$PY" -W ignore "$W/jobs-prep/pack_v2_rescore/resolve_diff_012.py" \
  --pack-dir "$OUT" \
  --out-dir "$W/dr4std/pack_v2_full_rescore_012" \
  --baseline-json "$W/dr4std/pack_v2_rescore_012/resolve_diff_012.json" \
  --seed 4242 \
  --cores 16
