#!/bin/bash
# Track-3 Task 2 + Task 3:
#   1. Refit perspective-corrected, v_sys-fitted MUSE 1D BayesLOSVD (166 bins)
#   2. Refit perspective-corrected, v_sys-fitted Gaia DR4 RVS 1D BayesLOSVD (R in [360", 2400"], P > 0.9)
#   3. Assemble manifest-tracked Data Pack v2 into $W/dr4std/pack_v2 (LVM dropped) and run check_pack_v2.py
# Footprint: 4 cores (JAX 4 chains), peak RAM <= 4 GB, expected wall time ~15-20 min.
set -euo pipefail

W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
source "$W/env.sh"

SCRIPTS="$W/dr4std/pack_v2_scripts"
PROD="$W/dr4std/grid/input/NGC5139_dr4grid_xeast"
WORK="$W/dr4std/pack_v2_work"
OUT="$W/dr4std/pack_v2"
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python

export PYTHONPATH="$W/pylib:$W/veldist/src:$SCRIPTS"
export XLA_FLAGS="--xla_force_host_platform_device_count=4"

RVS_RMAX="${RVS_RMAX:-2400.0}"
RVS_PMIN="${RVS_PMIN:-0.9}"
RVS_MIN_STARS="${RVS_MIN_STARS:-15}"

mkdir -p "$WORK"

echo "=== [1/3] Refitting Gaia DR4 RVS (R_bin>=360\", R<=${RVS_RMAX}\", P>=${RVS_PMIN}, min_stars=${RVS_MIN_STARS}) ==="
nice -n 19 "$PY" -W ignore "$SCRIPTS/build_rvs_los_pack.py" \
  --input "$W/dr4std/inv/rvs/rvs_in.csv" \
  --ref-pack "$PROD" \
  --outdir "$WORK/rvs_xwest" \
  --xeast-outdir "$WORK/rvs_xeast" \
  --p-min "$RVS_PMIN" \
  --rmin-bin-center 360.0 \
  --rmax-arcsec "$RVS_RMAX" \
  --min-stars "$RVS_MIN_STARS" \
  --export-stars

echo "=== [2/3] Refitting MUSE (166 bins, perspective-corrected + fitted v_sys) ==="
nice -n 19 "$PY" -W ignore "$SCRIPTS/build_muse_los_pack.py" \
  --input "$W/dr4std/inv/rvs/muse_all.csv" \
  --ref-pack "$PROD" \
  --outdir "$WORK/muse_xwest" \
  --xeast-outdir "$WORK/muse_xeast" \
  --export-stars

echo "=== [3/3] Building & checking Data Pack v2 -> $OUT ==="
nice -n 19 "$PY" -W ignore "$SCRIPTS/build_pack_v2.py" \
  --prod-pack "$PROD" \
  --muse-dir "$WORK/muse_xeast" \
  --rvs-dir "$WORK/rvs_xeast" \
  --mge-file "$SCRIPTS/mge_dr4_floor2.ecsv" \
  --out "$OUT" \
  --overwrite

echo "=== PACK V2 COMPLETE ==="
ls -lh "$OUT"
