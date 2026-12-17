#!/bin/bash
# Track-3 Pack v2 (v2_gg_floor) Rebuild — Gaia DR4 PM (69 bins) + MUSE LOSVD (166 bins) + Gaia DR4 RVS (17 bins)
# ALL datasets rebuilt under unified prior='gg_core' + multinomial_floor=True.
# Runs cleanly in parallel with HST shards 0 & 1.
# Optional overrides: GAIA_RMAX_BIN (default unset -> 69 bins, R_eq=2400"), RVS_RMAX (default 2400.0).
# Footprint: 16 cores (Gaia PM) then 4 cores (MUSE/RVS 4-chain JAX), peak RAM <= 8 GB, wall time ~8-12 min.
set -euo pipefail

W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
source "$W/env.sh"

PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
SCRIPTS="$W/dr4std/pack_v2_scripts"
PROD="$W/dr4std/grid/input/NGC5139_dr4grid_xeast"
WORK="$W/dr4std/pack_v2_gg_work"

RVS_RMAX="${RVS_RMAX:-2400.0}"
RVS_PMIN="${RVS_PMIN:-0.9}"
RVS_MIN_STARS="${RVS_MIN_STARS:-25}"
GAIA_RMAX_BIN="${GAIA_RMAX_BIN:-}"

export PYTHONPATH="$W/veldist/src:$W/pylib:$SCRIPTS"
mkdir -p "$WORK"

echo "=== veldist commit: $(git -C "$W/veldist" rev-parse --short HEAD 2>/dev/null || echo unknown) ==="

echo "=== [1/3] Gaia DR4 PM 2D gg_core + multinomial_floor ==="
GAIA_EXTRA=()
if [[ -n "$GAIA_RMAX_BIN" ]]; then
  GAIA_EXTRA=(--rmax-bin-center "$GAIA_RMAX_BIN")
fi
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
nice -n 19 "$PY" -u -W ignore "$SCRIPTS/rebuild_gaia_pm_gg.py" \
  --out-dir "$WORK/gaia" \
  --prior gg_core \
  --num-warmup 300 \
  --num-samples 1000 \
  --target-accept-prob 0.92 \
  --pad-bucket 256 \
  --n-jobs 16 \
  "${GAIA_EXTRA[@]}"

echo "=== [2/3] Gaia DR4 RVS 1D gg_core + multinomial_floor (R_bin>=360\", R<=${RVS_RMAX}\", P>=${RVS_PMIN}, N>=${RVS_MIN_STARS}) ==="
XLA_FLAGS="--xla_force_host_platform_device_count=4" \
nice -n 19 "$PY" -u -W ignore "$SCRIPTS/build_rvs_los_pack.py" \
  --input "$W/dr4std/inv/rvs/rvs_in.csv" \
  --ref-pack "$PROD" \
  --outdir "$WORK/rvs_xwest" \
  --xeast-outdir "$WORK/rvs_xeast" \
  --p-min "$RVS_PMIN" \
  --rmin-bin-center 360.0 \
  --rmax-arcsec "$RVS_RMAX" \
  --min-stars "$RVS_MIN_STARS" \
  --prior gg_core \
  --multinomial-floor \
  --export-stars

echo "=== [3/3] MUSE 1D gg_core + multinomial_floor (166 bins, perspective + fitted v_sys) ==="
XLA_FLAGS="--xla_force_host_platform_device_count=4" \
nice -n 19 "$PY" -u -W ignore "$SCRIPTS/build_muse_los_pack.py" \
  --input "$W/dr4std/inv/rvs/muse_all.csv" \
  --ref-pack "$PROD" \
  --outdir "$WORK/muse_xwest" \
  --xeast-outdir "$WORK/muse_xeast" \
  --prior gg_core \
  --multinomial-floor \
  --export-stars

echo "=== GAIA PM + RVS + MUSE gg_core REBUILD COMPLETE ==="
