#!/bin/bash
# Track-3 quantitative audit wrapper:
#   Step 1: Extract exact model 012_002 per-bin/per-cell residuals (ENV_mkl, ~30s)
#   Step 2: Run LVM vs RVS + Gaia DR4 Membership & Tidal Radius + MUSE calibration audit (dr4_gc venv, ~60s)
# Footprint: <= 4 cores (brief bzip2 decompression), peak RAM <= 4 GB, wall time ~2-3 min.
set -euo pipefail

W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
source "$W/env.sh"

PREP="$W/jobs-prep/pack_v2_audit"
mkdir -p "$W/tmp/pack_v2_audit"

if [ -f "$W/tmp/pack_v2_audit/model012_residuals.npz" ]; then
  echo "=== [1/2] audit_model012.py already complete (skipping) ==="
else
  echo "=== [1/2] audit_model012.py ==="
  nice -n 19 /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -W ignore "$PREP/audit_model012.py"
fi

echo "=== [2/2] audit_data.py ==="
nice -n 19 /nexus/posix0/MIA-astro-env/nneum/pesmith/dr4_gc/venv/bin/python -W ignore "$PREP/audit_data.py"

echo "=== ALL DONE ==="
