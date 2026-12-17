#!/bin/bash
# Track-3 Task 3 (doc 16 item 7): Re-solve best model 012_002 on Data Pack v2 and diff per-dataset chi2 vs old pack.
# Footprint: 16 cores, peak RAM <= 16 GB, expected wall time ~20-30 min.
set -euo pipefail

W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
source "$W/env.sh"

PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
export PYTHONPATH="$W/dynamite-turbo:$W/pylib"

nice -n 19 "$PY" -W ignore "$W/jobs-prep/pack_v2_rescore/resolve_diff_012.py" \
  --pack-dir "$W/dr4std/pack_v2" \
  --out-dir "$W/dr4std/pack_v2_rescore_012" \
  --seed 4242 \
  --cores 16
