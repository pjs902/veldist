#!/bin/bash
# Track-3 Pack v2 (v2_gg_floor) Fast End-to-End Validation via dynamite-prod-v2 (mf_wseqp + fix1b)
# Run AFTER run_assemble_pack_v2_gg_floor.sh completes.
# BLOCK=native  : 3 solves on native 4-set 012_002 (raw kl10 vs gg_floor kl0.35 & kl0.50), ~8-12 min
# BLOCK=3model  : 6 solves on 012_002, cf01, 007_001 (raw vs gg_floor, zero-weight LVM), ~15-20 min
# BLOCK=all     : both blocks (~25-30 min sequentially, or run native and 3model in parallel!)
# Footprint: 8 cores (MKL), peak RAM <= 50 GB.
set -euo pipefail

W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
source "$W/env.sh"

PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
BLOCK="${BLOCK:-all}"

export MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export PYTHONPATH="$W/dynamite-prod-v2:$W/pylib:$W/dr4std/multinomial_ab"

exec nice -n 19 "$PY" -u -W ignore "$W/jobs-prep/pack_v2_gg_floor/validate_v2_gg_floor.py" \
  --pack-raw "$W/dr4std/pack_v2" \
  --pack-gg "$W/dr4std/pack_v2_gg_floor" \
  --out-dir "$W/dr4std/pack_v2_gg_floor_val" \
  --block "$BLOCK"
