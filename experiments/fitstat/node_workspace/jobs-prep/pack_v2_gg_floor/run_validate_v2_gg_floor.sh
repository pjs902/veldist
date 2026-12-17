#!/bin/bash
# Track-3 Pack v2 (v2_gg_floor) Fast End-to-End Validation via dynamite-prod-v2 (mf_wseqp + fix1b)
# Uses verified AVX512_E4 + GNU MKL threading (16 threads, ~117s/solve vs 15GF/s fallback).
# BLOCK=native  : 3 solves on native 4-set 012_002 (raw kl10 vs gg_floor kl0.35 & kl0.50), ~10-12 min
# BLOCK=3model  : 6 solves on 012_002, cf01, 007_001 (raw vs gg_floor, zero-weight LVM), ~20-25 min
# Footprint: 16 MKL threads, peak RAM <= 55 GB.
set -euo pipefail

W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
source "$W/env.sh"

PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
BLOCK="${BLOCK:-all}"
THREADS="${MKL_THREADS:-16}"

export PYTHONPATH="$W/dynamite-prod-v2:$W/pylib:$W/dr4std/multinomial_ab"

exec env -u KMP_AFFINITY -u OMP_PLACES -u OMP_PROC_BIND \
  GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 \
  MKL_THREADING_LAYER=GNU MKL_ENABLE_INSTRUCTIONS=AVX512_E4 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
  "$PY" -u -W ignore "$W/jobs-prep/pack_v2_gg_floor/validate_v2_gg_floor.py" \
    --pack-raw "$W/dr4std/pack_v2" \
    --pack-gg "$W/dr4std/pack_v2_gg_floor" \
    --out-dir "$W/dr4std/pack_v2_gg_floor_val" \
    --block "$BLOCK"
