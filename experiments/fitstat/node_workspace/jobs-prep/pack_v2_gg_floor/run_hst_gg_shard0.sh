#!/bin/bash
# Track-3 Pack v2 (v2_gg_floor) Rebuild — HST PM Shard 0/2 (703/1406 bins, elliptical DR4 add-back preserved)
# Prior: gg_core (full NUTS, num_warmup=300, num_samples=1000, pad_bucket=256) + multinomial_floor=True.
# Footprint: 16 cores, peak RAM <= 10 GB, wall time ~24 min.
set -euo pipefail

W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
source "$W/env.sh"

PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
SCRIPTS="$W/dr4std/pack_v2_scripts"
WORK="$W/dr4std/pack_v2_gg_work"

export PYTHONPATH="$W/veldist/src:$W/pylib:$SCRIPTS"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

echo "=== veldist commit: $(git -C "$W/veldist" rev-parse --short HEAD 2>/dev/null || echo unknown) ==="
exec nice -n 19 "$PY" -u -W ignore "$SCRIPTS/rebuild_hst_pm_gg.py" \
  --ckpt-dir "$WORK/hst_ckpt" \
  --out-dir "$WORK/hst" \
  --prior gg_core \
  --num-warmup 300 \
  --num-samples 1000 \
  --target-accept-prob 0.92 \
  --pad-bucket 256 \
  --n-jobs 16 \
  --shard 0 \
  --n-shards 2
