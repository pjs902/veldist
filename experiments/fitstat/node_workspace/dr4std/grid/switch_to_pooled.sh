#!/usr/bin/env bash
# Switch dr4grid from SplitModelIterator (dynamite-6aa90a7) to PooledModelIterator (dynamite-pool).
# Run ONLY after Round 1 solves finish (or after stopping dr4grid cleanly).
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/grid
cp -n "$D/config.yaml" "$D/config_split_r1_backup.yaml"
cp "$D/config_pooled.yaml" "$D/config.yaml"
echo "Updated $D/config.yaml from config_pooled.yaml (backup: config_split_r1_backup.yaml)."
echo "Launch with:"
echo "  $W/launch.sh dr4grid_r2 \"cd $D && MKL_NUM_THREADS=16 PYTHONPATH=$W/dynamite-pool /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u $D/grid_run.py $D/config.yaml\""
