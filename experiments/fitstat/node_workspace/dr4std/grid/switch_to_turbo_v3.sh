#!/usr/bin/env bash
# Switch dr4grid from Pooled Legacy (dynamite-pool) to dynamite-turbo v3 (feature/turbo-round).
# Run ONLY after Round 5 solves finish and dr4grid_r2 is stopped cleanly.
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/grid
cp -n "$D/config.yaml" "$D/config_pooled_r2_r5_backup.yaml"
cp "$D/config_turbo_v3.yaml" "$D/config.yaml"
echo "Updated $D/config.yaml from config_turbo_v3.yaml (backup: config_pooled_r2_r5_backup.yaml)."
echo "Launch on an idle node (e.g. astro-node-12, 64 cores -> ~2.0-2.4 h/round) with:"
echo "  $W/launch.sh dr4grid_turbo \"cd $D && OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0 MKL_NUM_THREADS=16 PYTHONPATH=$W/dynamite-turbo /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u $D/grid_run.py $D/config.yaml\""
