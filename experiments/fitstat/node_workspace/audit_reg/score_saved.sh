#!/usr/bin/env bash
# Task 1 (report 21): score the audit_reg variants already saved by the running jobs audreg_cf01 / audreg_701.
# Snapshots the npz/meta first (the running jobs rewrite them after every variant), then scores both models
# sequentially (16 MKL threads, ~60 GB peak RSS, ~20-35 min total) and prints the summarise.py table + gate.
# Read-only on everything except audit_reg/saved/.
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
S=$W/audit_reg/saved
mkdir -p $S
for t in cf01 m701; do
  cp -p $W/audit_reg/out/${t}_weights.npz $S/${t}_weights.npz
  cp -p $W/audit_reg/out/${t}_solve_meta.json $S/${t}_solve_meta.json
done
md5sum $S/${t}_weights.npz $S/cf01_weights.npz $S/*_solve_meta.json || md5sum $S/*
run() { # tag config model_dir gate
  env -u KMP_AFFINITY -u OMP_WAIT_POLICY OMP_PROC_BIND=false KMP_BLOCKTIME=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=16 \
    $PY -u $W/audit_reg/score_saved.py --config $2 --model-dir $3 --weights $S/$1_weights.npz \
    --out-json $S/$1_saved_scorecard.json --gate $4 | tee $S/$1_score.log
}
run cf01 $W/dr4std/counterfactuals/batch_d5494/config_cf.yaml \
  $W/dr4std/counterfactuals/batch_d5494/NGC5139_output/models/orblib_000_000/ml02.91 549182.6
run m701 $W/dr4std/grid/config.yaml \
  $W/dr4std/grid/NGC5139_output/models/orblib_007_001/ml02.91 554663.0
echo "=== SUMMARY ==="
$PY $W/audit_reg/summarise.py $S/cf01_saved_scorecard.json $S/m701_saved_scorecard.json 549182.6 554663.0
