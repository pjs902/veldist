#!/bin/bash
# Regulariser audit (prepared 2026-12-16, NOT launched). Main session launches after the
# pre-launch check (astronodes skill): >=100 GB free RAM per model and a quiet node.
# Footprint per model (estimated from the ab_gram_study runs, not measured for this script):
# peak RSS ~56 GB during the cache build (as ab_gram) + ~6 GB qgrid matrix + one 16 GB G per solve -> ~80 GB;
# cache 10-21 min; 10 solves x 5-26 min if they converge, worst case ~70 min each at 20,000 iterations;
# scoring 0.5-1.2 h. Expect 4-8 h per model, worst case ~12 h.
# Gate (read first): sum of the 5 unweighted kinematic chi2 of prod_col003 must reproduce the saved
#   all_models kinchi2 (kinematics only, SB excluded): 007_001 554,663.0 | cf01 549,182.6, to within ~100;
#   summarise.py prints it when given the two saved values. Else stop: the cached-Gram path is not a reproduction.
#   bench_* were saved with the v2 mass rows and Pareto weights, so they have no saved prod_col003
#   value; their gate is that prod_col003 converges.
[ "$1" = "--go" ] || { echo "prepared only; pass --go to launch"; exit 0; }
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
ENVV="env -u KMP_AFFINITY -u OMP_WAIT_POLICY OMP_PROC_BIND=false KMP_BLOCKTIME=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=24"
S=$W/audit_reg/audit_reg.py
# Pair A: Grid-v1 counterfactual pair (fixed geometry, fM_sBH 1.96, fr 0.72; M_BH 100 vs 12,287)
$W/launch.sh audreg_cf01 "$ENVV $PY -u $S --config $W/dr4std/counterfactuals/batch_d5494/config_cf.yaml --model-dir $W/dr4std/counterfactuals/batch_d5494/NGC5139_output/models/orblib_000_000/ml02.91 --tag cf01"
$W/launch.sh audreg_701 "$ENVV $PY -u $S --config $W/dr4std/grid/config.yaml --model-dir $W/dr4std/grid/NGC5139_output/models/orblib_007_001/ml02.91 --tag m701"
# Pair B: bench pair (fM_sBH 1, fr 1; M_BH 100 vs 20,000) -- run on a second node
# $W/launch.sh audreg_b00 "$ENVV $PY -u $S --config $W/dr4std/grid_v2_bench/config_bench_v2.yaml --model-dir $W/dr4std/grid_v2_bench/NGC5139_output/models/orblib_000_000/ml02.92 --tag b00"
# $W/launch.sh audreg_b01 "$ENVV $PY -u $S --config $W/dr4std/grid_v2_bench/config_bench_v2.yaml --model-dir $W/dr4std/grid_v2_bench/NGC5139_output/models/orblib_000_001/ml02.92 --tag b01"
# Afterwards:  $PY $W/audit_reg/summarise.py $W/audit_reg/out/cf01_scorecard.json $W/audit_reg/out/m701_scorecard.json 549182.6 554663.0
# Noise floor (separate, needs integration, ~hours): re-integrate bench_00 and bench_01 once each with a new
# random_seed via $W/dr4std/inv/fix_interp/run_one_v3.py --seed 4243, rerun this script on the replicas,
# and take sigma_Delta from the two Delta values per variant.
