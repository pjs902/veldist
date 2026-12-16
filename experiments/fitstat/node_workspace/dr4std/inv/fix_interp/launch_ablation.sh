#!/usr/bin/env bash
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-turbo
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0

# Job 1: m06 v3 chaotic realisation replica (1e-6 ml perturbation + seed 4243 -> measures TRUE DR4 noise floor!)
DYNAMITE_GRAM_PROFILE=$W/dr4std/inv/fix_interp/m06_replica/gram_profile.json \
$PY -u $W/dr4std/inv/fix_interp/run_m06_ablation.py \
    --out-dir $W/dr4std/inv/fix_interp/m06_replica \
    --legacy-dir $W/dynamite-turbo/legacy_fortran \
    --seed 4243 --perturb 1e-6 --cores 32 > $W/logs/m06_replica.log 2>&1 &
P1=$!

# Job 2: m06 v3 with dither_rtol DISABLED (isolates dither_rtol vs potential grid accuracy!)
DYNAMITE_GRAM_PROFILE=$W/dr4std/inv/fix_interp/m06_nodither/gram_profile.json \
$PY -u $W/dr4std/inv/fix_interp/run_m06_ablation.py \
    --out-dir $W/dr4std/inv/fix_interp/m06_nodither \
    --legacy-dir $W/dr4std/inv/fix_interp/ablation_bin \
    --seed 4242 --perturb 0.0 --cores 32 > $W/logs/m06_nodither.log 2>&1 &
P2=$!

wait $P1; E1=$?
wait $P2; E2=$?
echo "DONE E1=$E1 E2=$E2"
exit $((E1 + E2))
