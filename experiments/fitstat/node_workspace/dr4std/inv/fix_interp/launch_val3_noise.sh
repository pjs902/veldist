#!/usr/bin/env bash
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-turbo
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0

$PY -u $W/dr4std/inv/fix_interp/run_one_v3.py --out-dir $W/dr4std/inv/fix_interp/m00_v3      --dir-prefix orblib_001_001/ --seed 4242 --perturb 0.0   --cores 24 > $W/logs/m00_v3.log 2>&1 & P1=$!
$PY -u $W/dr4std/inv/fix_interp/run_one_v3.py --out-dir $W/dr4std/inv/fix_interp/m00_replica --dir-prefix orblib_001_001/ --seed 4243 --perturb 1e-6  --cores 24 > $W/logs/m00_replica.log 2>&1 & P2=$!
$PY -u $W/dr4std/inv/fix_interp/run_one_v3.py --out-dir $W/dr4std/inv/fix_interp/m06_rep2    --dir-prefix orblib_002_002/ --seed 4244 --perturb -1e-6 --cores 24 > $W/logs/m06_rep2.log 2>&1 & P3=$!

wait $P1; E1=$?
wait $P2; E2=$?
wait $P3; E3=$?
echo "DONE E1=$E1 E2=$E2 E3=$E3"
exit $((E1 + E2 + E3))
