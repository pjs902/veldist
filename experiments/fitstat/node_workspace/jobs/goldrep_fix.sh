#!/bin/bash
# goldrep: finish the library (noise_finish.py), solve, then compare both replicas with their stretch counterparts.
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=$W/veldist/experiments/fitstat; PY=$W/../ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
set -euo pipefail
D=$W/noise/goldrep; M=orblib_101_001/ml02.76
echo "[$(date +%FT%T)] start"
nice -n 10 $PY -u $F/noise_finish.py $D/config.yaml $M > $D/finish.log 2>&1; echo "[$(date +%FT%T)] finish ok"
nice -n 10 $PY -u $F/regrid_one.py $D/config.yaml $M $D/result.npz > $D/solve.log 2>&1; echo "[$(date +%FT%T)] goldrep solved"
echo 0 > $W/logs/goldrep_fix.exit
