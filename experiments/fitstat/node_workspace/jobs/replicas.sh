#!/bin/bash
# Library-realisation noise replicas (docs/ml-reuse-investigation.md follow-up 2): s1 and gold with every mass x (1+1e-6),
# the gold recipe at near-identity, so the only change is a chaotic orbit realisation. retune_setup -> noise_build -> regrid_one.
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=$W/veldist/experiments/fitstat; PY=$W/../ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
set -euo pipefail
echo "[$(date +%FT%T)] start"
$PY $F/retune_setup.py $W orblib_001_001/ml02.96 s1rep orblib_101_000/ml02.97 ml=2.9650029649999996 m-bh=20000.02 mscale-sbh=1.000001
$PY $F/retune_setup.py $W orblib_007_012/ml02.76 goldrep orblib_101_001/ml02.76 ml=2.7600034478634523 m-bh=18617.223931625318 mscale-sbh=0.9308611965812656
run() { D=$W/noise/$1; cd $D; nice -n 10 $PY -u $F/noise_build.py $D/config.yaml $2 > $D/build.log 2>&1; echo "[$(date +%FT%T)] $1 built"
  nice -n 10 $PY -u $F/regrid_one.py $D/config.yaml $2 $D/result.npz > $D/solve.log 2>&1; echo "[$(date +%FT%T)] $1 solved"; }
run s1rep orblib_101_000/ml02.97 & p1=$!
run goldrep orblib_101_001/ml02.76 & p2=$!
wait $p1; wait $p2
$PY - <<'EOF'
import numpy as np, ast
W='/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/'
def s(p): return ast.literal_eval(str(np.load(p, allow_pickle=True)['sets_new']))
for a,b in (('noise/s1rep/result.npz','stretch/s1/result.npz'),('noise/goldrep/result.npz','stretch/gold/result.npz')):
    x,y=s(W+a),s(W+b); print(a, {k: round(x[k]-y[k],1) for k in y}, 'kin', round(sum(x[k]-y[k] for k in y if k!='mass'),1))
EOF
echo "[$(date +%FT%T)] exit 0"; echo 0 > $W/logs/replicas.exit
