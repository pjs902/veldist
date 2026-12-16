set -euo pipefail
# veldist-route check: as stretch_r0_ml3.065 but pm_laplace_reexpand 0 (one pass, Laplace about the data h0); then exact.npz
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=$W/veldist/experiments/fitstat; PY=$W/../ENV_mkl/bin/python; D=$W/stretch/r0nx_ml3.065; MD=orblib_007_005/ml02.93
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
[ -e $D/config.yaml ] || bash $W/stretch/diag/stretch_r0nx_setup.sh $W ml3.065
cd $D
nice -n 19 $PY -u $F/regrid_one.py $D/config.yaml $MD $D/result.npz
nice -n 19 $PY -u $F/ml_stretch_exact.py $D/config.yaml $MD $D/result.npz $D/exact.npz
echo exit 0
