set -euo pipefail
# M/L stretch ray on a SECOND library (008, step 3c): as stretch_r0nx3_ml3.165 (005) but noise/orblib_007_008_seed4243/ml02.93.
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=$W/veldist/experiments/fitstat; PY=$W/../ENV_mkl/bin/python; D=$W/stretch/r0nx008_ml3.165; MD=orblib_007_008/ml02.93
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
[ -e $D/config.yaml ] || bash $W/stretch/diag/stretch_r0nx_setup_lib.sh $W ml3.165 008_seed4243
cd $D
nice -n 19 $PY -u $F/regrid_one.py $D/config.yaml $MD $D/result.npz
nice -n 19 $PY -u $F/ml_stretch_exact.py $D/config.yaml $MD $D/result.npz $D/exact.npz
