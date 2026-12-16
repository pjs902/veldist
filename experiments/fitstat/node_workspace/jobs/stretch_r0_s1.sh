set -euo pipefail
# A-prime stretch ray point s1: noise library orblib_007_005_seed4243b/ml02.93, data stretched, all-unsharpened rows,
# ridge 0, 4 passes, LVM hist pinned (docs/ml-reuse-investigation.md "A-prime stretch ray"). Launch:
#   ssh astro-node-11 '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/launch.sh stretch_r0_s1' < experiments/fitstat/work/stretch_r0_s1_job.sh
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=$W/veldist/experiments/fitstat; PY=$W/../ENV_mkl/bin/python; D=$W/stretch/r0_s1; MD=orblib_007_005/ml02.93
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
[ -e $D/config.yaml ] || bash $F/stretch_r0_setup.sh $W s1
cd $D
nice -n 19 $PY -u $F/regrid_one.py $D/config.yaml $MD $D/result.npz
nice -n 19 $PY -u $F/ml_stretch_exact.py $D/config.yaml $MD $D/result.npz $D/exact.npz
