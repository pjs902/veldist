set -euo pipefail
# sharpened-row h^p check, M/L ray on 005: exact.npz for the production-config sharpened stretch solves, then pt_test3 vs s1
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=$W/veldist/experiments/fitstat; S=$W/stretch; PY=$W/../ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
for n in ml2.66 ml2.76 ml3.065 ml3.165; do [ -e $S/$n/exact.npz ] || (cd $S/$n && nice -n 19 $PY -u $F/ml_stretch_exact.py $S/$n/config.yaml orblib_007_005/ml02.93 $S/$n/result.npz $S/$n/exact.npz); done
for n in ml2.66 ml2.76 ml2.86 ml3.065 ml3.165; do $PY -u $S/diag/pt_test3.py $S/$n $S/s1 > $S/diag/pt3sh_$n.txt; done
