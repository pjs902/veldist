set -euo pipefail
# sharpened-row h^p check, M/L ray (orblib_001_001, production config): pt_test3 vs s1 on the 4 solved points
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; S=$W/stretch; PY=$W/../ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
for n in ml2.76 ml2.86 ml3.065 ml3.165; do $PY -u $S/diag/pt_test3.py $S/$n $S/s1 > $S/diag/pt3sh_$n.txt; done
