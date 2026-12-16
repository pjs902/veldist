set -euo pipefail
# sharpened-row h^p check, M/L ray on 005: pt_test3 over the production-config sharpened stretch solves (stretch/ml*, s1)
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; S=$W/stretch; PY=$W/../ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
for n in ml2.66 ml2.76 ml2.86 ml3.065 ml3.165; do $PY -u $S/diag/pt_test3.py $S/$n $S/s1 > $S/diag/pt3sh_$n.txt; done
