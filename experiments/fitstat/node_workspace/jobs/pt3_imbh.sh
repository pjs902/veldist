set -euo pipefail
# 3b check: IMBH pair Delta (005 - 008) at s=1, exact vs quad in h^p, same pure-veldist weights (r0nx*_s1)
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; S=$W/stretch; PY=$W/../ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
$PY -u $S/diag/pt_test3.py $S/r0nx_s1 $S/r0nx008_s1 > $S/diag/pt3_imbh_005_008.txt
