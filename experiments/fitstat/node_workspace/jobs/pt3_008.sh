set -euo pipefail
# step 3c: quad-in-h^p vs exact on library 008 (r0nx008_*) and, as reproduction check, 005 (r0nx_*)
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; S=$W/stretch; PY=$W/../ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
$PY -u $S/diag/pt_test3.py $S/r0nx008_ml2.66 $S/r0nx008_s1 > $S/diag/pt3_r0nx008_ml2.66.txt
$PY -u $S/diag/pt_test3.py $S/r0nx_ml2.66 $S/r0nx_s1 > $S/diag/pt3_r0nx_ml2.66.txt
$PY -u $S/diag/pt_test3.py $S/r0nx008_ml2.76 $S/r0nx008_s1 > $S/diag/pt3_r0nx008_ml2.76.txt
$PY -u $S/diag/pt_test3.py $S/r0nx_ml2.76 $S/r0nx_s1 > $S/diag/pt3_r0nx_ml2.76.txt
$PY -u $S/diag/pt_test3.py $S/r0nx008_ml2.86 $S/r0nx008_s1 > $S/diag/pt3_r0nx008_ml2.86.txt
$PY -u $S/diag/pt_test3.py $S/r0nx_ml2.86 $S/r0nx_s1 > $S/diag/pt3_r0nx_ml2.86.txt
$PY -u $S/diag/pt_test3.py $S/r0nx008_ml3.065 $S/r0nx008_s1 > $S/diag/pt3_r0nx008_ml3.065.txt
$PY -u $S/diag/pt_test3.py $S/r0nx_ml3.065 $S/r0nx_s1 > $S/diag/pt3_r0nx_ml3.065.txt
$PY -u $S/diag/pt_test3.py $S/r0nx008_ml3.165 $S/r0nx008_s1 > $S/diag/pt3_r0nx008_ml3.165.txt
$PY -u $S/diag/pt_test3.py $S/r0nx_ml3.165 $S/r0nx_s1 > $S/diag/pt3_r0nx_ml3.165.txt
