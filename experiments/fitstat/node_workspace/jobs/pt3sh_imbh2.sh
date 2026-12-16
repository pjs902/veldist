set -euo pipefail
# sharpened-row h^p check, IMBH pair: exact.npz for the production (sharpened, ridge 0.03, reexpand 1) noise solves, then pt_test3 005 vs 008
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=$W/veldist/experiments/fitstat; S=$W/stretch; PY=$W/../ENV_mkl/bin/python; N=$W/noise
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
for L in 005_seed4243b 008_seed4243; do D=$N/orblib_007_$L; [ -e $D/exact.npz ] || (cd $D && nice -n 19 $PY -u $F/ml_stretch_exact.py $D/config.yaml orblib_007_${L%%_*}/ml02.93 $D/result.npz $D/exact.npz); done
$PY -u $S/diag/pt_test3.py $N/orblib_007_005_seed4243b $N/orblib_007_008_seed4243 > $S/diag/pt3sh_imbh_005_008.txt
cat $S/diag/pt3sh_imbh_005_008.txt
