set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; F=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/m32_ml288
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist && git log --oneline -1
# ridge-0 re-expansion check (A'): all sets unsharpened (config_dx inputs), ridge 0, 4 passes; score each pass on the exact statistic
sed -e 's/^\(    ridge_lambda: \)0.03$/\10.0/' -e 's/^\(    pm_laplace_reexpand: \)1$/\14/' $D/config_dx.yaml > $D/config_r0.yaml
test "$(diff $D/config_dx.yaml $D/config_r0.yaml | grep -c '^>')" = 2
$PY -u $F/regrid_one.py $D/config_r0.yaml orblib_100_000/ml02.88 $D/result_r0.npz
$PY -u $F/pass_files.py $D/result_r0.npz $D/w_r0
