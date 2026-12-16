set -euo pipefail
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist && git fetch -q && git checkout -q $(git rev-parse origin/feature/fit-statistic) && git log --oneline -1
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; F=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split; D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_005_seed4243b
# T2: unsharpened HST star rows, ridge_lambda 0, three re-expansion passes; score every pass on the exact statistic
sed -e 's/^\(    ridge_lambda: \)0.03$/\10.0/' -e 's/^\(    pm_laplace_reexpand: \)1$/\13/' $D/config.yaml | sed -e 's/^\(                datafile: "\)hst_veldist_pm_2dhist.npz"$/\1hst_veldist_pm_2dhist_unsharpened.npz"/' > $D/config_us0.yaml
test "$(diff $D/config.yaml $D/config_us0.yaml | grep -c '^>')" = 3
$PY -u $F/regrid_one.py $D/config_us0.yaml orblib_007_005/ml02.93 $D/result_us0.npz
$PY -u $F/pass_files.py $D/result_us0.npz $D/w_us0
for k in 1 2 3; do $PY -u $F/hst_split.py $D/config_us0.yaml orblib_007_005/ml02.93 $D/w_us0_p$k.npz $S/orblib_007_005_seed4243b_us0_p$k.npz; done
