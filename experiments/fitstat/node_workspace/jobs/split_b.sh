set -euo pipefail
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist && git fetch -q && git checkout -q $(git rev-parse origin/feature/fit-statistic) && git log --oneline -1
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; F=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split
# 1. convergence: second re-expansion pass on the seed4243 pair
for r in orblib_007_005_seed4243b orblib_007_008_seed4243; do
  o=${r%_seed*}; D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/$r
  sed 's/^\(    pm_laplace_reexpand: \)1$/\12/' $D/config.yaml > $D/config_re2.yaml
  test "$(diff $D/config.yaml $D/config_re2.yaml | grep -c '^>')" = 1
  $PY -u $F/regrid_one.py $D/config_re2.yaml $o/ml02.93 $D/result_re2.npz
  $PY -u $F/hst_split.py $D/config_re2.yaml $o/ml02.93 $D/result_re2.npz $S/${r}_re2.npz
done
# 2. re-split the pass-1 results with per-star kernel masses (floored exact offline)
for r in orblib_007_005_seed4243b orblib_007_008_seed4243 orblib_007_005_seed4244 orblib_007_008_seed4244 orblib_007_005_logrp; do
  o=${r%_seed*}; o=${o%_logrp}; D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/$r
  $PY -u $F/hst_split.py $D/config.yaml $o/ml02.93 $D/result.npz $S/${r}.npz
done
