set -euo pipefail
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist && git fetch -q && git checkout -q $(git rev-parse origin/feature/fit-statistic) && git log --oneline -1
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; F=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat; mkdir -p /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split
$PY -u $F/gp_argmin.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/all_models.ecsv /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/regrid/results 1e4 1.5e4 2.5e4 3.2e4 4.5e4
for r in orblib_007_005_seed4243b orblib_007_008_seed4243 orblib_007_005_seed4244 orblib_007_008_seed4244; do
  o=${r%_seed*}; D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/$r
  $PY -u $F/hst_split.py $D/config.yaml $o/ml02.93 $D/result.npz /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split/$r.npz
done
