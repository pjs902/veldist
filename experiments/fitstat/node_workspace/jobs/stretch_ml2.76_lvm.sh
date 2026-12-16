set -euo pipefail
export MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7
D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch/ml2.76_lvm; F=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat; PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python
cd $D
{ echo "[$(date +%FT%T)] start"
nice -n 19 $PY -u $F/regrid_one.py $D/config.yaml orblib_001_001/ml02.96 $D/result.npz
nice -n 19 $PY -u $F/ml_stretch_exact.py $D/config.yaml orblib_001_001/ml02.96 $D/result.npz $D/exact.npz
echo "[$(date +%FT%T)] exit 0"; echo 0 > /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/logs/stretch_ml2.76_lvm.exit; } 2>&1 | tee -a /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/logs/stretch_ml2.76_lvm.log
