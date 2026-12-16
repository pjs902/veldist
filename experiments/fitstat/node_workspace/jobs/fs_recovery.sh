set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/faststar
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u run_recovery.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/faststar/quality_R10.npz /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/faststar/recovery.npz 30
