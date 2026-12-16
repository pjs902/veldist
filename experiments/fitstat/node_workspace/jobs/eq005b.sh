set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u direct_exact_eq.py solve cache_005_s4243b us dx_005_c.npz eq_005_us.npz --eq intrinsic --threads 8 --newton-tol 1 --start-gap 1000
