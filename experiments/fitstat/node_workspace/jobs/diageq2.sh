set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/diag_eq.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/cache_005_s4243b > /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/diag/eq_005.log 2>&1
