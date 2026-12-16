set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/diag_cg.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/cache_005_s4243b us /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/dx_005_c.npz > /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/diag/cg_005.log 2>&1
cat /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/diag/cg_005.log
