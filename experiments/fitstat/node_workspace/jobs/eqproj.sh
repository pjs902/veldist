set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u diag_eqproj.py cache_005_s4243b us dx_005_c.npz > diag/eqproj_005.log 2>&1
