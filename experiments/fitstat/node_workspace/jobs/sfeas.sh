set -euo pipefail
export MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto
$PY -u $P/sharp_feasibility.py $P/cache_005_s4243b sharp $P/dx_005_c.npz
