set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split
$PY -u $P/direct_exact.py solve $P/cache_005_s4243b us $P/dx_005_outer0_resc.npz $P/dx_005_c.npz --threads 6 --split $S/orblib_007_005_seed4243b_dxc_p1.npz
