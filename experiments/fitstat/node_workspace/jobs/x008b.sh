set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split
$PY -u $P/direct_exact.py solve $P/cache_008_s4243 us $P/dx_008_x.npz $P/dx_008_xb.npz --threads 6 --maxiter 4000 --split $S/orblib_007_008_seed4243_dxxb_p1.npz
