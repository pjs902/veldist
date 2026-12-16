set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split
# cross-start: 3.2e4 from the 1e4 solution
$PY -u $P/direct_exact.py solve $P/cache_008_s4243 us $P/dx_005_outer0_resc.npz $P/dx_008_xs.npz --threads 8 --split $S/orblib_007_008_seed4243_dxxs_p1.npz
