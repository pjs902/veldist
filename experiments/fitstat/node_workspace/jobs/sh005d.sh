set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split
# sharpened rows (production packs, stars_sharp) on their domain, barrier from the unsharpened optimum
$PY -u $P/direct_exact.py solve $P/cache_005_s4243b sharp $P/dx_005_c.npz $P/sharp_005.npz --threads 6 --newton-tol 1 --start-gap 1000 --split $S/orblib_007_005_seed4243b_dxs_p1.npz
