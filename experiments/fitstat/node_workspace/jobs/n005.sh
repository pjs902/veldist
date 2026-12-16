set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split
# Newton benchmark: known optima 1e4 18458004.18, 3.2e4 18471695.74
$PY -u $P/direct_exact.py eval $P/cache_005_s4243b us $P/dx_005_c.npz --fdcheck --threads 6
$PY -u $P/direct_exact.py solve $P/cache_005_s4243b us /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_005_seed4243b/result.npz $P/newton005.npz --threads 6 --maxiter 4000 --split $S/orblib_007_005_seed4243b_dxn_p1.npz
