set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split
# Newton benchmark: known optima 1e4 18458004.18, 3.2e4 18471695.74
$PY -u $P/direct_exact.py eval $P/cache_008_s4243 us $P/dx_008_c.npz --fdcheck --threads 6
$PY -u $P/direct_exact.py solve $P/cache_008_s4243 us /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_008_seed4243/result.npz $P/newton008.npz --threads 6 --maxiter 4000 --split $S/orblib_007_008_seed4243_dxn_p1.npz
