set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split
$PY -u $P/direct_exact.py stars /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_005_seed4243b/config_dx.yaml $P/cache_005_s4243b us
$PY -u $P/direct_exact.py stars /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_008_seed4243/config_dx.yaml $P/cache_008_s4243 us
# must equal the pre-collapse F at these weights: 18458004.179 / 18471695.737
$PY -u $P/direct_exact.py eval $P/cache_005_s4243b us $P/dx_005_c.npz --fdcheck --threads 6 --split $S/orblib_007_005_seed4243b_dxc2_p1.npz
$PY -u $P/direct_exact.py eval $P/cache_008_s4243 us $P/dx_008_c.npz --fdcheck --threads 6 --split $S/orblib_007_008_seed4243_dxc2_p1.npz
