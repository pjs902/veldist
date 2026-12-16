set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split
cp $P/dx_005.npz $P/dx_005_outer0.npz; cp $P/dx_008.npz $P/dx_008_outer0.npz
$PY -u $P/direct_exact.py eval $P/cache_005_s4243b us $P/dx_005_outer0.npz --threads 4 --split $S/orblib_007_005_seed4243b_dx0_p1.npz
$PY -u $P/direct_exact.py eval $P/cache_008_s4243 us $P/dx_008_outer0.npz --threads 4 --split $S/orblib_007_008_seed4243_dx0_p1.npz
# same at the start weights (pass-1 ADMM), unsharpened rows
$PY -u $P/direct_exact.py eval $P/cache_005_s4243b us /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_005_seed4243b/result.npz --threads 4 --split $S/orblib_007_005_seed4243b_dxstart_p1.npz
$PY -u $P/direct_exact.py eval $P/cache_008_s4243 us /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_008_seed4243/result.npz --threads 4 --split $S/orblib_007_008_seed4243_dxstart_p1.npz
