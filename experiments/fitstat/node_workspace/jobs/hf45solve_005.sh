set -euo pipefail
# h/1.96 HST library 005: production per-star Laplace solve (same config as noise seed4243*/result.npz, only the HST pack finer).
# Compare with coarse noise/orblib_007_005_seed4243b/result.npz (docs/row-accuracy-diagnostics.md M10/M11).
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; D=$W/noise/orblib_007_005_hf45
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=12 OMP_NUM_THREADS=12
cd $D && $W/../ENV_mkl/bin/python -u $W/veldist/experiments/fitstat/regrid_one.py $D/config.yaml orblib_007_005/ml02.93 $D/result.npz
