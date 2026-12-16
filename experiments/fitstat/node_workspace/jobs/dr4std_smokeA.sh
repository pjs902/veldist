set -euo pipefail
# dr4std smoke A: standard histogram chi2 on the DR4 pack, dr4mge gold library reused (weight solve only)
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; D=$W/dr4std/smokeA
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
cd $D && $W/../ENV_mkl/bin/python -u $W/veldist/experiments/fitstat/diag_solve_one.py $D/config.yaml orblib_000_000/ml02.93 $D/result.npz
