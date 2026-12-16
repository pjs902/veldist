set -euo pipefail
# dr4std smoke B: DR4 pack + RVS (renamed), standard histogram chi2, gold parameters, fresh library (48 integration procs)
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; D=$W/dr4std/smokeB
export MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 PYTHONPATH=$W/dynamite-6aa90a7
cd $D && $W/../ENV_mkl/bin/python -u $D/run_one.py $D/config.yaml
