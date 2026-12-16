set -euo pipefail
# paper-1 candidate grid: all-DR4 pack, standard histogram chi2 (diag), fresh BayesOpt (24 Sobol + GP), n_max_mods 98
D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid
cd $D && MKL_NUM_THREADS=16 PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u $D/grid_run.py $D/config.yaml