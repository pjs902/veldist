set -e
for T in 4 8 16; do MKL_NUM_THREADS=$T OMP_NUM_THREADS=$T /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/speed/m1_syrk_bench.py $T /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/speed/m1_T$T.json 45000 2048; done
