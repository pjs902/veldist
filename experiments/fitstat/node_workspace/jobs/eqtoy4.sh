set -uo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for a in "60 15 0" "60 15 1" "200 50 2" "200 120 3" "500 300 4"; do echo "== $a"; /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/eq_toy.py $a 2>&1 | tail -14; done
