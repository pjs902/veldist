set -euo pipefail
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto
cd $P
$PY -u $P/rl_toy.py 50000 3 &
$PY -u $P/rl_toy.py 50000 4 > $P/rl_toy_seed4.log 2>&1 &
wait
cat $P/rl_toy_seed4.log
