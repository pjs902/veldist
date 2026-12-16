set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; P=$W/proto; PY=$W/../ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
for p in 1 5; do echo "== m32 pass $p"; $PY -u $P/direct_exact.py eval $P/cache_m32_ml288 us $W/noise/m32_ml288/w_r0_p$p.npz --threads 8; done
