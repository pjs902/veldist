set -euo pipefail
export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u $P/diag_richardson.py $P/diag/rich_005_008.npz $P/cache_005_s4243b $P/dx_005_c.npz $P/cache_008_s4243 $P/dx_008_c.npz > $P/diag/rich.log 2>&1
cat $P/diag/rich.log
