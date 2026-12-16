set -euo pipefail
export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; N=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise; PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python
# IMBH pair at their unsharpened optima, and the matched-M/L pair at their DYNAMITE weights (mm solves not finished)
$PY -u $P/diag_richardson.py $P/diag/rich_005_008.npz $P/cache_005_s4243b $P/dx_005_c.npz $P/cache_008_s4243 $P/dx_008_c.npz > $P/diag/rich.log 2>&1 &
$PY -u $P/diag_richardson.py $P/diag/rich_m10_m32.npz $P/cache_m10_ml288 $N/m10_ml288/result.npz $P/cache_m32_ml288 $N/m32_ml288/result.npz > $P/diag/rich_mm.log 2>&1 &
wait
grep -A12 'Delta F bias,' $P/diag/rich.log $P/diag/rich_mm.log
