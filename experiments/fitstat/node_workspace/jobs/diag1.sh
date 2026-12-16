set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; O=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/diag; mkdir -p $O
# M1+M2 (row widths, negative sharpened rows) and M3 (CG conditioning) on IMBH 1e4 library at its unsharpened optimum
$PY -u $P/diag_rows.py $P/cache_005_s4243b $P/dx_005_c.npz $P/fb_imbh.npz $O/rows_005.npz > $O/rows_005.log 2>&1 &
$PY -u $P/diag_cg.py $P/cache_005_s4243b us $P/dx_005_c.npz > $O/cg_005.log 2>&1 &
wait
cat $O/rows_005.log $O/cg_005.log
