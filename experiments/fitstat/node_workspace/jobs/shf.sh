set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split
# sharpened rows on their domain, IMBH pair 1e4 / 3.2e4 (seed4243); one fallback star list for both libraries
$PY -u $P/direct_exact.py fallback $P/fb_imbh.npz sharp $P/cache_005_s4243b $P/cache_008_s4243
FB="--fallback $P/fb_imbh.npz --fallback-rows us"
$PY -u $P/direct_exact.py solve $P/cache_005_s4243b sharp $P/dx_005_c.npz $P/sharp_005.npz --threads 6 --newton-tol 1 --start-gap 20000 $FB --split $S/orblib_007_005_seed4243b_dxs_p1.npz &
$PY -u $P/direct_exact.py solve $P/cache_008_s4243 sharp $P/dx_008_c.npz $P/sharp_008.npz --threads 6 --newton-tol 1 --start-gap 20000 $FB --split $S/orblib_007_008_seed4243_dxs_p1.npz &
wait
