set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split
# matched-M/L pair (outer HST +190 null test): capture, star rows (sharp + unsharpened), unsharpened then sharpened direct solves
D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/m10_ml288; C=$P/cache_m10_ml288
$PY -u $P/direct_exact.py capture $D/config.yaml orblib_100_003/ml02.88 $C
$PY -u $P/direct_exact.py stars $D/config.yaml $C sharp
$PY -u $P/direct_exact.py stars $D/config_dx.yaml $C us
$PY -u $P/direct_exact.py solve $C us $D/result.npz $P/dx_m10_ml288_c.npz --threads 6 --split $S/m10_ml288_dxc_p1.npz
$PY -u $P/direct_exact.py solve $C sharp $P/dx_m10_ml288_c.npz $P/sharp_m10_ml288.npz --threads 6 --newton-tol 1 --start-gap 1000 --split $S/m10_ml288_dxs_p1.npz
