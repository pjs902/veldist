set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_008_seed4243; C=$P/cache_008_s4243
$PY -u $P/direct_exact.py capture $D/config.yaml orblib_007_008/ml02.93 $C
$PY -u $P/direct_exact.py stars $D/config.yaml $C sharp
# gate: sharpened rows, clip as the scorer does; must equal split/orblib_007_008_seed4243.npz floored per set
$PY -u $P/direct_exact.py eval $C sharp $D/result.npz --clip --fdcheck --threads 8
du -sh $C
