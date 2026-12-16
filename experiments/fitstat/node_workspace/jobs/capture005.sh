set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_005_seed4243b; C=$P/cache_005_s4243b
/usr/bin/time -v $PY -u $P/direct_exact.py capture $D/config.yaml orblib_007_005/ml02.93 $C 2>&1 | grep -v "^\s*\(Average\|Socket\|Swaps\|File\|Page\|Signals\|Minor\|Major\|Voluntary\|Involuntary\|Exit\|Percent\|System time\|User time\)"
$PY -u $P/direct_exact.py stars $D/config.yaml $C sharp
# gate: sharpened rows, clip as the scorer does; must equal split/orblib_007_005_seed4243b.npz floored per set
/usr/bin/time -v $PY -u $P/direct_exact.py eval $C sharp $D/result.npz --clip --fdcheck --threads 8 2>&1 | grep -E -v "^\s*(Average|Socket|Swaps|File|Page|Signals|Minor|Major|Voluntary|Involuntary|Exit|Percent|System time|User time)"
du -sh $C
