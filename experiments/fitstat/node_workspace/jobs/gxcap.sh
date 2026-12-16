set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split; T=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/stretch
# Exact-statistic gold test of the Upsilon data stretch (docs/ml-reuse-investigation.md): sharpened rows on their domain,
# s1 library captured once; ml2.76 = s1 library + stretched packs (LVM pinned) -> new quad rows + star rows only.
CS=$P/cache_s1; CG=$P/cache_gold
$PY -u $P/direct_exact.py capture $T/s1/config.yaml orblib_001_001/ml02.96 $CS
$PY -u $P/direct_exact.py stars $T/s1/config.yaml $CS sharp
$PY -u $P/direct_exact.py capture $T/ml2.76_lvm/config.yaml orblib_001_001/ml02.96 $CS --quad-tag s276
$PY -u $P/direct_exact.py stars $T/ml2.76_lvm/config.yaml $CS s276
$PY -u $P/direct_exact.py capture $T/gold/config.yaml orblib_007_012/ml02.76 $CG
$PY -u $P/direct_exact.py stars $T/gold/config.yaml $CG sharp
du -sh $CS $CG
