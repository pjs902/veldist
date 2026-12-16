export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite
PRIV=$W/c3/v4priv
for m in orblib_000_010/ml03.06 orblib_004_010/ml03.08 orblib_004_005/ml03.05 orblib_003_006/ml03.12 orblib_004_004/ml03.10 orblib_003_003/ml03.16 orblib_002_011/ml03.07 orblib_002_010/ml03.06 orblib_002_002/ml03.09 orblib_003_007/ml03.11 ; do
  tag=$(echo $m | tr '/' '_'); out=$W/c3/rescore_$tag.npz
  [ -e $out ] && continue
  mkdir $W/c3/lock_$tag 2>/dev/null || continue   # atomic lock: the other worker has it
  python3 $W/veldist/experiments/fitstat/rescore_v4.py $PRIV/config.yaml $m $W/c3/hst_v4_star_terms.npz $out 2>&1 | grep --line-buffered -v "it/s" | tail -12 || echo "RESCORE-FAILED $m"
done
