export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite
PRIV=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/v4priv
for m in $(cat /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/done_models.txt); do
  tag=$(echo $m | tr / _); out=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/rescore_$tag.npz
  [ -e $out ] && continue
  mkdir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/lock_$tag 2>/dev/null || continue
  python3 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/rescore_v4.py $PRIV/config.yaml $m /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/hst_v4_star_terms.npz $out 2>&1 | grep --line-buffered -E "^kinchi2|^done|Error|Traceback" || echo "RESCORE-FAILED $m"
done
