export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-fitstat
PRIV=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/v4priv
for m in $(cat /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/e1_queue.txt); do
  tag=$(echo $m | tr / _); out=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/e1s_$tag.npz
  [ -e $out ] && continue
  mkdir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/e1slock_$tag 2>/dev/null || continue
  echo "[$(date -Is)] E1 sharpened $m"
  python3 -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/e1_solve.py $PRIV/config.yaml $m /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/hst_v4_star_terms_sharp.npz $out 1
  echo "[$(date -Is)] done $m exit $?"
done
