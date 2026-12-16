export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite
G=/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4; PRIV=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/v4priv
for i in $(seq 1 1); do
  for m in $(/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -c "from astropy.table import Table; t=Table.read('$G/NGC5139_output/all_models.ecsv'); print(' '.join(str(d).strip('/') for d,a in zip(t['directory'],t['all_done']) if a))"); do
    tag=$(echo $m | tr / _); out=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/rescore_f_$tag.npz
    [ -e $out ] && continue
    mkdir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/lock_f_$tag 2>/dev/null || continue
    echo "[$(date -Is)] floor rescore $m"
    bash /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/c3_private_copy.sh $G $PRIV $m/
    python3 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/rescore_v4.py $PRIV/config.yaml $m /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/hst_v4_star_terms_sharp.npz $out /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/hst_v4_star_terms.npz
  done

done
