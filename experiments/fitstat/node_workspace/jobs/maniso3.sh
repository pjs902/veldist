export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-fitstat
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat
for t in orblib_000_007/ml03.06 orblib_002_000/ml03.05; do s=$(echo $t | tr / _); python3 -u $F/model_aniso.py $W/c3/v4priv/config.yaml $t $W/outer/model_aniso_${s%_ml*}.npz $W/c3/e1s_$s.npz:w_lap || exit 1; done
