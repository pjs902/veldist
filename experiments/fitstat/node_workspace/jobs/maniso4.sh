export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-fitstat
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=$W/veldist/experiments/fitstat
for t in orblib_002_003/ml03.08 orblib_002_011/ml03.07 orblib_000_011/ml03.06; do s=$(echo $t | tr / _); python3 -u $F/model_aniso.py $W/c3/v4priv/config.yaml $t $W/outer/model_aniso_${s%_ml*}.npz $W/c3/e1s_$s.npz:w_lap || exit 1; done
