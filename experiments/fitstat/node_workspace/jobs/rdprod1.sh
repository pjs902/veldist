export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-fitstat
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat; P=$W/prodone/prod_orblib_001_001_ml02.96.npz:w_new; E=$W/c3/e1s_orblib_001_001_ml02.96.npz:w_lap
python3 -u $F/model_hists.py $W/c3/v4priv/config.yaml orblib_001_001/ml02.96 $W/outer/model_hists_prod1.npz $E $P || exit 1
python3 -u $F/model_aniso.py $W/c3/v4priv/config.yaml orblib_001_001/ml02.96 $W/outer/model_aniso_prod1.npz $E $P
