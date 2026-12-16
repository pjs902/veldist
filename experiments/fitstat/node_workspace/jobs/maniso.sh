export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-fitstat
python3 -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/model_aniso.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/v4priv/config.yaml orblib_001_001/ml02.96 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/outer/model_aniso_001_001.npz /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/e1s_orblib_001_001_ml02.96.npz:w_lap
