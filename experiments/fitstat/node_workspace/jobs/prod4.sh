export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-fitstat
python3 -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/prod_one.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodthree/config.yaml orblib_003_006/ml03.12 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodthree/prod_orblib_003_006_ml03.12.npz
