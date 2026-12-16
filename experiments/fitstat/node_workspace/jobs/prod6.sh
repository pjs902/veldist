export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-fitstat
python3 -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/prod_one.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodthree/config.yaml orblib_002_006/ml03.06 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodthree/prod_orblib_002_006_ml03.06.npz
