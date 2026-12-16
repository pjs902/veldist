export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-fitstat
python3 -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/prod_one.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodtwo/config.yaml orblib_002_000/ml03.05 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodtwo/prod_orblib_002_000_ml03.05.npz
