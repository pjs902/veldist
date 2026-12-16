export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-losonly
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/losonly
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/losonly/los_only.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodtwo/config.yaml orblib_004_005/ml03.05 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodtwo/prod_orblib_004_005_ml03.05.npz /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/losonly/los_004_005_ml03.05_ridge0.003.npz 0.003
