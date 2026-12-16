export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-losonly
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/losonly
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/losonly/los_only.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodthree/config.yaml orblib_000_002/ml03.06 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodthree/prod_orblib_000_002_ml03.06.npz /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/losonly/los_000_002_ml03.06_ridge0.003.npz 0.003
