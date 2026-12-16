export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-losonly
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/losonly
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/losonly/los_only.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodthree/config.yaml orblib_003_006/ml03.12 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodthree/prod_orblib_003_006_ml03.12.npz /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/losonly/los_003_006_ml03.12_ridge0.003.npz 0.003
