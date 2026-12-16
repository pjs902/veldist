export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-losonly
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/losonly
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/losonly/los_only.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodone/config.yaml orblib_001_001/ml02.96 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodone/prod_orblib_001_001_ml02.96.npz /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/losonly/los_001_001_ml02.96_ridge0.0003.npz 0.0003
