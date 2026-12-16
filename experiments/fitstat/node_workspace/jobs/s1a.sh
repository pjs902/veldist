export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-rowspace
export DYNAMITE_GRAM_PROFILE=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/speed/s1a_profile.json
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/speed
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/speed/s1_resolve.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodone/config.yaml orblib_001_001/ml02.96 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodone/prod_orblib_001_001_ml02.96.npz /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/speed/s1a_k10_f05.npz 10 0.5
