export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-rowspace
python3 -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/speed/m4_rowspace.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodone/config.yaml orblib_001_001/ml02.96 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodone/prod_orblib_001_001_ml02.96.npz:w_new 10 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/speed/m4_prod1_k10.npz
