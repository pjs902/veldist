export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-rel
python3 -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/rel_pilot.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/relprod/privC6/config.yaml orblib_001_001/ml02.96 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/relprod/relC6_orblib_001_001_ml02.96.npz
