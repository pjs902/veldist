export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-fitstat
python3 -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/laplace_solve_probe.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/v4priv/config.yaml orblib_002_011/ml03.07 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/hst_v4_star_terms.npz /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/rescore_orblib_002_011_ml03.07.npz 2>&1 | grep --line-buffered -v DEBUG
