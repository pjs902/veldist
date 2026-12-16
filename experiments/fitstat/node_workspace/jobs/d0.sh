export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite
python3 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/d0_probe.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/v4priv/config.yaml orblib_003_007/ml03.11 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/hst_v4_star_terms.npz /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/d0_orblib_003_007.npz --solve 2>&1 | grep -v DEBUG
