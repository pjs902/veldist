set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
bash /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/noise_setup.sh /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat orblib_007_005 seed4243b random_seed=4243
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_005_seed4243b
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/noise_build.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_005_seed4243b/config.yaml orblib_007_005/ml02.93
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/regrid_one.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_005_seed4243b/config.yaml orblib_007_005/ml02.93 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_005_seed4243b/result.npz
