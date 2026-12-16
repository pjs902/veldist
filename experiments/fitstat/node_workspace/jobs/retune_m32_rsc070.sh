set -euo pipefail
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist && git fetch -q && git checkout -q $(git rev-parse origin/feature/fit-statistic) && git log --oneline -1
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/retune_setup.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat orblib_007_008/ml02.93 m32_rsc070 orblib_100_002/ml02.93 rscale-sbh=0.70
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/m32_rsc070
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/noise_build.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/m32_rsc070/config.yaml orblib_100_002/ml02.93
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/regrid_one.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/m32_rsc070/config.yaml orblib_100_002/ml02.93 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/m32_rsc070/result.npz
