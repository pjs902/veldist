export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/escape_check.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/config.yaml /nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/fast_stars.ecsv 14
