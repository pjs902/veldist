export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun
mv profile_fill.ecsv profile_fill_dryrun_20261123.ecsv
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/gp_profile_fill.py
