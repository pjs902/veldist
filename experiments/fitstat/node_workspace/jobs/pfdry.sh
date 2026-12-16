cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=4
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/gp_profile_fill.py
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python /nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/add_fill_rows.py config.yaml profile_fill.ecsv
