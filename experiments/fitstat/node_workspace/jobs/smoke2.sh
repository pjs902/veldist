export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-fitstat
python3 -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/smoke_outer.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/smoke/config.yaml /nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/NGC5139_output/all_models.ecsv orblib_001_001/ml02.96
