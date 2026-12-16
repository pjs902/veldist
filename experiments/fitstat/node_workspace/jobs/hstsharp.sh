export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/pylib:/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/src
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast && mv hst_veldist_pm_2dhist.npz hst_veldist_pm_2dhist_unsharpened.npz
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/sharpen_star_rows.py hst_veldist_pm_2dhist_unsharpened.npz hst_veldist_pm_2dhist.npz
