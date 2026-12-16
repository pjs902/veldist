set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; IN=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/; US=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast_us; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto
test -e $US || { mkdir -p $US; for f in $IN/*; do ln -s $f $US/; done; }
# method check on HST, where the true unsharpened rows exist
$PY -u $P/unsharpen_star_rows.py $IN/hst_veldist_pm_2dhist.npz $P/hst_check_unsharp.npz PM 2 $IN/hst_veldist_pm_2dhist_unsharpened.npz
rm $P/hst_check_unsharp.npz
$PY -u $P/unsharpen_star_rows.py $IN/gaia_veldist_pm_2dhist.npz $US/gaia_veldist_pm_2dhist_unsharpened.npz PM 2
$PY -u $P/unsharpen_star_rows.py $IN/veldist_kinematics_stars.npz $US/veldist_kinematics_stars_unsharpened.npz LOS 1
ls -la $US | grep unsharp
