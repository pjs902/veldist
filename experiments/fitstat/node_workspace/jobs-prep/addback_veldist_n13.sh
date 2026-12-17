#!/usr/bin/env bash
set -euo pipefail
source /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/env.sh
export PYTHONPATH="$W/pylib:$W/veldist/src"
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
$PY -u "$W/addback_ell/rebuild_hst_veldist.py" \
  --mode new \
  --addback-fits "$W/addback_ell/out/addback_ell_dr4.fits" \
  --out-dir "$W/addback_ell/out/hst_ell_dr4" \
  --n-jobs 16 \
  --subset-bins 0

# Stage validated x-East HST files to $W/dr4std/pack_v2/hst/ (never touching production pack)
mkdir -p "$W/dr4std/pack_v2/hst"
cp -f "$W/addback_ell/out/hst_ell_dr4/xeast/hst_veldist_pm_2dhist.npz" "$W/dr4std/pack_v2/hst/"
cp -f "$W/addback_ell/out/hst_ell_dr4/xeast/hst_veldist_aperture.dat" "$W/dr4std/pack_v2/hst/"
cp -f "$W/addback_ell/out/hst_ell_dr4/xeast/hst_veldist_bins.dat" "$W/dr4std/pack_v2/hst/"
cp -f "$W/addback_ell/out/addback_ell_dr4.fits" "$W/dr4std/pack_v2/hst/"
cp -f "$W/addback_ell/out/hst_ell_dr4/rebuild_summary.json" "$W/dr4std/pack_v2/hst/"

# Run dynamite_frame.check_datapack on a staged symlink view with production LOS sets
CHK="$W/addback_ell/out/check_pack_view"
rm -rf "$CHK" && mkdir -p "$CHK"
for f in veldist_aperture.dat veldist_bins.dat veldist_kinematics.ecsv lvm_aperture.dat lvm_bins.dat lvm_kins.ecsv gaia_veldist_aperture.dat gaia_veldist_bins.dat gaia_veldist_pm_2dhist.npz mge.ecsv; do
  ln -s "$W/dr4std/grid/input/NGC5139_dr4grid_xeast/$f" "$CHK/$f"
done
for f in hst_veldist_aperture.dat hst_veldist_bins.dat hst_veldist_pm_2dhist.npz; do
  ln -s "$W/dr4std/pack_v2/hst/$f" "$CHK/$f"
done
$PY "$W/addback_ell/ref_xwest/dynamite_frame.py" --check "$CHK"
echo "STAGED_AND_CHECKED_OK"
