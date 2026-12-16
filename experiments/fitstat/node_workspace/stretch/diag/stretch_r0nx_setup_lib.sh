#!/bin/bash
# VARIANT r0nx: pm_laplace_reexpand 0 (single pass about data h0). Private all-unsharpened, ridge 0, 4-pass stretched-data solve of the noise library orblib_007_005_seed4243b/ml02.93
# (docs/ml-reuse-investigation.md, "A-prime stretch ray"). Node job step, idempotent-refusing.
#   stretch_r0_setup.sh W NAME        NAME = an existing sharpened stretch pack $W/stretch/NAME/replace
#                                     (s1 ml2.66 ml2.76 ml2.86 ml3.065 ml3.165; s = sqrt(ml/2.965))
# Makes $W/stretch/r0_NAME/:
#   replace/        stretch_us_pack.py output (unsharpened rows, E0 recomputed, stretch_meta.npz)
#   input/          = prod/input/NGC5139_perstar_xeast_us (dereferenced copy) with the four replace/ files swapped in
#   config.yaml     = noise/orblib_007_005_seed4243b/config_dx.yaml (all-unsharpened) with input/output directories
#                     swapped, ridge_lambda 0.0, pm_laplace_reexpand 3 (= 4 passes, as config_r0.yaml), and the LVM
#                     histogram pinned to the library's (hist_width 108.90702384848748, hist_center 0.0, hist_bins 107)
#   NGC5139_output/ all_models.ecsv and a private copy of the library (large read-only files symlinked, as stretch_setup.sh)
set -euo pipefail
W=$1; NAME=$2; LIB=$3   # LIB = 005_seed4243b or 008_seed4243 (noise/orblib_007_$LIB)
F=$W/veldist/experiments/fitstat; PY=$W/../ENV_mkl/bin/python
NZ=$W/noise/orblib_007_$LIB; ORB=orblib_007_${LIB%%_*}; ML=ml02.93
US=$W/prod/input/NGC5139_perstar_xeast_us
D=$W/stretch/r0nx${LIB%%_*}_$NAME; PO=$D/NGC5139_output
[ -d "$W/stretch/$NAME/replace" ] || { echo "no $W/stretch/$NAME/replace"; exit 1; }
[ -e "$D/config.yaml" ] && { echo "exists: $D/config.yaml"; exit 1; }
mkdir -p "$D/replace" "$PO/models"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY -u $F/stretch_us_pack.py "$W/stretch/$NAME/replace" "$D/replace" $W/proto/unsharpen_star_rows.py "$US"
REPL="hst_veldist_pm_2dhist_unsharpened.npz gaia_veldist_pm_2dhist_unsharpened.npz veldist_kinematics_stars_unsharpened.npz lvm_kins.ecsv"
mkdir "$D/input"
for f in "$US"/*; do
    b=$(basename "$f")
    if [[ " $REPL " == *" $b "* ]]; then cp "$D/replace/$b" "$D/input/$b"; else cp -L "$f" "$D/input/$b"; fi
done
for f in "$US"/*; do  # the swapped files equal replace/, every other file equals the pack
    b=$(basename "$f")
    if [[ " $REPL " == *" $b "* ]]; then ref="$D/replace/$b"; else ref="$f"; fi
    [ "$(md5sum < "$D/input/$b")" = "$(md5sum < "$ref")" ] || { echo "mismatch $b"; exit 1; }
done
awk -v out="$PO/" -v inp="$D/input/" '
    /^ *output_directory: "/ { sub(/"[^"]*"/, "\"" out "\"") }
    /^ *input_directory: "/  { sub(/"[^"]*"/, "\"" inp "\"") }
    /^    ridge_lambda: /    { $0 = "    ridge_lambda: 0.0" }
    /^    pm_laplace_reexpand: / { $0 = "    pm_laplace_reexpand: 0" }
    { print }
    /^                aperturefile: "lvm_aperture.dat"/ {
        print "                # pinned to the library histogram (infil/orblib.in): the data-derived default scales with the stretched LVM data"
        print "                hist_width: 108.90702384848748"
        print "                hist_center: 0.0"
        print "                hist_bins: 107" }' "$NZ/config_dx.yaml" > "$D/config.yaml"
[ "$(diff "$NZ/config_dx.yaml" "$D/config.yaml" | grep -c '^>')" = 8 ]  # 4 changed + 4 added lines, nothing else
grep -q 'ridge_lambda: 0.0$' "$D/config.yaml"; grep -q 'pm_laplace_reexpand: 0$' "$D/config.yaml"
grep -q 'hist_bins: 107' "$D/config.yaml"; grep -q "input_directory: \"$D/input/\"" "$D/config.yaml"
grep -q "output_directory: \"$PO/\"" "$D/config.yaml"
cp "$NZ/NGC5139_output/all_models.ecsv" "$PO/all_models.ecsv"
src=$NZ/NGC5139_output/models/$ORB; dst=$PO/models/$ORB
mkdir -p "$dst/datfil" "$dst/$ML"
for e in "$src"/*; do
    b=$(basename "$e"); [ "$b" = datfil ] || [ "$b" = "$ML" ] || cp -r "$e" "$dst/"
done
cp -r "$src/$ML/." "$dst/$ML/"
rm -f "$dst/$ML/orbit_weights.ecsv" "$dst/$ML"/config_*.yaml  # solved fresh here
for f in "$src"/datfil/*; do
    b=$(basename "$f")
    case "$b" in
        *_p[0-9]*.dat) ;;
        *.bz2|*.npz|begin*.dat|*orbclass.out) ln -s "$f" "$dst/datfil/$b" ;;
        *) cp "$f" "$dst/datfil/$b" ;;
    esac
done
echo "ready: $D (stretch $($PY -c "import numpy as np; print(float(np.load('$D/replace/stretch_meta.npz')['stretch']))"))"
