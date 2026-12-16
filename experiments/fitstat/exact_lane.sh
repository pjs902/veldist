#!/bin/bash
# Exact-likelihood grid lane with Upsilon reuse (docs/ml-reuse-investigation.md, direct_exact.py).
#   exact_lane.sh W LIBLIST SLIST OUTDIR [THREADS] [EXTRA_SOLVE_ARGS]
# EXTRA_SOLVE_ARGS e.g. "--fallback FB.npz" (sharpened rows: one fallback list for every library of the grid)
# LIBLIST lines: NAME CONFIG MODEL_DIR [W0.npz]   (CONFIG's all_models holds MODEL_DIR; libraries at the reference
#                 Upsilon; W0 = start weights of the first stretch, default uniform)
# SLIST lines:   TAG INPUT_DIR           (TAG s1000 = the unstretched input; others = ml_stretch_pack.py packs on the
#                                         same stars, LVM hist pinned; first line is the start of the warm-start chain)
# Per library: build the orbit library if not done (noise_build.py), capture once (H, quadratic rows), then per
# stretch: config with input_directory swapped, quadratic rows (--quad-tag; LVM GH rows depend on the stretched
# data), star rows, barrier solve warm-started from the previous stretch. Results OUTDIR/NAME_TAG.npz (F, F_cmp =
# F + jacobian, parts, w_new). The 14 GB cache is removed after the library's last stretch. Skips finished results;
# a failed step is logged and the lane goes on to the next library. Libraries are built by noise_build.py, which only
# accepts model directories under $W/noise/ (private copies): put grid copies there.
# Not yet: writing results into all_models (results are per-(library, stretch) npz files only).
set -uo pipefail
W=$1; LIBS=$2; SL=$3; OUT=$4; TH=${5:-6}; EXTRA=${6:-}
PY=$W/../ENV_mkl/bin/python; DX=$W/proto/direct_exact.py
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=$TH OMP_NUM_THREADS=$TH
mkdir -p "$OUT/logs" "$OUT/cache"
mapfile -t STR < "$SL"
while read -r NAME CFG MD W0; do
    [ -z "$NAME" ] && continue
    L=$OUT/logs/$NAME.log; C=$OUT/cache/$NAME; D=$(dirname "$CFG")
    todo=0; for s in "${STR[@]}"; do t=${s%% *}; [ -e "$OUT/${NAME}_$t.npz" ] || todo=1; done
    [ $todo = 0 ] && { echo "done already: $NAME"; continue; }
    echo "### $(date -u +%FT%T) $NAME $MD" | tee -a "$L"
    $PY - "$CFG" <<'EOF' || { echo "FAILED $NAME: LVM hist not pinned in $CFG" | tee -a "$L"; continue; }
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
def find(d):
    if isinstance(d, dict):
        for k, v in d.items():
            if k == "lvm" and isinstance(v, dict):
                return v
            r = find(v)
            if r is not None:
                return r
lvm = find(c)
assert lvm is not None and all(k in lvm for k in ("hist_width", "hist_center", "hist_bins")), lvm
EOF
    (
    set -e
    noml=$($PY -c "import sys; print(sys.argv[1].split('/')[0])" "$MD")
    out_dir=$(sed -n 's/^ *output_directory: "\(.*\)"/\1/p' "$CFG")
    [ -e "$out_dir/models/$noml/datfil/tube_box_done" ] || $PY -u $W/veldist/experiments/fitstat/noise_build.py "$CFG" "$MD"
    [ -e "$C/meta.json" ] || $PY -u $DX capture "$CFG" "$MD" "$C"
    prev=""
    for s in "${STR[@]}"; do
        t=${s%% *}; inp=${s#* }; res=$OUT/${NAME}_$t.npz
        cfg_t=$D/config_lane_$t.yaml
        sed "s|input_directory: \".*\"|input_directory: \"$inp\"|" "$CFG" > "$cfg_t"
        [ "$(diff "$CFG" "$cfg_t" | grep -c '^>')" -le 1 ]
        if [ ! -e "$res" ]; then
            q=""; [ "$t" = s1000 ] || { [ -e "$C/quad_$t.npz" ] || $PY -u $DX capture "$cfg_t" "$MD" "$C" --quad-tag "$t"; q="--quad $t"; }
            [ -e "$C/stars_$t.npz" ] || $PY -u $DX stars "$cfg_t" "$C" "$t"
            if [ -n "$prev" ]; then w0=$prev; gap="--start-gap 300"; elif [ -n "$W0" ]; then w0=$W0; gap="--start-gap 20000"; else
                w0=$C/w_uniform.npz; gap=""
                $PY -c "import numpy as np, json, sys; n=json.load(open(sys.argv[1]+'/meta.json'))['n_orbs']; np.savez(sys.argv[1]+'/w_uniform.npz', w_new=np.ones(n))" "$C"
            fi
            $PY -u $DX solve "$C" "$t" "$w0" "$res" --threads $TH --newton-tol 1 $gap $q $EXTRA
        fi
        prev=$res
    done
    ) >> "$L" 2>&1 || { echo "FAILED $NAME (exit $?): $L"; continue; }
    ls -d "$C" && rm -r -- "$C"
    grep -h "final:" "$L" | cut -c1-200
done < "$LIBS"
