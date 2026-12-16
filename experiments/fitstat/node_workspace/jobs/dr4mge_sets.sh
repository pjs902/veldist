#!/bin/bash
# Waits for dr4mge_gold (exit file), then per-set scoring of its single model (same recipe as work/dr4sets_job.sh mk), model hists/aniso,
# and a per-set comparison with dr4prod/priv/sets.npz.  Independent of the laptop.  Log: logs/dr4mge_sets.log
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=$W/veldist/experiments/fitstat; PY=$W/../ENV_mkl/bin/python
exec > >(tee -a $W/logs/dr4mge_sets.log) 2>&1
echo "[$(date +%FT%T)] waiting for dr4mge_gold"
while [ ! -e $W/logs/dr4mge_gold.exit ]; do sleep 120; done
rc=$(cat $W/logs/dr4mge_gold.exit); echo "[$(date +%FT%T)] gold exit $rc"; [ "$rc" = 0 ] || exit 1
set -e
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=8
LIVE=$W/dr4mge; CFG=$LIVE/config.yaml; PRIV=$W/dr4mge_priv
MD=$(cd $LIVE/NGC5139_output/models && ls -d orblib_*/ml* | head -1)/; echo "model dir $MD"
LO=$LIVE/NGC5139_output; PO=$PRIV/NGC5139_output; mkdir -p $PO/models
cp $LO/all_models.ecsv $PO/; cp $LO/mass_aper.ecsv $PO/ 2>/dev/null || true
sed -E "s|^( *output_directory:).*|\1 \"$PO/\"|; s|input_directory: \"input/|input_directory: \"$LIVE/input/|" $CFG > $PRIV/config.yaml
grep -q "output_directory: \"$PO/\"" $PRIV/config.yaml
sed 's/statistic: laplace/statistic: diag/' $PRIV/config.yaml > $PRIV/config_diag.yaml
orb=${MD%%/*}; ml=$(basename $MD); src=$LO/models/$orb; dst=$PO/models/$orb
mkdir -p $dst/datfil $dst/$ml; cp -r $src/infil $dst/; cp $src/interpolgrid $src/fort.30 $dst/; cp $src/$ml/* $dst/$ml/
for f in $src/datfil/*; do b=$(basename $f); case $b in *_p[0-9]*.dat) ;; *.bz2|*.npz|begin*.dat|*orbclass.out) ln -sf $f $dst/datfil/$b ;; *) cp $f $dst/datfil/$b ;; esac; done
$PY -c "from astropy.io import ascii; import numpy as np; t=ascii.read('$dst/$ml/orbit_weights.ecsv'); c='weights' if 'weights' in t.colnames else t.colnames[0]; np.savez('$PRIV/w.npz', w=np.asarray(t[c],float))"
$PY -u $F/eval_weights.py $PRIV/config.yaml $MD $PRIV/w.npz w $PRIV/sets.npz
mkdir -p $LIVE/plots
$PY -u $F/model_hists.py $PRIV/config_diag.yaml ${MD%/} $LIVE/plots/model_hists_dr4mge.npz
$PY -u $F/model_aniso.py $PRIV/config_diag.yaml ${MD%/} $LIVE/plots/model_aniso_dr4mge.npz
$PY -c "
import numpy as np
a=np.load('$W/dr4prod/priv/sets.npz',allow_pickle=True); b=np.load('$PRIV/sets.npz',allow_pickle=True)
for k in b.files:
    va=a[k] if k in a.files else None; print(k, 'dr4prod', np.round(va,2) if va is not None and np.size(va)<20 else ('-' if va is None else np.shape(va)), 'dr4mge', np.round(b[k],2) if np.size(b[k])<20 else np.shape(b[k]))
"
tail -3 $LO/all_models.ecsv
echo "[$(date +%FT%T)] DR4MGE SETS DONE"
