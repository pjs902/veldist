set -e
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=$W/veldist/experiments/fitstat; PY=$W/../ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=8
mk() { LIVE=$1; CFG=$2; MD=$3; PRIV=$4
  LO=$LIVE/NGC5139_output; PO=$PRIV/NGC5139_output; mkdir -p $PO/models
  cp $LO/all_models.ecsv $PO/; cp $LO/mass_aper.ecsv $PO/ 2>/dev/null || true
  sed -E "s|^( *output_directory:).*|\1 \"$PO/\"|; s|input_directory: \"input/|input_directory: \"$LIVE/input/|" $CFG > $PRIV/config.yaml
  grep -q "output_directory: \"$PO/\"" $PRIV/config.yaml
  sed 's/statistic: laplace/statistic: diag/' $PRIV/config.yaml > $PRIV/config_diag.yaml
  orb=${MD%%/*}; ml=$(basename $MD); src=$LO/models/$orb; dst=$PO/models/$orb
  mkdir -p $dst/datfil $dst/$ml; cp -r $src/infil $dst/; cp $src/interpolgrid $src/fort.30 $dst/; cp $src/$ml/* $dst/$ml/
  for f in $src/datfil/*; do b=$(basename $f); case $b in *_p[0-9]*.dat) ;; *.bz2|*.npz|begin*.dat|*orbclass.out) ln -sf $f $dst/datfil/$b ;; *) cp $f $dst/datfil/$b ;; esac; done
  $PY -c "from astropy.io import ascii; import numpy as np; t=ascii.read('$dst/$ml/orbit_weights.ecsv'); print(t.colnames); c='weights' if 'weights' in t.colnames else t.colnames[0]; np.savez('$PRIV/w.npz', w=np.asarray(t[c],float))"
  $PY -u $F/eval_weights.py $PRIV/config.yaml $MD $PRIV/w.npz w $PRIV/sets.npz
}
mk $W/dr4prod $W/dr4prod/config.yaml orblib_000_000/ml02.93/ $W/dr4prod/priv
mk $W/gprun $W/gprun/config_stage3.yaml orblib_007_005/ml02.93/ $W/gprun_priv
mkdir -p $W/dr4prod/plots
$PY -u $F/model_hists.py $W/dr4prod/priv/config_diag.yaml orblib_000_000/ml02.93 $W/dr4prod/plots/model_hists_dr4prod.npz
$PY -u $F/model_aniso.py $W/dr4prod/priv/config_diag.yaml orblib_000_000/ml02.93 $W/dr4prod/plots/model_aniso_dr4prod.npz
