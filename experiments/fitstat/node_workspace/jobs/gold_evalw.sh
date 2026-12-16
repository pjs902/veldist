#!/bin/bash
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=$W/veldist/experiments/fitstat; PY=$W/../ENV_mkl/bin/python; Gd=$W/stretch/gold
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
cd $Gd
$PY -c "import numpy as np; np.savez('$Gd/w_both.npz', wg=np.load('$Gd/result.npz')['w_new'], ws=np.load('$W/stretch/ml2.76/result.npz')['w_new'])"
for k in wg ws; do nice -n 19 $PY -u $F/eval_weights.py $Gd/config.yaml orblib_007_012/ml02.76/ $Gd/w_both.npz $k $Gd/sets_$k.npz; done
$PY -c "
import numpy as np
a=np.load('$Gd/sets_wg.npz',allow_pickle=True); b=np.load('$Gd/sets_ws.npz',allow_pickle=True)
for k in a.files:
    if np.size(a[k])<20: print(k, 'gold w', np.round(a[k],2), 'stretch w', np.round(b[k],2))
"
echo EVDONE