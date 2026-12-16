#!/bin/bash
# Cross-weight check (docs/ml-reuse-investigation.md 2026-12-05): stretched library at the gold weights and gold library at the
# stretched weights. Gold is a velocity-scaled copy of s1 (begin.dat v x0.96481, periods /0.96481), so per-orbit histograms should agree.
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; LOG=$W/logs/xweights.log; F=$W/veldist/experiments/fitstat; PY=$W/../ENV_mkl/bin/python
[ -e "$LOG" ] && { echo "exists $LOG"; exit 3; }
{
echo "[$(date +%FT%T)] start"
set -euo pipefail
export XW=1 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 PYTHONPATH=$W/dynamite-6aa90a7
S=$W/stretch/ml2.76; Gd=$W/stretch/gold
$PY -c "
import numpy as np
s=dict(np.load('$S/result.npz',allow_pickle=True)); g=dict(np.load('$Gd/result.npz',allow_pickle=True))
ws, wg = s['w_new'].copy(), g['w_new'].copy(); assert ws.shape == wg.shape
s['w_new']=wg; np.savez('$S/result_wgold.npz', **s); g['w_new']=ws; np.savez('$Gd/result_wstretch.npz', **g)
print('dirs', s['directory'], g['directory'])"
SD=$($PY -c "import numpy as np;print(np.load('$S/result.npz',allow_pickle=True)['directory'])")
GD=$($PY -c "import numpy as np;print(np.load('$Gd/result.npz',allow_pickle=True)['directory'])")
cd $S; nice -n 19 $PY -u $F/ml_stretch_exact.py $S/config.yaml $SD $S/result_wgold.npz $S/exact_wgold.npz
cd $Gd; nice -n 19 $PY -u $F/ml_stretch_exact.py $Gd/config.yaml $GD $Gd/result_wstretch.npz $Gd/exact_wstretch.npz
for pair in "exact.npz exact.npz" "exact_wgold.npz exact.npz" "exact.npz exact_wstretch.npz"; do echo "== stretch/gold exact files: $pair"
  $PY -u $F/ml_stretch_stardiff.py $S $Gd $W/stretch/xw_$(echo $pair | tr ' ' '_').npz $pair; done
echo "[$(date +%FT%T)] exit 0"; echo 0 > $W/logs/xweights.exit
} 2>&1 | tee -a $LOG
