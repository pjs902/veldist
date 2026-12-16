set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; G=$W/gprun; T=$W/gptest
[ -e $T ] && { echo "exists $T"; exit 1; }
cp -a $G $T
sed -i -e "s|$G/NGC5139_output/|$T/NGC5139_output/|" -e 's|^\( *\)n_max_iter: 2$|\1n_max_iter: 0|' $T/config.yaml
grep -q "output_directory: \"$T/NGC5139_output/\"" $T/config.yaml && grep -q "n_max_iter: 0$" $T/config.yaml
rm $T/NGC5139_output/models/orblib_001_001/ml02.96/orbit_weights.ecsv
$W/../ENV_mkl/bin/python - $T/NGC5139_output/all_models.ecsv <<'PY'
import sys, numpy as np
from astropy.table import Table
t=Table.read(sys.argv[1]); i=[k for k,d in enumerate(t["directory"]) if str(d).strip("/")=="orblib_001_001/ml02.96"][0]
t["weights_done"][i]=t["all_done"][i]=False; t["kinchi2"][i]=t["chi2"][i]=np.nan
t.write(sys.argv[1],format="ascii.ecsv",overwrite=True); print("reset row",i)
PY
cd $T && MKL_NUM_THREADS=16 PYTHONPATH=$W/dynamite-6aa90a7 $W/../ENV_mkl/bin/python $W/veldist/experiments/fitstat/gp_run.py config.yaml
$W/../ENV_mkl/bin/python -c "
from astropy.table import Table; t=Table.read('$T/NGC5139_output/all_models.ecsv')
r=[x for x in t if str(x['directory']).strip('/')=='orblib_001_001/ml02.96'][0]; print('TEST kinchi2', r['kinchi2'], 'expect 14688.96', 'rows', len(t))"
