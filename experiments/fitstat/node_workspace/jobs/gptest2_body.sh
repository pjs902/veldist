set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; T=$W/gptest
cd $T && MKL_NUM_THREADS=16 PYTHONPATH=$W/dynamite-6aa90a7 $W/../ENV_mkl/bin/python $W/veldist/experiments/fitstat/gp_run.py config.yaml
$W/../ENV_mkl/bin/python -c "
from astropy.table import Table; t=Table.read('$T/NGC5139_output/all_models.ecsv')
r=[x for x in t if str(x['directory']).strip('/')=='orblib_001_001/ml02.96'][0]; print('TEST kinchi2', r['kinchi2'], 'expect 14688.96', 'rows', len(t))"
