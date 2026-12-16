# $W/jobs job body: full addback_dr4 run (one fixed model, nE 20/nI2 9/nI3 8 = the 4320-orbit fine library of addback_fine).
# Resumes by default (run_production.py without --fresh). Launch ONLY after job_smoke exit 0.
export PYTHONPATH=$W/dynamite-fitstat MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
cd $W/dr4/full || exit 1
$W/../ENV_mkl/bin/python -u $W/dr4/run_production.py $W/dr4/NGC5139_config_addback_dr4_node.yaml
