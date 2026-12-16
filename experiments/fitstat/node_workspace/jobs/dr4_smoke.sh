# $W/jobs job body (run via launch.sh; env.sh already sourced, nice 19). TINY orblib: tests the orblib build + datfil for all
# four kinematic sets (incl. the 69-bin DR4 Gaia pack) + one weight solve. Not science (mass fit will be poor).
export PYTHONPATH=$W/dynamite-fitstat MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
cd $W/dr4/smoke || exit 1
$W/../ENV_mkl/bin/python -u $W/dr4/run_production.py $W/dr4/NGC5139_config_addback_dr4_smoke_node.yaml --fresh
