# Dump the dr4prod model's LVM LOSVD moments per aperture (read-only on the model; one rhs-only read, no solve).
# Copy dump_model_lvm.py to $F on the node first. Runtime ~ one model_hists.py pass (a few min), RAM ~ the orbit library
# read (tens of GB; node has >1 TB, check free first), 8 MKL threads. Output: dr4prod/plots/model_lvm_dr4prod.npz
set -e
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; F=$W/veldist/experiments/fitstat; PY=$W/../ENV_mkl/bin/python
export PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=8
P=$W/dr4prod/priv; MD=orblib_000_000/ml02.93
mkdir -p $W/dr4prod/plots
$PY -u $F/dump_model_lvm.py $P/config_diag.yaml $MD $P/NGC5139_output/models/$MD/orbit_weights.ecsv $W/dr4prod/plots/model_lvm_dr4prod.npz
