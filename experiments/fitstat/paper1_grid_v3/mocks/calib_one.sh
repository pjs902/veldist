#!/bin/bash
# Mock calibration campaign: truth TRUTH_NPZ, seeds given as args. Refits cored spine + CMC ridge on each mock.
set -e
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact/mocks_dev
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 DYNAMITE_PM_FLOAT32=1 DYNAMITE_QGRID_LIGHT_ONLY=1 DYNAMITE_INTEGRATOR=dprkn8 MKL_THREADING_LAYER=GNU OMP_PROC_BIND=false GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE PATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:$PATH
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
TAG=$1; TRUTH=$2; SEED=$3
CORED=w3c_sp_bh00100,w3c_sp_bh03000,w3c_sp_bh10000,w3c_sp_bh14000,w3c_sp_bh18000,w3c_sp_bh22000,w3c_sp_bh26000,w3c_sp_bh32000
CMC=w5bk_r10_m55_ml220_bh11000,w5k_r10_m55_ml220_bh14000,w5k_r10_m55_ml220_bh17000,w5k_r10_m55_ml220_bh20000
S=$(printf %03d $SEED)
PACK=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact/mocks_dev/packs/${TAG}_s$S
[ -d $PACK ] || $PY -u make_mock_pack.py --h-npz $TRUTH --seed $SEED --out $PACK
$PY -u run_mock_refit.py --mock-pack $PACK --name ${TAG}_s${S}_cored --config /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact/config_v4_cored.yaml --model-root /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact/cored_output/models --spec-file /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact/mocks_dev/spec_calib.json --ids $CORED --workdir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact/mocks_dev/refits --solve-threads 16 --max-sqp-iter 150 --gap-tol 0.05 --run
$PY -u run_mock_refit.py --mock-pack $PACK --name ${TAG}_s${S}_cmc --config /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact/config_v4_compact.yaml --model-root /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact/compact_output/models --spec-file /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact/mocks_dev/spec_calib.json --ids $CMC --workdir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v4_exact/mocks_dev/refits --solve-threads 16 --max-sqp-iter 150 --gap-tol 0.05 --run
echo "MOCKDONE $TAG $SEED"
