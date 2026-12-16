set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto
tot=$($PY -c "import json;print(json.load(open('$P/cache_005_s4243b/meta.json'))['sum_w'])")
tot8=$($PY -c "import json;print(json.load(open('$P/cache_008_s4243/meta.json'))['sum_w'])")
echo totals $tot $tot8
# 1. rescale check: F at w*total/sum(w) vs F(w), per part
$PY $P/rescale.py $P/dx_005_outer0.npz $P/dx_005_outer0_resc.npz $tot
$PY $P/rescale.py $P/dx_008_outer0.npz $P/dx_008_outer0_resc.npz $tot8
$PY -u $P/direct_exact.py eval $P/cache_005_s4243b us $P/dx_005_outer0_resc.npz --threads 8
$PY -u $P/direct_exact.py eval $P/cache_008_s4243 us $P/dx_008_outer0_resc.npz --threads 8
