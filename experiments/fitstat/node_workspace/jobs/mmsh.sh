set -euo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; S=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/split
# matched-M/L pair, sharpened step (mm10/mm32 ran capture + unsharpened solves; their own sharpened step lacks --fallback)
while [ ! -e /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/logs/mm10.exit ] || [ ! -e /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/logs/mm32.exit ]; do sleep 60; done
ls $P/dx_m10_ml288_c.npz $P/dx_m32_ml288_c.npz
$PY -u $P/direct_exact.py fallback $P/fb_ml288.npz sharp $P/cache_m10_ml288 $P/cache_m32_ml288
FB="--fallback $P/fb_ml288.npz --fallback-rows us"
for n in m10_ml288 m32_ml288; do
  $PY -u $P/direct_exact.py solve $P/cache_$n sharp $P/dx_${n}_c.npz $P/sharp_$n.npz --threads 6 --newton-tol 1 --start-gap 20000 $FB --split $S/${n}_dxs_p1.npz &
done
wait
