set -uo pipefail
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto
for m in 005:orblib_007_005_seed4243b:cache_005_s4243b 008:orblib_007_008_seed4243:cache_008_s4243; do
  IFS=: read tag dir cache <<< "$m"
  for k in 1 2 3 4; do echo "== $tag pass $k"; $PY -u $P/direct_exact.py eval $P/$cache us /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/$dir/w_us0_p$k.npz --threads 8 2>&1 | grep -E '^F |sum\(w\)' | cut -c1-300; done
  echo "== $tag direct L-BFGS"; $PY -u $P/direct_exact.py eval $P/$cache us $P/dx_${tag}_c.npz --threads 8 2>&1 | grep -E '^F ' | cut -c1-300
done
