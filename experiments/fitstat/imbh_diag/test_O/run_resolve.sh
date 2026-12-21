#!/usr/bin/env bash
# Test O part 3: re-solve weights on the existing libraries with ridge_kl_lambda 0 and 2 (baseline 0.5). Weights only
# (no orbit integration): ~60 s load + ~75 s solve per model at 38 cores in the original runs. 4 configs, run two at a time
# with the original per-process budget would need 76 cores; here ncpus_weights=2 x ncpus=4 as in the configs. UNTESTED end to end.
set -uo pipefail
T=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/test_O
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
export PYTHONPATH="$W/dynamite-prod:$W/dynamite_analysis-prod" DYNAMITE_PM_FLOAT32=1
export MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU GOMP_SPINCUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
unset DYNAMITE_QGRID_LIGHT_ONLY || true
cd "$T"
for lam in 0.0 2.0; do
  for tag in 0 1; do
    "$PY" -u resolve_driver.py config_resolve_lam${lam}_fin${tag}.yaml > resolve_lam${lam}_fin${tag}.log 2>&1 &
    sleep 20
  done
  wait
done
tail -n 6 resolve_lam*.log
