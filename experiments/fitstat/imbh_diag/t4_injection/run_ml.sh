#!/usr/bin/env bash
# Doc 25, R1-6: noise-free truths fitted at several M/L: run_ml.sh TRUTH=LIB:ROW ...  (two refits at a time x 22 threads)
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/t4_injection
FAIL=0
while [ $# -gt 0 ]; do
  PIDS=()
  for x in "${@:1:2}"; do t=${x%%=*}; m=${x#*=}; bash run_relinked.sh 22 asiown "A_${t}_prod" "$m" > "logs/ml_${t}_${m/:/_}.log" 2>&1 & PIDS+=($!); done
  for q in "${PIDS[@]}"; do wait $q || FAIL=1; done
  shift $(( $# > 1 ? 2 : 1 ))
done
echo "=== R1-6 FITS COMPLETE (fail=$FAIL) ==="
exit $FAIL
