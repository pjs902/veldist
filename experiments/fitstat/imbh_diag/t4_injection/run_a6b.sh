#!/usr/bin/env bash
# Doc 24 test A6b: noise-free full-covariance fits. run_a6b.sh MODE (asiownB | asiown): 4 fits, 2 at a time x 22 threads, ~160 GB
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/t4_injection
FAIL=0
for p in A_imbh_prod A_null_prod; do
  PIDS=()
  for m in imbh null; do bash run_relinked.sh 22 "${1:?mode}" $p $m > "logs/$1_${p}_$m.log" 2>&1 & PIDS+=($!); done
  for q in "${PIDS[@]}"; do wait $q || FAIL=1; done
  grep -h "HST Q" logs/$1_${p}_*.log
done
bash run_relinked.sh read | grep "$1 "
echo "=== A6B $1 COMPLETE (fail=$FAIL) ==="
exit $FAIL
