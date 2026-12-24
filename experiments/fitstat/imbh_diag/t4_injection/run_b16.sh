#!/usr/bin/env bash
# Doc 24, B16 on the observed data: run_b16.sh LIB:ROW ...  (two refits at a time x 22 threads)
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/t4_injection
FAIL=0
while [ $# -gt 0 ]; do
  PIDS=()
  for x in "${@:1:2}"; do bash run_relinked.sh 22 real "${x%:*}" "${x#*:}" > "logs/b16_${x%:*}_${x#*:}.log" 2>&1 & PIDS+=($!); done
  for q in "${PIDS[@]}"; do wait $q || FAIL=1; done
  shift $(( $# > 1 ? 2 : 1 ))
done
echo "=== B16 FITS COMPLETE (fail=$FAIL) ==="
exit $FAIL
