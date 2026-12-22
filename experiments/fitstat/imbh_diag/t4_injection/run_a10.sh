#!/usr/bin/env bash
# Doc 24 test A10: point against extended central mass. Two libraries (44 cores, ~13 core-h), two noise-free fits (2 x 22 threads, ~160 GB), stray-star scan
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/t4_injection
A5B=3 bash run_a5.sh libs || exit 1
PIDS=(); FAIL=0
for m in ext2 ext7; do bash run_relinked.sh 22 asiownE A_imbh_prod $m > "logs/a10_$m.log" 2>&1 & PIDS+=($!); done
for q in "${PIDS[@]}"; do wait $q || FAIL=1; done
grep -hE "HST Q|asiownE" logs/a10_ext*.log
[ $FAIL = 0 ] && { bash run_relinked.sh stray ext || FAIL=1; }
echo "=== A10 COMPLETE (fail=$FAIL) ==="
exit $FAIL
