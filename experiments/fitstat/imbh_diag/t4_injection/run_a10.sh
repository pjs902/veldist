#!/usr/bin/env bash
# Doc 24. run_a10.sh ext: A10, point against the same mass widened | run_a10.sh rival: A12, against clusters that bind the fast stars
# Two libraries (44 cores, ~13 core-h), two noise-free fits (2 x 22 threads, ~160 GB), stray-star scan
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/t4_injection
case "${1:?ext|rival}" in
ext) B=3; MODE=asiownE; MODELS="ext2 ext7" ;;
rival) B=4; MODE=asiownF; MODELS="riv2 riv4" ;;
esac
A5B=$B bash run_a5.sh libs || exit 1
PIDS=(); FAIL=0
for m in $MODELS; do bash run_relinked.sh 22 $MODE A_imbh_prod $m > "logs/a10_$m.log" 2>&1 & PIDS+=($!); done
for q in "${PIDS[@]}"; do wait $q || FAIL=1; done
for m in $MODELS; do grep -hE "HST Q|^$MODE" logs/a10_$m.log; done
[ $FAIL = 0 ] && { bash run_relinked.sh stray $1 || FAIL=1; }
echo "=== A10 $1 COMPLETE (fail=$FAIL) ==="
exit $FAIL
