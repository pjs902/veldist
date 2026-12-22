#!/usr/bin/env bash
# Doc 24 test A7: 4 noise-free own-mass fits with density-shifted mass targets, one at a time (THREADS cores, ~80 GB)
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/t4_injection
FAIL=0
for p in A_imbh_prod A_null_prod; do for m in imbh null; do bash run_relinked.sh "${1:?threads}" controlownD $p $m || FAIL=1; done; done
bash run_relinked.sh read | grep controlown
echo "=== A7 COMPLETE (fail=$FAIL) ==="
exit $FAIL
