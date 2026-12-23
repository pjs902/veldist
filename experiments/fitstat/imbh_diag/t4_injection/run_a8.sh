#!/usr/bin/env bash
# Doc 24. run_a8.sh split: radial split of the solved A1 fits (REDO, 4 at a time x 8 threads) | run_a8.sh fits: A8, 8 fits, 2 at a time x 22 threads, ~160 GB
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/t4_injection
case "${1:?split|fits|stray|bright|eta|eta2|mass}" in
split) M=wseqpown; T=8; export REDO=1; GROUPS_=("G_imbh_s0 G_imbh_s1" "G_null_s0 G_null_s1") ;;
fits) M=wseqpownB; T=22; GROUPS_=(G_imbh_s0 G_null_s0 G_imbh_s1 G_null_s1) ;;
eta|eta2) M=$1ownB; T=22; GROUPS_=("G_$2_s0" "G_$2_s1") ;;  # B5: run_a8.sh eta imbh|null, then eta2
bright) M=asiownG; T=22; GROUPS_=(A_imbh_prod A_null_prod) ;;  # B1
mass) M=asiownH; T=22; GROUPS_=(A_null_prod A_imbh_prod) ;;  # B7
stray) M=strayownB; T=22; GROUPS_=(G_imbh_s0 G_null_s0 G_imbh_s1 G_null_s1) ;;  # A13
esac
FAIL=0
if [ "$1" = cored ]; then  # B15: run_a8.sh cored TRUTH [TRUTH ...]
  for g in "${@:2}"; do g=A_${g}_prod; for ms in "c00 c15" "c27 c39" "c55 c75"; do
    PIDS=()
    for m in $ms; do bash run_relinked.sh 22 asiownJ $g $m > "logs/a8_cored_${g}_$m.log" 2>&1 & PIDS+=($!); done
    for q in "${PIDS[@]}"; do wait $q || FAIL=1; done
  done; done
  echo "=== A8 cored COMPLETE (fail=$FAIL) ==="
  exit $FAIL
fi
if [ "$1" = off ]; then  # B9, B14: run_a8.sh off TRUTH [TRUTH ...]
  for g in "${@:2}"; do g=A_${g}_prod; for ms in "asiownB:imbh asiownB:null" "asiownH:m15 asiownH:m27" "asiownH:m55 asiownH:m75"; do
    PIDS=()
    for x in $ms; do bash run_relinked.sh 22 "${x%:*}" $g "${x#*:}" > "logs/a8_off_${g}_${x#*:}.log" 2>&1 & PIDS+=($!); done
    for q in "${PIDS[@]}"; do wait $q || FAIL=1; done
  done; done
  echo "=== A8 off COMPLETE (fail=$FAIL) ==="
  exit $FAIL
fi
PAIRS=("imbh null"); [ "$1" = mass ] && PAIRS=("m15 m27" "m55 m75")
for g in "${GROUPS_[@]}"; do for ms in "${PAIRS[@]}"; do
  PIDS=()
  for p in $g; do for m in $ms; do bash run_relinked.sh $T $M $p $m > "logs/a8_$1_${p}_$m.log" 2>&1 & PIDS+=($!); done; done
  for q in "${PIDS[@]}"; do wait $q || FAIL=1; done
done; done
bash run_relinked.sh read | grep "$M " || true
echo "=== A8 $1 COMPLETE (fail=$FAIL) ==="
exit $FAIL
