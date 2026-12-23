#!/usr/bin/env bash
# Doc 24 tests A5/A6. libs: two independent libraries (44 cores, ~13 core-h) | fits: 4 noise-free own-mass refits, 2 at a time x 22 threads
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
source "$W/env.sh"
cd "$W/dr4std/imbh_diag/t4_injection"
case "${1:?libs|fits}" in
libs)  # same environment as run_bright_tracer.sh d3
  export PATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:$PATH
  export PYTHONPATH="$W/dynamite-prod:$W/dynamite_analysis-prod"
  export DYNAMITE_PM_FLOAT32=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
  export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=16
  unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY KMP_INIT_AT_FORK KMP_DUPLICATE_LIB_OK KMP_BLOCKTIME DYNAMITE_QGRID_LIGHT_ONLY || true
  T=a5_lib; [ "${A5B:-}" = 1 ] && T=a5_lib2; [ "${A5B:-}" = 2 ] && T=a5_lib3; [ "${A5B:-}" = 3 ] && T=a5_lib4; [ "${A5B:-}" = 4 ] && T=a5_lib5; [ "${A5B:-}" = 5 ] && T=a5_lib6; [ "${A5B:-}" = 6 ] && T=a5_lib7; [ "${A5B:-}" = 7 ] && T=a5_lib8; [ "${A5B:-}" = 8 ] && T=a5_lib9; [ "${A5B:-}" -ge 9 ] 2>/dev/null && T=a5_lib$((A5B + 1))
  [ -d $T/part0/NGC5139_output ] || python -u -W ignore a5_library.py setup
  python -u -W ignore a5_library.py run
  echo "=== A5 LIBS COMPLETE ==="
  ;;
fitb)  # A5b: one fit, 44 threads, ~200 GB
  bash run_relinked.sh 44 controlownC A_imbh_prod "$([ "$A5B" = 2 ] && echo null || echo imbh)"
  echo "=== A5B FIT COMPLETE ==="
  ;;
fits)
  FAIL=0
  for p in A_imbh_prod A_null_prod; do
    PIDS=()
    for m in imbh null; do bash run_relinked.sh 22 controlownB $p $m > logs/a5_${p}_$m.log 2>&1 & PIDS+=($!); done
    for q in "${PIDS[@]}"; do wait $q || FAIL=1; done
  done
  bash run_relinked.sh read | grep -E "controlown"
  echo "=== A5 FITS COMPLETE (fail=$FAIL) ==="
  exit $FAIL
  ;;
esac
