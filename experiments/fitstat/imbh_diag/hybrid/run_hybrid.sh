#!/usr/bin/env bash
# Hybrid central likelihood on the Test-2 (decoupled_sbh) libraries; doc 17.
#   pack      : calibrate f_bad (catalogue read + fit) and build central_prod7_qa.npz       (1 proc, ~6 min, <16 GB)
#   smoke     : fin1 M_BH = 100 and 4.5e4, f_bad = model, selected                        (2 procs x 16 threads)
#   test2     : all 16 libraries, f_bad = model, selected                                  (4 procs x 16 threads)
#   sens F    : family F (0, 0p5, 1, 2), 4 M_BH x f_bad {model, model*0.3, model*3, 0.01, 0.03}
#               x {selected, minus_haeberle}                                               (4 procs x 16 threads)
# Production env as decoupled_sbh/run_decoupled.sh. Outputs: out_qa/, out_qa_sens/ (out/ = the old strict-cut smoke).
set -uo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/imbh_diag/hybrid
T2=$W/dr4std/imbh_diag/decoupled_sbh
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
PACK=$D/central_prod7_qa.npz
cd "$D"
if [ "${1:-}" = pack ]; then
  export PYTHONPATH="$D:$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$W/dr4std/imbh_diag/t3_pack_nomember:$W/dr4std/imbh_diag/core_tail"
  export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  "$PY" -W ignore calibrate_fbad.py prepare && "$PY" -W ignore calibrate_fbad.py > fbad_calib.log && \
    "$PY" -W ignore build_central_pack.py --layout prod7 --out "$PACK"
  exit $?
fi
export PYTHONPATH="$D:$W/dynamite-prod:$W/dynamite_analysis-prod"
export DYNAMITE_PM_FLOAT32=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1
unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY DYNAMITE_QGRID_LIGHT_ONLY || true
one() {  # outdir tag row fbad sets
  local od=$1 tag=$2 row=$3 fb=$4 sets=$5
  mkdir -p "$D/$od"
  OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 "$PY" -u hybrid_solve.py --config "$T2/config_fin$tag.yaml" \
    --model-dir "$T2/out_fin$tag/models/orblib_000_00$row/ml02.45" --row "$row" --pack "$PACK" \
    --fbad "$fb" --star-sets "$sets" --threads 16 --out-json "$D/$od/fin${tag}_row${row}.json" \
    > "$D/$od/fin${tag}_row${row}.log" 2>&1
}
throttle() { while [ "$(jobs -rp | wc -l)" -ge 4 ]; do sleep 20; done; }
case "${1:-smoke}" in
  smoke) one out_qa 1 0 model selected & one out_qa 1 3 model selected & wait; OD=out_qa ;;
  test2)
    for tag in 0 0p5 1 2; do for row in 0 1 2 3; do throttle; one out_qa $tag $row model selected & done; done
    wait; OD=out_qa ;;
  member)  # Haeberle stars as confirmed members (HB26): pack with f_infl=f_cat=0 for them, C_s=0; families given as args
    PACK=$D/central_prod7_qa_hbm.npz
    for tag in "${@:2}"; do for row in 0 1 2 3; do throttle; one out_qa_hbm $tag $row model haeberle_member & done; done
    wait; OD=out_qa_hbm ;;
  hbmpack)
    export PYTHONPATH="$D:$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$W/dr4std/imbh_diag/t3_pack_nomember:$W/dr4std/imbh_diag/core_tail"
    export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
    "$PY" -W ignore build_central_pack.py --layout prod7 --haeberle-member --out $D/central_prod7_qa_hbm.npz; exit $? ;;
  sens)
    tag=${2:?family}
    for row in 0 1 2 3; do one out_qa_sens $tag $row model,model*0.3,model*3,0.01,0.03 selected,minus_haeberle & done
    wait; OD=out_qa_sens ;;
esac
"$PY" read_hybrid.py "$OD" "$(basename "$PACK")" | tee "$D/$OD/summary.txt"
