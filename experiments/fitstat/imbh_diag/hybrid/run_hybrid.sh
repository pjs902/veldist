#!/usr/bin/env bash
# Hybrid central likelihood, first test on the Test-2 (decoupled_sbh) libraries; doc 17.
#   smoke : fin1 M_BH = 100 and 4.5e4 (rows 0, 3), f_bad = 0.01, selected stars        (2 procs x 16 threads)
#   test2 : all 16 libraries, f_bad = 0.01, selected                                   (4 procs x 16 threads)
#   sens F: family F (0, 0p5, 1, 2), 4 M_BH x f_bad {0.003, 0.01, 0.03} x {selected, plus_haeberle} (4 x 16)
# Production env as decoupled_sbh/run_decoupled.sh. Nothing existing is written: outputs go to $D/out/.
set -uo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/imbh_diag/hybrid
T2=$W/dr4std/imbh_diag/decoupled_sbh
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
export PYTHONPATH="$D:$W/dynamite-prod:$W/dynamite_analysis-prod"
export DYNAMITE_PM_FLOAT32=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1
unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY DYNAMITE_QGRID_LIGHT_ONLY || true
mkdir -p "$D/out"
cd "$D"
one() {  # tag row fbad sets
  local tag=$1 row=$2 fb=$3 sets=$4
  OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 "$PY" -u hybrid_solve.py --config "$T2/config_fin$tag.yaml" \
    --model-dir "$T2/out_fin$tag/models/orblib_000_00$row/ml02.45" --row "$row" --pack "$D/central_prod7.npz" \
    --fbad "$fb" --star-sets "$sets" --threads 16 --out-json "$D/out/fin${tag}_row${row}.json" \
    > "$D/out/fin${tag}_row${row}.log" 2>&1
}
case "${1:-smoke}" in
  smoke)
    one 1 0 0.01 selected & one 1 3 0.01 selected & wait ;;
  test2)
    jobs_=(); for tag in 0 0p5 1 2; do for row in 0 1 2 3; do jobs_+=("$tag $row"); done; done
    for j in "${jobs_[@]}"; do
      while [ "$(jobs -rp | wc -l)" -ge 4 ]; do sleep 20; done
      one $j 0.01 selected &
    done
    wait ;;
  sens)
    tag=${2:?family}; mkdir -p "$D/out_sens"
    for row in 0 1 2 3; do
      OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 "$PY" -u hybrid_solve.py --config "$T2/config_fin$tag.yaml" \
        --model-dir "$T2/out_fin$tag/models/orblib_000_00$row/ml02.45" --row "$row" --pack "$D/central_prod7.npz" \
        --fbad 0.003,0.01,0.03 --star-sets selected,plus_haeberle --threads 16 \
        --out-json "$D/out_sens/fin${tag}_row${row}.json" > "$D/out_sens/fin${tag}_row${row}.log" 2>&1 &
    done
    wait; "$PY" read_hybrid.py out_sens | tee "$D/out_sens/summary.txt"; exit 0 ;;
esac
"$PY" read_hybrid.py | tee "$D/out/summary.txt"
