#!/usr/bin/env bash
# 3-seed orbit-library noise (sigma_mc) measurement & forkserver+MF-WSEQP smoke test
# on the exact locked Grid v3 stack (G1_012_002, alpha_seg=0, ml=2.72, pack_v2_gg_floor, kl_lambda=0.50).
#
# Runs 3 independent seeds (42, 4242, 1337) with ml*(1 + {0, +1e-6, -1e-6}) in parallel:
#   - 64 cores default -> 21 cores x 3 = 63 cores (~18 min wall)
#   - 96 cores option  -> 28 cores x 3 = 84 cores (~12 min wall)
#
# Usage (main session ONLY, after astronodes precheck):
#   $W/launch.sh sigma_mc_v2_n12 "bash $W/dr4std/grid_v3/measure_sigma_mc_v2.sh [64|96]"
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/grid_v3
OUT=$D/sigma_mc_v2
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python

TOTAL_CORES="${1:-64}"
PER_SEED=$(( TOTAL_CORES / 3 ))
if (( PER_SEED > 28 )); then PER_SEED=28; fi
if (( PER_SEED < 1 )); then PER_SEED=1; fi

export PYTHONPATH="$W/dynamite-prod:$W/dynamite_analysis-prod"
export DYNAMITE_PM_FLOAT32=1
export MKL_ENABLE_INSTRUCTIONS=AVX512_E4
export MKL_THREADING_LAYER=GNU
export GOMP_SPINCOUNT=0
export OMP_WAIT_POLICY=PASSIVE
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY KMP_INIT_AT_FORK KMP_DUPLICATE_LIB_OK KMP_BLOCKTIME || true

# Verify Grid v3 config & checkout gate before launching the 3-seed smoke test
"$PY" "$D/check_grid_v3_gate.py" --config "$D/config_draft.yaml" --dynamite-dir "$W/dynamite-prod" --check-env

if pgrep -u "$USER" -f "[o]rblib_new_mirror" >/dev/null; then
  echo "refusing: another orblib job runs on $(hostname)"
  exit 3
fi

mkdir -p "$OUT"
echo "Launching 3-seed sigma_mc_v2 on $(hostname): total_cores=${TOTAL_CORES}, per_seed=${PER_SEED} (seeds=42,4242,1337)"

"$PY" -u "$D/measure_sigma_mc_v2.py" --run-one --seed 42   --perturb 0.0   --cores "$PER_SEED" > "$OUT/seed_42.log"   2>&1 & P1=$!
"$PY" -u "$D/measure_sigma_mc_v2.py" --run-one --seed 4242 --perturb=1e-6  --cores "$PER_SEED" > "$OUT/seed_4242.log" 2>&1 & P2=$!
"$PY" -u "$D/measure_sigma_mc_v2.py" --run-one --seed 1337 --perturb=-1e-6 --cores "$PER_SEED" > "$OUT/seed_1337.log" 2>&1 & P3=$!

FAIL=0
wait "$P1" || FAIL=1
wait "$P2" || FAIL=1
wait "$P3" || FAIL=1
if (( FAIL != 0 )); then
  echo "ERROR: one or more seed runs failed; inspect $OUT/seed_*.log"
  exit 1
fi

"$PY" -u "$D/measure_sigma_mc_v2.py" --summarize --seeds 42,4242,1337
