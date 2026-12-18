#!/usr/bin/env bash
# Option-B mass-segregation A/B test (18 models: 2 anchors x 3 alpha x 3 ml) on locked stack.
# Locked stack: $W/dynamite-prod (>= e17a5cf), $W/dynamite_analysis-prod (14d36ef), DPRKN8,
#   fix1b (shell_plus_outer_polar), mf_wseqp, reuse_orblib_across_ml=false, DYNAMITE_PM_FLOAT32=1, pack_v2_gg_floor.
# Usage (main session ONLY, after atomic swap dynamite-prod-v2 -> dynamite-prod & Wave 3 lambda_rec):
#   $W/launch.sh optb_ab_n12 "bash $W/dr4std/option_b_ab/run_option_b_ab.sh --kl-lambda <LAMBDA_REC> [--total-cores 64]"
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/option_b_ab

export PYTHONPATH="$W/dynamite-prod:$W/dynamite_analysis-prod"
export DYNAMITE_PM_FLOAT32=1
export MKL_ENABLE_INSTRUCTIONS=AVX512_E4
export MKL_THREADING_LAYER=GNU
export GOMP_SPINCOUNT=0
export OMP_WAIT_POLICY=PASSIVE
# CRITICAL: export OMP_PROC_BIND=false (NEVER unset!) because adelie/__init__.py:19 calls
# os.environ.setdefault("OMP_PROC_BIND", "TRUE") when unset, pinning all 64 libgomp-linked
# orblib_new_mirror processes to CPU Core 0. Keep parent OMP_NUM_THREADS=1 (PooledModelIterator
# sets ic_threads for IC prep and MKL_NUM_THREADS=16 inside _init_weight_worker for NNLS).
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY KMP_INIT_AT_FORK KMP_DUPLICATE_LIB_OK KMP_BLOCKTIME || true

if pgrep -u "$USER" -f "[o]rblib_new_mirror" >/dev/null; then
  echo "refusing: another orblib job runs on $(hostname)"
  exit 3
fi

mkdir -p "$D"
( while true; do echo "$(date +%FT%T) $(free -g | awk 'NR==2{print "used_GB="$3" avail_GB="$7}')"; sleep 60; done ) >> "$D/mem.log" &
MEM=$!
trap 'kill $MEM 2>/dev/null || true' EXIT

/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u "$D/run_option_b_ab.py" --run "$@"
