#!/usr/bin/env bash
# Gated Grid v3 launcher (252 models = 21 batches of 12 on 64 cores).
# Refuses to start unless check_grid_v3_gate.py prints GATE-PASS.
# Usage (main session ONLY, after astronodes precheck):
#   $W/launch.sh grid_v3_n12 "bash $W/dr4std/grid_v3/run_grid_v3.sh [--sigma-mc 250] [--allow-resume]"
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/grid_v3
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python

GATE_ARGS=()
DRIVER_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--allow-resume" || "$arg" == "--allow-dirty" || "$arg" == "--allow-no-manifest" ]]; then
    GATE_ARGS+=("$arg")
  else
    DRIVER_ARGS+=("$arg")
  fi
done

"$PY" "$D/check_grid_v3_gate.py" --config "$D/config_draft.yaml" --dynamite-dir "$W/dynamite-prod" "${GATE_ARGS[@]}"

export PYTHONPATH=$W/dynamite-prod
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
unset KMP_AFFINITY OMP_PROC_BIND GOMP_CPU_AFFINITY KMP_INIT_AT_FORK KMP_DUPLICATE_LIB_OK KMP_BLOCKTIME GOMP_SPINCOUNT || true

if pgrep -u "$USER" -f "[o]rblib_new_mirror" >/dev/null; then
  echo "refusing: another orblib job runs on $(hostname)"
  exit 3
fi

mkdir -p "$D/NGC5139_output"
( while true; do echo "$(date +%FT%T) $(free -g | awk 'NR==2{print "used_GB="$3" avail_GB="$7}')"; sleep 60; done ) >> "$D/mem.log" &
MEM=$!
trap 'kill $MEM 2>/dev/null || true' EXIT

cd "$D"
"$PY" -u "$D/grid_v3_driver.py" --config "$D/config_draft.yaml" "${DRIVER_ARGS[@]}"
