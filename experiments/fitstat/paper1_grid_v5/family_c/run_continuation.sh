#!/usr/bin/env bash
# Grid v5 family C continuation (doc 19 section 7): 6 branch-following sweeps of the phaseflow-limepy joint profile,
# each pinned to 2 cores (CORE0..CORE0+11), then the NS+sBH profile solve at every point, both variants.
# Usage (node): bash run_continuation.sh [CORE0]   outputs: cont/<tag>.npz, cont/<tag>.log, nodes_cont/<tag>/*.npz
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CORE0=${1:-144}
PYV=/nexus/posix0/MIA-astro-env/nneum/pesmith/phaseflow-limepy/.venv_jax/bin/python
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$HERE/cont"
core=$CORE0
pids=()
for spec in 9:up:A_up 9:down:A_down 10:up:B_up 10:down:B_down 16:up:C_up 16:down:C_down; do
  IFS=: read -r idx dir tag <<< "$spec"
  nice -n 19 taskset -c "$core-$((core + 1))" "$PYV" -u "$HERE/pf_continuation.py" --seed-idx "$idx" \
    --direction "$dir" --tag "$tag" > "$HERE/cont/$tag.log" 2>&1 &
  pids+=($!)
  core=$((core + 2))
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "[$(date -Is)] sweeps done (fail=$fail)"
for tag in A_up A_down B_up B_down C_up C_down; do
  [ -f "$HERE/cont/$tag.npz" ] || continue
  for v in base fsbh46; do
    nice -n 19 taskset -c "$CORE0-$((CORE0 + 1))" "$PYV" -u "$HERE/pf_solve_nodes.py" --variant "$v" \
      --xfile "cont/$tag.npz" --outdir "nodes_cont/$tag" >> "$HERE/cont/solve_nodes.log" 2>&1 || fail=1
  done
done
echo "[$(date -Is)] all done (fail=$fail)"
exit $fail
