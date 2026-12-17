#!/usr/bin/env bash
ulimit -s unlimited  # legacy probe builds a 640x64x64 table on the stack
# T2: force-accuracy probe, legacy vs production, on one production potential.
# Usage: run_t2.sh [MODEL_DIR]   (default: best dr4std/grid model orblib_012_002)
# Each probe builds its own interpolation table in t2/<code>/, which T1 then reuses.
set -euo pipefail
D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/orbit_potential
M=${1:-/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/models/orblib_012_002}
for code in legacy turbo; do
  T=$D/t2/$code; mkdir -p "$T/infil"
  cp "$M/infil/parameters_pot.in" "$T/infil/"
  ( cd "$T" && SECONDS=0; echo infil/parameters_pot.in | "$D/build_$code/probe_force" > probe.out 2>&1; echo "elapsed_s $SECONDS" > probe.time )
  grep -E "Max relative|Mean relative|stratified|harmonic" "$T/probe.out" || true
  cat "$T/probe.time"
done
python3 $D/summarise_t2.py | tee $D/t2/summary.txt
