#!/usr/bin/env bash
# Build legacy (6aa90a7 sources) and production (e7596e8, dynamite-turbo) copies:
#   build_<code>/orblib_new_mirror  -- patched with patch_audit.py (phase lock + energy log)
#   build_<code>/probe_force        -- force probe (unpatched module sources)
# Compiler flags are taken from each tree's own Makefile (FAST=TRUE). ~3 min, 1 core.
set -euo pipefail
D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/orbit_potential
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
declare -A SRC=([legacy]=$W/dynamite-6aa90a7/legacy_fortran [turbo]=$W/dynamite-turbo/legacy_fortran)
for code in legacy turbo; do
  B=$D/build_$code
  rm -rf "$B"; mkdir -p "$B/sub"
  s=${SRC[$code]}
  cp "$s"/*.f90 "$s"/*.f "$s"/Makefile "$B"/
  cp "$s"/sub/*.f "$s"/sub/*.f90 "$B"/sub/
  # GCC 11.5 on the nodes has no isl: the legacy Makefile's -ftree-loop-linear (Graphite) is a hard error there.
  # Dropping it is semantics-neutral (Graphite would only reorder loops). Recorded in FLAGS.
  sed -i 's/-ftree-loop-linear//' "$B/Makefile"
  git -C "$s" rev-parse HEAD > "$B/SOURCE_COMMIT"; git -C "$s" status --short -- . > "$B/SOURCE_DIRTY" || true
  FLAGS=$(cd "$B" && make -s -n orblib_new_mirror | grep -m1 -o '\-ffast-math.*-std=legacy')
  echo "$code flags: $FLAGS" | tee "$B/FLAGS"
  ( cd "$B" && gfortran $FLAGS -fexternal-blas -o probe_force ran1_nr.f sub/numeric_kinds_f.f90 sub/dqxgs.f \
        sub/ellipint.f90 iniparam_f.f90 triaxpotent.f90 dmpotent.f90 interpolpotent.f90 sub/specfunc_beta.f90 \
        $D/probe_force.f90 > build_probe.log 2>&1 ) || { cat "$B/build_probe.log"; exit 1; }
  python3 $D/patch_audit.py "$B/orblib_f_new_mirror.f90"
  ( cd "$B" && rm -f *.o *.mod && make orblib_new_mirror > build_orblib.log 2>&1 ) || { tail -40 "$B/build_orblib.log"; exit 1; }
  ls -la "$B/orblib_new_mirror" "$B/probe_force"
done
echo BUILD_OK
