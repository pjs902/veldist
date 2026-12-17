#!/usr/bin/env bash
# T1x builds (audit follow-up, 2026-12-16). Hybrids swap ONLY the potential modules:
#   build_h1 = legacy integrator/histograms (phase-lock patched) + production interpolpotent.f90/dmpotent.f90
#   build_h2 = production integrator/histograms (phase-lock patched) + legacy interpolpotent.f90/dmpotent.f90
# Interfaces checked: both orblib versions use only ip_setup/ip_setup_bar/ip_accel/ip_potent(/ip_stop), all public in both.
# ~3-5 min, 1 core.
set -euo pipefail
D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/orbit_potential
for pair in "h1 legacy turbo" "h2 turbo legacy"; do
  set -- $pair; B=$D/build_$1
  rm -rf "$B"; mkdir -p "$B"
  cp -r $D/build_$2/*.f90 $D/build_$2/*.f $D/build_$2/Makefile $D/build_$2/sub "$B"/
  cp $D/build_$3/interpolpotent.f90 $D/build_$3/dmpotent.f90 "$B"/
  grep -q "AUDIT phase lock" "$B/orblib_f_new_mirror.f90" || { echo "orblib not patched in $B"; exit 1; }
  ( cd "$B" && rm -f *.o *.mod && make orblib_new_mirror > build_orblib.log 2>&1 ) || { tail -30 "$B/build_orblib.log"; exit 1; }
  ls -la "$B/orblib_new_mirror"
done
echo BUILD_HYBRIDS_OK
