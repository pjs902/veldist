#!/bin/bash
# Build orblib_new_mirror from the feature/turbo-fixes sources copied here (never in dynamite-turbo).
set -euo pipefail
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/fixes/src/legacy_fortran
rm -f *.o *.mod
make orblib_new_mirror
