#!/bin/bash
# Fix 1 (dynamite feature/turbo-fixes 2ea7bb6): PSF Gaussian draws chunk-invariant again.
# NOT LAUNCHED. Launch via launch.sh after the precheck, e.g.
#   /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/launch.sh fix1_chunk "bash /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/fixes/run_fix1_chunk_test.sh"
# Footprint: 1 core, < 2 GB RAM, ~1 GB disk under /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/fixes/work; ~1-1.5 h total
# (quick probe ~2 min x2; full ranges ~10-15 min per family per exe, from audit T1 estimates).
# Reads production model dirs only (rng_chunk_test.py copies inputs).
# PASS criteria:
#   new exe: psf1 AND psf0 chunked == monolithic for qgrid/losvd_hist/pm_hist/orbclass (both families)
#   new exe psf0 monolithic SHA == production turbo exe psf0 monolithic SHA (fix changes PSF>0 only;
#     the Fortran of turbo-round-lint equals e7596e8). The new exe is built here with -march=native
#     -ffast-math -flto on node-10, the production exe possibly elsewhere: a psf0 mismatch alone is
#     INCONCLUSIVE (build host), not a failure of the fix.
set -euo pipefail
FX=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/fixes
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
T1=$W/audit_turbo/pipeline/rng_chunk_test.py
M16=$W/dr4std/grid/NGC5139_output/models/orblib_016_011
NEW=$FX/src/legacy_fortran/orblib_new_mirror
OLD=$W/dynamite-turbo/legacy_fortran/orblib_new_mirror
DYN=$FX/src   # fixed merge_files (orblib_chunks.py) of feature/turbo-fixes
[ -x "$NEW" ] || bash $FX/build.sh
cd $FX
# quick probe (the audit's: tube orbits 7501-7502, K=2), then the T1-full ranges
$PY $T1 $M16 $FX/work/new_probe $NEW $DYN 7501 2 2 orblib
$PY $T1 $M16 $FX/work/new $NEW $DYN 7001 24 6 orblib
$PY $T1 $M16 $FX/work/new $NEW $DYN 7001 24 6 orblibbox
$PY $T1 $M16 $FX/work/old $OLD $DYN 7001 24 6 orblib
$PY - <<'EOF'
import json
fx = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/fixes/work"
ok = True
for fam in ("orblib", "orblibbox"):
    r = json.load(open(f"{fx}/new/result_{fam}_7001_24_6.json"))
    for p, c in r["cases"].items():
        same = all(c[k]["identical"] for k in ("qgrid", "losvd_hist", "pm_hist")) and c["orbclass_identical"]
        print(f"new {fam} {p}: chunked == monolithic: {same}")
        ok &= same
pr = json.load(open(f"{fx}/new_probe/result_orblib_7501_2_2.json"))
for p, c in pr["cases"].items():
    same = all(c[k]["identical"] for k in ("qgrid", "losvd_hist", "pm_hist")) and c["orbclass_identical"]
    print(f"new probe {p}: chunked == monolithic: {same}"); ok &= same
new = json.load(open(f"{fx}/new/result_orblib_7001_24_6.json"))["cases"]["psf0"]
old = json.load(open(f"{fx}/old/result_orblib_7001_24_6.json"))["cases"]["psf0"]
psf0_same = True
for k in ("qgrid", "losvd_hist", "pm_hist"):
    same = new[k]["mono_sha"] == old[k]["mono_sha"]
    print(f"psf0 {k}: new exe == production turbo exe: {same}"); psf0_same &= same
print("FIX1 chunk invariance:", "PASS" if ok else "FAIL")
print("psf0 vs production exe:", "IDENTICAL" if psf0_same else "DIFFERS (inconclusive: build host/flags)")
EOF
