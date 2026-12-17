"""T1x setup: extra variants on the same orbit subset as T1 (phase-locked, PSF off).

Variants (name: build, interpolation table, accuracy, phase shift):
  turbo_a098   production code, RTOL=ATOL 0.98e-5   -> trajectory-noise baseline (chaos), production
  legacy_a098  legacy code,     RTOL=ATOL 0.98e-5   -> trajectory-noise baseline, legacy
  h1           legacy integrator + production potential  (vs turbo: isolates dither_rtol inheritance + flags;
                                                          vs legacy: isolates the potential)
  h2           production integrator + legacy potential  (vs legacy: isolates inheritance; vs turbo: potential)
T1 runs (legacy_s0.0_*, turbo_s0.0_*) must exist. Writes t1/commands_x.txt.
"""
import os
import re
import shutil
import sys

D = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/orbit_potential"
M = sys.argv[1] if len(sys.argv) > 1 else (
    "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/models/orblib_012_002")
SHELLS = (1, 3, 6, 10, 15, 20, 25, 30)
NB, I2, PER_SHELL = 20, 13, 500
TAB = {"legacy": ("interpolgrid", f"{D}/t2/legacy/interpolgrid"),
       "turbo": ("interpolgrid_v3", f"{D}/t2/turbo/interpolgrid_v3")}
VARIANTS = {
    "turbo_a098": ("build_turbo", "turbo", "0.98d-5"),
    "legacy_a098": ("build_legacy", "legacy", "0.98d-5"),
    "h1": ("build_h1", "turbo", "1.0d-5"),
    "h2": ("build_h2", "legacy", "1.0d-5"),
}
cmds = []
for name, (build, tab, acc) in VARIANTS.items():
    if not os.path.isfile(f"{D}/{build}/orblib_new_mirror"):
        sys.exit(f"missing {D}/{build}/orblib_new_mirror (run build_hybrids.sh)")
    for fam, begin in (("orblib", "begin.dat"), ("orblibbox", "beginbox.dat")):
        for e in SHELLS:
            start = (e - 1) * PER_SHELL + (I2 - 1) * 20 + 1
            run = f"{D}/t1/{name}_s0.0_{fam}_E{e:02d}"
            if os.path.exists(run):
                shutil.rmtree(run)
            os.makedirs(f"{run}/infil")
            os.makedirs(f"{run}/datfil")
            for f in os.listdir(f"{M}/infil"):
                if f.endswith(".dat") or f == "parameters_pot.in":
                    shutil.copy(f"{M}/infil/{f}", f"{run}/infil/{f}")
            os.symlink(f"{M}/datfil/{begin}", f"{run}/datfil/{begin}")
            os.symlink(TAB[tab][1], f"{run}/{TAB[tab][0]}")
            out = []
            for l in open(f"{M}/infil/{fam}.in").read().split("\n"):
                if "[starting orbit]" in l:
                    l = f"{start}\t\t\t\t\t\t\t\t[starting orbit]"
                elif "[orbits to integrate" in l:
                    l = f"{NB}\t\t\t\t\t\t\t\t[orbits to integrate; audit subset]"
                elif "[accuracy]" in l:
                    l = f"{acc}\t\t\t\t\t\t\t\t[accuracy]"
                elif re.search(r"\[weight, sigma of comp \d+ of kins psf \d+\]", l):
                    l = f"{l.split()[0]} 0.0\t\t\t\t\t\t\t[weight, sigma (audit: PSF off)]"
                out.append(l)
            open(f"{run}/infil/{fam}.in", "w").write("\n".join(out))
            cmds.append(f"cd {run} && AUDIT_PHASE_SHIFT=0.0 {D}/{build}/orblib_new_mirror"
                        f" < infil/{fam}.in > datfil/{fam}.log 2>&1; echo $? > datfil/exit")
cmds.sort(key=lambda c: ("legacy" not in c and "h1" not in c, "_E01" not in c and "_E03" not in c))
open(f"{D}/t1/commands_x.txt", "w").write("\n".join(cmds) + "\n")
print(f"{len(cmds)} runs written to {D}/t1/commands_x.txt")
