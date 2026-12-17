"""T1 setup: per-orbit phase-locked A/B of legacy vs production orbit integration.

Creates run directories t1/<code>_s<shift>_<family>_E<shell>/ on copies of one
production model's inputs. Every run integrates NB contiguous orbit bundles
(one I2 value, all I3 values) in energy shell <shell>, with all PSF sigmas set
to 0 (so no random deviates are drawn: the phase lock then makes the sampling
identical between codes and only the integration differs).
Writes t1/commands.txt (one shell command per run) for run_t1.sh.
"""
import os
import re
import shutil
import sys

D = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/orbit_potential"
M = sys.argv[1] if len(sys.argv) > 1 else (
    "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/models/orblib_012_002")
SHELLS = tuple(int(s) for s in os.environ.get("T1_SHELLS", "1,3,6,10,15,20,25,30").split(","))
NB = int(os.environ.get("T1_NB", "20"))  # bundles per run (20 = one I2 value x all 20 I3)
I2 = 13                                  # middle of 25 I2 values
PER_SHELL = 500                          # 25 x 20 bundles per energy shell
SHIFTS = ("0.0", "0.5")
GRID = {"legacy": "interpolgrid", "turbo": "interpolgrid_v3"}
GRID = {c: GRID[c] for c in os.environ.get("T1_CODES", "legacy,turbo").split(",")}  # smoke tests: T1_CODES=turbo

for code in GRID:
    g = f"{D}/t2/{code}/{GRID[code]}"
    if not os.path.isfile(g):
        sys.exit(f"missing {g}: run run_t2.sh first (it builds the tables)")

os.makedirs(f"{D}/t1", exist_ok=True)
cmds = []
for code in GRID:
    for shift in SHIFTS:
        for fam, begin in (("orblib", "begin.dat"), ("orblibbox", "beginbox.dat")):
            for e in SHELLS:
                start = (e - 1) * PER_SHELL + (I2 - 1) * 20 + 1
                run = f"{D}/t1/{code}_s{shift}_{fam}_E{e:02d}"
                if os.path.exists(run):
                    shutil.rmtree(run)
                os.makedirs(f"{run}/infil")
                os.makedirs(f"{run}/datfil")
                for f in os.listdir(f"{M}/infil"):
                    if f.endswith(".dat") or f == "parameters_pot.in":
                        shutil.copy(f"{M}/infil/{f}", f"{run}/infil/{f}")
                os.symlink(f"{M}/datfil/{begin}", f"{run}/datfil/{begin}")
                os.symlink(f"{D}/t2/{code}/{GRID[code]}", f"{run}/{GRID[code]}")
                out = []
                for l in open(f"{M}/infil/{fam}.in").read().split("\n"):
                    if "[starting orbit]" in l:
                        l = f"{start}\t\t\t\t\t\t\t\t[starting orbit]"
                    elif "[orbits to integrate" in l:
                        l = f"{NB}\t\t\t\t\t\t\t\t[orbits to integrate; audit subset]"
                    elif re.search(r"\[weight, sigma of comp \d+ of kins psf \d+\]", l):
                        l = f"{l.split()[0]} 0.0\t\t\t\t\t\t\t[weight, sigma (audit: PSF off)]"
                    out.append(l)
                open(f"{run}/infil/{fam}.in", "w").write("\n".join(out))
                cmds.append(f"cd {run} && AUDIT_PHASE_SHIFT={shift} {D}/build_{code}/orblib_new_mirror"
                            f" < infil/{fam}.in > datfil/{fam}.log 2>&1; echo $? > datfil/exit")
cmds.sort(key=lambda c: ("legacy" not in c, "_E01" not in c and "_E03" not in c))  # longest first
open(f"{D}/t1/commands.txt", "w").write("\n".join(cmds) + "\n")
print(f"{len(cmds)} runs written to {D}/t1/commands.txt")
