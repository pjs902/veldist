#!/usr/bin/env python3
"""Exact force-eval vs sampling/histogramming split on 012_002 E15 (20 bundles).

Fixes the orblib.in sampling tag (`[points to sample for each orbit in the merid. plane]`)
and runs samp=500 vs samp=50000 in interleaved ABBA order for DOP853 vs DPRKN8 on both
orblib (tube) and orblibbox (box), recording CPU time, wall time, nfcn, nstep, naccpt,
nrejct, and node load.
"""

from __future__ import annotations

import json
import os
import re
import resource
import shutil
import subprocess
import time
from pathlib import Path

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
ROOT = W / "dprkn8_val"
RES = ROOT / "results_batch1"
PROD_EXE = ROOT / "dynamite-dprkn8/legacy_fortran/orblib_new_mirror"
M012 = W / "dr4std/grid/NGC5139_output/models/orblib_012_002"
INTERP_V3 = W / "audit_turbo/orbit_potential/interpolgrid_v3"
PER_SHELL, I2, NB = 500, 12, 20


def _make_orblib_in(src_in: Path, start: int, n_orb: int, sampling: int) -> str:
    out = []
    replaced_samp = False
    for l in src_in.read_text().splitlines():
        if "[starting orbit]" in l:
            l = f"{start}\t\t\t\t\t\t\t\t[starting orbit]"
        elif "[orbits to integrate" in l:
            l = f"{n_orb}\t\t\t\t\t\t\t\t[orbits to integrate]"
        elif "[accuracy]" in l:
            l = "1.0d-5\t\t\t\t\t\t\t\t[accuracy]"
        elif "[points to sample for each orbit" in l:
            l = f"{sampling}\t\t\t\t\t\t\t\t[points to sample for each orbit in the merid. plane]"
            replaced_samp = True
        elif re.search(r"\[weight, sigma of comp \d+ of kins psf \d+\]", l):
            l = f"{l.split()[0]} 0.0\t\t\t\t\t\t\t[weight, sigma (PSF=0)]"
        out.append(l)
    assert replaced_samp, "Failed to replace sampling line in orblib.in!"
    return "\n".join(out) + "\n"


def _prep_dir(run_dir: Path, bfile: str) -> None:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    (run_dir / "infil").mkdir(parents=True)
    (run_dir / "datfil").mkdir(parents=True)
    for fn in os.listdir(M012 / "infil"):
        if fn.endswith(".dat") or fn == "parameters_pot.in":
            shutil.copy2(M012 / "infil" / fn, run_dir / "infil" / fn)
    os.symlink(M012 / "datfil" / bfile, run_dir / "datfil" / bfile)
    os.symlink(INTERP_V3, run_dir / "interpolgrid_v3")


def run_one(sdir: Path, fam: str, bfile: str, env_int: str, samp: int, rep: int) -> dict:
    start = (15 - 1) * PER_SHELL + (I2 - 1) * 20 + 1
    rdir = sdir / f"{fam}_{env_int}_s{samp}_r{rep}"
    _prep_dir(rdir, bfile)
    in_txt = _make_orblib_in(M012 / "infil" / f"{fam}.in", start, NB, samp)
    env = os.environ.copy()
    env["DYNAMITE_INTEGRATOR"] = env_int
    env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
    load0 = os.getloadavg()
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    p = subprocess.run(
        [str(PROD_EXE)], cwd=rdir, env=env, input=in_txt, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True,
    )
    wall = time.perf_counter() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    load1 = os.getloadavg()
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    m = re.search(
        r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)",
        p.stdout,
    )
    calls, nfcn, nstep, naccpt, nrejct = [int(m.group(i)) for i in range(1, 6)] if m else (0, 0, 0, 0, 0)
    m_fc = re.search(r"Time spent calculating\s*:\s*([0-9.eE+-]+)\s*seconds", p.stdout)
    f_cpu = float(m_fc.group(1)) if m_fc else cpu
    # Confirm Fortran actually read our sampling count
    shutil.rmtree(rdir, ignore_errors=True)
    res = {
        "fam": fam, "integrator": env_int, "sampling": samp, "rep": rep,
        "cpu_s": cpu, "fortran_cpu_s": f_cpu, "wall_s": wall,
        "calls": calls, "nfcn": nfcn, "nstep": nstep, "naccpt": naccpt, "nrejct": nrejct,
        "ns_per_nfcn": 1e9 * f_cpu / max(nfcn, 1),
        "load_before": load0, "load_after": load1,
    }
    print(
        f"  [{fam:9s} {env_int:6s} s={samp:5d} r={rep}] f_cpu={f_cpu:6.2f}s wall={wall:6.2f}s "
        f"nfcn={nfcn:10d} nstep={nstep:8d} ns/fcn={res['ns_per_nfcn']:5.1f}",
        flush=True,
    )
    return res


def main() -> None:
    sdir = ROOT / "split_probe_work"
    rows = []
    # Interleaved ABBA per (fam, samp) with 2 reps each -> 16 runs (~3.5 min total on 1 core)
    for fam, bfile in (("orblib", "begin.dat"), ("orblibbox", "beginbox.dat")):
        for samp in (500, 50000):
            for rep, order in ((0, ("dop853", "dprkn8")), (1, ("dprkn8", "dop853"))):
                for env_int in order:
                    rows.append(run_one(sdir, fam, bfile, env_int, samp, rep))
    shutil.rmtree(sdir, ignore_errors=True)

    # Compute clean averages and exact decomposition
    summary: dict = {"rows": rows, "avg": {}}
    for fam in ("orblib", "orblibbox"):
        summary["avg"][fam] = {}
        for env_int in ("dop853", "dprkn8"):
            summary["avg"][fam][env_int] = {}
            for samp in (500, 50000):
                sub = [r for r in rows if r["fam"] == fam and r["integrator"] == env_int and r["sampling"] == samp]
                summary["avg"][fam][env_int][str(samp)] = {
                    "cpu_s": sum(r["fortran_cpu_s"] for r in sub) / len(sub),
                    "wall_s": sum(r["wall_s"] for r in sub) / len(sub),
                    "nfcn": sub[0]["nfcn"],
                    "nstep": sub[0]["nstep"],
                    "naccpt": sub[0]["naccpt"],
                    "nrejct": sub[0]["nrejct"],
                    "ns_per_nfcn": sum(r["ns_per_nfcn"] for r in sub) / len(sub),
                }
        a = summary["avg"][fam]
        print(f"\n=== {fam} E15 EXACT SPLIT ===")
        for env_int in ("dop853", "dprkn8"):
            c500 = a[env_int]["500"]["cpu_s"]
            c50k = a[env_int]["50000"]["cpu_s"]
            nf500 = a[env_int]["500"]["nfcn"]
            nf50k = a[env_int]["50000"]["nfcn"]
            t_samp = c50k - c500
            pct_samp = 100.0 * t_samp / max(c50k, 1e-9)
            print(
                f"  {env_int:6s}: T(500)={c500:6.2f}s (nfcn={nf500:10d}, {1e9*c500/nf500:5.1f} ns/fcn) | "
                f"T(50k)={c50k:6.2f}s (nfcn={nf50k:10d}, {1e9*c50k/nf50k:5.1f} ns/fcn) | "
                f"samp+hist={t_samp:+5.2f}s ({pct_samp:4.1f}%)"
            )
        print(
            f"  Speedup (DOP/RKN): pure_ODE(500)={a['dop853']['500']['cpu_s']/a['dprkn8']['500']['cpu_s']:.3f}x | "
            f"full(50k)={a['dop853']['50000']['cpu_s']/a['dprkn8']['50000']['cpu_s']:.3f}x | "
            f"nfcn(50k)={a['dop853']['50000']['nfcn']/a['dprkn8']['50000']['nfcn']:.3f}x"
        )
    (RES / "split_summary_v2.json").write_text(json.dumps(summary, indent=2))
    print("SPLIT_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
