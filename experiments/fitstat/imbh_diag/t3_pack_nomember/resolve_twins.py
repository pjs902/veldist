#!/usr/bin/env python3
"""Audit E test: is the triaxial preference (272 in kinchi2) still there on the F814W < 18.5 pack?

Weight-only re-solves of the four Test X axisymmetric libraries (p = 0.9999) and their four Test 2 triaxial twins:
same q, M/L, dark mass and M_BH, only p and u differ. q, M/L and dark mass were tuned for the triaxial shape, so a
triaxial win here is an upper bound on its advantage. Reuses resolve_t3 (solve, decompose).
Usage: resolve_twins.py run PART NPARTS | compare
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

T3 = Path(__file__).resolve().parent
sys.path.insert(0, str(T3))
import resolve_t3 as R  # noqa: E402

DIAG = T3.parent
OUT = T3 / "twins"
SRC = {"axisym": DIAG / "test_X", "triax": DIAG / "decoupled_sbh"}
CASES = [(g, fin, m) for fin, m in (("fin1", 1e2), ("fin1", 1.5e4), ("fin0", 1.5e4), ("fin0", 3e4)) for g in SRC]


def pack():
    """cut18.5 pack plus the fin0/fin1 dark-mass MGEs (symlinks)."""
    p = OUT / "pack"
    p.mkdir(parents=True, exist_ok=True)
    files = list((T3 / "cut18.5/pack").iterdir()) + [SRC["triax"] / "input" / f"mge_sbh_{f}.ecsv" for f in ("fin0", "fin1")]
    for f in files:
        if not (p / f.name).exists():
            os.symlink(f.resolve(), p / f.name)
    return p


def run(part, nparts):
    import dynamite as dyn

    for geom, fin, mbh in CASES[part::nparts]:
        f = OUT / "results" / f"{geom}_{fin}_{mbh:.0f}.json"
        if f.exists():
            continue
        src = SRC[geom] / f"out_{fin}"
        t = Table.read(src / "all_models.ecsv")
        i = int(np.flatnonzero(np.isclose(t["m-bh"], mbh))[0])
        t["grid_v3_row"] = np.arange(len(t))
        snap = OUT / f"rows_{geom}_{fin}_{mbh:.0f}.ecsv"
        t.write(snap, format="ascii.ecsv", overwrite=True)
        R.G3_OUT, R.G3_CFG, R.SNAP = src, SRC[geom] / f"config_{fin}.yaml", snap
        R.HERE, R.PACKS = OUT / f"{geom}_{fin}", {"cut18.5": OUT / "pack"}
        cfg = R.solve(i, "cut18.5", dyn)
        dec = R.decompose(cfg, 0)
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps({"geom": geom, "fin": fin, "mbh": mbh, "kin_all_mag": float(t["kinchi2"][i]),
                                 "solved": json.loads((cfg.parent / "solved.json").read_text()), "decomp": dec}, default=float))
        print(f.name, round(dec["recon_kinchi2"], 1), flush=True)


def compare():
    d = {(r["geom"], r["fin"], r["mbh"]): r for r in (json.loads(p.read_text()) for p in (OUT / "results").glob("*.json"))}
    print("dark mass, M_BH: kinchi2 axisym - triax, all-magnitude pack | cut18.5 | cut18.5 by dataset")
    for geom, fin, m in CASES[::2]:
        a, b = d.get(("axisym", fin, m)), d.get(("triax", fin, m))
        if a and b:
            ds = {k: round(v["chi2_kin"] - b["decomp"]["datasets"][k]["chi2_kin"], 1) for k, v in a["decomp"]["datasets"].items()}
            print(fin, int(m), round(a["kin_all_mag"] - b["kin_all_mag"], 1), "|",
                  round(a["decomp"]["recon_kinchi2"] - b["decomp"]["recon_kinchi2"], 1), "|", ds)
    for g in SRC:
        print(g, "cut18.5 kinchi2:", {f"{f}/{m:.0f}": round(r["decomp"]["recon_kinchi2"], 1) for (gg, f, m), r in d.items() if gg == g})


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare()
    else:
        pack()
        sys.path[:0] = [str(R.W / "dynamite_analysis-prod"), str(R.W / "dynamite-prod")]
        run(int(sys.argv[2]), int(sys.argv[3]))
