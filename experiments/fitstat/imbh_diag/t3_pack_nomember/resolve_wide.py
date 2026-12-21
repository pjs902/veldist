#!/usr/bin/env python3
"""Audit of the 20-model contrast: re-solve a wide set of Grid v3 models on cut18.5 (existing libraries, weights only).

The 20 frozen models were ranked on the all-magnitude pack, and the cut18.5 contrast (-31.6) rests on one of them
(022_002, unusual viewing angle phi). Here: the best 40 models by the production kinchi2 in each of M_BH <= 1e3,
1e3-2e4 and >= 2e4, plus the next 40 M_BH <= 1e3 models with u - p > 3e-5 (phi well above 1.6 deg, as 022_002).
Reuses resolve_t3 (solve, decompose) with its output directory and snapshot pointed at wide/.
Usage: resolve_wide.py select | run PART NPARTS | compare
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

T3 = Path(__file__).resolve().parent
sys.path.insert(0, str(T3))
import resolve_t3 as R  # noqa: E402

OUT = T3 / "wide"
SNAP = OUT / "rows.ecsv"
VARIANT = "cut18.5"


def select():
    OUT.mkdir(exist_ok=True)
    t = Table.read(R.G3_OUT / "all_models.ecsv")
    t["grid_v3_row"] = np.arange(len(t))
    k, mb = np.asarray(t["kinchi2"], float), np.asarray(t["m-bh"], float)
    done = np.asarray(t["all_done"], bool) & np.isfinite(k)
    groups = [np.flatnonzero(done & s) for s in (mb <= 1e3, (mb > 1e3) & (mb < 2e4), mb >= 2e4)]
    groups = [g[np.argsort(k[g])] for g in groups]
    du = np.asarray(t["u-stars"], float) - np.asarray(t["p-stars"], float)
    order = [int(g[i]) for i in range(40) for g in groups if i < len(g)]
    order += [int(i) for i in groups[0][40:] if du[i] > 3e-5][:40]
    t[order].write(SNAP, format="ascii.ecsv", overwrite=True)
    print("selected", len(order), "no-IMBH with u-p > 3e-5:", int(np.sum((du[order] > 3e-5) & (mb[order] <= 1e3))),
          "kinchi2 max per group", [round(float(k[g[: 40]].max()), 1) for g in groups])


def compare():
    rec = [json.loads(p.read_text()) for p in (OUT / "results" / VARIANT).glob("*.json")]
    old = {json.loads(p.read_text())["directory"]: json.loads(p.read_text())["decomp"]["recon_kinchi2"]
           for p in (T3 / "results" / VARIANT).glob("*.json")}
    dev = [abs(r["decomp"]["recon_kinchi2"] - old[r["directory"]]) for r in rec if r["directory"] in old]
    print(len(rec), "models; overlap with the 20:", len(dev), "max |d kin|", round(max(dev), 3) if dev else None)
    rec.sort(key=lambda r: r["decomp"]["recon_kinchi2"])
    kin = lambda r: r["decomp"]["recon_kinchi2"]  # noqa: E731
    for lab, lo, hi in (("<=1e3", 0, 1e3), ("1e3-1e4", 1e3 + 1e-6, 1e4), ("1e4-2e4", 1e4, 2e4), ("2e4-3e4", 2e4, 3e4), (">=3e4", 3e4, 1e9)):
        s = [r for r in rec if lo <= r["params"]["m-bh"] <= hi]
        print(f"\nM_BH {lab}: n={len(s)}")
        for r in s[:6]:
            p = r["params"]
            print(f"  {r['directory'][7:14]} kin={kin(r):.1f} prod={r['grid_v3_kinchi2']:.1f} mbh={p['m-bh']:.0f} msbh={p['mscale-sbh']:.2f} "
                  f"rs={p['rscale-sbh']:.2f} q={p['q-stars']:.3f} p={p['p-stars']:.4f} u-p={p['u-stars'] - p['p-stars']:.1e} ml={p['ml']:.3f} "
                  + " ".join(f"{d}={r['decomp']['datasets'][d]['chi2_kin']:.0f}" for d in ("hst_pm", "gaia_pm", "veldist", "rvs")))
    a = np.array([[r["grid_v3_kinchi2"], kin(r)] for r in rec])
    print("\nspearman(prod, cut18.5) =", round(float(np.corrcoef(a.argsort(0).argsort(0).T)[0, 1]), 3))


def main():
    mode = sys.argv[1]
    if mode == "select":
        return select()
    if mode == "compare":
        return compare()
    pack = T3 / VARIANT / "pack"
    n = len(Table.read(SNAP))
    R.HERE, R.SNAP, R.PACKS = OUT, SNAP, {**R.PACKS, VARIANT: pack}
    sys.argv = ["resolve_t3.py", "--variant", VARIANT, "--rows", ",".join(map(str, range(n))), "--part", sys.argv[2], "--nparts", sys.argv[3]]
    R.main()


if __name__ == "__main__":
    main()
