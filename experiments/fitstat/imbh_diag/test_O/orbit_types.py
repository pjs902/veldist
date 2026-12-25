#!/usr/bin/env python3
"""Test O part 1: weight and library composition by orbit class and radius, decoupled-sBH models.
Read-only, numpy only (~1 min, 1 core). Classes from time-averaged (lx, ly, lz)/(r*vrms) of each
dithered orbit (orbclass.out): S = short-axis tube (|lz| > C, |lz| >= |lx|), L = long-axis tube
(|lx| > C, |lx| > |lz|), B = rest (box-like, includes chaotic/irregular; time-averaged L cannot separate them).
Weight order (DYNAMITE): tube+ = 2i, tube- = 2i+1 (L signs flipped), box = 2*n_orb + i.
Usage: python orbit_types.py   -> orbit_types.json + printed tables
"""
import json, sys
from pathlib import Path
import numpy as np
from astropy.table import Table
D = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/decoupled_sbh")
CONV = 0.005494 * 1e6 * 1.49598e8  # km per arcsec
NO, ND, C = 15000, 27, 0.25
RB = [0, 2, 5, 10, 30, 100, 300, 1e9]
MODELS = [("fin1", 100), ("fin0", 100), ("fin0", 15000), ("fin0", 30000), ("fin0", 45000)]


def rd(p):
    return np.array(open(p).read().split(), float).reshape((5, ND, NO), order="F")


def classes(oc):
    r = oc[3]; lam = oc[:3] / (r * np.sqrt(oc[4]))[None]
    ax, az = np.abs(lam[0]), np.abs(lam[2])
    S = (az > C) & (az >= ax); L = (ax > C) & (ax > az)
    f = np.stack([S, L, ~(S | L)]).mean(1)  # (3, NO) fraction of dithers per class
    return f, r.mean(0) / CONV, lam


def load(tag, m):
    out = D / f"out_{tag}"; am = Table.read(out / "all_models.ecsv")
    i = [k for k in range(len(am)) if int(round(am["m-bh"][k])) == m][0]
    d = out / "models" / str(am["directory"][i]).strip().split("/")[0]
    w = np.array(Table.read(d / "ml02.45/orbit_weights.ecsv")["weights"], float)
    ft, rt, lt = classes(rd(d / "datfil/orblib.dat_orbclass.out"))
    fb, rbx, lb = classes(rd(d / "datfil/orblibbox.dat_orbclass.out"))
    return w, ft, rt, fb, rbx, lt, lb


def main():
    res, W = {}, {}
    for tag, m in MODELS:
        key = f"{tag}_mbh{m}"; w, ft, rt, fb, rbx, lt, lb = load(tag, m)
        W[key] = w; wp, wn, wb = w[0:2*NO:2], w[1:2*NO:2], w[2*NO:]
        rows = []
        for lo, hi in zip(RB[:-1], RB[1:]):
            mt, mb = (rt >= lo) & (rt < hi), (rbx >= lo) & (rbx < hi)
            wt = wp + wn
            row = dict(r=f"{lo:g}-{hi:g}", n_tube_lib=int(mt.sum()), n_box_lib=int(mb.sum()),
                       w_S=float((wt * ft[0])[mt].sum()), w_L=float((wt * ft[1])[mt].sum()), w_Btube=float((wt * ft[2])[mt].sum()),
                       w_box=float(wb[mb].sum()),
                       w_rot=float((wp - wn)[mt].sum()),  # net (+ minus -) tube weight
                       lib_tube_S=float(ft[0][mt].mean()) if mt.any() else None, lib_tube_L=float(ft[1][mt].mean()) if mt.any() else None,
                       lib_box_tubelike=float(1 - fb[2][mb].mean()) if mb.any() else None,
                       lib_box_S=float(fb[0][mb].mean()) if mb.any() else None, lib_box_L=float(fb[1][mb].mean()) if mb.any() else None,
                       nnz=int(((wt > 0) & mt).sum() + ((wb > 0) & mb).sum()))
            p = np.concatenate([(wt)[mt], wb[mb]]); s = p.sum()
            row["neff"] = float(s * s / (p * p).sum()) if s > 0 else 0.0
            rows.append(row)
        res[key] = dict(total_w=float(w.sum()), nnz=int((w > 0).sum()), rows=rows)
    # per-orbit-index weight shift relative to reference (same grid indices; ICs differ inside only)
    ref = W["fin1_mbh100"]
    for key in W:
        if key == "fin1_mbh100": continue
        dw = W[key] - ref; res[key]["sum_abs_dw_by_family"] = dict(
            tube=float(np.abs(dw[:2*NO]).sum()), box=float(np.abs(dw[2*NO:]).sum()), ref_tube=float(ref[:2*NO].sum()), ref_box=float(ref[2*NO:].sum()),
            new_tube=float(W[key][:2*NO].sum()), new_box=float(W[key][2*NO:].sum()))
    Path(__file__).with_name("orbit_types.json").write_text(json.dumps(res, indent=1))
    hdr = "r[arcsec]   nTub nBox |  wS      wL      wBt     wBox   | libS libL | boxlib: tubelike S  L | nnz  neff"
    for key, v in res.items():
        print(f"\n== {key}: total w {v['total_w']:.4g}, nnz {v['nnz']}"); print(hdr)
        for r in v["rows"]:
            f = lambda x: "  -  " if x is None else f"{x:5.3f}"
            print(f"{r['r']:>10s} {r['n_tube_lib']:5d} {r['n_box_lib']:5d} | {r['w_S']:.3e} {r['w_L']:.3e} {r['w_Btube']:.3e} {r['w_box']:.3e} | {f(r['lib_tube_S'])} {f(r['lib_tube_L'])} | {f(r['lib_box_tubelike'])} {f(r['lib_box_S'])} {f(r['lib_box_L'])} | {r['nnz']:5d} {r['neff']:7.1f}")
        if "sum_abs_dw_by_family" in v: print("vs fin1_mbh100:", v["sum_abs_dw_by_family"])


if __name__ == "__main__":
    main()
