#!/usr/bin/env python3
"""Audit of D1 (gaia_dr4_check.py): is c_direct a completeness, or an artefact of matching radius, colour or offsets?

Tests HST F814W < 17.33 and < 18.33 stars against ALL sources of the DR4 members table (any P): match fraction against radius,
position offset and G - F814W against R and magnitude, and the count ratio with a per-magnitude colour transform.
Reads only; writes d1_match_audit.json (HERE). Run with the popdyn-omegaCen venv python.
"""
import json

import numpy as np
import pyarrow.parquet as pq
from astropy.table import Table
from scipy.spatial import cKDTree

import gaia_dr4_check as g

E = np.array([50, 100, 150, 200, 250, 300, 350])


def main():
    t = Table.read(g.ASTRO, memmap=True)
    x, y = g.sky_xy(np.asarray(t["RA"], float), np.asarray(t["DEC"], float))
    m = np.load(g.PHOT)["mag814"]
    pmx, pmy = np.asarray(t["pmra_corrected"], float), np.asarray(t["pmdec_corrected"], float)
    has = np.isfinite(pmx) & np.isfinite(pmy)
    mem = ~has | (np.hypot(pmx - np.nanmedian(pmx), pmy - np.nanmedian(pmy)) < 4.5)
    f = np.isfinite(x) & np.isfinite(m)
    fp = g.footprint(x[f], y[f])
    core = f & g.in_core(fp, x, y)
    tb = pq.read_table(g.DR4, columns=["ra", "dec", "phot_g_mean_mag", "P", "astrometry_origin"])
    c = {k: tb.column(k).to_numpy(zero_copy_only=False) for k in tb.column_names}
    print("origins", dict(zip(*np.unique(c["astrometry_origin"].astype(str), return_counts=True))), flush=True)
    gx, gy = g.sky_xy(c["ra"].astype(float), c["dec"].astype(float))
    gm, gp = c["phot_g_mean_mag"].astype(float), c["P"].astype(float)
    sea = c["astrometry_origin"].astype(str) == "gaia_source_environment"
    ok = np.isfinite(gx) & np.isfinite(gm)
    gin = ok & g.in_core(fp, gx, gy)
    off = np.array(json.loads((g.HERE / "gaia_dr4_check.json").read_text())["offset_arcsec"])
    hs = core & (m < 21)
    ht = cKDTree(np.c_[x[hs], y[hs]])
    hidx = np.flatnonzero(hs)
    out = {"edges": E.tolist(), "offset": off.tolist()}
    R = np.hypot(x, y)
    # (a) match fraction of bright HST stars vs radius, no magnitude condition and |dG| < 0.75, with/without SEA sources
    for lab, gs in (("nonSEA", ok & ~sea), ("all", ok)):
        idx = np.flatnonzero(gs)
        gt = cKDTree(np.c_[gx[gs] + off[0], gy[gs] + off[1]])
        for ilim in (17.33, 18.33):
            hb = core & mem & (m < ilim)
            j = np.digitize(R[hb], E) - 1
            for rad in (0.1, 0.2, 0.3, 0.5, 1.0):
                cand = gt.query_ball_point(np.c_[x[hb], y[hb]], rad)
                hm = m[hb]
                anym = np.array([bool(q) for q in cand])
                mag = np.array([bool(q) and np.any(np.abs(gm[idx[q]] - 0.673 - hm[k]) < 0.75) for k, q in enumerate(cand)])
                fr = [[float(a[j == b].mean()) for b in range(len(E) - 1)] for a in (anym, mag)]
                out[f"match_{lab}_{ilim}_{rad}"] = fr
                print(f"{lab:7s} F814W<{ilim} r={rad}: any {np.round(fr[0], 3)}  |dG|<.75 {np.round(fr[1], 3)}", flush=True)
    # (b) offsets and colour of nearest pairs, by R and by magnitude
    b = gin & (gm < 19.5)
    d, i = ht.query(np.c_[gx[b] + off[0], gy[b] + off[1]], distance_upper_bound=0.5)
    k = np.isfinite(d)
    hh = hidx[i[k]]
    dx, dy, dm = x[hh] - gx[b][k] - off[0], y[hh] - gy[b][k] - off[1], gm[b][k] - m[hh]
    Rg = np.hypot(gx[b][k], gy[b][k])
    print("nearest-pair distance and colour by R")
    for lo, hi in zip(E[:-1], E[1:]):
        s = (Rg >= lo) & (Rg < hi) & (np.abs(dm - 0.673) < 0.75)
        print(f"  {lo}-{hi}: n={s.sum()} med dx={np.median(dx[s]):+.3f} dy={np.median(dy[s]):+.3f} d50={np.median(d[k][s]):.3f} "
              f"d90={np.percentile(d[k][s], 90):.3f} G-I={np.median(dm[s]):.3f}")
    print("G - F814W by F814W")
    col = []
    for lo in np.arange(13.5, 19.0, 0.5):
        s = (m[hh] >= lo) & (m[hh] < lo + 0.5) & (np.abs(dm - 0.673) < 0.75)
        if s.sum() > 20:
            col.append((lo + 0.25, float(np.median(dm[s])), float(np.percentile(dm[s], 84) - np.percentile(dm[s], 16)) / 2, int(s.sum())))
            print("  %.2f  %.3f  +-%.3f  n=%d" % col[-1])
    out["colour"] = col
    cc = np.array(col)
    # (c) count ratio with the magnitude-dependent colour, F814W converted to G
    mg = m + np.interp(m, cc[:, 0], cc[:, 1])
    Rgall = np.hypot(gx, gy)
    for glim in (17.0, 17.5, 18.0, 18.5, 19.0):
        nh = np.histogram(R[core & mem & (mg < glim)], E)[0]
        nold = np.histogram(R[core & mem & (m < glim - 0.673)], E)[0]
        s = gin & ~sea & (gm < glim) & np.isfinite(gp)
        sp = np.histogram(Rgall[s], E, weights=gp[s])[0]
        out[f"ratio_G{glim}"] = {"new": (sp / nh).tolist(), "old": (sp / nold).tolist(), "n_hst": nh.tolist()}
        print(f"sumP/N_HST G<{glim}: colour(m) {np.round(sp / nh, 3)}   fixed 0.673 {np.round(sp / nold, 3)}  c_s {np.round(np.interp(np.log(np.sqrt(E[1:] * E[:-1])), np.log(np.load(g.COMPL)['bright_rc']), np.load(g.COMPL)['bright_c_s']), 3)}", flush=True)
    (g.HERE / "d1_match_audit.json").write_text(json.dumps(out, indent=1, default=float))
    print("=== D1_MATCH_AUDIT COMPLETE ===")


if __name__ == "__main__":
    main()
