#!/usr/bin/env python3
"""Audit: are the DR4 "gaia_source_environment" (SEA) sources the stars that the numdens completeness curve c_s calls missing?

(1) SEA against non-SEA surface density of bright sources by annulus, duplicates between the two (< 0.3", |dG| < 1),
    finite P and PM of SEA sources; (2) unique (SEA + non-SEA) DR4 counts / HST with the measured colour term;
(3) 1 - f_SEA against c_s to 1500"; (4) unique counts with no completeness correction against the current MGE.
Reads only; writes d1_sea_audit.json (HERE). popdyn-omegaCen venv python.
"""
import json

import numpy as np
import pyarrow.parquet as pq
from astropy.table import Table
from scipy.spatial import cKDTree

import gaia_dr4_check as g

E = np.array([50, 100, 150, 200, 250, 300, 350, 400, 450, 550, 700, 900, 1200, 1500.0])


def main():
    names = pq.read_schema(g.DR4).names
    print("columns", names, flush=True)
    pmc = [n for n in names if n.lower() in ("pmra", "pmdec")]
    tb = pq.read_table(g.DR4, columns=["ra", "dec", "phot_g_mean_mag", "P", "astrometry_origin", *pmc])
    c = {k: tb.column(k).to_numpy(zero_copy_only=False) for k in tb.column_names}
    gx, gy = g.sky_xy(c["ra"].astype(float), c["dec"].astype(float))
    gm, gp = c["phot_g_mean_mag"].astype(float), c["P"].astype(float)
    R = np.hypot(gx, gy)
    sea = c["astrometry_origin"].astype(str) == "gaia_source_environment"
    crowd = c["astrometry_origin"].astype(str) == "crowded_field_source"
    ok = np.isfinite(gx) & np.isfinite(gm)
    out = {"edges": E.tolist()}
    print("SEA: n", sea.sum(), "finite P", np.isfinite(gp[sea]).mean().round(3), "G range", np.nanpercentile(gm[sea], [1, 50, 99]).round(2),
          *(f"finite {k} {np.isfinite(c[k][sea].astype(float)).mean():.3f}" for k in pmc))
    ia, ib = np.flatnonzero(ok & sea), np.flatnonzero(ok & ~sea)
    tr = cKDTree(np.c_[gx[ib], gy[ib]])
    dup = np.array([bool(q) and bool(np.any(np.abs(gm[ib[q]] - gm[k]) < 1)) for k, q in zip(ia, tr.query_ball_point(np.c_[gx[ia], gy[ia]], 0.3))])
    print("SEA sources with a non-SEA twin:", dup.mean().round(4))
    uniq = ok.copy()
    uniq[ia[dup]] = False
    if len(pmc) == 2:
        px, py = c[pmc[0]].astype(float), c[pmc[1]].astype(float)
        core = ok & ~sea & (R < 600) & (gm < 18) & np.isfinite(px)
        d = np.hypot(px - np.median(px[core]), py - np.median(py[core]))
        print("|PM - cluster| < 3.5 mas/yr fraction, G<18, R<600: SEA", np.mean(d[sea & (gm < 18) & (R < 600) & np.isfinite(d)] < 3.5).round(3))
    comp = np.load(g.COMPL)
    mid = np.sqrt(E[1:] * E[:-1])
    cs = np.interp(np.log(mid), np.log(comp["bright_rc"]), comp["bright_c_s"])
    print("completeness file keys", list(comp.keys()))
    mge = g.mge_annulus(E[:-1], E[1:])
    H = lambda s, w=None: np.histogram(R[s], E, weights=None if w is None else w[s])[0].astype(float)  # noqa: E731
    p = np.where(np.isfinite(gp), gp, 0)
    for lim in (17.0, 18.0, 19.0):
        b = gm < lim
        n_s, n_n, n_c = H(uniq & sea & b), H(ok & ~sea & b), H(ok & crowd & b)
        sp = H(ok & ~sea & b, p)
        tot = sp + n_s * sp / np.maximum(n_n, 1)  # SEA given the mean P of non-SEA stars in the annulus
        a, k = tot / mge, sp / cs / mge
        w = (E[:-1] >= 700) & (E[1:] <= 1200)
        r = {"R": mid.tolist(), "f_kept": (n_n / (n_n + n_s)).tolist(), "f_crowded": (n_c / n_n).tolist(), "c_s": cs.tolist(), "n_sea": n_s.tolist(),
             "mean_P": (sp / n_n).tolist(), "uniq_over_mge": (a / a[w].mean()).tolist(), "cs_corr_over_mge": (k / k[w].mean()).tolist()}
        out[f"G{lim:g}"] = r
        print(f"G<{lim}")
        for kk, v in r.items():
            print(f"  {kk:17s}", np.round(v, 3 if kk not in ("R", "n_sea") else 0))
    # HST ratio with the measured G - F814W(F814W)
    t = Table.read(g.ASTRO, memmap=True)
    x, y = g.sky_xy(np.asarray(t["RA"], float), np.asarray(t["DEC"], float))
    m = np.load(g.PHOT)["mag814"]
    f = np.isfinite(x) & np.isfinite(m)
    fp = g.footprint(x[f], y[f])
    pmx, pmy = np.asarray(t["pmra_corrected"], float), np.asarray(t["pmdec_corrected"], float)
    has = np.isfinite(pmx) & np.isfinite(pmy)
    hc = f & g.in_core(fp, x, y) & (~has | (np.hypot(pmx - np.nanmedian(pmx), pmy - np.nanmedian(pmy)) < 4.5))
    col = np.array(json.loads((g.HERE / "d1_match_audit.json").read_text())["colour"])
    mg = m + np.interp(m, col[:, 0], col[:, 1])
    gin = uniq & g.in_core(fp, gx, gy)
    Rh = np.hypot(x, y)
    for lim in (17.0, 17.5, 18.0, 18.5, 19.0):
        nh = np.histogram(Rh[hc & (mg < lim)], E[:7])[0]
        q = {"uniq": np.histogram(R[gin & (gm < lim)], E[:7])[0] / nh, "nonSEA": np.histogram(R[gin & ~sea & (gm < lim)], E[:7])[0] / nh}
        out[f"hst_G{lim:g}"] = {a: b.tolist() for a, b in q.items()}
        print(f"DR4/HST G<{lim}: unique {np.round(q['uniq'], 3)}  nonSEA {np.round(q['nonSEA'], 3)}", flush=True)
    (g.HERE / "d1_sea_audit.json").write_text(json.dumps(out, indent=1, default=float))
    print("=== D1_SEA_AUDIT COMPLETE ===")


if __name__ == "__main__":
    main()
