#!/usr/bin/env python3
"""Doc 21, D2 Gaia input: unique DR4 counts INCLUDING the gaia_source_environment (SEA) sources, for refit_mge.py --gaia sea.

numdens and D1 drop SEA sources (P = NaN). They are real stars: with them ~97% of HST bright stars are found in DR4
(d1_match_audit.py), so the numdens curve c_s, applied to counts without SEA, is not a detection completeness.
Counts: N(R) = sum P (non-SEA) + N_SEA(no non-SEA twin within 0.3", |dG| < 1) x mean P of the non-SEA stars of the annulus.
Checks that d1_match_audit / d1_sea_audit do not contain (unique DR4 / HST is 1.0-1.2 although ~97% of HST is matched):
  (a) pairs left inside the unique list (< 0.1" and < 0.3", |dG| < 1) by annulus: duplicates between origins;
  (b) reverse match: fraction of unique DR4 stars with an HST star within 0.2" (with F814W / any catalogue star);
  (c) G - F814W of matched pairs by origin and annulus: a photometry step between origins moves stars across the limit;
  (d) SEA assumptions: P = 1 for all SEA, no twin removal, 0.5" twins without magnitude condition, finite PM fraction;
  (e) per G limit, N / c(R) over HST F814W < 22 in the same footprint at 200-350" (the junction of the refit). The limit
      with the smallest error-weighted scatter there is glim_best (rule fixed before running; all limits are refitted).
c(R): HST -> DR4 match fraction (0.2", |dG| < 0.75) at the F814W equivalent of the limit; its 250-350" mean is used beyond.
Reads only; popdyn-omegaCen venv python; writes gaia_dr4_unique.json (HERE). 1 core, < 12 GB, ~1 min.
"""
import json

import numpy as np
import pyarrow.parquet as pq
from astropy.table import Table
from scipy.spatial import cKDTree

import gaia_dr4_check as g

E, LIMS, SEA = g.EDGES, (17.0, 17.5, 18.0, 18.5, 19.0), "gaia_source_environment"


def pairs_removed(x, y, m, rad, prefer):
    """Mask of sources that lose against a preferred source within rad and 1 mag (one of each pair is dropped)."""
    drop = np.zeros(len(x), bool)
    for i, j in cKDTree(np.c_[x, y]).query_pairs(rad, output_type="ndarray"):
        if not drop[i] and not drop[j] and abs(m[i] - m[j]) < 1:
            drop[i if prefer[i] < prefer[j] else j] = True
    return drop


def twins(x, y, m, sea, rad, dmag):
    ia, ib = np.flatnonzero(sea), np.flatnonzero(~sea)
    q = cKDTree(np.c_[x[ib], y[ib]]).query_ball_point(np.c_[x[ia], y[ia]], rad)
    out = np.zeros(len(x), bool)
    out[ia] = [bool(c) and bool(np.any(np.abs(m[ib[c]] - m[k]) < dmag)) for k, c in zip(ia, q)]
    return out


def main():
    assert pairs_removed(np.array([0, 0.05, 5.0]), np.zeros(3), np.array([15, 15.1, 15.0]), 0.1, np.array([1, 0, 1])).tolist() == [False, True, False]
    t = Table.read(g.ASTRO, memmap=True)
    x, y = g.sky_xy(np.asarray(t["RA"], float), np.asarray(t["DEC"], float))
    m = np.load(g.PHOT)["mag814"]
    pmx, pmy = np.asarray(t["pmra_corrected"], float), np.asarray(t["pmdec_corrected"], float)
    has = np.isfinite(pmx) & np.isfinite(pmy)
    mem = ~has | (np.hypot(pmx - np.nanmedian(pmx), pmy - np.nanmedian(pmy)) < 4.5)
    f = np.isfinite(x) & np.isfinite(y) & np.isfinite(m)
    fp = g.footprint(x[f], y[f])
    hc = f & mem & g.in_core(fp, x, y)
    r = np.hypot(x, y)
    tb = pq.read_table(g.DR4, columns=["ra", "dec", "phot_g_mean_mag", "P", "astrometry_origin", "pma_res", "pmd_res"])
    c = {k: tb.column(k).to_numpy(zero_copy_only=False) for k in tb.column_names}
    gx, gy = g.sky_xy(c["ra"].astype(float), c["dec"].astype(float))
    off = json.loads((g.HERE / "gaia_dr4_check.json").read_text())["offset_arcsec"]
    gx, gy, gm = gx + off[0], gy + off[1], c["phot_g_mean_mag"].astype(float)
    ok = np.isfinite(gx) & np.isfinite(gy) & np.isfinite(gm) & (gm < 20.5) & (np.hypot(gx, gy) < E[-1] + 5)
    gx, gy, gm = gx[ok], gy[ok], gm[ok]
    P, org = c["P"].astype(float)[ok], c["astrometry_origin"].astype(str)[ok]
    pmf = np.isfinite(c["pma_res"].astype(float))[ok]
    sea, gr = org == SEA, np.hypot(gx, gy)
    tw = twins(gx, gy, gm, sea, 0.3, 1.0)
    uniq = ~tw
    p0 = np.where(np.isfinite(P), P, 0.0)
    gin = g.in_core(fp, gx, gy)
    ann = lambda s, w=None: g.ann(gr[s], None if w is None else w[s])  # noqa: E731

    def total(sel, u):
        ns, nn, sp = ann(sel & u & sea), ann(sel & ~sea), ann(sel & ~sea, p0)
        return sp + ns * sp / np.maximum(nn, 1), ns, nn, sp

    # sensitivity masks
    pref = np.where(sea, 0, np.where(org == "crowded_field_source", 1, 2))
    ui = np.flatnonzero(uniq)
    masks = {}
    for rad in (0.1, 0.3):
        mk = uniq.copy()
        mk[ui[pairs_removed(gx[ui], gy[ui], gm[ui], rad, pref[ui])]] = False
        masks[rad] = mk
    tw5 = twins(gx, gy, gm, sea, 0.5, 99.0)
    ht = cKDTree(np.c_[x[f], y[f]])
    hall = np.isfinite(x) & np.isfinite(y)
    ha = cKDTree(np.c_[x[hall], y[hall]])
    mi = m[f]
    gt = cKDTree(np.c_[gx[ui], gy[ui]])
    n22 = g.ann(r[hc & (m < 22.0)])
    mid = np.sqrt(E[1:] * E[:-1])
    np.set_printoptions(linewidth=220, precision=3, suppress=True)
    out = {"edges": E.tolist(), "R_mid": mid.tolist(), "mge_integral": g.mge_annulus(E[:-1], E[1:]).tolist(), "n_hst22": n22.tolist(),
           "sea_finite_pm": float(pmf[sea].mean()), "sea_twin_frac": float(tw[sea].mean()), "limits": {}}
    print("SEA finite PM", out["sea_finite_pm"], "twin fraction", out["sea_twin_frac"], "\nR", mid)
    nohst = E[:-1] >= 350
    score = {}
    for lim in LIMS:
        b = gm < lim
        n, ns, nn, sp = total(b, uniq)
        # (c): colour and match of unique DR4 stars in the footprint
        s = np.flatnonzero(b & uniq & gin)
        d, i = ht.query(np.c_[gx[s], gy[s]], distance_upper_bound=0.2)
        hit = np.isfinite(d)
        dany, _ = ha.query(np.c_[gx[s], gy[s]], distance_upper_bound=0.2)
        with np.errstate(invalid="ignore", divide="ignore"):
            rev = g.ann(gr[s][hit]) / g.ann(gr[s])
            rev_any = g.ann(gr[s][np.isfinite(dany)]) / g.ann(gr[s])
        dm = gm[s][hit] - mi[i[hit]]
        near = np.abs(dm - g.G_MINUS_I) < 0.75
        top = near & (gm[s][hit] > lim - 0.5)
        colour = {}
        for o in np.unique(org):
            k = top & (org[s][hit] == o)
            j = np.digitize(gr[s][hit], E) - 1
            colour[o] = [float(np.median(dm[k & (j == a)])) if (k & (j == a)).sum() > 15 else None for a in range(12)]
        # forward completeness at the F814W equivalent of the limit
        ilim = lim - float(np.median(dm[top]))
        h = np.flatnonzero(hc & (m < ilim))
        seen = np.array([bool(q) and bool(np.any(np.abs(gm[ui[q]] - g.G_MINUS_I - m[k]) < 0.75))
                         for k, q in zip(h, gt.query_ball_point(np.c_[x[h], y[h]], 0.2))])
        nh = g.ann(r[h])
        cf = g.ann(r[h][seen]) / np.maximum(nh, 1)
        z = (E[:-1] >= 250) & (E[1:] <= 350)
        cf = np.where(nohst, np.sum(cf[z] * nh[z]) / nh[z].sum(), cf)
        nin = total(b & gin, uniq)[0]
        w = (E[:-1] >= 200) & (E[1:] <= 350)
        q, e = nin[w] / cf[w] / n22[w], np.sqrt(1 / nin[w] + 1 / n22[w])
        q0 = np.sum(q / (q * e) ** 2) / np.sum(1 / (q * e) ** 2)
        score[lim] = float(np.sqrt(np.sum(((q / q0 - 1) / e) ** 2) / np.sum(1 / e**2)))
        with np.errstate(invalid="ignore", divide="ignore"):
            L = {"N": n.tolist(), "c": cf.tolist(), "n_sea": ns.tolist(), "n_nonsea": nn.tolist(), "f814w_equiv": ilim,
                 "reverse_match": rev.tolist(), "reverse_match_any": rev_any.tolist(), "colour_top_half_mag": colour, "n_hst": nh.tolist(),
                 "dr4_over_hst_same_limit": (nin / np.where(nh > 0, nh, np.nan)).tolist(),
                 "corr_over_hst22_200_350": (q / q0).tolist(), "e_200_350": e.tolist(), "scatter_200_350": score[lim],
                 "alt_ratio": {"sea_P1": ((sp + ns) / n).tolist(), "no_twin_removal": (total(b, np.ones(len(uniq), bool))[0] / n).tolist(),
                               "twin_0p5_any_mag": (total(b, ~tw5)[0] / n).tolist(),
                               **{f"pairs_removed_{k}": ((ann(b & v) / ann(b & uniq))).tolist() for k, v in masks.items()}}}
        out["limits"][f"{lim:g}"] = L
        print(f"\nG < {lim} (F814W < {ilim:.3f})")
        for k in ("N", "c", "reverse_match", "reverse_match_any", "dr4_over_hst_same_limit", "corr_over_hst22_200_350"):
            print(f"  {k:26s}", np.array(L[k]))
        for k, v in L["alt_ratio"].items():
            print(f"  alt {k:22s}", np.array(v))
        for k, v in colour.items():
            print(f"  G-F814W {k:24s}", v)
        print("  scatter", round(score[lim], 4), flush=True)
    out["glim_best"] = f"{min(score, key=score.get):g}"
    print("\nglim_best", out["glim_best"], score)
    (g.HERE / "gaia_dr4_unique.json").write_text(json.dumps(out, indent=1, default=float))
    print("=== DR4_UNIQUE_COUNTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
