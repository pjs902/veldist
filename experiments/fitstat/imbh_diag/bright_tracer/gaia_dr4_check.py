#!/usr/bin/env python3
"""Doc 21, test D1: HST bright star counts against Gaia DR4 member counts at 100-700", and the DR4 completeness curve
that the current MGE's Gaia input uses (numdens dr4_gaia_inputs: c_DR4 = c_VB21 x DR4/VB21 ratio, G < 18 inside 800").

Runs with the popdyn-omegaCen venv python (has pyarrow; ENV_mkl has no parquet reader); numpy/astropy/pyarrow/scipy only.
1. HST: oMEGACat stars with F814W (photometry file), |PM - median| < 4.5 mas/yr where a PM exists; F814W footprint
   (as measure_bright_density.py).  G -> F814W: F814W = G - 0.673 (median of matched pairs, doc 21 first run).
2. DR4: membership_v3_dr4wide members (non-SEA, finite P); P-weighted counts S(G < 18) and S(G < 19).
3. Per annulus inside the HST footprint: S_DR4 / N_HST, the direct DR4 detection fraction of HST stars (0.2" match,
   |G - 0.673 - F814W| < 0.75, bulk offset removed), and (S_DR4 / c_s) / N_HST with c_s the numdens bright curve.
4. Outside: (S_DR4 / c_s) against the current MGE integrated over full annuli to 1500".
Output: gaia_dr4_check.json (HERE).
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from astropy.table import Table
from scipy.spatial import cKDTree

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
HERE = W / "dr4std/imbh_diag/bright_tracer"
ASTRO = W / "addback_ell/data/astrometry.fits"
PHOT = W / "dr4std/imbh_diag/hybrid/phot_qual.npz"
MGE = W / "dr4std/pack_v2_gg_floor/mge.ecsv"
DR4 = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/dr4_gc/research/omegaCen/gaia_dr4/results/membership_v3_dr4wide/members_v2.parquet")
COMPL = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/dr4_gc/research/omegaCen/numdens_dr4/out/gaia_dr4_completeness.npz")
RA0, DEC0, PA_KIN = 201.696833, -47.479569, 104.3  # rebuild_hst_pm_gg (DYNAMITE frame)
G_MINUS_I = 0.673
PIX, BLOCK = 2.0, 4
EDGES = np.array([50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 325, 350, 400, 450, 550, 700, 900, 1200, 1500])
NORM = (150.0, 200.0)


def sky_xy(ra, dec):
    ra_r, de_r, r0, d0 = np.radians(ra), np.radians(dec), np.radians(RA0), np.radians(DEC0)
    x = -np.cos(de_r) * np.sin(ra_r - r0) * 206264.806
    y = (np.sin(de_r) * np.cos(d0) - np.cos(de_r) * np.sin(d0) * np.cos(ra_r - r0)) * 206264.806
    return x, y


def footprint(x, y):
    """Same rule as measure_bright_density.footprint (8" blocks with >= 3 stars, eroded by one block)."""
    ext = min(max(np.abs(x).max(), np.abs(y).max()), 1200.0)
    half = PIX * BLOCK * np.ceil(ext / (PIX * BLOCK) + 1)
    nb = int(round(2 * half / (PIX * BLOCK)))
    eb = np.linspace(-half, half, nb + 1)
    cnt, _, _ = np.histogram2d(y, x, bins=[eb, eb])
    cov = cnt >= 3
    core = cov.copy()
    core[1:] &= cov[:-1]
    core[:-1] &= cov[1:]
    core[:, 1:] &= cov[:, :-1]
    core[:, :-1] &= cov[:, 1:]
    core[[0, -1]] = False
    core[:, [0, -1]] = False
    return {"half": half, "eb": eb, "core": core, "nb": nb}


def in_core(fp, x, y):
    s = PIX * BLOCK
    ok = np.isfinite(x) & np.isfinite(y)  # NaN positions: excluded explicitly (the int cast of NaN is undefined)
    ix = np.floor((np.where(ok, x, -1e9) + fp["half"]) / s).astype(int)
    iy = np.floor((np.where(ok, y, -1e9) + fp["half"]) / s).astype(int)
    ok &= (ix >= 0) & (ix < fp["nb"]) & (iy >= 0) & (iy < fp["nb"])
    out = np.zeros(len(x), bool)
    out[ok] = fp["core"][iy[ok], ix[ok]]
    return out


def ann(r, w=None):
    j = np.digitize(r, EDGES) - 1
    ok = (j >= 0) & (j < len(EDGES) - 1)
    return np.bincount(j[ok], None if w is None else w[ok], minlength=len(EDGES) - 1)[: len(EDGES) - 1].astype(float)


def mge_annulus(rin, rout):
    """Current MGE integrated over full circular annuli (I units x arcsec^2), elliptical Gaussians, numerical in R."""
    t = Table.read(MGE)
    out = []
    for a, b in zip(rin, rout):
        rr = np.linspace(a, b, 200)
        phi = np.linspace(0, 2 * np.pi, 181)[:-1]
        R, P = np.meshgrid(rr, phi, indexing="ij")
        xm, ym = R * np.cos(P), R * np.sin(P)
        sb = sum(float(g["I"]) * np.exp(-(xm**2 + (ym / float(g["q"])) ** 2) / (2 * float(g["sigma"]) ** 2)) for g in t)
        out.append(np.trapezoid(sb.mean(1) * 2 * np.pi * rr, rr))
    return np.array(out)


def main():
    t = Table.read(ASTRO, memmap=True)
    ph = np.load(PHOT)
    x, y = sky_xy(np.asarray(t["RA"], float), np.asarray(t["DEC"], float))
    m814 = ph["mag814"]
    pmx, pmy = np.asarray(t["pmra_corrected"], float), np.asarray(t["pmdec_corrected"], float)
    has = np.isfinite(pmx) & np.isfinite(pmy)
    member = ~has | (np.hypot(pmx - np.nanmedian(pmx), pmy - np.nanmedian(pmy)) < 4.5)
    f814 = np.isfinite(x) & np.isfinite(m814)
    fp = footprint(x[f814], y[f814])
    core = f814 & in_core(fp, x, y)
    r = np.hypot(x, y)
    tb = pq.read_table(DR4, columns=["ra", "dec", "phot_g_mean_mag", "P", "astrometry_origin"])  # no pandas in this env
    col = {c: tb.column(c).to_numpy(zero_copy_only=False) for c in tb.column_names}
    keep = (col["astrometry_origin"] != "gaia_source_environment") & np.isfinite(col["phot_g_mean_mag"].astype(float))
    gx, gy = sky_xy(col["ra"][keep].astype(float), col["dec"][keep].astype(float))
    gm, gp = col["phot_g_mean_mag"][keep].astype(float), col["P"][keep].astype(float)
    gr = np.hypot(gx, gy)
    gin = in_core(fp, gx, gy)
    res = {"edges": EDGES.tolist(), "g_minus_i": G_MINUS_I, "n_dr4": int(len(gm)), "norm": NORM}
    # bulk offset from bright pairs
    hs = core & (m814 < 21)
    tree = cKDTree(np.c_[x[hs], y[hs]])
    b = gin & (gm < 18)
    d, i = tree.query(np.c_[gx[b], gy[b]], distance_upper_bound=0.5)
    ok = np.isfinite(d)
    off = np.median(np.c_[x[hs][i[ok]] - gx[b][ok], y[hs][i[ok]] - gy[b][ok]], 0)
    res["offset_arcsec"] = off.tolist()
    gtree = cKDTree(np.c_[gx + off[0], gy + off[1]])
    c = np.load(COMPL)
    cs = lambda rr: np.interp(np.log(rr), np.log(c["bright_rc"]), c["bright_c_s"])  # noqa: E731
    res["numdens_bright_c_s"] = {"rc": c["bright_rc"].tolist(), "c": c["bright_c_s"].tolist()}
    mid = np.sqrt(EDGES[:-1] * EDGES[1:])
    res["R_mid"] = mid.tolist()
    for glim in (18.0, 19.0):
        ilim = glim - G_MINUS_I
        hb = core & member & (m814 < ilim)
        n_h = ann(r[hb])
        fin = np.isfinite(gp)
        s_g = ann(gr[gin & fin & (gm < glim)], gp[gin & fin & (gm < glim)])
        n_graw = ann(gr[gin & (gm < glim)])
        seen = np.zeros(hb.sum(), bool)
        hm = m814[hb]
        for k, cand in enumerate(gtree.query_ball_point(np.c_[x[hb], y[hb]], 0.2)):
            if cand:
                seen[k] = np.any(np.abs(gm[cand] - G_MINUS_I - hm[k]) < 0.75)
        c_direct = ann(r[hb][seen]) / np.maximum(n_h, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            rat = s_g / n_h
            corr = s_g / cs(mid) / n_h
        w = (EDGES[:-1] >= NORM[0]) & (EDGES[1:] <= NORM[1])
        key = f"G{glim:g}"
        res[key] = {"n_hst": n_h.tolist(), "sum_P_dr4": s_g.tolist(), "n_dr4_raw": n_graw.tolist(),
                    "dr4_over_hst": rat.tolist(), "c_direct": c_direct.tolist(),
                    "dr4_corr_over_hst_norm": (corr / np.nansum(s_g[w] / cs(mid[w])) * np.nansum(n_h[w])).tolist(),
                    "e_rel": np.sqrt(1 / np.maximum(n_h, 1) + 1 / np.maximum(n_graw, 1)).tolist()}
        print(key, "c_direct", np.round(c_direct, 3), "\n  corr/HST", np.round(res[key]["dr4_corr_over_hst_norm"], 3), flush=True)
    # full annuli: DR4 corrected (G < 18) against the MGE, normalised at 700-900"
    fin = np.isfinite(gp) & (gm < 18)
    s_full = ann(gr[fin], gp[fin])
    m_full = mge_annulus(EDGES[:-1], EDGES[1:])
    v = s_full / cs(mid) / m_full
    w = (EDGES[:-1] >= 700) & (EDGES[1:] <= 900)
    res["dr4corr_over_mge_full_norm700_900"] = (v / v[w].mean()).tolist()
    res["full_sum_P_G18"] = s_full.tolist()  # raw P-weighted DR4 G < 18 counts in full annuli (refit_mge.py input)
    res["full_mge_integral"] = m_full.tolist()
    res["full_c_s"] = cs(mid).tolist()
    res["dr4raw_over_mge_full_norm700_900"] = ((s_full / m_full) / (s_full[w] / m_full[w]).mean()).tolist()
    (HERE / "gaia_dr4_check.json").write_text(json.dumps(res, indent=1, default=float))
    print("=== GAIA_DR4_CHECK COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
