"""DR4 replacements for the three Gaia-based inputs of run_direct.load_data (see mge/docs/DR4_GAIA_INPUTS.md, section 2 for the choices).

  (a) Gaia VB21 sector points  (radius ["], angle [deg from major axis], counts [DECam ADU/arcsec^2], err [fractional], grp 1 = bright G<18 inside --rsplit, 2 = all beyond)
  (b) S8 radial table          (n, 6): R_w, SB [same units], err [fractional], N [net members], a, b  -- 1200-2700'' and 2700-rad_hi'' greedy bins of >= nmin members
  (c) Gaia members shape bins  (4, n): R, q, err, n_points; first-order (F.binned) and the R5-refined/"corrected" (shape_points.reconciled_shape) versions

Input: members parquet of gaia_dr4/analysis/membership_v2.py (columns used: ra, dec, phot_g_mean_mag, P, astrometry_origin).  Every star is weighted by P (no hard
membership cut); SEA rows and rows with P = NaN are excluded, and the radius where P stops being defined is detected and used as the outer limit.
Output: <outdir>/gaia_dr4_inputs.npz (+ gaia_dr4_diag.json, gaia_dr4_completeness.npz, gaia_dr4_shape_rows.csv).  numpy / pandas / scipy / astropy only; the only Python
loops are over rings, sectors and annuli (O(1e3)), never over stars.

Run (from mge/scripts):  python dr4_gaia_inputs.py MEMBERS.parquet OUTDIR [--z5 ../data/fit_FIDUCIAL_v5.npz] [--jwst ../../data/profile_2arcsec_circular_mag22.fits]
Use:  MGE_GAIA_DIR=OUTDIR python run_final.py ...   (run_direct.load_data then reads the file instead of the DR3 inputs).
"""
import argparse, json, pathlib
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq

HERE = pathlib.Path(__file__).resolve().parent
RA0, DEC0 = 201.6970988, -47.4794533         # legacy.CENTRE (AvdM10); offsets x West+, y North+ [arcsec]
ARCSEC = 206264.806
PIX = 10.0
NSEC_PHOTO, NSEC_M2 = 19, 24                  # sector-photometry angles 0..90 step 5; m=2 fit sectors (plot_fits.NSEC)
D53_FALLBACK = {"Gaia bright": 1.12970033, "Gaia all": 1.60185381, "S8": 1.0}   # shape_error_scale of fit_FIDUCIAL_v5.npz (DR3 fits), used if --z5 lacks it
DQ_MAX = 0.06


# ------------------------------------------------------------------ members
def to_west_north(ra, dec):
    """Gnomonic offsets [arcsec] about (RA0, DEC0), x West+, y North+ (legacy.tangent_xy to ~1e-3 relative within 106')."""
    a, d, a0, d0 = np.radians(ra), np.radians(dec), np.radians(RA0), np.radians(DEC0)
    cc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / cc
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cc
    return -xi * ARCSEC, eta * ARCSEC


def load_members(path, gmax, log):
    t = pd.read_parquet(path, columns=["source_id", "ra", "dec", "phot_g_mean_mag", "P", "astrometry_origin"])
    t = t[(t["phot_g_mean_mag"] < gmax) & (t["astrometry_origin"] != "gaia_source_environment")]   # SEA excluded (user decision)
    x, y = to_west_north(t["ra"].values, t["dec"].values)
    R, P, G = np.hypot(x, y), t["P"].values.astype(float), t["phot_g_mean_mag"].values.astype(float)
    # P is NaN beyond the radius the membership was run to (and for a few stars without a usable astrometric solution): find where it stops being defined
    ring = (R // 300).astype(int)
    n_ring = np.bincount(ring); fin = np.bincount(ring, np.isfinite(P).astype(float)) / np.maximum(n_ring, 1)
    bad = np.flatnonzero((fin < 0.5) & (n_ring > 100))
    r_valid = float(bad[0] * 300) if bad.size else float(np.floor(R.max() / 10) * 10)
    log["r_valid_arcsec"], log["n_nan_P_inside_r_valid"], log["n_stars_G_lt_gmax_nonSEA"] = r_valid, int((np.isnan(P) & (R < r_valid)).sum()), int(len(t))
    k = np.isfinite(P) & (R < r_valid)
    assert np.all(P[k] >= 0) and np.all(P[k] <= 1.0 + 1e-9), "P outside [0,1]"
    ring = (R[k] // 300).astype(int)       # outer rings: how much of the sum P is low-P leakage (see --include-outer)
    sp, n9 = np.bincount(ring, P[k]), np.bincount(ring, P[k] > 0.9)
    log["outer_rings_sumP_and_N_P_gt_0.9"] = {int(i * 300): [float(sp[i]), int(n9[i])] for i in range(12, len(sp))}
    return x[k], y[k], R[k], P[k], G[k], r_valid, t["source_id"].values[k].astype(np.int64)


# ------------------------------------------------------------------ pixel grid and geometry
class Grid:
    """Square grid of PIX'' cells centred on the cluster centre (centre cell c0); x West+, y North+; major axis at PA (N through E), axis ratio 1 - eps."""
    def __init__(self, half, pa, eps):
        self.c0 = int(np.ceil(half / PIX)) + 1
        self.n = 2 * self.c0 + 1
        j, i = np.meshgrid(np.arange(self.n) - self.c0, np.arange(self.n) - self.c0)      # j: West (columns), i: North (rows)
        self.xw, self.yn = j * PIX, i * PIX
        self.R = np.hypot(self.xw, self.yn)
        p = np.radians(pa)
        self.u = -self.xw * np.sin(p) + self.yn * np.cos(p)            # along the major axis (fl_common.sb_map)
        self.v = -self.xw * np.cos(p) - self.yn * np.sin(p)
        q = 1.0 - eps
        self.a = np.hypot(self.u, self.v / q)                          # major-axis-equivalent elliptical radius
        self.ang = np.degrees(np.arctan2(np.abs(self.v) / q, np.abs(self.u)))   # 0..90 from the major axis (the model's sector angle)
        self.quad = (self.u >= 0) * 2 + (self.v >= 0)

    def image(self, x, y, w):
        ix, iy = np.rint(x / PIX).astype(int) + self.c0, np.rint(y / PIX).astype(int) + self.c0
        ok = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        return np.bincount(iy[ok] * self.n + ix[ok], w[ok], minlength=self.n ** 2).reshape(self.n, self.n)


# ------------------------------------------------------------------ completeness tied to JWST
def log_rings(rmax):
    return np.append(10 ** np.arange(1.0, np.log10(rmax) - 0.05, 0.1), rmax)     # gaia_rmin.py's rings


def jwst_rings(jw, edges, hi):
    """JWST completeness-corrected density [arcsec^-2] and error in the given annuli (bins by r_mean); NaN where the annulus is not inside [0, hi]."""
    rm, den = np.asarray(jw["r_mean"], float), np.asarray(jw["counts_corr"], float)
    area = np.asarray(jw["area"], float)
    e = np.asarray(jw["e_density"], float) * np.where(rm > 500, 1.36, 1.0)    # numdens/CLAUDE.md error-bar test
    rho, err = np.full(len(edges) - 1, np.nan), np.full(len(edges) - 1, np.nan)
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        s = (rm >= a) & (rm < b) & (area > 0)
        if b <= hi and s.sum() >= 2:
            rho[k] = den[s].sum() / area[s].sum(); err[k] = np.sqrt(np.sum((e[s] * area[s]) ** 2)) / area[s].sum()
    return rho, err


def completeness(R, P, sel, rmax, jw, a, log, tag):
    """c'(R) = circular-annulus DR4 member density / JWST completeness-corrected density (JWST units), where JWST has data.
    Normalisation: k = median of that ratio over the overlap window [norm_lo, norm_hi] (JWST azimuthal coverage 0.3-1 there); beyond norm_lo DR4 is taken complete
    (c' = k).  Inside norm_lo c' follows the ratio.  The ratio over 150-650'' is stored as a diagnostic (a trend there is a population gradient or JWST patch bias, NOT used)."""
    edges = log_rings(rmax); rc = np.sqrt(edges[1:] * edges[:-1])
    area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    n = np.histogram(R[sel], edges, weights=P[sel])[0]; n2 = np.histogram(R[sel], edges, weights=P[sel] ** 2)[0]
    rho_d = n / area; err_d = np.hypot(np.sqrt(n2) / np.maximum(n, 1e-9), 0.03)       # Poisson-with-weights (+) 3 % (the S8 table's floor)
    rho_j, err_j = jwst_rings(jw, edges, 700.0)
    ratio = rho_d / rho_j
    w = (rc >= a.norm_lo) & (rc <= a.norm_hi) & np.isfinite(ratio)
    k = float(np.median(ratio[w]))
    fin = np.flatnonzero(np.isfinite(ratio) & (rc <= a.follow_to))
    tail = k if a.follow_to <= a.norm_lo else float(np.median(ratio[fin[-3:]]))     # beyond the last JWST ring c' is clamped (gaia_rmin's right=c_s[-1])
    c_raw = np.where(rc <= max(a.follow_to, a.norm_lo), np.nan_to_num(ratio, nan=0.0), tail)
    c_raw = np.where((rc >= a.norm_lo) & (rc <= a.follow_to) & ~np.isfinite(ratio), tail, c_raw)
    c_s = gaussian_filter1d(c_raw, 1.0, mode="nearest")
    t = (rc >= 150) & (rc <= 650) & np.isfinite(ratio)
    sl = np.polyfit(np.log(rc[t]), np.log(ratio[t] / k), 1, w=1 / np.hypot(err_d[t], err_j[t] / rho_j[t]))
    log[tag] = dict(k=k, c_tail_over_k=tail / k, norm_ring_ratios=(ratio[w] / k).tolist(), norm_ring_scatter=float(np.std(ratio[w] / k)),
                    rho_dr4_per_arcsec2_at_norm=float(np.median(rho_d[w])), ring_centres_arcsec=rc[np.isfinite(ratio)].tolist(), ratio_over_k=(ratio / k)[np.isfinite(ratio)].tolist(),
                    dlnratio_dlnR_150_650=float(sl[0]))
    return dict(rc=rc, c_s=c_s, c_raw=c_raw, k=np.float64(k), rho_d=rho_d, rho_j=rho_j, edges=edges)


def cfun_of(C):
    return lambda r: np.interp(np.log(np.clip(r, 1e-3, None)), np.log(C["rc"]), C["c_s"], left=0.0, right=C["c_s"][-1])


def rmin_rule(R, phi, P, sel, C, a, rmax):
    """gaia_v3.py: smallest R beyond which c/k >= cmin and every one of 12 wedges holds >= 10 weighted members in all annuli."""
    e = C["edges"]; wd = np.minimum((np.mod(phi, 2 * np.pi) / (2 * np.pi) * 12).astype(int), 11)
    ri = np.searchsorted(e, R[sel], side="right") - 1
    ok = (ri >= 0) & (ri < len(e) - 1)
    sec = np.bincount(ri[ok] * 12 + wd[sel][ok], P[sel][ok], minlength=(len(e) - 1) * 12).reshape(-1, 12)
    keep = ((sec >= 10).all(1) & (C["c_s"] / C["k"] >= a.cmin)) | (e[1:] > rmax)      # only annuli the sample is used in (bright: inside rsplit)
    bad = np.flatnonzero(~keep)
    return float(e[bad.max() + 1] if bad.size else e[0])


# ------------------------------------------------------------------ completeness tied to VB21 (default): DR4 / VB21 of the same stars
def load_vb21(path):
    """VB21 omega Cen catalogue (gaia_rmin.load_gaia's file): source_id (read as int64: 19 digits), ra, dec, g_mag, memberprob."""
    t = pd.read_csv(path, sep=r"\s+", skiprows=1, header=None, usecols=[0, 1, 2, 12, 16], names=["sid", "ra", "dec", "g", "p"], dtype={"sid": np.int64})
    x, y = to_west_north(t["ra"].values, t["dec"].values)
    return t["sid"].values, np.hypot(x, y), t["g"].values.astype(float), t["p"].values.astype(float)


def vb21_tie(a, sid, R, P, G, r_valid, z5, log):
    """c_DR4(R) = c_VB21(R) x r(R): c_VB21 = the DR3 chain's stored completeness curve (gaia_completeness[_bright].npz, de Boer-tied, 1 on its plateau), r(R) = sum P_DR4 /
    sum memberprob_VB21 in 0.1-dex rings for the same G sample (bright G < gbright; all G < gmax), measured where VB21 has data (R <= its cone edge).  counts / c_DR4 is then
    in the VB21/DR3 calibrated units (fluxratio and K chain unchanged) wherever the two overlap.  Beyond the VB21 cone r is held at the median of its last 3 rings.  In the
    core VB21 itself is incomplete (c_VB21 < 0.2 inside ~200''): r there is a real DR4-over-VB21 gain, but c_VB21 (hence the absolute level) is only the de Boer-based DR3
    extrapolation; the rmin floor keeps the sector points outside it by default."""
    vs, vR, vG, vp = load_vb21(a.vb21)
    order = np.argsort(sid); pos = np.clip(np.searchsorted(sid[order], vs), 0, len(sid) - 1); hit = sid[order][pos] == vs
    gb, rb = [0, 16, 17, 18, 19, 20], [0, 200, 400, 800, 1200, 2400]
    mem = vp > 0.5          # VB21 members present in the DR4 weighted sample (G < gmax, non-SEA, finite P)
    log["match_fraction_vb21_members_by_G"] = {f"{lo}-{hi}": float(hit[mem & (vG >= lo) & (vG < hi)].mean()) for lo, hi in zip(gb[:-1], gb[1:])}
    log["match_fraction_vb21_members_by_R"] = {f"{lo}-{hi}": float(hit[mem & (vR >= lo) & (vR < hi)].mean()) for lo, hi in zip(rb[:-1], rb[1:])}
    log["match_fraction_vb21_members_G_lt_gmax_inside_rvalid"] = float(hit[mem & (vG < a.gmax) & (vR < r_valid)].mean())
    gm = np.where(hit, G[order][pos], np.nan)
    log["median_dG_dr4_minus_vb21_matched_members"] = float(np.nanmedian((gm - vG)[hit & mem]))
    rcov = float(np.floor(vR.max() / 10) * 10)
    edges = log_rings(min(r_valid, rcov)); rc = np.sqrt(edges[1:] * edges[:-1])
    full = log_rings(r_valid); rcf = np.sqrt(full[1:] * full[:-1])

    def ratio(selD, selV):
        n4 = np.histogram(R[selD], edges, weights=P[selD])[0]; nv = np.histogram(vR[selV], edges, weights=vp[selV])[0]
        n42 = np.histogram(R[selD], edges, weights=P[selD] ** 2)[0]
        r = np.where(nv >= 30, n4 / np.maximum(nv, 1e-9), np.nan)
        return r, np.hypot(np.sqrt(n42) / np.maximum(n4, 1e-9), 1 / np.sqrt(np.maximum(nv, 1)))
    slices = {"G<16": (0, 16), "16-17": (16, 17), "17-18": (17, 18), "18-19": (18, 19), "19-20": (19, a.gmax)}
    diag = {nm: ratio((G >= lo) & (G < hi), (vG >= lo) & (vG < hi))[0] for nm, (lo, hi) in slices.items()}
    out, curves = {}, {}
    for tag, hi_g, npz in (("bright", a.gbright, a.cvb21_bright), ("all", a.gmax, a.cvb21_all)):
        r, er = ratio(G < hi_g, (vG < hi_g) if tag == "bright" else np.ones(len(vG), bool))   # "all": DR4 G < gmax over the WHOLE VB21 catalogue (it reaches G ~ 21), which is what the DR3 calibration was built on
        good = np.isfinite(r)
        rf = np.interp(np.log(rcf), np.log(rc[good]), r[good])       # end values held outside the measured rings
        tail = float(np.median(r[good][-3:])); rf = np.where(rcf > rc[good][-1], tail, rf)
        cv = np.load(npz); cvb = np.interp(np.log(rcf), np.log(cv["R"]), cv["c_smooth"], left=0.0, right=float(cv["c_smooth"][-1]))
        c_s = cvb * rf
        out[tag] = dict(rc=rcf, c_s=c_s, c_raw=c_s, k=np.float64(c_s[-1]), edges=full, ratio=r, ratio_err=er, ring_rc=rc, c_vb21=cvb)
        curves[tag] = dict(ring_centres=rc[good].tolist(), ratio=r[good].tolist(), tail_ratio=tail)
    log["vb21_tie"] = dict(curves=curves, vb21_cone_edge=rcov, ratio_by_G_slice={k: {int(round(x_)): (None if not np.isfinite(v_) else round(float(v_), 4)) for x_, v_ in zip(rc, v)} for k, v in diag.items()})
    # K: 20-37.5' overlap of the S8-like table with the VB21 corrected profile (s8_v5.scale_constant: same annuli, inverse-variance mean)
    ca_ = np.load(a.cvb21_all); cvall = lambda r_: np.interp(np.log(r_), np.log(ca_["R"]), ca_["c_smooth"], right=float(ca_["c_smooth"][-1]))
    e = np.geomspace(1200.0, 2250.0, 7); rows = []
    for lo, hi in zip(e[:-1], e[1:]):
        sD = (R >= lo) & (R < hi); sV = (vR >= lo) & (vR < hi)
        nD = P[sD].sum(); rows.append((np.sqrt(lo * hi), np.sum(vp[sV] / cvall(vR[sV])) / nD, np.sqrt(np.sum(P[sD] ** 2)) / nD))
    rows = np.array(rows); w8 = 1 / rows[:, 2] ** 2
    K4 = float(np.sum(w8 * rows[:, 1]) / w8.sum())
    log["K_vb21_overlap_1200_2250"] = dict(K=K4, K_dr3_s8=float(z5["s8_K"]), rows=rows.tolist())
    return out["all"], out["bright"], K4


# ------------------------------------------------------------------ sector photometry (mgefit-like) and point merging
def sector_points(g, corr, raw, raw_w2, valid):
    """Per (log-R ring 24.2/dex, 5-deg sector) means of corr over valid cells; radius = flux-weighted elliptical radius; fractional error from the quadrant scatter,
    floored by Poisson on the raw weighted counts (and sqrt(sum w^2)/sum w) and 1 %.  Returns r, ang, mean corr per cell, n cells, raw mean per cell, frac err."""
    s = valid & np.isfinite(corr) & (g.a > 0.5)
    ring = (24.2 * np.log10(g.a[s])).astype(int); sec = np.rint(g.ang[s] / (90.0 / (NSEC_PHOTO - 1))).astype(int)
    key, inv = np.unique(ring * 64 + sec, return_inverse=True); m = len(key)
    cv, rv, wv, av, qd = corr[s], raw[s], raw_w2[s], g.a[s], g.quad[s]
    npx = np.bincount(inv, minlength=m).astype(float)
    sc, sr, sw = (np.bincount(inv, v, minlength=m) for v in (cv, rv, wv))
    fl = np.clip(cv, 0, None)
    rad = np.bincount(inv, av * fl, minlength=m) / np.maximum(np.bincount(inv, fl, minlength=m), 1e-300)
    qn = np.bincount(inv * 4 + qd, minlength=4 * m).reshape(m, 4).astype(float)
    qs = np.bincount(inv * 4 + qd, cv, minlength=4 * m).reshape(m, 4)
    with np.errstate(all="ignore"):
        qm = np.where(qn > 0, qs / qn, np.nan)
        nq = np.isfinite(qm).sum(1)
        fe = np.nanstd(qm, 1, ddof=1) / np.nanmean(qm, 1) / np.sqrt(nq)
    fe[nq < 2] = np.nan
    ang = (key % 64) * (90.0 / (NSEC_PHOTO - 1)); mean = sc / npx
    ok = np.isfinite(fe); lr = np.log10(np.maximum(rad, 1e-9))
    for i in np.flatnonzero(~ok):                     # neighbours within 0.1 dex (run_fits._quadrant_errors)
        nb = ok & (np.abs(lr - lr[i]) < 0.1)
        fe[i] = np.median(fe[nb]) if nb.any() else (np.median(fe[ok]) if ok.any() else 0.05)
    with np.errstate(all="ignore"):
        fe = np.maximum.reduce([fe, 1 / np.sqrt(np.maximum(sr, 1.0)), np.sqrt(sw) / sr, np.full(m, 0.01)])
    good = (mean > 0) & (sr > 0)
    return rad[good], ang[good], mean[good], npx[good], (sr / npx)[good], fe[good]


def merge_points(r, a, c, n, craw, fe, nmin):
    """run_v3.merge_points: consecutive rings of a sector merged until the point holds >= nmin raw weighted members (errors propagated, floor 1 %)."""
    R, A, C, FE = [], [], [], []
    for ang in np.unique(a):
        idx = np.flatnonzero(np.isclose(a, ang)); idx = idx[np.argsort(r[idx])]
        groups, acc, tot = [], [], 0.0
        for i in idx:                                  # over ring-sector cells (O(1e3)), not stars
            acc.append(i); tot += craw[i] * n[i]
            if tot >= nmin:
                groups.append(acc); acc, tot = [], 0.0
        if acc:
            if groups: groups[-1] += acc
            else: groups.append(acc)
        for gr in groups:
            gr = np.array(gr); w = c[gr] * n[gr]
            R.append(np.sum(r[gr] * w) / w.sum()); A.append(ang); C.append(w.sum() / n[gr].sum())
            FE.append(max(np.sqrt(np.sum((fe[gr] * w) ** 2)) / w.sum(), 0.01))
    return np.array(R), np.array(A), np.array(C), np.array(FE)


# ------------------------------------------------------------------ m = 2 shape (plot_fits.m2_annuli, r5_refined, r1_imager_slope_bias.fine_slope)
def m2_annuli(g, img, valid, edges):
    sec = np.minimum(((np.arctan2(g.yn, g.xw) + np.pi) / (2 * np.pi) * NSEC_M2).astype(int), NSEC_M2 - 1)
    phik = (np.arange(NSEC_M2) + 0.5) * 2 * np.pi / NSEC_M2 - np.pi
    X = np.c_[np.ones(NSEC_M2), np.cos(phik), np.sin(phik), np.cos(2 * phik), np.sin(2 * phik)]
    sinc = np.sin(2 * np.pi / NSEC_M2) / (2 * np.pi / NSEC_M2)
    out = {k: [] for k in ("R", "S", "a2", "ph", "sig")}
    for a, b in zip(edges[:-1], edges[1:]):
        sel = valid & (g.R >= a) & (g.R < b) & np.isfinite(img)
        cnt = np.bincount(sec[sel], minlength=NSEC_M2).astype(float); tot = np.bincount(sec[sel], img[sel], minlength=NSEC_M2)
        good = cnt >= max(3.0, 0.4 * np.median(cnt[cnt > 0]) if (cnt > 0).any() else 3.0)
        if good.sum() < 14:
            for k in out: out[k].append(np.nan)
            continue
        y = tot[good] / cnt[good]; c, *_ = np.linalg.lstsq(X[good], y, rcond=None)
        s = np.sqrt(np.sum((y - X[good] @ c) ** 2) / (good.sum() - 5))
        out["R"].append(g.R[sel].mean()); out["S"].append(y.mean()); out["a2"].append(np.hypot(c[3], c[4]) / c[0] / sinc)
        out["ph"].append(np.arctan2(c[4], c[3]) / 2); out["sig"].append(s * np.sqrt(2 / good.sum()) / c[0] / sinc)
    return {k: np.array(v, float) for k, v in out.items()}


def slope_n(R, S, deg=3):
    ok = np.isfinite(S) & (S > 0)
    p = np.polyfit(np.log(R[ok]), np.log(S[ok]), min(deg, ok.sum() - 2))
    return lambda r: -np.polyval(np.polyder(p), np.log(r))


def fine_slope(g, img, valid, lo, hi, at):
    e = np.geomspace(lo, hi, 25); Rb, Sb = [], []
    for a, b in zip(e[:-1], e[1:]):
        s = valid & np.isfinite(img) & (g.R >= a) & (g.R < b)
        if s.sum() > 20: Rb.append(g.R[s].mean()); Sb.append(img[s].mean())
    return -np.polyval(np.polyder(np.polyfit(np.log(Rb), np.log(Sb), 2)), np.log(at))


def q_refined(g, img, valid, edge, a2d, ph, R0):
    """r5_refined.q_refined: local quadratic profile (+-50 %), circular mean at m = R ghat(q), q solved so the mock's a2 equals the measured debiased a2."""
    if not np.isfinite(a2d) or a2d <= 0: return np.nan
    e = np.geomspace(R0 / 1.5, R0 * 1.5, 25); rb, sb = [], []
    for a, b in zip(e[:-1], e[1:]):
        s = valid & np.isfinite(img) & (g.R >= a) & (g.R < b)
        if s.sum() > 20: rb.append(g.R[s].mean()); sb.append(img[s].mean())
    p = np.polyfit(np.log(rb), np.log(sb), 2)
    f = np.arctan2(g.yn, g.xw); phi = np.linspace(0, 2 * np.pi, 721)[:-1]

    def a2_of(q):
        lg = float(np.mean(0.5 * np.log(np.cos(phi) ** 2 + np.sin(phi) ** 2 / q ** 2)))
        m = g.R * np.sqrt(np.cos(f - ph) ** 2 + np.sin(f - ph) ** 2 / q ** 2)
        mock = np.exp(np.polyval(p, np.log(np.clip(m, 1.0, None)) - lg))
        return m2_annuli(g, mock, valid, np.asarray(edge))["a2"][0] - a2d
    try: return brentq(a2_of, 0.5, 1.0, xtol=1e-4)
    except ValueError: return np.nan


def fourier_sig(phi, w):
    return np.sqrt(2 * np.sum(w ** 2)) / np.sum(w)


def bin_points(R, q, e, per_dex=4):
    b = np.floor(np.log10(R) * per_dex).astype(int); out = []
    for k in np.unique(b):
        m = b == k; w = 1 / e[m] ** 2
        out.append((np.exp(np.sum(w * np.log(R[m])) / w.sum()), np.sum(w * q[m]) / w.sum(), w.sum() ** -0.5, m.sum()))
    return np.array(out, float).T


def radial_bins(r, w, nmin, lo, hi):
    """legacy.s8_radial_bins (greedy bins of >= nmin net members, the remainder merged into the last bin), vectorised with a cumulative sum."""
    o = np.argsort(r); r, w = r[o], w[o]; m = (r >= lo) & (r < hi); r, w = r[m], w[m]
    cs = np.cumsum(w); edges = [lo]; base = 0.0
    while True:
        i = np.searchsorted(cs, base + nmin)
        if i >= len(cs): break
        edges.append(r[i]); base = cs[i]
    if cs.size and cs[-1] - base > 0 and len(edges) > 1: edges[-1] = hi
    else: edges.append(hi)
    return np.array(edges)


# ------------------------------------------------------------------ main
def build(a):
    log = {"args": {k: (str(v) if isinstance(v, pathlib.Path) else v) for k, v in vars(a).items()}}
    z5 = np.load(a.z5, allow_pickle=True); jw = fits.getdata(a.jwst)
    vb = a.tie == "vb21"
    pa, eps = float(z5["pa_fg"]), float(z5["eps"])
    x, y, R, P, G, r_valid, sid = load_members(a.members, a.gmax, log)
    if a.boot is not None:   # star bootstrap (Poisson(1) weights) for empirical errors of the derived products; seed = a.boot
        P = P * np.random.default_rng(a.boot).poisson(1.0, len(P))
    rad_hi = min(a.rad_hi, r_valid, r_valid if a.include_outer else a.r_outer_limit)    # beyond 86' the sum P is mostly low-P leakage: dropped unless --include-outer
    rfoot = min(a.rfoot, r_valid); phi = np.arctan2(y, x)
    log["rfoot"], log["rad_hi"] = rfoot, rad_hi
    scale = dict(D53_FALLBACK)
    if "tracer_names" in z5.files and "shape_error_scale" in z5.files:
        scale.update({str(n): float(v) for n, v in zip(z5["tracer_names"], z5["shape_error_scale"]) if str(n) in scale})
    log["d53_error_scale_used"] = scale

    # --- unit tie: DECam SB (z5 grp 0, 60-180'') over JWST density in the same annuli -> ADU per (star arcsec^-2); replaces run_fits.flux_ratio's de Boer chain
    g0 = np.asarray(z5["grp"]) == 0; r0, a0, c0 = (np.asarray(z5[k], float)[g0] for k in ("radius", "angle", "counts"))
    wang = np.where((a0 == 0) | (a0 == 90), 0.5, 1.0); ed = np.geomspace(60, 180, 7)
    sb = np.array([np.sum((c0 * wang)[(r0 >= p) & (r0 < q)]) / np.sum(wang[(r0 >= p) & (r0 < q)]) for p, q in zip(ed[:-1], ed[1:])])
    rj, _ = jwst_rings(jw, ed, 1e9)
    fr_j = float(np.median(sb / rj)); log["fluxratio_jwst"] = fr_j; log["fluxratio_jwst_ring_ratios"] = (sb / rj).tolist()
    log["fluxratio_dr3_for_reference"] = float(z5["fluxratio"])

    g = Grid(rfoot, pa, eps)
    split = a.rsplit > 0
    allsel = np.ones(len(R), bool); brsel = G < a.gbright
    if vb:
        C_all, C_b, K4 = vb21_tie(a, sid, R, P, G, r_valid, z5, log)
        fr = float(z5["fluxratio"])                                   # the DR3 calibration, unchanged
    else:
        C_all = completeness(R, P, allsel, r_valid, jw, a, log, "all"); fr = fr_j
    cnt_a = g.image(x, y, P); w2_a = g.image(x, y, P ** 2)
    c_all = cfun_of(C_all)(g.R)
    ca = np.where(c_all / C_all["k"] >= a.cmin, cnt_a / np.where(c_all > 0, c_all, 1), np.nan)
    if split:
        if not vb: C_b = completeness(R, P, brsel, r_valid, jw, a, log, "bright")
        rmin = max(rmin_rule(R, phi, P, brsel, C_b, a, a.rsplit), a.rmin_floor)
        cnt_b = g.image(x[brsel], y[brsel], P[brsel]); w2_b = g.image(x[brsel], y[brsel], P[brsel] ** 2)
        c_b = cfun_of(C_b)(g.R)
        cb = np.where(c_b / C_b["k"] >= a.cmin, cnt_b / np.where(c_b > 0, c_b, 1), np.nan)
        w = (g.R >= 700) & (g.R < 900) & np.isfinite(cb) & np.isfinite(ca)
        kscale = float(np.nanmean(ca[w]) / np.nanmean(cb[w])); log["bright_to_all_continuity_scale_700_900_computed"] = kscale
        if vb: kscale = float(z5["gaia_v3_scale"])                     # the DR3 chain's own bright->all scale (gaia_v3.py l.70): keeps the VB21 level
        log["kscale_applied"] = kscale
        inner = g.R < a.rsplit
        v3 = np.where(inner, cb * kscale, ca); raw = np.where(inner, cnt_b, cnt_a); rw2 = np.where(inner, w2_b, w2_a)
    else:
        rmin = max(rmin_rule(R, phi, P, allsel, C_all, a, rfoot), a.rmin_floor)
        v3, raw, rw2 = ca, cnt_a, w2_a
    log["rmin_arcsec"] = rmin
    valid = (g.R >= rmin) & (g.R <= rfoot) & np.isfinite(v3)

    # --- (a) sector points
    r, an, cm, npx, craw, fe = sector_points(g, v3, raw, rw2, valid)
    R2, A2, C2, E2 = merge_points(r, an, cm, npx, craw, fe, a.nmin)
    out = dict(gaia_radius=R2, gaia_angle=A2, gaia_counts=C2 * fr / PIX ** 2, gaia_err=E2, gaia_grp=np.where(R2 < a.rsplit, 1, 2).astype(np.int64))
    log["n_sector_points"] = int(len(R2))

    # --- (b) S8-like radial table: net members, plateau completeness, same units
    gs = Grid(rad_hi, pa, eps)
    sel = (R >= 1200) & (R < rad_hi)
    cs = cfun_of(C_all)
    tabs = []
    for lo, hi in ((1200.0, 2700.0), (2700.0, rad_hi)):
        if hi <= lo: continue
        edges = radial_bins(R[sel], P[sel], a.nmin, lo, hi)
        for p, q in zip(edges[:-1], edges[1:]):
            m = sel & (R >= p) & (R < q); N = P[m].sum()
            if N <= 0: continue
            ncell = int(((gs.R >= p) & (gs.R < q)).sum()); Rw = np.sum(R[m] * P[m]) / N
            sbv = (K4 * N if vb else N / float(cs(Rw))) / ncell / PIX ** 2 * fr   # vb21: K tied to VB21 over 20-37.5' (the DR3 recipe); jwst: c' = k on the plateau
            tabs.append((Rw, sbv, np.hypot(np.sqrt(np.sum(P[m] ** 2)) / N, 0.03), N, p, q))
    out["s8_radial_table"] = np.array(tabs, float)

    # --- (c) shape bins
    rows = []
    e_b = np.geomspace(rmin, a.rsplit, 8) if split else np.zeros(0)
    e_a = np.geomspace(a.rsplit if split else rmin, 2250.0, 6)
    ed_all = np.concatenate([e_b, e_a[1:]]) if split else e_a
    mb = m2_annuli(g, v3, valid, ed_all); nfun = slope_n(mb["R"], mb["S"])
    cstar = cfun_of(C_b if split else C_all)
    for name, edges, brt in ([("Gaia bright", e_b, True)] if split else []) + [("Gaia all", e_a, False)]:
        m = m2_annuli(g, v3, valid, edges)
        for i, Ri in enumerate(m["R"]):
            if not np.isfinite(Ri): continue
            s = (R >= edges[i]) & (R < min(edges[i + 1], rfoot)) & ((G < a.gbright) if brt else True)
            sg = fourier_sig(phi[s], P[s] / np.maximum(cstar(R[s]), 1e-3)); a2d = np.sqrt(max(m["a2"][i] ** 2 - 2 * m["sig"][i] ** 2, 0.0))
            nu, nf = float(nfun(Ri)), float(fine_slope(g, v3, valid, Ri / 1.5, Ri * 1.5, Ri))
            rows.append(dict(dataset=name, R=Ri, a2d=a2d, sig_ok=bool(a2d > 0 and m["a2"][i] > 3 * sg), q_first=1 - 2 * a2d / nu, dq_first=2 * sg / nu * scale[name],
                             q_refined=q_refined(g, v3, valid, edges[i:i + 2], a2d, m["ph"][i], Ri), err_refined=2 * sg / nf * scale[name], sig=sg))
    # S8 (own members, 20-45'): net-member image, first-order q only (R1 does not cover S8)
    gi = gs.image(x[sel], y[sel], P[sel]); v8 = (gs.R >= 1200) & (gs.R < rad_hi); gi = np.where(v8, gi, np.nan)
    e8 = np.geomspace(1200.0, 2700.0, 5); m = m2_annuli(gs, gi, v8, e8)
    for i, Ri in enumerate(m["R"]):
        if not np.isfinite(Ri): continue
        s = sel & (R >= e8[i]) & (R < e8[i + 1]); sg = fourier_sig(phi[s], P[s])
        a2d = np.sqrt(max(m["a2"][i] ** 2 - 2 * m["sig"][i] ** 2, 0.0)); nf = float(fine_slope(gs, gi, v8, Ri / 1.5, Ri * 1.5, Ri))
        rows.append(dict(dataset="S8", R=Ri, a2d=a2d, sig_ok=bool(a2d > 0 and m["a2"][i] > 3 * sg), q_first=1 - 2 * a2d / nf, dq_first=2 * sg / nf * scale["S8"],
                         q_refined=1 - 2 * a2d / nf, err_refined=2 * sg / nf * scale["S8"], sig=sg))
    T = pd.DataFrame(rows)
    use = T["sig_ok"] & np.isfinite(T["q_first"]) & (T["dq_first"] < DQ_MAX)
    use_c = np.isfinite(T["q_refined"]) & (T["sig_ok"] | (T["dataset"] == "Gaia all")) & (T["err_refined"] > 0)
    out["shape_binned"] = bin_points(T["R"][use].values, T["q_first"][use].values, T["dq_first"][use].values)
    out["shape_binned_corrected"] = bin_points(T["R"][use_c].values, T["q_refined"][use_c].values, T["err_refined"][use_c].values)
    meta = dict(fluxratio_used=fr, fluxratio_jwst=fr_j, k_all=C_all["k"], k_bright=(C_b["k"] if split else np.nan), rmin=rmin, r_valid=r_valid)
    out.update({k: np.float64(v) for k, v in meta.items()})
    return out, T, log, dict(all=C_all, bright=(C_b if split else None))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("members", type=pathlib.Path); ap.add_argument("outdir", type=pathlib.Path)
    ap.add_argument("--z5", type=pathlib.Path, default=HERE.parent / "data/fit_FIDUCIAL_v5.npz", help="DR3 v5 fit npz: geometry (pa_fg, eps), DECam SB points, D53 error scales")
    ap.add_argument("--jwst", type=pathlib.Path, default=HERE.parents[1] / "data/profile_2arcsec_circular_mag22.fits")
    ap.add_argument("--tie", choices=("vb21", "jwst"), default="vb21", help="level/completeness tie: DR4 vs the DR3 chain's VB21 counts (default; fluxratio and K chain unchanged) or JWST")
    ap.add_argument("--vb21", type=pathlib.Path, default=pathlib.Path("/Users/pesmith/research/omegaCen/archival_rv/VB_gaia_clusters/catalogues/NGC_5139_oCen.txt"), help="VB21 NGC 5139 EDR3 catalogue (source_id, g_mag, memberprob)")
    ap.add_argument("--cvb21-all", type=pathlib.Path, default=HERE.parent / "_archive/data/gaia_completeness.npz", help="DR3 chain's c_VB21(R), all members")
    ap.add_argument("--cvb21-bright", type=pathlib.Path, default=HERE.parent / "_archive/data/gaia_completeness_bright.npz", help="DR3 chain's c_VB21(R), G<18")
    ap.add_argument("--r-outer-limit", type=float, default=5160.0, help="86': beyond this the membership is mostly low-P leakage; dropped (table stops here) unless --include-outer")
    ap.add_argument("--include-outer", action="store_true")
    ap.add_argument("--boot", type=int, default=None, help="bootstrap seed: P *= Poisson(1) per star (empirical error runs)")
    ap.add_argument("--gmax", type=float, default=20.0); ap.add_argument("--gbright", type=float, default=18.0)
    ap.add_argument("--rsplit", type=float, default=800.0, help="bright (G<gbright) inside, all beyond (D38/D41); 0 = no split")
    ap.add_argument("--rfoot", type=float, default=1200.0, help="outer radius of the sector points (VB21's role; the S8-like table beyond)")
    ap.add_argument("--rad-hi", type=float, default=4800.0, help="outer radius of the S8-like table (80')")
    ap.add_argument("--nmin", type=float, default=100.0); ap.add_argument("--cmin", type=float, default=0.2, help="c/k floor (gaia_rmin C_MIN)")
    ap.add_argument("--norm-lo", type=float, default=50.0); ap.add_argument("--norm-hi", type=float, default=120.0,
                    help="JWST overlap window [arcsec] that sets the plateau k = DR4 members / JWST counts; DR4 is taken complete (c = k) beyond norm-lo")
    ap.add_argument("--follow-to", type=float, default=650.0, help="c' follows the DR4/JWST ratio up to this radius [arcsec] (JWST has none beyond ~700), then is clamped at the median of the last 3 rings; <= norm-lo: c' = k beyond norm-lo (DR4 taken complete)")
    ap.add_argument("--rmin-floor", type=float, default=200.0, help="innermost Gaia point radius [arcsec] (DR3's rmin_bright was 199.5); lower it to use the DR4 crowded-field gain")
    a = ap.parse_args()
    out, T, log, C = build(a)
    a.outdir.mkdir(parents=True, exist_ok=True)
    np.savez(a.outdir / "gaia_dr4_inputs.npz", **out)
    np.savez(a.outdir / "gaia_dr4_completeness.npz", **{f"{k}_{n}": v for k, c in C.items() if c for n, v in c.items()})
    T.to_csv(a.outdir / "gaia_dr4_shape_rows.csv", index=False, float_format="%.5g")
    json.dump(log, open(a.outdir / "gaia_dr4_diag.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in log.items() if k != "args"}, indent=1, default=float))


if __name__ == "__main__":
    main()
