"""Shared plotting code for the per-dataset shape plots 02a-02f (numdens/mge/scripts); imported, not run directly.

Nothing is remeasured.  The b/a points come from data/shape_view_cache.npz (figs_v5.shape_tracers of the v5 fit); the annulus sector means shown on the right are recomputed with a copy
of plot_fits.m2_annuli's inner loop (`annulus()` below) and asserted to reproduce that tracer's own a2 to 1e-6.

Left panel: the measured image or member-count map, East left, North up (the arrays have axis 0 = North, axis 1 = West), offsets in arcmin from the
AvdM10 centre (never recentred).  Smoothing = Gaussian, normalised over the valid cells (masked cells do not leak in), sigma given per dataset;
log stretch between the 2nd and 99.5th percentile of the valid smoothed cells (Greys: dark = bright).  Light grey = cells not used (masked,
outside the footprint or outside the annulus range of the measurement).  One measured ellipse (b/a and PA E of N from that annulus' own fit, semi-major axis = the annulus mean radius R) for EVERY fitted annulus
(significant a2, error < 0.06; or the dataset's own fitted set T["used"]), and ONE dotted circle of the outermost radius: the flattening reads as the gap between ellipse and circle.  (02b: no annulus passes the cuts; its outermost finite annulus is drawn.)
Light grey = cells outside the measured annulus range or masked.

Right panel: sector means (24 sectors) of one or two annuli vs position angle E of N (full circle), normalised by the annulus mean, the m = 1
term removed (it is fitted with the m = 2 term but is not part of the shape), the fitted m = 2 curve 1 + a2 cos 2(PA - PA0), and the flat line for
"round".  The second annulus is shifted up by SHIFT for legibility.  b/a = 1 - 2 a2 / n with n the local logarithmic slope of the annulus means
(plot_fits.add_q), a2 debiased and the error scaled as in the v5 fit (figs_v5.shape_tracers); the legend gives that b/a, not the raw curve amplitude.
"""
import numpy as np
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import fl_common as F
from paths import DATA

NSEC, SHIFT = 24, 0.55     # sectors per annulus (plot_fits.NSEC), vertical shift of the second annulus
COL = {"omc": ("^", "mediumpurple"), "ground": ("o", "seagreen"), "gaia": ("s", "dodgerblue"), "dr3": ("s", "darkorange"), "check": ("o", "0.5")}   # "check" = check-only dataset (grey)


def annulus(img, valid, c, pix, a, b, nsec=NSEC):
    """Copy of plot_fits.m2_annuli for one annulus [a, b): returns dict R, phi (sector centres, rad from West toward North), y (sector means), good,
    coef (c0, c1, s1, c2, s2), a2, sinc."""
    yy, xx = np.indices(img.shape)
    xw, yn = (xx - c[1]) * pix, (yy - c[0]) * pix
    R, phi = np.hypot(xw, yn), np.arctan2(yn, xw)
    sec = np.minimum(((phi + np.pi) / (2 * np.pi) * nsec).astype(int), nsec - 1)
    phik = (np.arange(nsec) + 0.5) * 2 * np.pi / nsec - np.pi
    X = np.c_[np.ones(nsec), np.cos(phik), np.sin(phik), np.cos(2 * phik), np.sin(2 * phik)]
    sinc = np.sin(2 * np.pi / nsec) / (2 * np.pi / nsec)
    sel = valid & (R >= a) & (R < b) & np.isfinite(img)
    cnt = np.bincount(sec[sel], minlength=nsec).astype(float)
    tot = np.bincount(sec[sel], weights=img[sel], minlength=nsec)
    good = cnt >= max(3.0, 0.4 * np.median(cnt[cnt > 0]))
    y = tot[good] / cnt[good]
    co, *_ = np.linalg.lstsq(X[good], y, rcond=None)
    return dict(R=R[sel].mean(), phi=phik[good], y=y, coef=co, a2=np.hypot(co[3], co[4]) / co[0] / sinc)


def pa_full(phi):
    """Position angle E of N (0-360) of the direction phi (rad from West toward North)."""
    return np.mod(np.degrees(phi) - 90.0, 360.0)


def smooth(img, valid, sigma_pix):
    v = valid & np.isfinite(img)
    num = gaussian_filter(np.where(v, img, 0.0), sigma_pix)
    den = gaussian_filter(v.astype(float), sigma_pix)
    out = np.where(v & (den > 0.5), num / np.maximum(den, 1e-9), np.nan)
    return out


def rows(t):
    """Index sets of a shape_tracers() entry: used (summary plot 03 rule), shown-but-cut (finite, 0.5 < b/a <= 1, error known, not used)."""
    used = t["used"] if "used" in t else t["ok"] & t["sig_ok"] & (t["dq"] < F.DQ_MAX) & (t["dq"] > 0)   # "used" given: the dataset's own fitted set (02: S12 safe + caution)
    cut = np.isfinite(t["q"]) & (t["q"] > 0.5) & (t["q"] <= 1.0) & (t["dq"] < 0.2) & ~used
    return used, cut


def make(name, kind, img, valid, c, pix, edges, S, T_main, show, sigma_arcsec, rmax_arcmin=None, extra=(), label="", mask_note=None, annvalid=None):
    """Draw and save plots/<name>.png/.npz.
    img, valid, c, pix, edges: the image the m = 2 estimator was run on and its footprint/centre/annulus edges (S[...] entry of the pipeline);
    S: that pipeline entry (for the a2 assertion); T_main: shape_tracers() entry; show: the two annulus radii (nearest table R) for the right panel;
    annvalid(a, b) -> footprint mask for that annulus' sector means (default: valid; 02a drops depth-failing sectors per annulus);
    extra: [(shape_tracers entry, pipeline entry, edges)] check-only annuli drawn dashed grey (e.g. S8 outer).  img for the map may differ
    (`map_img` passed in `kind` dict): kind = (colour key, map image)."""
    ck, mapimg = kind
    mk, col = COL[ck]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw=dict(width_ratios=[1, 1.05]))
    # ---- map
    ny, nx = img.shape
    yy, xx = np.indices(img.shape)
    Rg = np.hypot(yy - c[0], xx - c[1]) * pix
    sm = smooth(mapimg, valid & (Rg >= edges[0]) & (Rg < edges[-1]), sigma_arcsec / pix)
    ext = np.array([(-0.5 - c[1]) * pix, (nx - 0.5 - c[1]) * pix, (-0.5 - c[0]) * pix, (ny - 0.5 - c[0]) * pix]) / 60.0
    pos = sm[np.isfinite(sm) & (sm > 0)]
    lo, hi = np.percentile(pos, [2, 99.5])
    z = np.where(np.isfinite(sm), np.log10(np.clip(sm, lo, None)), np.nan)
    cm = plt.get_cmap("Greys").copy(); cm.set_bad("0.88")
    ax.imshow(z, origin="lower", extent=ext, cmap=cm, vmin=np.log10(lo), vmax=np.log10(hi), interpolation="nearest")
    used, cut = rows(T_main)
    Rmax = max(T_main["R"][used | cut]) / 60.0
    ell = []
    def draw(R, q, pa, ls, colr, lw):
        ang = np.degrees(np.arctan2(np.cos(np.radians(pa)), -np.sin(np.radians(pa))))
        ax.add_patch(Ellipse((0, 0), 2 * R / 60, 2 * q * R / 60, angle=ang, fill=False, ls=ls, ec=colr, lw=lw))
        ell.append((R, q, pa))
    sel = used if used.any() else cut          # DECam stack: nothing passes the cuts, its outermost finite annulus is drawn instead
    idx = np.where(sel)[0]
    for i in idx:                              # every fitted annulus (user, 2026-10-28)
        draw(T_main["R"][i], T_main["q"][i], T_main["pa"][i], "-", col, 1.8)
    Rc = T_main["R"][idx[-1]]
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(Rc / 60 * np.cos(th), Rc / 60 * np.sin(th), ":", color="k", lw=1.6)
    lim = rmax_arcmin or 1.35 * Rmax
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel(r"offset toward West [arcmin]"); ax.set_ylabel(r"offset toward North [arcmin]")
    ax.legend(handles=[Line2D([], [], color=col, lw=2.4, label="isophotes (not used: fail cuts)" if not used.any() else "fitted isophotes (%d)" % len(idx) + (" (not fitted)" if ck == "check" else "")), Line2D([], [], color="k", ls=":", lw=1.8, label="circle")],
              loc="upper left", fontsize=12, borderaxespad=0.1, labelspacing=0.2, handlelength=1.4)
    # ---- azimuthal profiles
    data = {"map_extent_arcmin": ext, "ellipses_R_q_pa": np.array(ell)}
    for k, Rs in enumerate(show):
        i = int(np.argmin(np.abs(S["R"] - Rs)))
        a, b = S["ab"][i] if "ab" in S else (edges[i], edges[i + 1])
        an = annulus(img, valid if annvalid is None else annvalid(a, b), c, pix, a, b)
        assert abs(an["a2"] - S["a2"][i]) < 1e-6 and abs(an["R"] - S["R"][i]) < 1e-6, (name, an["a2"], S["a2"][i])
        j = int(np.argmin(np.abs(T_main["R"] - an["R"])))
        q, dq = T_main["q"][j], T_main["dq"][j]
        co = an["coef"]; pa = pa_full(an["phi"]); o = np.argsort(pa)
        ynorm = (an["y"] - co[1] * np.cos(an["phi"]) - co[2] * np.sin(an["phi"])) / co[0]
        pp = np.linspace(0, 360, 721); phi = np.radians(pp) + np.pi / 2    # PA = phi - 90 -> phi = PA + 90 (deg)
        curve = 1 + (co[3] * np.cos(2 * phi) + co[4] * np.sin(2 * phi)) / co[0]
        off = k * SHIFT
        bx.axhline(1 + off, color="0.5", ls="--", lw=1.2, label="round" if k == 0 else None)
        bx.plot(pp, curve + off, "-", color="k", lw=2, label="m = 2 fit" if k == 0 else None)
        bx.plot(pa[o], ynorm[o] + off, mk, color=col, mfc="none" if ck == "check" else col, mec=col if ck == "check" else None, ms=8, ls="none", label="%s$''$ annulus: b/a = %.2f $\\pm$ %.2f%s" % (int(round(an["R"])), q, dq, " (not fitted)" if ck == "check" else ""))
        data["annulus%d_R_q_dq" % k] = np.array([an["R"], q, dq])
        data["annulus%d_PA_sectormean_curve" % k] = np.c_[pa[o], ynorm[o]]
        data["annulus%d_fit_PA_curve" % k] = np.c_[pp, curve]
    bx.set_xlim(0, 360); bx.set_xticks([0, 90, 180, 270, 360])
    bx.set_xlabel(r"position angle, East of North [deg]"); bx.set_ylabel(("relative star density" if ck in ("omc", "gaia", "dr3") else "relative brightness") + (" (shifted)" if len(show) > 1 else ""))
    ymin = bx.get_ylim()[0]; ymax = bx.get_ylim()[1]
    bx.set_ylim(ymin, ymax + 0.3 * (ymax - ymin))
    bx.legend(loc="upper left", fontsize=11, ncol=1, borderaxespad=0.2, labelspacing=0.3)
    data["used_R_q_dq_pa"] = np.c_[T_main["R"][used], T_main["q"][used], T_main["dq"][used], T_main["pa"][used]]
    data["cut_R_q_dq_pa"] = np.c_[T_main["R"][cut], T_main["q"][cut], T_main["dq"][cut], T_main["pa"][cut]]
    F.save(fig, name, **data)
    return data


def context():
    """(C, T): the images' annulus entries (R, a2, edges, valid, c, pix) and the b/a points (R, q, dq, pa, ok, sig_ok) of the v5 fit for 'Gaia bright', 'Gaia all', 'S8',
    from data/shape_view_cache.npz (the return values of run_v5.setup5() and figs_v5.shape_tracers(), saved by _archive/scripts/make_plot_caches.py); C["gaia_counts"] is the Gaia VB21 count image."""
    z = np.load(DATA / "shape_view_cache.npz")
    def val(v): return v.item() if v.ndim == 0 else tuple(v.tolist()) if v.shape == (2,) and v.dtype.kind == "f" else v
    C, T = {"S": {}, "gaia_counts": z["gaia_counts"]}, {}
    for k in z.files:
        if k == "gaia_counts": continue
        tag, name, key = k.split("|")
        (C["S"] if tag == "S" else T).setdefault(name, {})[key] = val(z[k])
    return C, T


def summary_check(T_main, family, B=None):
    """Print this dataset's used points and, per summary-plot bin (fl_common.binned), the dataset's own inverse-variance mean next to the
    summary value (the summary bin also contains the other datasets of its family).  B: binned dict (default fl_common.binned(); the
    02c-02e scripts pass shape_points.reconciled_shape()['binned'] and a corrected T_main)."""
    used, _ = rows(T_main)
    R, q, d = T_main["R"][used], T_main["q"][used], T_main["dq"][used]
    B = (B or F.binned())[family]
    b = np.floor(np.log10(R) * F.BINS_PER_DEX).astype(int)
    for R_, q_, d_ in zip(R, q, d):
        print("  R = %7.1f''  b/a = %.3f +- %.3f" % (R_, q_, d_))
    for k in np.unique(b):
        m = b == k; w = 1 / d[m] ** 2
        own = np.sum(w * q[m]) / w.sum()
        j = int(np.argmin(np.abs(B[0] - np.exp(np.mean(np.log(R[m]))))))
        print("  summary bin R = %6.1f'': this dataset alone %.3f +- %.3f (%d pts); summary-plot value %.3f +- %.3f (%d pts, whole family)" % (B[0][j], own, w.sum() ** -0.5, m.sum(), B[1][j], B[2][j], B[3][j]))
