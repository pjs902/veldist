"""Direct Refit of the omega Cen MGE: least squares on exactly what the numbered plots show (radial profile, plot 01; isophote b/a, plots 02-05).

Objective  chi2 = chi2_radial + chi2_shape, every dataset at its own errors, no extra weights:
  radial (points, errors and scale factors of plot 01; sector points from data/fit_FIDUCIAL_v5.npz):
    JWST R <= 150''   2'' annuli of data/profile_2arcsec_circular_mag22.fits vs the model's annulus mean (analytic azimuthal mean
                      exp(-R^2/2s^2) i0e(R^2 (1/q^2-1)/4s^2), 5 Gauss-Legendre nodes as run_fits.circ_average, archived), one analytic best scale,
                      errors x1.8 at 20-50'' (as run_fits.jwst_check, archived)
    DECam rings       the DECam 10-180'' sector points (grp 0) in legacy.decam_rings' 32 log-R rings: ring mean of data/model vs 1, error of the ring
                      mean
    Gaia VB21         Gaia bright + all sector points (grp 1, 2): (1 - model/data)/err (plot 01's chi2 is on these points)
    Gaia DR3 members (20-80')  S8 radial table, 178 bins of >= 100 net members: the 9 bins of 45-80' as stored in v5 plus the 20-45' ring levels of the
                      same image (legacy.s8_radial_table(lo=1200, hi=2700): same K, fluxRatio, error = stat (+) 3%); (1 - circular-mean model / SB)/err
  shape (plot 04's points; model = b/a of the isophote through major-axis radius R, fl_common.isophote_q's definition; for coaxial
  Gaussians the isophote's extremes lie on the axes, so b/a = b/R with sum I_j exp(-b^2/2 s_j^2 q_j^2) = sum I_j exp(-R^2/2 s_j^2), solved
  by bisection; checked against isophote_q to 1e-4 in tests/test_run_direct.py):
    oMEGACat HST      S10 trusted q at 111/137/170/210'' (stat and sys in quadrature); the 170'' row at S10's persistent limit F814W 20
                      (q_persist = 0.872, strict-row errors, as v7B+).  chi2 against the plotted strict value (0.844) is reported too.
    DECam + WFI       fl_common.binned_deep() 'ground light' bins
    Gaia members      fl_common.binned_deep() 'Gaia star counts' bins
    Geyer et al. 1983 (R2 only) the 12 bins of plots/data/geyer83/geyer83_ngc5139.csv (kind == bin), a surface-brightness tracer
Model (2026-10-27, inner-free; --inner-round restores the old one): v5's eight JWST Gaussians (sigma <= 30'') are free too (log L, q in [0.5, 1],
sigma within x/ 1.4 of v5's ladder and <= 30'', so JWST sets their radial profile; JWST is circular annuli and circ() uses each Gaussian's q).  No shape
data exist inside ~80'' (Geyer's first bin is 83''), so their q is set by the q(sigma) smoothness prior (now over ALL sigma-sorted Gaussians) plus
the 83-140'' data: prior-dominated.  Old model: the eight Gaussians round and fixed, inner amplitudes from inner_bracket.py.  + N free outer Gaussians (log L, log sigma in [30, 6000]'', q in [0.5, 1]); one common axis (exported at
PA 104.3 deg, PA_twist 0).  Fit: scipy least_squares (trf, finite-difference Jacobian), >= 20 starts (random sigma ladders and q, amplitudes
by NNLS on the Fiducial's circular profile; plus the Fiducial's and v7C's own outer Gaussians when N matches).  Optional mild smoothness
prior on q(sigma) (--smooth TAU: residual (q_k+1 - q_k)/TAU over sigma-sorted outer Gaussians), used only if a flat/round pair appears.
The Refit is the FINAL fit of run_final.py (frozen 2026-10-28; products/mge_direct_refit.ecsv).  This module is its data/model library, imported by run_roundcore.py and run_final.py
(load_data, residuals, chi2_table, circ, isoq, sector, outer_pen, mono_pen, comp_of, starts_all, export); it has no command line.  The older modes (nscan, tauscan, reach, summary,
validate, sector_check, the R1/R2 fits) are in _archive/scripts/run_direct_legacy_modes.py.
Outer profile: one-sided prior outer_pen, b/a at 2700/3000/4000'' no flatter than the last Gaia-members shape point (S8 shape 20-45').
Monotone b/a: one-sided hinge mono_pen, b/a non-decreasing with log R from 600'' to 4000'' (90-node log grid), so the outer Gaussians cannot alternate.
"""
import os, sys, pathlib
import numpy as np
from scipy.optimize import nnls
from scipy.special import i0e
from astropy.io import fits

HERE = pathlib.Path(__file__).resolve().parent
from paths import DATA, PRODUCTS, PREV, ROOT
sys.path.insert(0, str(HERE))
import legacy as LG  # noqa: E402
import fl_common as F  # noqa: E402

OUT = PRODUCTS     # where run_final / export write; inputs are read from DATA
Z5 = np.load(DATA / "fit_FIDUCIAL_v5.npz", allow_pickle=True)
PA_FG = float(Z5["pa_fg"])
INNER = LG.composite(np.zeros((3, 0)))                  # v5's eight round JWST Gaussians (sigma <= 30'')
RQ = np.array([60., 80., 100., 120., 150., 170., 200., 300., 500., 1000., 2000., 3000.])
RADIAL = ("JWST", "DECam rings", "Gaia VB21", "Gaia DR3 members (20-80')")
SHAPE = ("oMEGACat HST", "DECam + WFI", "Gaia members", "Geyer et al. 1983")
SIG_RNG = (30.0, 6000.0)
INNER_FREE = "--inner-round" not in sys.argv     # eight inner Gaussians free (default) or v5's round fixed block
NIN = INNER.shape[1]
ANCHOR = "--no-anchor" not in sys.argv           # inner-free: hold the circular-mean profile at 0.5-30'' to the old Refit's (tolerance ANCHOR_TOL, log)
ANCHOR_TOL = 0.03
TAU_MID = float(sys.argv[sys.argv.index("--tau-mid") + 1]) if "--tau-mid" in sys.argv else 0.0   # weaker q(sigma) prior only between the sigma 60-160'' and 160-400'' Gaussians (2026-10-27 weights test)
R_ANCHOR = np.geomspace(0.5, 30.0, 14)
UT = "S10 untrusted (72, 89'')"                  # optional weak shape family (--untrusted)
C97 = "assumed core b/a 0.97 (10, 20, 40'')"     # optional ASSUMPTION, not data (--core97): b/a = 0.97 +- 0.02 at R = 10, 20, 40''
EXTRA = (UT, C97)


def ntot(n):
    return n + (NIN if INNER_FREE else 0)


# ------------------------------------------------------------------ data
def load_data(untrusted=False, core97=False, corrected=False):
    g = np.asarray(Z5["grp"]); r, a, c, e = (np.asarray(Z5[k], float) for k in ("radius", "angle", "counts", "err"))
    m0, ring = LG.decam_rings({"grp": g, "radius": r})
    mg = np.isin(g, [1, 2])
    jw = fits.getdata(ROOT.parent / "data/profile_2arcsec_circular_mag22.fits")
    jr, je, jd = (np.asarray(jw[k], float) for k in ("r_mean", "e_density", "density"))
    je = np.where((jr >= 20) & (jr <= 50), 1.8 * je, je)
    w = (jr <= 150) & np.isfinite(jd) & (je > 0)
    # 45-80' table as stored in v5, plus the 20-45' ring levels of the same image (same K, fluxRatio, errors)
    G4 = np.load(pathlib.Path(os.environ["MGE_GAIA_DIR"]) / "gaia_dr4_inputs.npz") if os.environ.get("MGE_GAIA_DIR") else None   # opt-in DR4 Gaia inputs (scripts/dr4_gaia_inputs.py)
    tab = G4["s8_radial_table"] if G4 is not None else np.vstack([LG.s8_radial_table(float(Z5["s8_K"]), float(Z5["fluxratio"]), lo=LG.R_SHAPE_LO, hi=LG.R_SHAPE_HI), np.asarray(Z5["s8_radial_table"], float)])
    B = F.binned()
    Rs, qs, es = LG.s10_trusted(persistent=True)
    Rg, qg, eg = F.geyer_bins()
    shp = {"oMEGACat HST": (Rs, qs, es), "DECam + WFI": tuple(B["ground light"][:3]),
           "Gaia members": tuple(B["Gaia star counts"][:3]), "Geyer et al. 1983": (Rg, qg, eg)}
    if untrusted:   # S10's 72'' and 89'' rows (untrusted: depth cap, mask/twist systematics), errors stat (+) sys
        import pandas as pd
        t = pd.read_csv(LG.S10_TABLE); t = t[(~t["trusted"].astype(bool)) & t["R"].between(70, 90)]
        shp[UT] = (t["R"].values, t["q"].values, np.hypot(t["q_err_stat"], t["q_err_sys"]).values)
    if corrected:   # scripts/shape_points.reconciled_shape(): R1 bias-corrected imagers + Gaia, oMEGACat = S11 pooled 70/90/120'' + S10 170 (persistent, 0.007) / 210''
        # (S10 111/137'' dropped: same stars as the pooled curve; pooled rows correlated, treated as independent)
        import shape_points as SP
        Bc = SP.reconciled_shape()["binned"]
        shp["oMEGACat HST"], shp["DECam + WFI"], shp["Gaia members"] = (tuple(Bc[k][:3]) for k in ("HST star counts", "ground light", "Gaia star counts"))
    if G4 is not None:   # (a) Gaia sector points, (c) Gaia members shape bins (the corrected variant is what run_final/run_roundcore use); (b) is tab above
        gg = (G4["gaia_radius"], G4["gaia_angle"], G4["gaia_counts"], G4["gaia_err"])
        shp["Gaia members"] = tuple(G4["shape_binned_corrected" if corrected else "shape_binned"][:3])
    if core97:
        shp[C97] = (np.array([10., 20., 40.]), np.full(3, 0.97), np.full(3, 0.02))
    return dict(decam=(r[m0], a[m0], c[m0], e[m0], ring), gaia=gg if G4 is not None else (r[mg], a[mg], c[mg], e[mg]),
                jwst=(np.asarray(jw["r_min"], float)[w], np.asarray(jw["r_max"], float)[w], jd[w], je[w]), s8=tab[:, :3].T,
                shape=shp,
                omc_strict=F.omegacat_deep(True))


# ------------------------------------------------------------------ model pieces (comp: (3, n) rows L, sigma, q in the fit's ADU units)
def circ(comp, rlo, rhi, nr=5):
    """Annulus mean of the intrinsic SB: exact azimuthal mean, nr Gauss-Legendre nodes in R^2 (run_fits.circ_average's scheme)."""
    u, w = np.polynomial.legendre.leggauss(nr)
    r2 = (0.5 * (rhi ** 2 - rlo ** 2))[:, None] * 0.5 * (u + 1) + (rlo ** 2)[:, None]
    L, s, q = comp
    x = r2[..., None] / (2 * s ** 2)
    val = np.sum(L / (2 * np.pi * s ** 2 * q) * np.exp(-x) * i0e(x * (1 / q ** 2 - 1) / 2), -1)
    return val @ w / w.sum()


def isoq(comp, R):
    """b/a of the isophote through major-axis radius R (coaxial Gaussians: minor-axis radius / R, bisection to 2^-60)."""
    L, s, q = comp; I0 = L / (2 * np.pi * s ** 2 * q)
    R = np.atleast_1d(np.asarray(R, float))
    T = np.sum(I0 * np.exp(-0.5 * (R[:, None] / s) ** 2), 1)
    lo, hi = 0.4 * R, R.copy()
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        big = np.sum(I0 * np.exp(-0.5 * (mid[:, None] / (s * q)) ** 2), 1) > T
        lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    return 0.5 * (lo + hi) / R


def sector(comp, r, a):
    return LG._sector_model(LG.pad4(comp), r, a, LG.SIGEFF)


def residuals(comp, D, geyer):
    """dict dataset -> residual vector (chi2 = sum of squares)."""
    out = {}
    rlo, rhi, den, e = D["jwst"]
    m = circ(comp, rlo, rhi); s = np.sum(den * m / e ** 2) / np.sum(m ** 2 / e ** 2)
    out["JWST"] = (den - s * m) / e
    r, a, c, e, ring = D["decam"]
    n = np.bincount(ring)
    out["DECam rings"] = (np.bincount(ring, c / sector(comp, r, a)) / n - 1) / (np.sqrt(np.bincount(ring, e ** 2)) / n)
    r, a, c, e = D["gaia"]
    out["Gaia VB21"] = (1 - sector(comp, r, a) / c) / e
    Rw, sb, e = D["s8"]
    u = circ(comp, Rw * 0.98, Rw * 1.02) / sb
    ks = float(os.environ.get("MGE_S8_KSIG", "0"))     # opt-in: marginalise the S8 tie constant K (fractional prior sd), Hogg+2020 eqs 12-13 with one linear parameter
    if ks > 0:   # residual = (1 - t u)/e, prior t ~ N(1, ks^2); the min over t of the quadratic is the marginal chi2 (shortcut: drops ln(1 + ks^2 sum u^2/e^2), ~const at the fit)
        t = (np.sum(u / e ** 2) + 1 / ks ** 2) / (np.sum(u ** 2 / e ** 2) + 1 / ks ** 2)
        out["Gaia DR3 members (20-80')"] = (1 - t * u) / e
        out["S8 K prior"] = np.atleast_1d((t - 1) / ks)
    else:
        out["Gaia DR3 members (20-80')"] = (1 - u) / e
    for k in SHAPE[:3] + (SHAPE[3:] if geyer else ()) + tuple(k for k in EXTRA if k in D["shape"]):
        R, q, e = D["shape"][k]
        out[k] = (isoq(comp, R) - q) / e
    return out


R_OUT = np.array([2700., 3000., 4000.])      # beyond the last shape point (Gaia members 2009'', S8 shape reaches 2700'')


def outer_pen(comp, D):
    """One-sided prior: no flatter than the last Gaia-members shape point (S8 shape 20-45') at 2700-4000'' (hinge, that point's error).  Without it
    the radial data alone leave a 0.7%-light q 0.76 Gaussian that drags b/a to 0.87 at 3000''."""
    q, e = D["shape"]["Gaia members"][1][-1], D["shape"]["Gaia members"][2][-1]
    return np.maximum(0.0, q - isoq(comp, R_OUT)) / e


R_MONO = np.geomspace(600., 4000., 90)       # b/a must not decrease with R beyond the b/a minimum (~400-600'')
MONO_SIG = 5e-4
SIG_OUT = 600.0


def mono_pen(comp):
    """One-sided hinge on the isophote b/a: beyond 600'' (fixed; the minimum sits at 400-600'') b/a may not fall with log R, evaluated on a fine log grid
    to 4000''.  Residual = decrease between neighbouring nodes / MONO_SIG.  Removes the outer-Gaussian wiggles (shoulder, dip, overshoot, turn-down)."""
    return np.maximum(0.0, -np.diff(isoq(comp, R_MONO))) / MONO_SIG


def comp_of(x, n):
    """n = number of fitted Gaussians (outer only with the round inner block, inner + outer when INNER_FREE: inner first)."""
    if INNER_FREE:
        return np.array([np.exp(x[:n]), np.exp(x[n:2 * n]), x[2 * n:]])
    return np.hstack([INNER, np.array([np.exp(x[:n]), np.exp(x[n:2 * n]), x[2 * n:]])])


def chi2_table(comp, D, geyer=True):
    res = residuals(comp, D, geyer)
    t = {k: dict(chi2=round(float(np.sum(v ** 2)), 3), N=int(v.size), chi2n=round(float(np.mean(v ** 2)), 3)) for k, v in res.items()}
    R, q, e = D["omc_strict"]
    t["oMEGACat HST (plotted, 170'' strict)"] = dict(chi2=round(float(np.sum(((isoq(comp, R) - q) / e) ** 2)), 3), N=int(R.size))
    return t


# ------------------------------------------------------------------ starts
def nnls_amplitudes(sig, q):
    """Start amplitudes: NNLS of the Fiducial's outer circular profile (relative residuals, 30-5000'')."""
    R = np.geomspace(30, 5000, 80)
    fid = LG.composite(np.asarray(Z5["sol"]))
    tgt = circ(fid, R * 0.99, R * 1.01); inn = circ(INNER, R * 0.99, R * 1.01)
    A = np.array([circ(np.array([[1.0], [s_], [q_]]), R * 0.99, R * 1.01) for s_, q_ in zip(sig, q)]).T
    L, _ = nnls(A / tgt[:, None], (tgt - inn) / tgt)
    return np.maximum(L, 1e-4 * L.sum())


def starts(n, nstart, seed):
    rng = np.random.default_rng(seed)
    out = []
    for name in ("fit_FIDUCIAL_v5.npz", "fit_v7C.npz"):
        so = np.asarray(np.load(DATA / name, allow_pickle=True)["sol"])[:3]; so = so[:, (so[1] > 30) & (so[0] / so[0].sum() > 1e-3)]
        if so.shape[1] == n:
            out.append(np.r_[np.log(so[0]), np.log(so[1]), np.clip(so[2], 0.5, 1)])
    if n == 6:   # N=6 after the N=5 Refit: its five Gaussians plus a sixth at 500-800'' (the sigma gap 478-778'')
        for tag in ("R1", "R2"):
            p = PREV / "pre_shoulder" / f"fit_direct_{tag}.npz"
            if p.exists():
                z = np.load(p); x5 = z["x"]; n5 = len(x5) // 3
                for _ in range(4):
                    s6 = rng.uniform(500, 800); q6 = rng.uniform(0.92, 0.98); l6 = np.exp(x5[:n5]).sum() * 10 ** rng.uniform(-3, -1.5)
                    out.append(np.r_[x5[:n5], np.log(l6), x5[n5:2 * n5], np.log(s6), x5[2 * n5:], q6])
    p7 = DATA / "weights/fit_direct_R2_corrected.npz"
    if n == 7 and p7.exists():   # the 6-outer weights fit plus a 7th Gaussian at sigma 50-150'' (one extra free Gaussian test)
        x6 = np.load(p7)["x"]; m = len(x6) // 3; k = NIN
        for _ in range(6):
            s7 = rng.uniform(50, 150); q7 = rng.uniform(0.9, 0.99); l7 = np.exp(x6[k:m]).sum() * 10 ** rng.uniform(-2.5, -1)
            out.append(np.r_[x6[k:m], np.log(l7), x6[m + k:2 * m], np.log(s7), x6[2 * m + k:], q7])
    while len(out) < nstart:
        sig = np.geomspace(rng.uniform(40, 90), rng.uniform(1500, 3500), n) * 10 ** rng.uniform(-0.05, 0.05, n)
        q = rng.uniform(0.8, 1.0, n)
        out.append(np.r_[np.log(nnls_amplitudes(sig, q)), np.log(np.clip(sig, *SIG_RNG)), q])
    return out


def starts_all(n, nstart, seed):
    """Start vectors for the fitted set.  Inner-free: v5's inner Gaussians (L, sigma) with q starting round (0.99), at the outer minimum q, or random,
    in front of the outer starts; the old Refit's own solution is start 0."""
    so = starts(n, nstart, seed)
    if not INNER_FREE:
        return so
    rng = np.random.default_rng(seed + 77); out = []
    li, si = np.log(INNER[0]), np.log(INNER[1])
    for k, x in enumerate(so):
        qo = x[2 * n:]
        qi = np.full(NIN, 0.99) if k % 3 == 0 else np.full(NIN, qo.min()) if k % 3 == 1 else rng.uniform(0.7, 1.0, NIN)
        out.append(np.r_[li, x[:n], si, x[n:2 * n], qi, qo])
    return out


def export(comp, tag, name="mge_direct_refit", npz=None, outdir=OUT):
    import export_mge as E
    zpd = LG.load_zp()
    z = np.load(npz or DATA / f"fit_direct_{tag}.npz")
    free = bool(z["inner_free"]) if "inner_free" in z.files else False
    E.SHAPE_INPUTS = ("radial: JWST <= 150, DECam 10-180 rings, Gaia VB21 sector points, S8 DR3 members 20-80 arcmin; shape (isophote b/a): oMEGACat S10 "
                      "trusted 111-210 (170 persistent), DECam-raw + WFI bins, Gaia bins" + ("; Geyer+83 bins" if bool(z["geyer"]) else "")
                      + ("; S10 untrusted 72/89 as weak shape data" if "untrusted" in z.files and bool(z["untrusted"]) else "")
                      + ("; ASSUMED core b/a 0.97 +- 0.02 at 10/20/40 arcsec (not data)" if "core97" in z.files and bool(z["core97"]) else "")
                      + ("; DECam/WFI/Gaia b/a from reconcile R1_corrected_q_full.csv" if "corrected" in z.files and bool(z["corrected"]) else ""))
    E.DATE = "2026-10-27, direct Refit (%s)" % tag
    if "shape_inputs" in z.files:      # run_final.py: dataset list, variant text, decisions and date are stored in the fit npz
        E.SHAPE_INPUTS, E.DATE = str(z["shape_inputs"]), str(z["date"])
    inner = ("Inner: eight JWST Gaussians (sigma <= 30'') with free L, sigma and q (q set by the q(sigma) smoothness prior + 83-140'' data; no shape data inside ~80'': prior-dominated)."
             if free else "Inner: v5's JWST Gaussians (flat-in-log-I prior, median).")
    if "variant_text" in z.files:
        hdr = E.header(str(z["variant_text"]), str(z["source_text"]), str(z["decisions"]), zpd)
        E.export(comp, E.PA_APERTURE, 0.0, zpd["zp_mag"], zpd["Msun_r"], pathlib.Path(outdir) / (name + ".ecsv"), hdr)
        np.save(pathlib.Path(outdir) / (name + "_sol.npy"), comp)
        return
    hdr = E.header("direct Refit %s: least squares on the plotted radial profile + isophote b/a (scripts/run_direct.py); %d free outer Gaussians%s. %s"
                   % (tag, int(z["n_outer"]), ", q(sigma) smoothness tau %g" % float(z["tau"]) if float(z["tau"]) > 0 else "", inner),
                   "outputs/fit_direct_%s.npz[comp]" % tag if free else "outputs/inner_brackets.npz[flatlog_median_sol] sigma <= 30 + outputs/fit_direct_%s.npz[comp] sigma > 30" % tag,
                   "D24 D31 (common PA, no twist); not adopted", zpd)
    E.export(comp, E.PA_APERTURE, 0.0, zpd["zp_mag"], zpd["Msun_r"], pathlib.Path(outdir) / (name + ".ecsv"), hdr)
    np.save(pathlib.Path(outdir) / (name + "_sol.npy"), comp)
