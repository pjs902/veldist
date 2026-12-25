#!/usr/bin/env python3
"""Doc 20 (IMBH diagnosis): energy equipartition in the HST PM sample of the Paper 1 packs, and the magnitude cut.

Node only (reads astrometry.fits, ~1.5M rows; single process, < 8 GB). Run via run_equipartition.sh, which sets
PYTHONPATH = $W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$W/dr4std/imbh_diag/{t3_pack_nomember,core_tail,hybrid}.

1. Stars: production HST selection ("prod" = HQ astrometry & membership) and "quality" (HQ astrometry only), loaded with
   build_t3_pack.load_hst_stars (identical to the production builder). F606W/F814W from the oMEGACat photometry files
   (hybrid/phot_qual.npz, row-aligned with astrometry.fits, asserted); the merged.parquet F814W (used by bright18) too.
2. PMs -> (v_R, v_T) km/s with the full 2x2 error covariance. Dispersion-profile shape sigma_R,T(R) from all stars of the
   selection in fine log annuli.
3. Per (annulus, F814W bin): ML fit of mu_R, mu_T, scales a_R, a_T (sigma_i = a * profile(R_i), so the radial spread of
   stars inside an annulus cancels), and an outlier fraction (<= 0.2, 50 km/s Gaussian). Ratio = a(bin) / a(reference,
   F814W < REF_MAG) in the same annulus; errors from the numerical Hessian. Error-model checks: errors x1.3, and each
   bin split at its median PM error.
4. Mass from MIST v1.2 ([Fe/H] = -1.75, 12.6 Gyr, ACS/WFC), shifted so its turnoff (bluest MS point) lands on the
   observed one; eta per annulus from ln ratio = -eta ln(m/m_ref) over MS bins; eta(R) = e0 + e1 log10(R/100").
5. Per production aperture: magnitude mix; predicted dispersion bias for candidate cuts and its chi2
   (4 N delta^2 per aperture: two PM components, sigma error = sigma/sqrt(2N)); the same after removing the N-weighted
   mean bias (absorbed by M/L); residual chi2 of a mass-dependent velocity rescaling from the eta(R) uncertainty.
6. Population checks: number density of each magnitude group per aperture / MGE surface brightness, vs R;
   F814W distribution of the MUSE LOS sample; Gaia G distribution of the Gaia PM input (G -> F814W via MUSE-Gaia stars).
7. Core: the hybrid central sample (qa, 7 central apertures, all 7 Haeberle stars kept): ratio by F814W, eta, bias.
Outputs: equip_results.json, equip_apertures.npz (HERE).
"""
from __future__ import annotations

import json
import sys
import numpy as np
from astropy.table import Table
from scipy.optimize import minimize

import build_core_tail as CT
import build_t3_pack as T3
import calibrate_fbad as CF

R0 = T3.R0
W = R0.W_ROOT
HERE = W / "dr4std/imbh_diag/equipartition"
PHOT = W / "dr4std/imbh_diag/hybrid/phot_qual.npz"
MGE = W / "dr4std/pack_v2_gg_floor/mge.ecsv"
MUSE = W / "dr4std/inv/rvs/muse_all.csv"
GAIA = W / "dr4std/inv/pm/veldist_input_dr4.csv"
ISO = HERE / "mist_feh-1.75_age10.10_acswfc.txt"
REDGES = [0, 10, 20, 30, 50, 75, 100, 150, 200, 300, 450, 1e4]
MEDGES = [-np.inf, 16, 17, 17.5, 18, 18.5, 19, 19.5, 20, 20.5, 21, 21.5, 22, 22.5, 23, np.inf]
REF_MAG = 17.5  # reference group: turnoff, SGB and giants (MIST mass 0.76-0.79 Msun)
CUTS = [17.5, 18.0, 18.5, 19.0, 19.5, 20.0, 20.5, 21.0, 21.5, 22.0, 23.0, np.inf]
SIG_OUT = 50.0
EPS_MAX = 0.2
MIN_FIT = 150  # stars per fitted group


def polar(st):
    """(pm1, pm2) kinematic-PA frame -> (v_R, v_T) on the sky, covariance included. x-West, y-North."""
    pa = np.radians(R0.PA_KIN)
    ux, uy = -np.sin(pa), np.cos(pa)
    q = np.array([[ux, uy], [-uy, ux]])  # (pm1, pm2) = q @ (pm_W, pm_N)
    r = np.hypot(st["x"], st["y"])
    cx, cy = st["x"] / r, st["y"] / r
    p = np.stack([np.stack([cx, cy], -1), np.stack([-cy, cx], -1)], 1)  # (n, 2, 2): (v_R, v_T) = p @ (pm_W, pm_N)
    a = p @ q.T[None]
    v = np.einsum("nij,nj->ni", a, np.c_[st["pm1"], st["pm2"]])
    c = a @ st["cov"] @ np.transpose(a, (0, 2, 1))
    return r, v, c


def nll(th, v, c, prof):
    s1, s2 = np.exp(th[2]) * prof[:, 0], np.exp(th[3]) * prof[:, 1]
    eps = EPS_MAX / (1 + np.exp(-th[4]))
    dx, dy = v[:, 0] - th[0], v[:, 1] - th[1]

    def lg(a, d, b):
        det = a * d - b * b
        return -0.5 * (d * dx * dx - 2 * b * dx * dy + a * dy * dy) / det - 0.5 * np.log(det) - np.log(2 * np.pi)

    l1 = lg(s1**2 + c[:, 0, 0], s2**2 + c[:, 1, 1], c[:, 0, 1])
    l2 = lg(SIG_OUT**2 + c[:, 0, 0], SIG_OUT**2 + c[:, 1, 1], c[:, 0, 1])
    return -np.sum(np.logaddexp(np.log1p(-eps) + l1, np.log(eps) + l2))


def hessian(f, x, h=1e-3):
    n = len(x)
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            e_i, e_j = np.eye(n)[i] * h, np.eye(n)[j] * h
            out[i, j] = out[j, i] = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * h * h)
    return out


def fit(v, c, prof):
    """ML (mu_R, mu_T, ln a_R, ln a_T, logit eps); returns dict with values and 1-sigma errors."""
    med = np.median(v, 0)
    mad = 1.4826 * np.median(np.abs(v - med), 0)
    x0 = np.r_[med, np.log(mad / np.median(prof, 0)), -3.0]
    f = lambda t: nll(t, v, c, prof)  # noqa: E731
    res = minimize(f, x0, method="BFGS", options={"gtol": 1e-3})
    h = hessian(f, res.x)
    err = np.full(5, np.nan)
    for k in (5, 4):  # full; if eps sits at its bound (flat direction), errors conditional on eps
        try:
            dg = np.diag(np.linalg.inv(h[:k, :k]))
        except np.linalg.LinAlgError:
            continue
        if np.all(np.isfinite(dg)) and np.all(dg > 0):
            err[:k] = np.sqrt(dg)
            break
    t = res.x
    return {"n": int(len(v)), "mu_R": t[0], "mu_T": t[1], "ln_aR": t[2], "ln_aT": t[3], "e_mu_R": err[0], "e_mu_T": err[1],
            "e_ln_aR": err[2], "e_ln_aT": err[3], "eps": EPS_MAX / (1 + np.exp(-t[4])), "ok": bool(res.success)}


def profile(r, v, c):
    """sigma_R, sigma_T in fine log annuli (all stars) -> interpolator of log sigma in log R."""
    edges = np.r_[0.0, np.geomspace(3.0, r.max() + 1, 28)]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (r >= lo) & (r < hi)
        if s.sum() < 300:
            continue
        if s.sum() > 40000:  # shortcut: subsample big annuli for the shape only (40k stars -> ~0.4% on sigma)
            s = np.flatnonzero(s)[np.random.default_rng(int(lo)).permutation(s.sum())[:40000]]
        p = fit(v[s], c[s], np.ones((len(v[s]), 2)))
        rows.append((np.median(r[s]), p["ln_aR"], p["ln_aT"], p["e_ln_aR"], p["e_ln_aT"]))
    rows = np.array(rows)
    lr = np.log(rows[:, 0])

    def prof(rr):
        x = np.log(np.maximum(rr, 1e-3))
        return np.exp(np.c_[np.interp(x, lr, rows[:, 1]), np.interp(x, lr, rows[:, 2])])

    return prof, rows


def mass_model(m606, m814, r):
    """MIST mass vs apparent F814W, isochrone shifted so its turnoff matches the observed MS ridge turnoff."""
    iso = np.loadtxt(ISO, comments="#")
    mi, i606, i814, ph = iso[:, 1], iso[:, 3], iso[:, 4], iso[:, 5]
    ms = ph == 0
    k_to = np.argmin((i606 - i814)[ms])
    to_abs, to_col_iso = i814[ms][k_to], (i606 - i814)[ms][k_to]
    s = (r > 100) & (r < 400) & np.isfinite(m606) & np.isfinite(m814) & (m814 > 15.5) & (m814 < 22.5)
    col = m606[s] - m814[s]
    grid = np.arange(15.5, 22.5, 0.1)
    ridge = np.array([np.median(col[(m814[s] >= g) & (m814[s] < g + 0.1)]) for g in grid])
    sm = np.convolve(ridge, np.ones(5) / 5, mode="same")
    win = (grid > 16.0) & (grid < 18.5)
    to_obs = float(grid[win][np.nanargmin(sm[win])] + 0.05)
    shift, cshift = to_obs - to_abs, float(np.nanmin(sm[win]) - to_col_iso)
    app = i814 + shift
    order = np.argsort(app)
    a_s, m_s = app[order], np.maximum.accumulate(mi[order][::-1])[::-1]  # mass non-increasing with magnitude

    def mass(mag):
        return np.interp(mag, a_s, m_s, left=m_s[0], right=np.nan)

    iso_col = np.interp(grid + 0.05, app[ms][::-1], (i606 - i814 + cshift)[ms][::-1])
    chk = {"to_obs_F814W": to_obs, "to_iso_abs_F814W": float(to_abs), "shift_F814W": float(shift),
           "nominal_shift": 13.70 + 0.22, "colour_shift": cshift, "nominal_colour_shift": 0.12,
           "mass_at": {str(m): float(mass(m)) for m in (16.0, 17.0, 17.5, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0)},
           "ridge_minus_iso_colour": {f"{g + 0.05:.2f}": float(d) for g, d in zip(grid[::5], (sm - iso_col)[::5])}}
    return mass, chk


def mag_groups(mag):
    g = np.digitize(mag, MEDGES[1:-1])
    g[~np.isfinite(mag)] = -1
    return g


def ratios(r, v, c, prof, mag, err_scale=1.0, split=None):
    """Per annulus: reference fit and per-magnitude-bin fits; split = None | 'lo' | 'hi' (PM-error halves)."""
    out = []
    pr = prof(r)
    perr = np.sqrt(c[:, 0, 0] + c[:, 1, 1])
    g = mag_groups(mag)
    for lo, hi in zip(REDGES[:-1], REDGES[1:]):
        inr = (r >= lo) & (r < hi)
        ref = inr & (mag < REF_MAG)
        if ref.sum() < MIN_FIT:
            continue
        fr = fit(v[ref], c[ref] * err_scale**2, pr[ref])
        rows = []
        for k in range(len(MEDGES) - 1):
            s = inr & (g == k)
            if split is not None and s.sum() >= 2 * MIN_FIT:
                med = np.median(perr[s])
                s &= (perr <= med) if split == "lo" else (perr > med)
            if s.sum() < MIN_FIT or MEDGES[k + 1] <= REF_MAG:
                continue
            fk = fit(v[s], c[s] * err_scale**2, pr[s])
            fk.update(bin=[MEDGES[k], MEDGES[k + 1]], mag_med=float(np.median(mag[s])), R_med=float(np.median(r[s])),
                      ratio_R=float(np.exp(fk["ln_aR"] - fr["ln_aR"])), ratio_T=float(np.exp(fk["ln_aT"] - fr["ln_aT"])),
                      e_lnratio_R=float(np.hypot(fk["e_ln_aR"], fr["e_ln_aR"])),
                      e_lnratio_T=float(np.hypot(fk["e_ln_aT"], fr["e_ln_aT"])),
                      d_mu_T=float(fk["mu_T"] - fr["mu_T"]), e_d_mu_T=float(np.hypot(fk["e_mu_T"], fr["e_mu_T"])),
                      sigma_err_med=float(np.median(perr[s]) / np.sqrt(2)))
            rows.append(fk)
        out.append({"R": [lo, hi], "R_med_ref": float(np.median(r[ref])), "ref": fr, "bins": rows})
    return out


def eta_fits(ann, mass, m_ref):
    """eta per annulus (R, T, both) from MS bins; then eta(R) = e0 + e1 log10(R/100) (weighted)."""
    per = []
    for a in ann:
        rec = {"R": a["R"], "R_med": a["R_med_ref"]}
        for comp in ("R", "T", "RT"):
            x, y, w = [], [], []
            for b in a["bins"]:
                if not np.isfinite(mass(b["mag_med"])):
                    continue
                for cc in (("R", "T") if comp == "RT" else (comp,)):
                    x.append(np.log(mass(b["mag_med"]) / m_ref))
                    y.append(np.log(b[f"ratio_{cc}"]))
                    w.append(1 / b[f"e_lnratio_{cc}"] ** 2)
            x, y, w = map(np.asarray, (x, y, w))
            if len(x) < 2:
                continue
            sxx = np.sum(w * x * x)
            eta = -np.sum(w * x * y) / sxx
            chi2 = float(np.sum(w * (y + eta * x) ** 2))
            rec[comp] = {"eta": float(eta), "e_eta": float(1 / np.sqrt(sxx)), "chi2": chi2, "dof": int(len(x) - 1)}
        per.append(rec)
    out = {"per_annulus": per}
    for comp in ("R", "T", "RT"):
        rr = [(np.log10(p["R_med"] / 100), p[comp]["eta"], p[comp]["e_eta"]) for p in per if comp in p]
        xx, yy, ee = map(np.asarray, zip(*rr))
        a = np.c_[np.ones_like(xx), xx] / ee[:, None]
        cov = np.linalg.inv(a.T @ a)
        beta = cov @ a.T @ (yy / ee)
        out[f"eta_R_{comp}"] = {"e0": float(beta[0]), "e1": float(beta[1]), "cov": cov.tolist(),
                                "chi2": float(np.sum(((yy - np.c_[np.ones_like(xx), xx] @ beta) / ee) ** 2)),
                                "dof": int(len(xx) - 2)}
    return out


def eta_of_r(r, e0, e1, clip=True):
    e = e0 + e1 * np.log10(np.maximum(r, 1.0) / 100.0)
    return np.clip(e, 0.0, None) if clip else e


def aperture_bias(ap, r, mag, mstar, m_ref, n_ap, e0, e1, cut, clip=True):
    """delta_a = sqrt(mean r_i^2) - 1 for the stars kept by the cut; fallback to all stars if < MIN_STARS (as bright18)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        lnr2 = -2 * eta_of_r(r, e0, e1, clip) * np.log(np.minimum(mstar, m_ref) / m_ref)
    lnr2 = np.where(np.isfinite(lnr2), lnr2, 0.0)  # no magnitude / beyond the isochrone: taken as reference
    keep = mag < cut if np.isfinite(cut) else np.ones(len(mag), bool)
    nk = np.bincount(ap[keep], minlength=n_ap)
    fb = nk < R0.MIN_STARS
    use = keep | fb[ap]
    n = np.bincount(ap[use], minlength=n_ap)
    s = np.bincount(ap[use], weights=np.exp(lnr2[use]), minlength=n_ap)
    delta = np.sqrt(s / np.maximum(n, 1)) - 1
    return delta, n, fb


def chi2_of(delta, n, rap, shells=((0, 10), (10, 30), (30, 100), (100, 300), (300, 1e4))):
    dbar = np.sum(n * delta) / np.sum(n)
    raw, shape = 4 * n * delta**2, 4 * n * (delta - dbar) ** 2
    return {"chi2_raw": float(raw.sum()), "chi2_shape": float(shape.sum()), "delta_mean": float(dbar),
            "shape_by_shell": {f"{lo:g}-{hi:g}": float(shape[(rap >= lo) & (rap < hi)].sum()) for lo, hi in shells},
            "delta_by_shell": {f"{lo:g}-{hi:g}": float(np.average(delta[(rap >= lo) & (rap < hi)],
                                                                 weights=n[(rap >= lo) & (rap < hi)] + 1e-9))
                               for lo, hi in shells}}


def template():
    meta, pix, x0, y0, xs, ys, nx, ny = R0.load_xwest_template(T3.REF)
    ps = xs / nx
    n_ap = len(meta["bins"])
    iy, ix = np.nonzero(pix > 0)
    lab = pix[iy, ix] - 1
    cnt = np.bincount(lab, minlength=n_ap)
    xc = np.bincount(lab, weights=x0 + (ix + 0.5) * ps, minlength=n_ap) / cnt
    yc = np.bincount(lab, weights=y0 + (iy + 0.5) * ps, minlength=n_ap) / cnt
    return {"pix": pix, "x0": x0, "y0": y0, "ps": ps, "nx": nx, "ny": ny, "n_ap": n_ap, "area": cnt * ps * ps,
            "xc": xc, "yc": yc}


def aperture_of(tp, x, y):
    ix = np.floor((x - tp["x0"]) / tp["ps"]).astype(int)
    iy = np.floor((y - tp["y0"]) / tp["ps"]).astype(int)
    ok = (ix >= 0) & (ix < tp["nx"]) & (iy >= 0) & (iy < tp["ny"])
    ap = np.full(len(x), -1)
    ap[ok] = tp["pix"][iy[ok], ix[ok]] - 1
    return ap


def mge_sb(x, y):
    t = Table.read(MGE)
    pa = np.radians(R0.PA_KIN)
    ux, uy = -np.sin(pa), np.cos(pa)
    xp, yp = ux * x + uy * y, -uy * x + ux * y
    return sum(float(g["I"]) * np.exp(-(xp**2 + (yp / float(g["q"])) ** 2) / (2 * float(g["sigma"]) ** 2)) for g in t)


def load(selection, ph, mmerged):
    mask = T3.selection_mask(selection)
    rows = np.flatnonzero(mask)
    st = T3.load_hst_stars(mask)
    r, v, c = polar(st)
    return {"rows": rows, "x": st["x"], "y": st["y"], "r": r, "v": v, "c": c, "m814": ph["mag814"][rows],
            "m606": ph["mag606"][rows], "m814_merged": mmerged[rows]}


def population_checks(d, tp, mass):
    out = {}
    ap = aperture_of(tp, d["x"], d["y"])
    sb = mge_sb(tp["xc"], tp["yc"])
    rap = np.hypot(tp["xc"], tp["yc"])
    dens = {}
    for name, lo, hi in (("lt17p5", -np.inf, 17.5), ("17p5_19", 17.5, 19), ("19_21", 19, 21), ("21_23", 21, 23)):
        s = (ap >= 0) & (d["m814"] >= lo) & (d["m814"] < hi)
        nn = np.bincount(ap[s], minlength=tp["n_ap"]) / tp["area"] / sb
        norm = np.median(nn[(rap > 100) & (rap < 300)])
        dens[name] = (nn / norm)
    redges = [0, 10, 20, 30, 50, 75, 100, 150, 200, 300, 450, 1e4]
    out["density_over_mge_norm100_300"] = {
        k: {f"{lo:g}-{hi:g}": float(np.median(x[(rap >= lo) & (rap < hi)])) for lo, hi in zip(redges[:-1], redges[1:])}
        for k, x in dens.items()}
    mu = pd_read(MUSE)
    sel = (mu["selection_hq_los"] == 1) & (mu["selection_hq_astrometry_and_membership"] == 1) & np.isfinite(mu["RVel"])
    ph_ids = ID_SORT["ids"]
    pos = np.searchsorted(ph_ids, mu["ID"].to_numpy())
    pos = np.clip(pos, 0, len(ph_ids) - 1)
    hit = ph_ids[pos] == mu["ID"].to_numpy()
    m814 = np.where(hit, ID_SORT["m814"][pos], np.nan)
    mm = m814[sel.to_numpy()]
    ra_m, de_m = mu["RAdeg"].to_numpy(float), mu["DEdeg"].to_numpy(float)
    chk = sel.to_numpy() & hit & np.isfinite(ra_m)
    sep = 3600 * np.hypot((ra_m[chk] - ID_SORT["ra"][pos[chk]]) * np.cos(np.radians(de_m[chk])), de_m[chk] - ID_SORT["dec"][pos[chk]])
    out["muse"] = {"n": int(sel.sum()), "n_with_F814W": int(np.isfinite(mm).sum()),
                   "id_match_sep_arcsec_median_p99": [float(np.median(sep)), float(np.percentile(sep, 99))],
                   "F814W_quantiles_5_25_50_75_95": np.nanpercentile(mm, [5, 25, 50, 75, 95]).tolist(),
                   "frac_lt": {str(c): float(np.nanmean(mm < c)) for c in (17.5, 18, 19, 20, 21)}}
    g = mu["gaia_phot_g_mean_mag"].to_numpy(float)
    gm = np.isfinite(g) & np.isfinite(m814) & (g < 30)
    gb = np.arange(14, 21.5, 0.5)
    out["G_to_F814W_median"] = {f"{x:.1f}": float(np.median(m814[gm & (g >= x) & (g < x + 0.5)]))
                                for x in gb if (gm & (g >= x) & (g < x + 0.5)).sum() > 20}
    ga = pd_read(GAIA)
    ra, de = np.radians(ga["ra"].to_numpy(float)), np.radians(ga["dec"].to_numpy(float))
    r0, d0 = np.radians(R0.RA0_DEG), np.radians(R0.DEC0_DEG)
    xg = -np.cos(de) * np.sin(ra - r0) * 206264.806
    yg = (np.sin(de) * np.cos(d0) - np.cos(de) * np.sin(d0) * np.cos(ra - r0)) * 206264.806
    rg = np.hypot(xg, yg)
    gg = ga["g_mag"].to_numpy(float)
    s = (rg > 300) & (rg < 2400) & np.isfinite(gg)
    out["gaia_pm_input_R300_2400"] = {"n": int(s.sum()), "G_quantiles_5_25_50_75_95": np.percentile(gg[s], [5, 25, 50, 75, 95]).tolist()}
    return out, {k: v for k, v in dens.items()}


def pd_read(p):
    import pandas as pd

    return pd.read_parquet(p) if str(p).endswith(".parquet") else pd.read_csv(p)


ID_SORT: dict = {}


def core(ph, prof, mass, m_ref, tp):
    am, _, ids, _, base = CF.load_metrics()
    cand = base | np.isin(ids, T3.FAST_IDS)
    st = T3.load_hst_stars(cand)
    rows = np.flatnonzero(cand)
    ap = aperture_of(tp, st["x"], st["y"])
    keep = np.isin(ap, CT.CORE_APS)
    r, v, c = polar(st)
    r, v, c, rows = r[keep], v[keep], c[keep], rows[keep]
    m814, m606 = ph["mag814"][rows], ph["mag606"][rows]
    edges = [-np.inf, 17.5, 19, 20, 21, 22, np.inf]
    pr = prof(r)
    ref = m814 < edges[1]
    fr = fit(v[ref], c[ref], pr[ref])
    bins = []
    for lo, hi in zip(edges[1:-1], edges[2:]):
        s = (m814 >= lo) & (m814 < hi)
        if s.sum() < 100:
            continue
        fk = fit(v[s], c[s], pr[s])
        bins.append({"bin": [lo, hi], "n": int(s.sum()), "mag_med": float(np.median(m814[s])),
                     "mass": float(mass(np.median(m814[s]))),
                     "ratio_R": float(np.exp(fk["ln_aR"] - fr["ln_aR"])), "ratio_T": float(np.exp(fk["ln_aT"] - fr["ln_aT"])),
                     "e_lnratio_R": float(np.hypot(fk["e_ln_aR"], fr["e_ln_aR"])),
                     "e_lnratio_T": float(np.hypot(fk["e_ln_aT"], fr["e_ln_aT"]))})
    x = np.array([np.log(b["mass"] / m_ref) for b in bins for _ in (0, 1)])
    y = np.array([np.log(b[k]) for b in bins for k in ("ratio_R", "ratio_T")])
    w = np.array([1 / b[k] ** 2 for b in bins for k in ("e_lnratio_R", "e_lnratio_T")])
    ok = np.isfinite(x)
    eta = -np.sum((w * x * y)[ok]) / np.sum((w * x * x)[ok])
    e_eta = 1 / np.sqrt(np.sum((w * x * x)[ok]))
    ms = mass(m814)
    with np.errstate(invalid="ignore", divide="ignore"):
        lnr2 = np.where(np.isfinite(ms), -2 * eta * np.log(np.minimum(ms, m_ref) / m_ref), 0.0)
    delta = float(np.sqrt(np.mean(np.exp(lnr2))) - 1)
    hb = np.isin(ids[rows], T3.FAST_IDS)
    return {"n": int(len(r)), "R_range": [float(r.min()), float(r.max())], "n_ref": int(ref.sum()),
            "n_no_F814W": int((~np.isfinite(m814)).sum()), "n_haeberle": int(hb.sum()),
            "F814W_quantiles_5_25_50_75_95": np.nanpercentile(m814, [5, 25, 50, 75, 95]).tolist(),
            "F606W_quantiles_5_25_50_75_95": np.nanpercentile(m606, [5, 25, 50, 75, 95]).tolist(),
            "ref": fr, "bins": bins, "eta_RT": float(eta), "e_eta_RT": float(e_eta),
            "delta_sigma_sample_vs_ref": delta, "chi2_equiv_4Ndelta2": float(4 * len(r) * delta**2)}


def self_test() -> dict:
    """Mock: known sigma (15, 12) x profile, ratio 1.10, heteroscedastic correlated errors, 2% outliers; and the mass map."""
    rng = np.random.default_rng(3)
    n = 30000
    prof = np.c_[1 + rng.uniform(0, 0.3, n), 1 + rng.uniform(0, 0.3, n)]
    e = rng.uniform(0.5, 4.0, (n, 2))
    rho = rng.uniform(-0.5, 0.5, n)
    c = np.zeros((n, 2, 2))
    c[:, 0, 0], c[:, 1, 1] = e[:, 0] ** 2, e[:, 1] ** 2
    c[:, 0, 1] = c[:, 1, 0] = rho * e[:, 0] * e[:, 1]
    out = {}
    for name, scale in (("ref", 1.0), ("faint", 1.10)):
        s = np.c_[15 * scale * prof[:, 0], 12 * scale * prof[:, 1]]
        noise = np.einsum("nij,nj->ni", np.linalg.cholesky(c), rng.standard_normal((n, 2)))
        v = np.c_[2.0, -5.0] + s * rng.standard_normal((n, 2)) + noise
        bad = rng.random(n) < 0.02
        v[bad] = rng.normal(0, SIG_OUT, (bad.sum(), 2))
        out[name] = fit(v, c, prof)
    ratio = np.exp(out["faint"]["ln_aR"] - out["ref"]["ln_aR"])
    z = (np.log(ratio) - np.log(1.10)) / np.hypot(out["faint"]["e_ln_aR"], out["ref"]["e_ln_aR"])
    res = {"ratio_R": float(ratio), "z_R": float(z), "sigR_ref": float(np.exp(out["ref"]["ln_aR"])),
           "sigT_ref": float(np.exp(out["ref"]["ln_aT"])), "eps_ref": float(out["ref"]["eps"])}
    assert abs(z) < 4 and abs(res["sigR_ref"] - 15) < 0.5 and abs(res["sigT_ref"] - 12) < 0.5, res
    st = {"x": np.array([3.0, 0.0]), "y": np.array([4.0, 5.0]), "pm1": np.array([1.0, 0.3]), "pm2": np.array([-2.0, 0.7]),
          "cov": np.array([np.diag([1.0, 4.0])] * 2)}
    r, v, cc = polar(st)
    assert np.allclose(np.hypot(*v.T), np.hypot(st["pm1"], st["pm2"])), "polar transform must preserve |v|"
    assert np.allclose(np.trace(cc, axis1=1, axis2=2), 5.0), "polar transform must preserve the covariance trace"
    return res


def main() -> None:
    if "--self-test" in sys.argv:
        print(json.dumps(self_test(), indent=1))
        return
    HERE.mkdir(exist_ok=True)
    ph = np.load(PHOT)
    ta = Table.read(T3.ASTRO, memmap=True)
    ids = np.asarray(ta["ID"])
    real = ids < 999999
    assert np.array_equal(ph["ID"][real], ids[real]), "phot_qual.npz not row-aligned with astrometry.fits"
    o = np.argsort(ph["ID"])
    ID_SORT.update(ids=ph["ID"][o], m814=ph["mag814"][o], ra=np.asarray(ta["RA"], float)[o], dec=np.asarray(ta["DEC"], float)[o])
    mmerged = np.load(T3.F814W_NPZ)["mag"]
    res: dict = {"config": {"REDGES": REDGES, "MEDGES": [str(x) for x in MEDGES], "REF_MAG": REF_MAG, "SIG_OUT": SIG_OUT,
                            "CUTS": [str(x) for x in CUTS]}}
    tp = template()
    d = load("prod", ph, mmerged)
    print(f"prod: {len(d['r']):,} stars", flush=True)
    mass, res["mass_model"] = mass_model(d["m606"], d["m814"], d["r"])
    m_ref = float(mass(REF_MAG))
    res["mass_model"]["m_ref"] = m_ref
    res["photometry"] = {"n": int(len(d["r"])), "frac_finite_F814W_phot": float(np.isfinite(d["m814"]).mean()),
                         "frac_finite_F814W_merged": float(np.isfinite(d["m814_merged"]).mean()),
                         "median_abs_diff_phot_merged": float(np.nanmedian(np.abs(d["m814"] - d["m814_merged"]))),
                         "n_lt18_phot": int(np.sum(d["m814"] < 18)), "n_lt18_merged": int(np.sum(d["m814_merged"] < 18))}
    print(json.dumps(res["mass_model"], indent=1), json.dumps(res["photometry"]), flush=True)
    prof, prow = profile(d["r"], d["v"], d["c"])
    res["profile"] = prow.tolist()
    for name, kw in (("base", {}), ("err1.3", {"err_scale": 1.3}), ("err_lo", {"split": "lo"}), ("err_hi", {"split": "hi"})):
        res[f"ratios_prod_{name}"] = ratios(d["r"], d["v"], d["c"], prof, d["m814"], **kw)
        print(f"ratios {name} done", flush=True)
        (HERE / "equip_results.json").write_text(json.dumps(res, indent=1, default=float))
    res["eta_prod"] = eta_fits(res["ratios_prod_base"], mass, m_ref)
    res["eta_prod_err1.3"] = eta_fits(res["ratios_prod_err1.3"], mass, m_ref)
    print(json.dumps({k: v for k, v in res["eta_prod"].items() if k != "per_annulus"}, indent=1), flush=True)

    # per-aperture magnitude mix and predicted bias per cut
    ap = aperture_of(tp, d["x"], d["y"])
    assert (ap >= 0).all(), "production stars outside the aperture map"
    rap = np.hypot(tp["xc"], tp["yc"])
    ms = mass(d["m814"])
    g = mag_groups(d["m814"])
    mix = np.zeros((tp["n_ap"], len(MEDGES)))  # last column: no F814W
    np.add.at(mix, (ap, np.where(g < 0, len(MEDGES) - 1, g)), 1)
    e = res["eta_prod"]["eta_R_RT"]
    cut_rows = []
    for cut in CUTS:
        delta, n, fb = aperture_bias(ap, d["r"], d["m814"], ms, m_ref, tp["n_ap"], e["e0"], e["e1"], cut)
        row = {"cut": str(cut), "n_stars": int(np.sum(d["m814"] < cut) if np.isfinite(cut) else len(ap)),
               "n_fallback_apertures": int(fb.sum()), **chi2_of(delta, n, rap)}
        cut_rows.append(row)
        if not np.isfinite(cut):
            delta_all, n_all = delta, n
    res["cuts"] = cut_rows
    # rescaling residual: eta(R) drawn from its covariance, all stars rescaled by the fitted eta
    rng = np.random.default_rng(7)
    draws = rng.multivariate_normal([e["e0"], e["e1"]], np.array(e["cov"]), 300)
    resid = []
    for e0, e1 in draws:
        dd, nn, _ = aperture_bias(ap, d["r"], d["m814"], ms, m_ref, tp["n_ap"], e0 - e["e0"], e1 - e["e1"], np.inf, clip=False)
        resid.append(chi2_of(dd, nn, rap)["chi2_shape"])
    res["rescale_residual_chi2_shape_pct_16_50_84"] = np.percentile(resid, [16, 50, 84]).tolist()
    res["population"], dens = population_checks(d, tp, mass)
    print(json.dumps(res["population"], indent=1), flush=True)

    q = load("quality", ph, mmerged)
    res["ratios_quality_base"] = ratios(q["r"], q["v"], q["c"], prof, q["m814"])
    res["eta_quality"] = eta_fits(res["ratios_quality_base"], mass, m_ref)
    res["core"] = core(ph, prof, mass, m_ref, tp)
    print(json.dumps({k: v for k, v in res["core"].items() if k not in ("bins", "ref")}, indent=1), flush=True)
    np.savez(HERE / "equip_apertures.npz", xc=tp["xc"], yc=tp["yc"], R=rap, area=tp["area"], mix=mix,
             mix_edges=np.array(MEDGES), delta_all=delta_all, n_all=n_all, **{f"dens_{k}": v for k, v in dens.items()})
    (HERE / "equip_results.json").write_text(json.dumps(res, indent=1, default=float))
    print("=== EQUIPARTITION COMPLETE ===", flush=True)


if __name__ == "__main__":
    sys.exit(main())
