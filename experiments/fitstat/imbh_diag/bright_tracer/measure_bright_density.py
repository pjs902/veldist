#!/usr/bin/env python3
"""Doc 21: number density of the F814W < 18.5 kinematic tracer, why it differs from the DYNAMITE MGE, and a bright-tracer
MGE for DYNAMITE's mge_lum.  Node only (astrometry.fits, 1.48M rows; one process, 1 core, < 12 GB).
Run via run_bright_tracer.sh (PYTHONPATH as run_equipartition.sh).

1. Density.  All oMEGACat stars with finite F814W (photometry file, row-aligned with astrometry.fits) and a loose PM
   membership cut (|PM - median| < 4.5 mas/yr where a PM exists) are counted in circular annuli inside the HST
   footprint.  Footprint = 2" pixels whose 8" block (and its 4 neighbours) holds >= 3 catalogue stars.  The MGE is
   integrated over exactly the same area with 4x4 sub-points per pixel binned by their own radius, so the ratio
   counts / MGE is free of footprint, ellipticity and pixelisation effects (MGE integrated as mass, not sampled).
   Ratio normalised over NORM = 200-350" (where the MGE is fitted to Gaia G < 18 members, i.e. a bright tracer).
2. Completeness / selection checks: stars with F606W < 19 but no F814W; Gaia DR3 (cone file) <-> HST positional match
   both ways; luminosity-function shape inside the bright sample vs R; stability under F814W limits 17.5-19.0; colour
   (blue/red of the CMD ridge) and PSF-quality (QFIT, neighbour flux o) splits; production HQ fraction.
   JWST: the MGE's inner input (mag < 22, completeness-corrected) against the MGE and against HST F814W < X counts.
3. 2D: m = 2 moment of the bright stars in annuli against the MGE's moment over the same pixels -> b/a and PA offset;
   a 12" residual map (bright counts / scaled MGE).
4. Kinematics: (sigma_R, sigma_T) of production HQ stars, F814W < 18.5 and all magnitudes, in annuli (doc 20 fit).
5. Mass-segregation prediction: isotropic Jeans for two tracers in one potential with sigma_f = k sigma_b gives
   d ln(nu_b/nu_f)/dr = -(GM/r^2)(k^2-1)/sigma_f^2 + d ln k^2/dr  ->  projected Sigma_b/Sigma_MGE vs R, compared with 1.
6. Spherical isotropic Jeans (sphericalised MGEs; potential = ml x MGE + scaled sBH MGE + BH of a frozen Grid v3
   model): projected dispersion for tracer {MGE, bright MGE} x kinematics {F814W < 18.5, all}, one free scale each.
7. Bright MGE: NNLS amplitudes for fixed Gaussians (the MGE's 14 sigma and q plus 6 added sigma, q interpolated) to the
   HST annulus counts inside 350" and to (scale x current MGE) at 300-3000"; written for F814W < 18.0/18.5/19.0.
Outputs (HERE): bright_results.json, bright_density.npz, mge/mge_bright<X>.ecsv.  --self-test runs the numerical checks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.special import erf

import build_t3_pack as T3
import measure_equipartition as ME

R0 = T3.R0
W = R0.W_ROOT
HERE = W / "dr4std/imbh_diag/bright_tracer"
DATA = HERE / "data"
PACK = W / "dr4std/pack_v2_gg_floor"
MGE_FILE, SBH_FILE = PACK / "mge.ecsv", PACK / "mge_sbh_cmc5e3.ecsv"
GAIA3 = DATA / "gaia_dr3_cone120.fits"
JWST = DATA / "profile_2arcsec_circular_mag22.fits"
D_PC = 5494.0
A2PC = D_PC / 206264.806
GRAV = 4.300917e-3  # pc (km/s)^2 / Msun
PIX, SUB, BLOCK, MIN_BLOCK_STARS = 2.0, 4, 4, 3
REDGES = np.array([0, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 65, 80, 100, 125, 150, 175, 200, 250, 300, 350, 400,
                   450, 500, 600])
NORM = (200.0, 350.0)
CUTS = (17.5, 18.0, 18.5, 19.0)
TRACER = 18.5
KIN_EDGES = np.array([3, 6, 10, 15, 20, 30, 45, 65, 90, 125, 175, 250, 350, 450])
MODELS = {"no_imbh": "orblib_027_009", "imbh": "orblib_022_002"}  # best pair of the cut18.5 re-solve (doc 20)
EXTRA_SIG = (7.0, 11.0, 30.0, 45.0, 65.0, 130.0)
FIT_RMAX, OUT_R = 350.0, np.geomspace(300.0, 3000.0, 12)
PM_MEMBER = 4.5  # mas/yr


# ------------------------------------------------------------------ geometry and MGE
def sky_xy(ra, dec):
    """x West, y North [arcsec] about the kinematic centre (same arithmetic as build_t3_pack.load_hst_stars)."""
    ra_r, de_r = np.radians(ra), np.radians(dec)
    r0_r, d0_r = np.radians(R0.RA0_DEG), np.radians(R0.DEC0_DEG)
    x = -np.cos(de_r) * np.sin(ra_r - r0_r) * 206264.806
    y = (np.sin(de_r) * np.cos(d0_r) - np.cos(de_r) * np.sin(d0_r) * np.cos(ra_r - r0_r)) * 206264.806
    return x, y


def to_major(x, y):
    """(along major axis, along minor axis) for the MGE frame (major axis at PA_KIN, as equipartition.mge_sb)."""
    pa = np.radians(R0.PA_KIN)
    ux, uy = -np.sin(pa), np.cos(pa)
    return ux * x + uy * y, -uy * x + ux * y


def read_mge(path):
    t = Table.read(path)
    return np.asarray(t["I"], float), np.asarray(t["sigma"], float), np.asarray(t["q"], float)


def candidate_gaussians(sig0, q0):
    """Current Gaussians + EXTRA_SIG (q interpolated in log sigma over the current Gaussians, clipped to its range)."""
    o = np.argsort(sig0)
    qe = np.interp(np.log(EXTRA_SIG), np.log(sig0[o]), q0[o])
    return np.r_[sig0, EXTRA_SIG], np.clip(np.r_[q0, qe], q0.min(), 0.9999)


def unit_sb(xm, ym, sig, q):
    """(n, K) surface brightness of unit-amplitude Gaussians at major/minor-axis coordinates."""
    return np.exp(-(xm[:, None] ** 2 + (ym[:, None] / q[None, :]) ** 2) / (2 * sig[None, :] ** 2))


def circ_sb(R, sig, q, nphi=72):
    """Azimuthal mean of unit Gaussians on circles of radius R: (len(R), K)."""
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    out = np.zeros((len(R), len(sig)))
    for p in phi:
        out += unit_sb(R * np.cos(p), R * np.sin(p), sig, q)
    return out / nphi


# ------------------------------------------------------------------ footprint and area integrals
def footprint(x, y):
    ext = min(max(np.abs(x).max(), np.abs(y).max()), 1200.0)  # cap: stray positions must not blow up the grid
    half = PIX * BLOCK * np.ceil(ext / (PIX * BLOCK) + 1)
    nb = int(round(2 * half / (PIX * BLOCK)))
    eb = np.linspace(-half, half, nb + 1)
    cnt, _, _ = np.histogram2d(y, x, bins=[eb, eb])
    cov = cnt >= MIN_BLOCK_STARS
    core = cov.copy()
    core[1:] &= cov[:-1]
    core[:-1] &= cov[1:]
    core[:, 1:] &= cov[:, :-1]
    core[:, :-1] &= cov[:, 1:]
    core[[0, -1]] = False
    core[:, [0, -1]] = False
    pix = np.kron(core, np.ones((BLOCK, BLOCK), bool))
    n = pix.shape[0]
    cen = -half + (np.arange(n) + 0.5) * PIX
    yc, xc = np.meshgrid(cen, cen, indexing="ij")
    return {"half": half, "n": n, "core": pix, "xc": xc, "yc": yc}


def in_core(fp, x, y):
    ix = np.floor((x + fp["half"]) / PIX).astype(int)
    iy = np.floor((y + fp["half"]) / PIX).astype(int)
    ok = (ix >= 0) & (ix < fp["n"]) & (iy >= 0) & (iy < fp["n"])
    out = np.zeros(len(x), bool)
    out[ok] = fp["core"][iy[ok], ix[ok]]
    return out


def area_integrals(fp, sig, q, i_cur):
    """Per annulus: unit-Gaussian integrals B (n_ann, K) [arcsec^2], covered area, and for the current MGE the m = 2
    moments; per pixel: current MGE integral (map)."""
    nann = len(REDGES) - 1
    B, area = np.zeros((nann, len(sig))), np.zeros(nann)
    c2, s2 = np.zeros(nann), np.zeros(nann)
    k = np.flatnonzero(fp["core"].ravel())
    xc, yc = fp["xc"].ravel()[k], fp["yc"].ravel()[k]
    mpix = np.zeros(len(k))
    da = (PIX / SUB) ** 2
    offs = (np.arange(SUB) + 0.5) / SUB * PIX - PIX / 2
    for dx in offs:
        for dy in offs:
            x, y = xc + dx, yc + dy
            r = np.hypot(x, y)
            j = np.digitize(r, REDGES) - 1
            ok = (j >= 0) & (j < nann)
            xm, ym = to_major(x, y)
            g = unit_sb(xm, ym, sig, q) * da
            for kk in range(len(sig)):
                B[:, kk] += np.bincount(j[ok], g[ok, kk], minlength=nann)
            area += np.bincount(j[ok], minlength=nann) * da
            cur = g[:, : len(i_cur)] @ i_cur
            mpix += cur
            ph = 2 * np.arctan2(ym, xm)
            c2 += np.bincount(j[ok], (cur * np.cos(ph))[ok], minlength=nann)
            s2 += np.bincount(j[ok], (cur * np.sin(ph))[ok], minlength=nann)
    m_map = np.zeros(fp["n"] ** 2)
    m_map[k] = mpix
    return {"B": B, "area": area, "c2": c2, "s2": s2, "m_map": m_map.reshape(fp["n"], fp["n"])}


def ann_counts(r, sel):
    return np.bincount(np.digitize(r[sel], REDGES) - 1, minlength=len(REDGES))[: len(REDGES) - 1].astype(float)


def norm_ratio(n, m):
    """counts / MGE integral per annulus, normalised over NORM; Poisson errors (normalisation error included)."""
    lo, hi = REDGES[:-1], REDGES[1:]
    w = (lo >= NORM[0]) & (hi <= NORM[1]) & (m > 0)
    c = n[w].sum() / m[w].sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        rat = n / m / c
        err = rat * np.sqrt(1 / np.maximum(n, 1) + 1 / n[w].sum())
    return rat, err, c


# ------------------------------------------------------------------ spherical Jeans
RR = np.geomspace(1e-3, 5e4, 3000)  # pc
ZZ = np.r_[0.0, np.geomspace(1e-4, 5e4, 2500)]


def sph(I, sig, q):  # noqa: E741
    """Sphericalised MGE: totals L_k (I units x pc^2) and 3D dispersions s_k [pc]."""
    return 2 * np.pi * I * q * (sig * A2PC) ** 2, sig * np.sqrt(q) * A2PC


def nu_of(L, s, r):
    return (L[None, :] / ((2 * np.pi) ** 1.5 * s[None, :] ** 3) * np.exp(-0.5 * (r[:, None] / s[None, :]) ** 2)).sum(1)


def m_within(L, s, r):
    x = r[:, None] / s[None, :]
    return (L[None, :] * (erf(x / np.sqrt(2)) - np.sqrt(2 / np.pi) * x * np.exp(-0.5 * x**2))).sum(1)


def jeans_nusr2(nu, mass):
    """Isotropic nu sigma_r^2 on RR: int_r^inf nu G M / r'^2 dr' (kept as the product: nu underflows at large r)."""
    f = nu * GRAV * mass / RR**2 * RR  # d ln r measure
    seg = 0.5 * (f[1:] + f[:-1]) * np.diff(np.log(RR))
    return np.r_[np.cumsum(seg[::-1])[::-1], 0.0]


def project(fr, R_pc):
    """2 int_0^inf f(sqrt(R^2 + z^2)) dz for f tabulated on RR (log-log interpolation)."""
    lf = np.log(np.maximum(fr, 1e-300))
    out = np.zeros(len(R_pc))
    for i, R in enumerate(R_pc):
        r = np.sqrt(R * R + ZZ * ZZ)
        out[i] = 2 * np.trapz(np.exp(np.interp(np.log(r), np.log(RR), lf, right=-690.0)), ZZ)
    return out


def sigma_p(tracer, mass, R_pc):
    nu = nu_of(*tracer, RR)
    return np.sqrt(project(jeans_nusr2(nu, mass), R_pc) / project(nu, R_pc))


def potential_mass(model_row, lum):
    """M(<r) on RR [Msun]: ml x MGE + sBH MGE scaled exactly as StellarBlackHolesMGE.scaled_mge + BH."""
    ms, rs = float(model_row["mscale-sbh"]), float(model_row["rscale-sbh"])
    i_s, s_s, q_s = read_mge(SBH_FILE)
    sb = sph(i_s * ms / rs**2, s_s * rs, q_s)
    return float(model_row["ml"]) * m_within(*lum, RR) + m_within(*sb, RR) + float(model_row["m-bh"])


def segregation_ratio(lum, mass, k_of_r, R_pc):
    """Projected Sigma_b / Sigma_f for a tracer b with sigma_f = k sigma_b in the same potential (isotropic Jeans);
    f = the MGE tracer.  k_of_r: callable of r [pc]."""
    nu_f = nu_of(*lum, RR)
    tail = jeans_nusr2(nu_f, mass)
    k = k_of_r(RR)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where((nu_f > 0) & (tail > 0), GRAV * mass / RR**2 * (k**2 - 1) * nu_f / tail, 0.0)
    lr = np.log(RR)
    seg = 0.5 * (f[1:] * RR[1:] + f[:-1] * RR[:-1]) * np.diff(lr)
    inward = np.r_[np.cumsum(seg[::-1])[::-1], 0.0]  # int_r^rmax f dr'
    ln_ratio = inward - (np.log(k[-1] ** 2) - np.log(k**2))
    nu_b = nu_f * np.exp(ln_ratio - ln_ratio.max())
    return project(nu_b, R_pc) / project(nu_f, R_pc)


def self_test():
    """Numerical checks of the Jeans / projection / area-integral code (asserts)."""
    I, sig, q = np.array([100.0]), np.array([60.0]), np.array([1.0])  # noqa: E741
    lum = sph(I, sig, q)
    mass = m_within(*lum, RR)
    nu = nu_of(*lum, RR)
    nusr2 = jeans_nusr2(nu, mass)
    mt, s = lum[0][0], lum[1][0]
    k3 = 3 * np.trapz(nusr2 * 4 * np.pi * RR**3, np.log(RR))
    w = GRAV * mt**2 / (2 * np.sqrt(np.pi) * s)
    assert abs(k3 / w - 1) < 5e-3, f"virial {k3 / w}"
    Rp = np.geomspace(1e-2, 2e3, 400)
    sp2 = project(nusr2, Rp)
    kp = np.trapz(sp2 * 2 * np.pi * Rp**2, np.log(Rp))
    assert abs(kp / (k3 / 3) - 1) < 1e-2, f"projected virial {kp / (k3 / 3)}"
    sig_p = project(nu, Rp)
    an = mt / (2 * np.pi * s**2) * np.exp(-0.5 * (Rp / s) ** 2)
    sel = Rp < 2 * s
    assert np.max(np.abs(sig_p[sel] / an[sel] - 1)) < 2e-3, "projection of nu"
    one = segregation_ratio(lum, mass, lambda r: np.ones_like(r), np.array([1.0, 3.0, 10.0]))
    assert np.allclose(one, 1.0, atol=1e-6), "k = 1 must give ratio 1"
    rng = np.random.default_rng(1)
    xs, ys = rng.uniform(-300, 300, 400000), rng.uniform(-300, 300, 400000)
    fp = footprint(xs, ys)
    ai = area_integrals(fp, np.array([20.0]), np.array([0.9]), np.array([1.0]))
    tot = 2 * np.pi * 0.9 * 20.0**2
    assert abs(ai["B"][:, 0].sum() / tot - 1) < 3e-3, f"area integral {ai['B'][:, 0].sum() / tot}"
    print("SELF-TEST PASSED: virial", round(k3 / w, 5), "projected", round(kp / (k3 / 3), 5),
          "area", round(ai["B"][:, 0].sum() / tot, 5), flush=True)


# ------------------------------------------------------------------ data
def load_catalogue():
    t = Table.read(T3.ASTRO, memmap=True)
    ph = np.load(T3.PHOT_NPZ)
    ids = np.asarray(t["ID"])
    real = ids < 999999
    assert np.array_equal(ph["ID"][real], ids[real]), "phot_qual.npz rows are not aligned with astrometry.fits"
    ra, dec = np.asarray(t["RA"], float), np.asarray(t["DEC"], float)
    x, y = sky_xy(ra, dec)
    pmx, pmy = np.asarray(t["pmra_corrected"], float), np.asarray(t["pmdec_corrected"], float)
    has_pm = np.isfinite(pmx) & np.isfinite(pmy)
    dpm = np.hypot(pmx - np.nanmedian(pmx), pmy - np.nanmedian(pmy))
    member = ~has_pm | (dpm < PM_MEMBER)
    prod = np.load(T3.MASKS["prod"])
    return {"x": x, "y": y, "r": np.hypot(x, y), "ra": ra, "dec": dec, "m814": ph["mag814"], "m606": ph["mag606"],
            "qfit": ph["qfit606"], "o": ph["o606"], "member": member, "has_pm": has_pm, "prod": prod,
            "ok": np.isfinite(x) & np.isfinite(y)}


def ridge(mag, col, sel, lo=13.0, hi=19.5, step=0.1):
    g = np.arange(lo, hi, step)
    med = np.array([np.nanmedian(col[sel & (mag >= a) & (mag < a + step)]) if (sel & (mag >= a) & (mag < a + step)).sum() > 20
                    else np.nan for a in g])
    ok = np.isfinite(med)
    return lambda m: np.interp(m, g[ok] + step / 2, med[ok])


def per_mag_quantile(mag, val, sel, qtl, lo=13.0, hi=19.5, step=0.25):
    g = np.arange(lo, hi, step)
    qv = np.array([np.nanpercentile(val[sel & (mag >= a) & (mag < a + step)], qtl)
                   if (sel & (mag >= a) & (mag < a + step) & np.isfinite(val)).sum() > 20 else np.nan for a in g])
    ok = np.isfinite(qv)
    return lambda m: np.interp(m, g[ok] + step / 2, qv[ok])


def gaia_match(d, fp, base):
    """Gaia DR3 <-> HST positional match inside the footprint (two passes: bulk offset, then 0.2" + magnitude)."""
    g = Table.read(GAIA3, memmap=True)
    gx, gy = sky_xy(np.asarray(g["ra"], float), np.asarray(g["dec"], float))
    gm = np.asarray(g["phot_g_mean_mag"], float)
    keep = in_core(fp, gx, gy) & np.isfinite(gm)
    gx, gy, gm = gx[keep], gy[keep], gm[keep]
    hs = base & np.isfinite(d["m814"]) & (d["m814"] < 21)
    hx, hy, hm = d["x"][hs], d["y"][hs], d["m814"][hs]
    tree = cKDTree(np.c_[hx, hy])
    b = gm < 18
    dist, idx = tree.query(np.c_[gx[b], gy[b]], distance_upper_bound=0.5)
    ok = np.isfinite(dist)
    off = np.median(np.c_[hx[idx[ok]] - gx[b][ok], hy[idx[ok]] - gy[b][ok]], 0)
    dmag = float(np.median(gm[b][ok] - hm[idx[ok]]))
    gx, gy = gx + off[0], gy + off[1]
    out = {"offset_arcsec": off.tolist(), "G_minus_F814W_median": dmag, "n_gaia_in_footprint": int(len(gx))}
    gr = np.hypot(gx, gy)
    found = np.zeros(len(gx), bool)
    for i, cand in enumerate(tree.query_ball_point(np.c_[gx, gy], 0.2)):
        if cand and gm[i] < 19.5:
            found[i] = np.any(np.abs(hm[cand] - (gm[i] - dmag)) < 0.75)
    for lo, hi in ((0, 17), (17, 18), (18, 19)):
        s = (gm >= lo) & (gm < hi)
        out[f"hst_found_frac_G{lo}_{hi}"] = {"n": ann_counts(gr, s).tolist(), "frac": (ann_counts(gr, s & found) /
                                             np.maximum(ann_counts(gr, s), 1)).tolist()}
    gtree = cKDTree(np.c_[gx, gy])
    hb = hm < TRACER
    seen = np.zeros(hb.sum(), bool)
    gmb = gm
    for i, cand in enumerate(gtree.query_ball_point(np.c_[hx[hb], hy[hb]], 0.2)):
        if cand:
            seen[i] = np.any(np.abs(gmb[cand] - dmag - hm[hb][i]) < 0.75)
    hr = np.hypot(hx[hb], hy[hb])
    inside = in_core(fp, hx[hb], hy[hb])
    out["gaia_found_frac_F814W_lt_tracer"] = (ann_counts(hr, inside & seen) / np.maximum(ann_counts(hr, inside), 1)).tolist()
    out["gaia_G_lt_19_counts"] = ann_counts(gr, gm < 19).tolist()
    return out


def jwst_checks(d, base, ai, i_cur, sig, q):
    t = Table.read(JWST)
    r = np.asarray(t["r_mean"], float)
    den, eden = np.asarray(t["density"], float), np.asarray(t["e_density"], float)
    mcirc = circ_sb(r, sig[: len(i_cur)], q[: len(i_cur)]) @ i_cur
    w = (r > 50) & (r < 120)
    c = np.sum(den[w]) / np.sum(mcirc[w])
    out = {"r": r.tolist(), "jwst_over_mge_norm50_120": (den / mcirc / c).tolist(), "e": (eden / mcirc / c).tolist()}
    mid = 0.5 * (REDGES[:-1] + REDGES[1:])
    jw = np.array([np.mean(den[(r >= a) & (r < b)]) if ((r >= a) & (r < b)).any() else np.nan
                   for a, b in zip(REDGES[:-1], REDGES[1:])])
    hst = {}
    for lim in (19.0, 20.0, 21.0, 22.0, 23.0):
        n = ann_counts(d["r"], base & (d["m814"] < lim))
        dens = n / np.maximum(ai["area"], 1e-9)
        ww = (REDGES[:-1] >= 100) & (REDGES[1:] <= 150)
        hst[f"lt{lim:g}"] = (dens / jw / (np.nansum(dens[ww]) / np.nansum(jw[ww]))).tolist()
    out["hst_over_jwst_norm100_150"] = {"R_mid": mid.tolist(), **hst}
    return out


def shape_2d(d, sel, ai, i_cur, sig, q):
    """m = 2 moments in annuli with coverage >= 0.9; b/a = 1 - 4 c2 / n (n = local log slope of the MGE)."""
    xm, ym = to_major(d["x"][sel], d["y"][sel])
    ph = 2 * np.arctan2(ym, xm)
    j = np.digitize(d["r"][sel], REDGES) - 1
    nann = len(REDGES) - 1
    n = np.bincount(j, minlength=nann)[:nann].astype(float)
    c2 = np.bincount(j, np.cos(ph), minlength=nann)[:nann] / np.maximum(n, 1)
    s2 = np.bincount(j, np.sin(ph), minlength=nann)[:nann] / np.maximum(n, 1)
    m = ai["B"][:, : len(i_cur)] @ i_cur
    c2m, s2m = ai["c2"] / m, ai["s2"] / m
    mid = np.sqrt(np.maximum(REDGES[:-1], 1) * REDGES[1:])
    lr = np.log(mid)
    lsb = np.log(circ_sb(mid, sig[: len(i_cur)], q[: len(i_cur)]) @ i_cur)
    slope = -np.gradient(lsb, lr)
    cover = ai["area"] / (np.pi * (REDGES[1:] ** 2 - REDGES[:-1] ** 2))
    ok = (cover >= 0.9) & (mid >= 15) & (n > 200)
    e = np.sqrt(0.5 / np.maximum(n, 1))
    return {"R_mid": mid[ok].tolist(), "n": n[ok].tolist(), "q_stars": (1 - 4 * c2 / slope)[ok].tolist(),
            "q_mge": (1 - 4 * c2m / slope)[ok].tolist(), "e_q": (4 * e / slope)[ok].tolist(),
            "dPA_stars_deg": np.degrees(0.5 * np.arctan2(s2, c2))[ok].tolist(),
            "dPA_mge_deg": np.degrees(0.5 * np.arctan2(s2m, c2m))[ok].tolist(),
            "e_dPA_deg": np.degrees(0.5 * e / np.maximum(np.abs(c2), 1e-6))[ok].tolist()}


def residual_map(d, sel, fp, ai, cnorm, blk=6):
    n = fp["n"]
    ix = np.floor((d["x"][sel] + fp["half"]) / PIX).astype(int)
    iy = np.floor((d["y"][sel] + fp["half"]) / PIX).astype(int)
    ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    cnt = np.bincount(iy[ok] * n + ix[ok], minlength=n * n).reshape(n, n) * fp["core"]
    nb = n // blk
    def bs(a):  # noqa: E306
        return a[: nb * blk, : nb * blk].reshape(nb, blk, nb, blk).sum((1, 3))
    full = bs(fp["core"].astype(float)) == blk * blk
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(full, bs(cnt.astype(float)) / (cnorm * bs(ai["m_map"])), np.nan)
    ext = [-fp["half"], -fp["half"] + nb * blk * PIX]
    return ratio, ext


# ------------------------------------------------------------------ kinematics
def kin_profiles(sel_name_masks):
    st = T3.load_hst_stars(np.load(T3.MASKS["prod"]))
    rows = np.flatnonzero(np.load(T3.MASKS["prod"]))
    ph = np.load(T3.PHOT_NPZ)
    m814 = ph["mag814"][rows]
    r, v, c = ME.polar(st)
    out = {}
    rng = np.random.default_rng(21)
    for name, lim in sel_name_masks.items():
        sel = np.ones(len(r), bool) if lim is None else (m814 < lim)
        recs = []
        for lo, hi in zip(KIN_EDGES[:-1], KIN_EDGES[1:]):
            s = np.flatnonzero(sel & (r >= lo) & (r < hi))
            if len(s) < 150:
                continue
            if len(s) > 40000:
                s = s[rng.permutation(len(s))[:40000]]
            p = ME.fit(v[s], c[s], np.ones((len(s), 2)))
            sr, stt = np.exp(p["ln_aR"]), np.exp(p["ln_aT"])
            siso = np.sqrt(0.5 * (sr**2 + stt**2))
            e2 = np.hypot(sr**2 * p["e_ln_aR"], stt**2 * p["e_ln_aT"])
            recs.append({"R_lo": float(lo), "R_hi": float(hi), "R_med": float(np.median(r[s])), "n": int(len(s)),
                         "sigma_R": float(sr), "sigma_T": float(stt), "sigma_iso": float(siso),
                         "e_sigma_iso": float(e2 / (2 * siso)), "eps": float(p["eps"])})
            print(f"  kin {name} {lo}-{hi}: n={len(s)} sigma_iso={siso:.3f} +- {e2 / (2 * siso):.3f}", flush=True)
        out[name] = recs
    return out


def jeans_test(kin, lum_cur, lum_bright, rows):
    out = {}
    lums = {"mge": lum_cur, "bright": lum_bright}
    for mname, row in rows.items():
        mass = potential_mass(row, lum_cur) if row is not None else None
        if mass is None:
            continue
        res = {}
        for kname, recs in kin.items():
            R = np.array([k["R_med"] for k in recs]) * A2PC
            so = np.array([k["sigma_iso"] for k in recs])
            eo = np.array([k["e_sigma_iso"] for k in recs])
            for tname, lum in lums.items():
                sp = sigma_p(lum, mass, R)
                w = 1 / eo**2
                sc = np.sum(w * so * sp) / np.sum(w * sp * sp)
                chi = (so - sc * sp) / eo
                win = (R / A2PC >= 10) & (R / A2PC <= 300)
                res[f"{tname}__{kname}"] = {"scale": float(sc), "chi2": float(np.sum(chi**2)), "n": int(len(R)),
                                            "chi2_10_300": float(np.sum(chi[win] ** 2)), "n_10_300": int(win.sum()),
                                            "R_arcsec": (R / A2PC).tolist(), "sigma_model_scaled": (sc * sp).tolist(),
                                            "sigma_obs": so.tolist(), "e_obs": eo.tolist()}
        out[mname] = res
    return out


# ------------------------------------------------------------------ bright MGE
def fit_bright_mge(n_ann, ai, i_cur, sig, q, cnorm):
    """NNLS amplitudes (counts per I-unit) for the candidate Gaussians; returns I in the current MGE's units with the
    same total luminosity, plus fit diagnostics."""
    lo, hi = REDGES[:-1], REDGES[1:]
    use = (hi <= FIT_RMAX) & (ai["area"] > 0) & (n_ann > 0)
    A1 = ai["B"][use] / np.sqrt(np.maximum(n_ann[use], 1))[:, None]
    b1 = n_ann[use] / np.sqrt(np.maximum(n_ann[use], 1))
    cs = circ_sb(OUT_R, sig, q)
    tgt = cnorm * (cs[:, : len(i_cur)] @ i_cur)
    A2 = cs / (0.02 * tgt)[:, None]
    b2 = np.ones(len(OUT_R)) / 0.02
    a, _ = nnls(np.r_[A1, A2], np.r_[b1, b2], maxiter=50 * len(sig))
    pred = ai["B"] @ a
    chi = (n_ann - pred) / np.sqrt(np.maximum(n_ann, 1))
    l_cur = np.sum(2 * np.pi * i_cur * q[: len(i_cur)] * sig[: len(i_cur)] ** 2)
    l_a = np.sum(2 * np.pi * a * q * sig**2)
    I_b = a * l_cur / l_a
    rc = np.geomspace(0.5, 3000, 120)
    ratio = (circ_sb(rc, sig, q) @ I_b) / (circ_sb(rc, sig[: len(i_cur)], q[: len(i_cur)]) @ i_cur)
    return I_b, {"chi2_hst": float(np.sum(chi[use] ** 2)), "n_hst": int(use.sum()), "max_abs_pull": float(np.max(np.abs(chi[use]))),
                 "pull": chi.tolist(), "outer_resid_frac": ((cs @ a) / tgt - 1).tolist(),
                 "n_gauss_used": int(np.sum(a > 0)), "R_ratio": rc.tolist(), "bright_over_current_circ": ratio.tolist(),
                 "ratio_norm_200_350": float(np.mean(ratio[(rc >= 200) & (rc <= 350)]))}


def write_mge(path, I, sig, q, note, usage="Use as stars.mge_lum only; mge_pot stays mge.ecsv (potential unchanged)."):  # noqa: E741
    keep = I > 1e-6 * I.max()
    t = Table([I[keep], sig[keep], q[keep], np.zeros(keep.sum())], names=("I", "sigma", "q", "PA_twist"))
    t["I"].unit, t["sigma"].unit = "solLum / pc2", "arcsec"
    t.meta["comments"] = [note, f"Built by bright_tracer/measure_bright_density.py from {MGE_FILE.name}: same sigma/q "
                          "set plus added Gaussians; I in the same units, total luminosity equal to the current MGE "
                          "(DYNAMITE normalises mge_lum masses, so only the shape matters).",
                          usage]
    order = np.argsort(t["sigma"])
    t[order].write(path, format="ascii.ecsv", overwrite=True)


# ------------------------------------------------------------------ main
def main() -> None:
    if "--self-test" in sys.argv:
        self_test()
        return
    i_cur, s_cur, q_cur = read_mge(MGE_FILE)
    sig, q = candidate_gaussians(s_cur, q_cur)
    d = load_catalogue()
    res: dict = {"redges": REDGES.tolist(), "norm": NORM, "pm_member_masyr": PM_MEMBER, "pix": PIX, "block": BLOCK,
                 "mge_file": str(MGE_FILE), "cand_sigma": sig.tolist(), "cand_q": q.tolist()}
    # footprint of the F814W photometry, not of the astrometric catalogue: the catalogue extends beyond the F814W
    # coverage at R > ~250", and an all-star footprint there made the F814W-limited ratio fall to zero (first run)
    f814 = d["ok"] & np.isfinite(d["m814"])
    fp = footprint(d["x"][f814], d["y"][f814])
    core = d["ok"] & in_core(fp, d["x"], d["y"])
    ai = area_integrals(fp, sig, q, i_cur)
    m_ann = ai["B"][:, : len(i_cur)] @ i_cur
    res["coverage"] = (ai["area"] / (np.pi * (REDGES[1:] ** 2 - REDGES[:-1] ** 2))).tolist()
    has814 = np.isfinite(d["m814"])
    base = core & d["member"]
    res["n_catalogue"], res["n_core"], res["n_core_member"] = int(d["ok"].sum()), int(core.sum()), int(base.sum())
    res["pm_nonmember_frac"] = (1 - ann_counts(d["r"], base) / np.maximum(ann_counts(d["r"], core), 1)).tolist()
    nanfrac = ann_counts(d["r"], base & ~has814 & (d["m606"] < 19)) / np.maximum(ann_counts(d["r"], base & (d["m606"] < 19)), 1)
    res["frac_F606W_lt19_without_F814W"] = nanfrac.tolist()

    prof = {}
    def add(name, sel):  # noqa: E306
        n = ann_counts(d["r"], sel)
        rat, err, c = norm_ratio(n, m_ann)
        prof[name] = {"n": n.tolist(), "ratio": rat.tolist(), "err": err.tolist(), "norm_const": float(c)}
        return n
    n_cut = {}
    for cut in CUTS:
        n_cut[cut] = add(f"lt{cut:g}", base & (d["m814"] < cut))
    add("lt18.5_hq", base & d["prod"] & (d["m814"] < TRACER))
    add("lt18.5_no_pm_cut", core & (d["m814"] < TRACER))
    for lo, hi in ((-np.inf, 17.0), (17.0, 17.5), (17.5, 18.0), (18.0, 18.5), (18.5, 19.0), (19, 20), (20, 21), (21, 22), (22, 23)):
        add(f"{lo:g}_{hi:g}", base & (d["m814"] >= lo) & (d["m814"] < hi))
    outer = base & (d["r"] > 100) & (d["r"] < 400)
    col = d["m606"] - d["m814"]
    rg = ridge(d["m814"], col, outer & (d["m814"] < 19.5))
    bright = base & (d["m814"] < TRACER)
    add("lt18.5_blue", bright & (col < rg(d["m814"])))
    add("lt18.5_red", bright & (col >= rg(d["m814"])))
    q10 = per_mag_quantile(d["m814"], d["qfit"], outer & has814, 10)
    o90 = per_mag_quantile(d["m814"], d["o"], outer & has814, 90)
    clean = (d["qfit"] >= q10(d["m814"])) & (d["o"] <= o90(d["m814"]))
    add("lt18.5_clean", bright & clean)
    res["clean_removed_frac"] = (1 - ann_counts(d["r"], bright & clean) / np.maximum(ann_counts(d["r"], bright), 1)).tolist()
    res["hq_frac_of_bright"] = (ann_counts(d["r"], bright & d["prod"]) / np.maximum(ann_counts(d["r"], bright), 1)).tolist()
    res["profiles"] = prof
    n1 = np.array(prof["18_18.5"]["n"])
    n0 = np.array(prof["lt18"]["n"])
    lfr, lfe, _ = norm_ratio(n1, n0)
    res["lf_18_18p5_over_lt18_norm"] = {"ratio": lfr.tolist(), "err": lfe.tolist()}
    res["jwst"] = jwst_checks(d, base, ai, i_cur, sig, q)
    print("density profiles done", flush=True)
    try:
        res["gaia_match"] = gaia_match(d, fp, core)
    except Exception as exc:  # noqa: BLE001  # a missing cone file must not lose the rest
        res["gaia_match"] = {"error": repr(exc)}
    print("gaia match done", flush=True)
    res["shape_lt18.5"] = shape_2d(d, bright, ai, i_cur, sig, q)
    res["shape_19_21"] = shape_2d(d, base & (d["m814"] >= 19) & (d["m814"] < 21), ai, i_cur, sig, q)
    rmap, ext = residual_map(d, bright, fp, ai, prof["lt18.5"]["norm_const"])

    # bright MGEs
    (HERE / "mge").mkdir(exist_ok=True)
    res["bright_mge"] = {}
    i_b = {}
    for cut in (18.0, 18.5, 19.0):
        I_b, diag = fit_bright_mge(n_cut[cut], ai, i_cur, sig, q, prof[f"lt{cut:g}"]["norm_const"])
        i_b[cut] = I_b
        write_mge(HERE / "mge" / f"mge_bright{cut:g}.ecsv", I_b, sig, q,
                  f"Bright-tracer MGE of omega Cen: oMEGACat F814W < {cut:g} counts inside {FIT_RMAX:g} arcsec, "
                  "current MGE shape beyond 300 arcsec (Gaia G < 18 / G < 20 members).")
        res["bright_mge"][f"{cut:g}"] = diag
        print(f"bright MGE {cut}: chi2 {diag['chi2_hst']:.1f}/{diag['n_hst']} max pull {diag['max_abs_pull']:.2f}", flush=True)

    # kinematics, Jeans, segregation
    kin = kin_profiles({"lt18.5": TRACER, "all": None})
    res["kin"] = kin
    snap = Table.read(T3.HERE / "grid_v3_selected_rows.ecsv")
    rows = {}
    for k, dirn in MODELS.items():
        hit = [i for i in range(len(snap)) if str(snap["directory"][i]).startswith(dirn)]
        rows[k] = snap[hit[0]] if hit else None
    res["models"] = {k: (None if r is None else {c: float(r[c]) for c in ("m-bh", "mscale-sbh", "rscale-sbh", "ml", "q-stars")})
                     for k, r in rows.items()}
    lum_cur = sph(i_cur, s_cur, q_cur)
    lum_b = sph(i_b[TRACER], sig, q)
    res["jeans"] = jeans_test(kin, lum_cur, lum_b, rows)
    sk = {}
    by_lo = {k["R_lo"]: k for k in kin["all"]}
    pairs = [(k, by_lo[k["R_lo"]]) for k in kin["lt18.5"] if k["R_lo"] in by_lo]
    kr = np.array([b["R_med"] for b, _ in pairs])
    kmeas = np.array([a["sigma_iso"] / b["sigma_iso"] for b, a in pairs])
    nk = len(kr)
    win = (kr >= 20) & (kr <= 300)
    k_const = float(np.mean(kmeas[win]))
    sk["k_measured"] = {"R": kr[:nk].tolist(), "k": kmeas.tolist(), "mean_20_300": k_const}
    Rg = np.geomspace(2, 600, 60)
    sk["R_arcsec"] = Rg.tolist()
    for mname, row in rows.items():
        if row is None:
            continue
        mass = potential_mass(row, lum_cur)
        for lab, kf in (("k1.02", lambda r: np.full_like(r, 1.02)), ("k1.03", lambda r: np.full_like(r, 1.03)),
                        ("k1.04", lambda r: np.full_like(r, 1.04)), ("k_meas_mean", lambda r: np.full_like(r, k_const)),
                        ("k_meas_R", lambda r: np.interp(np.log(r / A2PC), np.log(kr[:nk]), kmeas))):
            pr = segregation_ratio(lum_cur, mass, kf, Rg * A2PC)
            w = (Rg >= NORM[0]) & (Rg <= NORM[1])
            sk[f"{mname}__{lab}"] = (pr / pr[w].mean()).tolist()
    res["segregation_prediction"] = sk
    np.savez(HERE / "bright_density.npz", resid_map=rmap, extent=np.array(ext), redges=REDGES)
    (HERE / "bright_results.json").write_text(json.dumps(res, indent=1, default=float))
    print("=== MEASURE_BRIGHT_DENSITY COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
