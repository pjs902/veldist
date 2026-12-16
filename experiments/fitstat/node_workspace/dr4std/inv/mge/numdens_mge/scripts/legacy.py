"""The few names the live code still needs from the retired v3-v7 chain (now in _archive/scripts), copied verbatim; origin in the comment above each block.

Used by run_direct (data and model), export_mge (sky frame, zero point), shape_view/02-04 (S8 member map).  Nothing here is new code.
"""
import json
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from scipy import special

from paths import DATA

# ---- common.py: sky frame (x West+, y North+, arcsec) and distance
CENTRE = SkyCoord(201.6970988, -47.4794533, unit="deg")
D_KPC = 5.494


def tangent_xy(ra, dec):
    """(x_west, y_north) in arcsec from sky positions in degrees."""
    dra, ddec = CENTRE.spherical_offsets_to(SkyCoord(np.asarray(ra) * 1.0, np.asarray(dec) * 1.0, unit="deg"))
    return -dra.arcsec, ddec.arcsec


# ---- zeropoint.py: surface-density conversion and the stored r-band zero point (data/zeropoint_r.json)
JSON = DATA / "zeropoint_r.json"
MU_SUN_OFFSET = 21.572  # mu[mag/arcsec^2] = Msun + 21.572 - 2.5 log10(Sigma[Lsun/pc^2])


def counts_to_Lsun_pc2(counts_per_arcsec2, zp, Msun):
    """ADU per arcsec^2 (total-ADU zero point zp) -> surface density in L_sun / pc^2."""
    mu = zp - 2.5 * np.log10(np.asarray(counts_per_arcsec2, dtype=float))
    return 10 ** (-0.4 * (mu - Msun - MU_SUN_OFFSET))


def load_zp(path=JSON):
    """Dict with zp_mag, zp_err, n_stars, Msun_r, Msun_ref (+ diagnostics)."""
    with open(path) as f:
        return json.load(f)


# ---- mge_core.py / run_fits.py: PSF-smoothed sector model of the DECam / Gaia sector points
def sigma_eff(sigmapsf, box_arcsec):
    return float(np.sqrt(sigmapsf**2 + box_arcsec**2 / 12.))


SIGPSF, BOX = 0.630, 7
SIGEFF = sigma_eff(SIGPSF, BOX)


def _sector_model(sol, radius, angle, sigmapsf):
    """Model counts/px at sector points (radius px, angle deg from major axis), PSF included."""
    sol = np.asarray(sol)
    lum, sig, q = sol[0][None], sol[1][None], sol[2][None]
    pa = sol[3][None] if sol.shape[0] > 3 else 0.
    a = np.radians(np.asarray(angle)[:, None] + pa)
    r2 = np.asarray(radius)[:, None] ** 2
    sx = np.sqrt(sig**2 + sigmapsf**2)
    sy = np.sqrt((sig * q) ** 2 + sigmapsf**2)
    g = lum / (2 * np.pi * sx * sy) * np.exp(-0.5 * r2 * ((np.cos(a) / sx) ** 2 + (np.sin(a) / sy) ** 2))
    cen = np.asarray(radius) < 0.5
    g[cen] = lum * special.erf(2**-1.5 / sx) * special.erf(2**-1.5 / sy)
    return g.sum(1)


# ---- run_v3.py
def pad4(sol):
    sol = np.asarray(sol)
    return sol if sol.shape[0] > 3 else np.vstack([sol, np.zeros(sol.shape[1])])


# ---- run_v7.py: DECam ring index, model table, v5 inner block + a fit's outer Gaussians, S10 trusted oMEGACat points
def decam_rings(D):
    """Ring index of every DECam sector point (log-R bins of 0.04 dex, the sectors_photometry ring spacing)."""
    g = D["grp"] == 0
    r = D["radius"][g]
    edges = 10 ** np.arange(np.log10(r.min()) - 1e-6, np.log10(r.max()) + 0.04, 0.04)
    return g, np.digitize(r, edges) - 1


def as_table(sol):
    sol = np.asarray(sol)
    return dict(I=sol[0] / (2 * np.pi * sol[1] ** 2 * sol[2]), sigma=sol[1], q=sol[2], PA_twist=np.zeros(sol.shape[1]))


def composite(sol):
    """v5's inner eight JWST Gaussians (sigma <= 30") + sol's Gaussians with sigma > 30" (ADU units, as the export)."""
    inner = np.load(DATA / "inner_brackets.npz")["flatlog_median_sol"]
    sol = np.asarray(sol)[:3]
    return np.hstack([inner[:, inner[1] <= 30.0 + 1e-9], sol[:, sol[1] > 30.0]])


S10_TABLE = DATA / "s10_q_table.csv"


def s10_trusted(persistent=False):
    """S10 trusted q (PA 104.3), error stat and sys in quadrature; the 170" row at the persistent limit if asked (q_persist; its stat error is
    not tabulated, so the strict row's errors are kept: conservative)."""
    t = pd.read_csv(S10_TABLE); t = t[t["trusted"].astype(bool)]
    q = (t["q_persist"] if persistent else t["q"]).values
    return t["R"].values, q, np.hypot(t["q_err_stat"], t["q_err_sys"]).values


# ---- s8_common.py / s8_v5.py: own Gaia DR3 net-member map at R >= 20' on 10'' cells (data/gaia_dr3_cone120.fits, data/s8_membership.npz) and its radial table
ARCSEC = 206264.806


def load_dr3(path=DATA / "gaia_dr3_cone120.fits"):
    t = fits.getdata(path)
    d = {k: (np.asarray(t[k]) if k == "source_id" else np.asarray(t[k]).astype(float)) for k in t.columns.names}
    d["x"], d["y"] = tangent_xy(d["ra"], d["dec"])        # arcsec, x increases West
    d["R"] = np.hypot(d["x"], d["y"])
    # offsets (radians) towards East / North for the perspective term of the cluster mean PM
    d["thE"], d["thN"] = -d["x"] / ARCSEC, d["y"] / ARCSEC
    d["G"], d["col"] = d["phot_g_mean_mag"], d["bp_rp"]
    # Riello+21 corrected BP/RP excess factor; colour is trusted only if |C*| < 3 sigma_C*
    c = d["col"]
    f = np.where(c < 0.5, 1.154360 + 0.033772 * c + 0.032277 * c ** 2,
                 np.where(c < 4.0, 1.162004 + 0.011464 * c + 0.049255 * c ** 2 - 0.005879 * c ** 3, 1.057572 + 0.140537 * c))
    cstar = d["phot_bp_rp_excess_factor"] - f
    sig = 0.0059898 + 8.817481e-12 * d["G"] ** 7.618399
    d["col_ok"] = np.isfinite(c) & np.isfinite(cstar) & (abs(cstar) < 3 * sig)
    d["good"] = (d["ruwe"] < 1.4) & np.isfinite(d["pmra"]) & np.isfinite(d["pmdec"]) & np.isfinite(d["parallax"]) \
        & np.isfinite(d["pmra_error"]) & np.isfinite(d["pmdec_error"]) & np.isfinite(d["parallax_error"])
    return d


S8_PIX = 10.0
S8_NG, S8_C0 = 961, 480
S8_HALF = 4800.0
R_SHAPE_LO, R_SHAPE_HI = 1200.0, 2700.0       # 20' - 45'
R_RAD_HI = 4800.0                              # 80'
_C = {}


def s8_load():
    if "s8" in _C:
        return _C["s8"]
    d = load_dr3()
    m = np.load(DATA / "s8_membership.npz")
    fit = np.isfinite(m["p"])
    pc = np.nanmean(np.where(np.isfinite(m["p_ctl"]), m["p_ctl"], np.nan), 0)
    w = np.where(fit, np.nan_to_num(m["p"]) - np.nan_to_num(pc), 0.0)
    sel = fit & (d["G"] < 20) & (d["R"] >= R_SHAPE_LO) & (d["R"] < S8_HALF)
    x, y, ww = d["x"][sel], d["y"][sel], w[sel]
    row, col = np.round(y / S8_PIX).astype(int) + S8_C0, np.round(x / S8_PIX).astype(int) + S8_C0
    ok = (row >= 0) & (row < S8_NG) & (col >= 0) & (col < S8_NG)
    img = np.zeros((S8_NG, S8_NG))
    np.add.at(img, (row[ok], col[ok]), ww[ok])
    yy, xx = np.indices((S8_NG, S8_NG))
    R = np.hypot(yy - S8_C0, xx - S8_C0) * S8_PIX
    _C["s8"] = dict(img=img, R=R, x=x[ok], y=y[ok], w=ww[ok], r=np.hypot(x[ok], y[ok]))
    return _C["s8"]


def s8_radial_bins(nmin=100.0, lo=R_SHAPE_HI, hi=R_RAD_HI):
    """Greedy radial bins over [lo, hi] with >= nmin net members each (the last one absorbs the remainder)."""
    s = s8_load()
    r = s["r"]; w = s["w"]
    o = np.argsort(r)
    r, w = r[o], w[o]
    m = (r >= lo) & (r < hi)
    r, w = r[m], w[m]
    edges = [lo]; acc = 0.0
    for ri, wi in zip(r, w):
        acc += wi
        if acc >= nmin:
            edges.append(ri); acc = 0.0
    if acc > 0 and len(edges) > 1:
        edges[-1] = hi
    else:
        edges.append(hi)
    return np.array(edges)


def s8_radial_table(K, fr, nmin=100.0, lo=R_SHAPE_HI, hi=R_RAD_HI):
    """Per-bin S8 circular-mean SB (DECam units): rows R_w, SB, err, N, a, b."""
    s = s8_load()
    edges = s8_radial_bins(nmin, lo, hi)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        sm = (s["R"] >= a) & (s["R"] < b)
        n_cells = sm.sum()
        mem = (s["r"] >= a) & (s["r"] < b)
        N = s["w"][mem].sum()
        Rw = np.sum(s["r"][mem] * s["w"][mem]) / N
        sb = K * N / n_cells * fr / S8_PIX**2
        err = np.hypot(np.sqrt(np.sum(s["w"][mem] ** 2)) / N, 0.03)
        rows.append((Rw, sb, err, N, a, b))
    return np.array(rows)


# ---- deproj_check.py: intrinsic-q (q-stars) interval of the near-oblate family
def qstar_range(q_obs_min, theta_lo=40., theta_hi=48.):
    """Near-oblate family (p=1): q_obs^2 = cos^2 i + q^2 sin^2 i  =>  q^2 = (q_obs^2 - cos^2 i)/sin^2 i.
    Returns the intrinsic-q (q-stars) interval (q_lo, q_hi) covering i in [theta_lo, theta_hi];
    i below arccos(q_obs_min) is impossible (q^2 < 0) and is clipped to q = 0."""
    def q_of(i):
        c2 = np.cos(np.radians(i)) ** 2
        return float(np.sqrt(max((q_obs_min ** 2 - c2) / (1 - c2), 0.)))
    return q_of(theta_lo), q_of(theta_hi)
