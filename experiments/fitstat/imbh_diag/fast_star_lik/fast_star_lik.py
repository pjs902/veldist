"""Simple fast-star likelihood for omega Cen Paper 1: boundness + sky-plane acceleration in a grid model's potential.

Doc: docs/imbh-diagnosis-2026-12-20/10-fast-star-likelihood.md.  Per star i and IMBH/cluster centre c,

    L_i(c) = int dz p(z | R_i, model) P_bound,i(z) N(a_obs,i | a_model,i(z), C_a,i),

with p(z|R) the model's tracer density along the line of sight (stellar MGE by default), P_bound the probability that
the true speed is below v_esc(r3D) of the model, and a_model = -g(r3D) (x, y) / r3D.  Everything is even in z, so z >= 0.
The centre is shared by all stars and is marginalised over a 2-D Gaussian prior on a grid.  No Keplerian orbits.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, logsumexp, roots_legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper1_grid_v3"))
from fast_star_bounds import (  # noqa: E402
    A_BH_PC,
    G_KMS,
    PC_PER_ARCSEC,
    R_TIDAL_DEFAULT,
    mge_triaxial_potential_avg,
)
from fast_star_per_model import load_inputs  # noqa: E402

D_KPC = PC_PER_ARCSEC * 206.264806247  # model distance, 5.494 kpc
KMS_PER_MASYR = 4.740470446 * D_KPC
YR_PER_PC_PER_KMS = 977792.2  # 1 pc / (1 km/s) in yr
V_SCALE = D_KPC / 5.43  # HB26 / Haeberle+24 velocities are at 5.43 kpc
V_CUT = 2.4 * 4.740470446 * D_KPC  # Haeberle+24 selection, 2.4 mas/yr (= 62 km/s at 5.43 kpc)
SIGMA_STARS_ARCSEC = 0.0221 / (5430.0 / 206264.806247)  # Haeberle+24 MCMC LOS prior width, 0.84"

R_GRID = np.geomspace(1e-3, 3.0e3, 700)  # arcsec
_LR = np.log(R_GRID)
Z_GRID = 1e-3 * np.sinh(np.linspace(0.0, np.arcsinh(3.0e3 / 1e-3), 300))  # arcsec, ~5% steps above 1e-3"
_DZ = np.gradient(Z_GRID)
_DZ[[0, -1]] *= 0.5  # trapezoid end weights
LOG_DZ = np.log(_DZ)
_GL_X, _GL_W = roots_legendre(48)

# Henault-Brunet, Hayduk & Thompson (arXiv:2612.05975v1), Appendix A, Table A1 (= Haeberle+24, Nature 631, 285, Extended
# Data Table 1). t0 = 2012.0. Offsets (E, N) from the AvdM10 centre [arcsec]; PM accelerations [1e-3 mas/yr^2], 1 sigma,
# no correlations reported (HB26 set rho = 0); v2D [km/s] at 5.43 kpc; vLOS from VLT/MUSE, systemic 232.78 subtracted.
HB26 = {
    "label": np.array(list("ABCDEFG")),
    "dx": np.array([-0.260, 0.135, -0.476, 0.003, 1.155, 2.139, -1.702]),
    "dy": np.array([-0.051, -0.520, 0.728, 0.886, -0.666, 1.105, 1.839]),
    "v2d": np.array([113.0, 66.6, 94.9, 77.9, 69.6, 67.4, 66.2]),
    "e2d": np.array([1.1, 4.1, 1.7, 2.0, 0.8, 0.4, 1.9]),
    "vlos": np.array([np.nan, np.nan, np.nan, np.nan, 28.9, -0.3, np.nan]),
    "elos": np.array([np.nan, np.nan, np.nan, np.nan, 2.7, 4.0, np.nan]),
    "ax": 1e-3 * np.array([-6.9, 70.2, 2.8, 35.7, 7.2, 5.2, -19.7]),
    "eax": 1e-3 * np.array([8.3, 23.9, 33.3, 17.7, 4.2, 3.8, 26.7]),
    "ay": 1e-3 * np.array([8.5, 22.8, -6.0, -19.4, -0.9, -1.5, 17.3]),
    "eay": 1e-3 * np.array([9.8, 15.7, 12.3, 16.2, 7.5, 3.8, 17.0]),
}
ROBUST = ("A", "C", "D", "E", "F")  # Haeberle+24 / HB26 baseline; B and G are not 3 sigma above v_esc


def stars_table(labels: tuple[str, ...] = ROBUST, vlos: str = "muse") -> dict[str, np.ndarray]:
    """HB26 Table A1 rows at the model distance; vlos = "muse" (E, F), "goold" (Paper 1 NIRSpec table, A-E) or "none"."""
    idx = np.array([int(np.flatnonzero(HB26["label"] == lb)[0]) for lb in labels])
    s = {k: np.array(v[idx]) for k, v in HB26.items()}
    s["v2d"], s["e2d"] = s["v2d"] * V_SCALE, s["e2d"] * V_SCALE
    if vlos == "goold":  # Paper 1 fast-star table (fast_stars_goold26.ecsv, as in the plot bundle): NIRSpec A-E
        g, _ = load_inputs()
        s["vlos"] = np.array([g["vlos"][ord(lb) - ord("A")] for lb in labels])
        s["elos"] = np.array([g["elos"][ord(lb) - ord("A")] for lb in labels])
    elif vlos == "none":
        s["vlos"] = s["elos"] = np.full(len(labels), np.nan)
    return s


def tracer_log_density(kind: str, mge: tuple | None, gamma: float = 1.5) -> np.ndarray:
    """log nu(r) on R_GRID (arbitrary units): stellar MGE ("mge"), r^-gamma ("cusp") or Haeberle+24 Gaussian ("gauss").

    shortcut: the MGE Gaussians are treated as spherical with their major-axis sigma (the inner 8 are round, q = 0.9999,
    and the flattened outer ones are nearly constant over the depths that matter); use the deprojected q if the outer
    tracer ever matters.
    """
    if kind == "cusp":
        return -gamma * _LR
    if kind == "gauss":
        return -0.5 * (R_GRID / SIGMA_STARS_ARCSEC) ** 2
    i, s, q = (np.asarray(a, dtype=float) for a in mge)
    terms = np.log(i * q / s) - 0.5 * (R_GRID[:, None] / s[None, :]) ** 2  # L_k / sigma_k^3 = 2 pi I q / sigma
    return logsumexp(terms, axis=1)


def background_phi(row: dict, mges: dict) -> np.ndarray:
    """Axis-averaged stars x ml + dark MGE (mscale, rscale) potential [(km/s)^2] on R_GRID, without the IMBH."""
    rp = R_GRID * PC_PER_ARCSEC
    si, ss, sq = mges["stars"]
    phi = mge_triaxial_potential_avg(rp, si, ss, sq, q_intr=row["q"], p_intr=row["p"], scale_mass=row["ml"])
    dark = mges.get(row.get("family"))
    if dark is not None and row.get("mscale_sbh", 0.0) > 0.0:
        di, dsg, dq = dark
        phi = phi + mge_triaxial_potential_avg(
            rp, di, dsg, dq, q_intr=0.9999, p_intr=0.99995, scale_mass=row["mscale_sbh"], scale_r=row["rscale_sbh"]
        )
    return phi


def radial_tables(row: dict, mges: dict, log_nu: np.ndarray, r_tidal: float | None = R_TIDAL_DEFAULT) -> dict:
    """v_esc, g = |dPhi/dr| [(km/s)^2/pc] and isotropic Jeans sigma [km/s] on R_GRID (IMBH = Plummer, DYNAMITE a)."""
    rp = R_GRID * PC_PER_ARCSEC
    mbh, s2 = float(row["m_bh"]), rp * rp + A_BH_PC * A_BH_PC
    phi_bg = background_phi(row, mges)
    phi = phi_bg - G_KMS * mbh / np.sqrt(s2)
    g = np.gradient(phi_bg, rp) + G_KMS * mbh * rp / s2**1.5
    phi_t = 0.0 if r_tidal is None else float(np.interp(np.log(r_tidal), _LR, phi))
    nu = np.exp(log_nu - log_nu.max())
    f = nu * g
    tail = np.concatenate([np.cumsum((0.5 * (f[1:] + f[:-1]) * np.diff(rp))[::-1])[::-1], [0.0]])
    sig = np.sqrt(np.maximum(tail, 0.0) / np.maximum(nu, 1e-300))
    return {"ve": np.sqrt(np.maximum(2.0 * (phi_t - phi), 0.0)), "g": g, "sig": sig, "log_nu": log_nu}


def vz_support(ve: np.ndarray, v2d: float, e2d: float) -> np.ndarray:
    """|v_z| beyond which v2D_true < v2D_obs - 8 e2D is needed (integrand < Phi(-8)); keeps the GL nodes on the step.

    Falls back to ve where no bound region exists (a star > 8 sigma unbound at every v_z).
    """
    b2 = ve * ve - np.maximum(v2d - 8.0 * e2d, 0.0) ** 2
    return np.where(b2 > 0.0, np.sqrt(np.maximum(b2, 0.0)), ve)


def log_p_bound(ve: np.ndarray, v2d: float, e2d: float, vlos: float, elos: np.ndarray | float) -> np.ndarray:
    """log P(|v_true| < ve): 2-D speed error as in fast_star_bounds; v_z ~ N(vlos, elos) on [-ve, ve] (48-node GL).

    2-D-only bound: vlos = 0, elos -> 0.  Unknown v_z: vlos = 0, elos = model sigma.
    """
    e = np.broadcast_to(np.maximum(elos, 1e-3), ve.shape)
    b = vz_support(ve, v2d, e2d)
    lo, hi = np.maximum(-b, vlos - 8.0 * e), np.minimum(b, vlos + 8.0 * e)
    hi = np.maximum(hi, lo + 1e-9)
    half, mid = 0.5 * (hi - lo), 0.5 * (hi + lo)
    vz = mid[..., None] + half[..., None] * _GL_X
    log_w = (
        np.log(half[..., None] * _GL_W)
        - 0.5 * ((vz - vlos) / e[..., None]) ** 2
        - np.log(np.sqrt(2 * np.pi) * e)[..., None]
    )
    vmax = np.sqrt(np.maximum(ve[..., None] ** 2 - vz * vz, 0.0))
    return logsumexp(log_w + log_ndtr((vmax - v2d) / e2d), axis=-1)


def model_accel(g_r3: np.ndarray, dx: np.ndarray, dy: np.ndarray, r3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sky-plane acceleration [mas/yr^2] towards the centre: -g(r3) (dx, dy) / r3, g in (km/s)^2/pc."""
    amag = g_r3 / YR_PER_PC_PER_KMS / KMS_PER_MASYR / r3
    return -amag * dx, -amag * dy


def z_log_weights(log_nu_r3: np.ndarray) -> np.ndarray:
    """Normalised log p(z | R) on Z_GRID (z >= 0) from log nu(sqrt(R^2 + z^2)) along the last axis."""
    lw = log_nu_r3 + LOG_DZ
    return lw - logsumexp(lw, axis=-1, keepdims=True)


def log_v_uniform_sphere(ve: np.ndarray, v2d: float, e2d: float) -> np.ndarray:
    """log of int_{-ve}^{ve} dv_z P(v2D_true < sqrt(ve^2 - v_z^2)): the v_z-marginal of the escape sphere (no RV)."""
    half = np.maximum(vz_support(ve, v2d, e2d), 1e-9)
    vz = half[..., None] * _GL_X
    vmax = np.sqrt(np.maximum(ve[..., None] ** 2 - vz * vz, 0.0))
    return logsumexp(np.log(half[..., None] * _GL_W) + log_ndtr((vmax - v2d) / e2d), axis=-1)


def velocity_term(ve: np.ndarray, star: dict, e_z: np.ndarray | float, df: str | None) -> np.ndarray:
    """log P_bound (df=None) or log of the error-convolved uniform-escape-sphere velocity density (df="uniform").

    df="uniform" is f(v | r) = 1 / (4/3 pi v_esc^3) for |v| < v_esc: the constant phase-space density of bound stars
    that HB26 adopt as their orbit prior (their eq. B2 with p(e) ~ e).  It is a normalised density, so a model is also
    penalised when the star would be moving far below the local escape speed.
    """
    if np.isfinite(star["vlos"]):
        lp = log_p_bound(ve, star["v2d"], star["e2d"], star["vlos"], star["elos"])
    elif df == "uniform":
        lp = log_v_uniform_sphere(ve, star["v2d"], star["e2d"])
    else:
        lp = log_p_bound(ve, star["v2d"], star["e2d"], 0.0, e_z)
    return lp if df is None else lp - np.log(4.0 / 3.0 * np.pi * np.maximum(ve, 1e-9) ** 3)


def selection_term(lw: np.ndarray, ve: np.ndarray, star: dict, v_cut: float | None, df: str | None) -> np.ndarray:
    """log P(selected | R, model) = log int dz p(z|R) P_sel(z); 0 if v_cut is None.

    df=None: P_sel = Phi((v_esc - v_cut) / e2D), the z-volume where a bound star could pass the cut.
    df="uniform": exact selected fraction of the escape sphere, (1 - v_cut^2 / v_esc^2)^(3/2).
    shortcut: floored at 1e-3 (stands in for a contaminant / unbound branch); only binds where v_esc < v_cut along the
    whole line of sight (no or small IMBH), which the numerator already excludes by > 100.
    """
    if not v_cut:
        return np.zeros(lw.shape[0])
    if df is None:
        lps = log_ndtr((ve - v_cut) / star["e2d"])
    else:
        with np.errstate(divide="ignore"):
            lps = 1.5 * np.log(np.clip(1.0 - (v_cut / np.maximum(ve, 1e-9)) ** 2, 0.0, None))
    return np.maximum(logsumexp(lw + lps, axis=1), np.log(1e-3))


def star_logs(tab: dict, star: dict, cx: np.ndarray, cy: np.ndarray, **cfg: object) -> dict:
    """Per-centre log terms for one star: bound, joint, acc_only and the selection normaliser (cfg: vz, v_cut, df)."""
    dx, dy = star["dx"] - cx, star["dy"] - cy
    r3 = np.hypot(np.hypot(dx, dy)[:, None], Z_GRID[None, :])
    lr = np.log(np.maximum(r3, R_GRID[0]))
    ve, g = np.interp(lr, _LR, tab["ve"]), np.interp(lr, _LR, tab["g"])
    lw = z_log_weights(np.interp(lr, _LR, tab["log_nu"]))
    e_z = np.interp(lr, _LR, tab["sig"]) if cfg.get("vz", "model") == "model" else 0.0
    edd = tab.get("edd")
    lpb = np.interp(lr, _LR, edd_star_logv(tab, edd, star)) if edd else velocity_term(ve, star, e_z, cfg.get("df"))
    ax, ay = model_accel(g, dx[:, None], dy[:, None], r3)
    lpa = -0.5 * ((star["ax"] - ax) / star["eax"]) ** 2 - 0.5 * ((star["ay"] - ay) / star["eay"]) ** 2  # chi2 form
    return {
        "bound": logsumexp(lw + lpb, axis=1),
        "joint": logsumexp(lw + lpb + lpa, axis=1),
        "acc_only": logsumexp(lw + lpa, axis=1),
        "sel": np.maximum(logsumexp(lw + np.interp(lr, _LR, edd["lsel"]), axis=1), np.log(1e-3))
        if edd
        else selection_term(lw, ve, star, cfg.get("v_cut"), cfg.get("df")),
    }


# ---------------------------------------------------------------------------------------------------------------------
# df="eddington" (doc 15): isotropic Eddington f(E) of the tracer in the total (IMBH + cluster) potential, truncated at
# Phi(r_tidal).  Relative energy eps = Psi(r) - v^2/2 with Psi = Phi_t - Phi = v_esc^2 / 2.
# ---------------------------------------------------------------------------------------------------------------------
_GL64_X, _GL64_W = roots_legendre(64)
_T01, _WT01 = 0.5 * (_GL64_X + 1.0), 0.5 * _GL64_W  # GL on [0, 1]
_EDD_C = 1.0 / (np.sqrt(8.0) * np.pi**2)


def eddington_f(psi: np.ndarray, log_nu: np.ndarray) -> dict:
    """f(eps) at eps = Psi nodes (ascending) from n(Psi) on R_GRID, second-derivative form of Eddington's formula.

    f = C [ int_0^eps d2n/dPsi2 dPsi / sqrt(eps - Psi) + dn/dPsi|_{Psi0} / sqrt(eps - Psi0) ], d2n/dPsi2 piecewise
    constant between nodes (exact sqrt integrals), derivatives taken in (ln Psi, ln n) so power laws are exact.
    The tracer below the lowest node Psi0 (outside R_GRID or r_tidal) enters only through the boundary term.
    """
    ok = psi > 0.0
    p, y = psi[ok][::-1], (log_nu[ok] - log_nu[ok].max())[::-1]  # ascending Psi
    x = np.log(p)
    y1 = np.gradient(y, x)
    d2 = np.exp(y - 2.0 * x) * (np.gradient(y1, x) + y1 * y1 - y1)
    c = 0.5 * (d2[1:] + d2[:-1])
    s = np.sqrt(np.maximum(p[:, None] - p[None, :], 0.0))  # s[j, k] = sqrt(eps_j - Psi_k)
    f = _EDD_C * (
        (c[None, :] * 2.0 * (s[:, :-1] - s[:, 1:])).sum(axis=1)
        + np.exp(y[0] - x[0]) * y1[0] / np.maximum(s[:, 0], 1e-300)
    )
    f[0] = f[1]
    return {"eps": p, "f": f, "neg_frac": float(np.mean(f < 0.0)), "min_rel": float(f.min() / f.max())}


def edd_eval(df: dict, eps: np.ndarray) -> np.ndarray:
    """f(eps) by log-log interpolation; 0 for eps <= Psi0 and where Eddington's f < 0 (clipped, reported in neg_frac)."""
    lf = np.log(np.maximum(df["f"], 1e-300))
    out = np.exp(np.interp(np.log(np.maximum(eps, 1e-300)), np.log(df["eps"]), lf))
    return np.where(eps > df["eps"][0], out, 0.0)


def edd_moments(df: dict, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """n_rec(r) = 4 pi int f sqrt(2(Psi - eps)) deps and isotropic sigma^2(r), with eps = Psi (1 - t^2) (64-node GL)."""
    eps = psi[:, None] * (1.0 - _T01**2)
    fv = edd_eval(df, eps)
    base = (
        4.0 * np.pi * np.sqrt(2.0 * psi)[:, None] * 2.0 * psi[:, None] * _T01**2 * _WT01
    )  # sqrt(2 Psi) t * 2 Psi t dt
    n = (fv * base).sum(axis=1)
    v2 = (fv * base * 2.0 * psi[:, None] * _T01**2).sum(axis=1)  # <v^2> n, v^2 = 2 Psi t^2
    return n, v2 / (3.0 * np.maximum(n, 1e-300))


def edd_tables(tab: dict, v_cut: float | None) -> dict:
    """Eddington f, n_rec and log P_sel(r) (true v_2D > v_cut) on R_GRID."""
    psi = 0.5 * tab["ve"] ** 2
    df = eddington_f(psi, tab["log_nu"])
    n_rec, _ = edd_moments(df, psi)
    lsel = np.zeros_like(psi)
    if v_cut:
        ve = tab["ve"]
        lo = np.minimum(v_cut, ve)
        vp = lo[:, None, None] + (ve - lo)[:, None, None] * _T01[None, :, None]  # v_p in [v_cut, ve]
        zmax = np.sqrt(np.maximum(ve[:, None, None] ** 2 - vp**2, 0.0))
        vz = zmax * _T01[None, None, :]
        fv = edd_eval(df, psi[:, None, None] - 0.5 * (vp**2 + vz**2))
        w = 2.0 * np.pi * vp * (ve - lo)[:, None, None] * _WT01[None, :, None] * 2.0 * zmax * _WT01[None, None, :]
        with np.errstate(divide="ignore"):
            lsel = np.log((fv * w).sum(axis=(1, 2)) / np.maximum(n_rec, 1e-300))
    return {"df": df, "n_rec": n_rec, "lsel": lsel, "psi": psi}


def edd_star_logv(tab: dict, et: dict, star: dict) -> np.ndarray:
    """log p(v_2D,obs [, v_LOS] | r) on R_GRID: int dv_z f(Psi - v^2/2) / n_rec, error-convolved (density per d^2 v_p)."""
    psi, ve = et["psi"], tab["ve"]
    e2 = star["e2d"]
    vp = star["v2d"] + 5.0 * e2 * _GL_X  # 48 GL nodes on +-5 sigma
    wp = 5.0 * e2 * _GL_W * np.exp(-0.5 * (25.0 * _GL_X**2)) / (np.sqrt(2 * np.pi) * e2)
    if np.isfinite(star["vlos"]):
        el = star["elos"]
        vz = (star["vlos"] + 6.0 * el * _GL_X)[None, None, :]
        wz = (6.0 * el * _GL_W * np.exp(-18.0 * _GL_X**2) / (np.sqrt(2 * np.pi) * el))[None, None, :]
    else:
        zmax = np.sqrt(np.maximum(ve[:, None] ** 2 - vp[None, :] ** 2, 0.0))[:, :, None]
        vz, wz = zmax * _GL_X, zmax * _GL_W
    fv = edd_eval(et["df"], psi[:, None, None] - 0.5 * (vp[None, :, None] ** 2 + vz**2))
    p = (fv * wz).sum(axis=2) @ wp
    return np.log(np.maximum(p / np.maximum(et["n_rec"], 1e-300), 1e-300))


def cusp_mge_log_nu(row: dict, mges: dict, gamma: float, r_break_factor: float = 1.0) -> tuple[np.ndarray, float]:
    """Tracer nu_MGE(r) (1 + (r_b / r)^gamma): r^-gamma cusp inside r_b = f * G M_BH / sigma_c^2, luminous MGE outside.

    sigma_c = isotropic Jeans sigma of the cluster alone (MGE tracer) at 10".  Returns (log nu, r_b [arcsec]).
    """
    lmge = tracer_log_density("mge", mges["stars"])
    bg = radial_tables({**row, "m_bh": 0.0}, mges, lmge, r_tidal=None)
    sig_c = float(np.interp(np.log(10.0), _LR, bg["sig"]))
    r_b = r_break_factor * G_KMS * float(row["m_bh"]) / sig_c**2 / PC_PER_ARCSEC
    return lmge + np.log1p((r_b / R_GRID) ** gamma), r_b


def centre_grid(centre: tuple[float, float], sigma: float | None, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre nodes and log prior weights: Gaussian (sigma) on +-3 sigma, flat on +-2" (None), or fixed (0)."""
    if sigma == 0.0:
        return np.array([centre[0]]), np.array([centre[1]]), np.zeros(1)
    half = 2.0 if sigma is None else 3.0 * sigma
    u = np.linspace(-half, half, n)
    ux, uy = (a.ravel() for a in np.meshgrid(u, u, indexing="ij"))
    lw = np.zeros(ux.size) if sigma is None else -0.5 * (ux * ux + uy * uy) / sigma**2
    return centre[0] + ux, centre[1] + uy, lw - logsumexp(lw)


def fast_star_m2lnl(row: dict, *, mges: dict | None = None, stars: dict | None = None, **cfg: object) -> dict:
    """Drop-in: -2 ln L of the fast stars for one model row (m_bh, mscale_sbh, rscale_sbh, ml, q, p, family).

    cfg: centre=(dx_E, dy_N) arcsec from AvdM10 [(0, 0)], centre_sigma [0.5; 0 = fixed, None = flat +-2"], n_centre [21],
    tracer ["mge" | "cusp" | "gauss" | "cusp_mge"], gamma [1.5], r_break_factor [1.0; cusp_mge only], vz ["model" | "2d"],
    v_cut [None; km/s selection normaliser], df [None = P_bound indicator | "uniform" = normalised escape-sphere
    velocity density | "eddington" = isotropic Eddington f(E) of the tracer in the total potential (doc 15)],
    r_tidal [2904"].  Returns centre-marginalised totals per term and per-star values at the prior-mean centre.
    """
    if mges is None:
        _, mges = load_inputs()
    stars = stars_table() if stars is None else stars
    gamma = float(cfg.get("gamma", 1.5))
    if cfg.get("tracer") == "cusp_mge":
        log_nu, _ = cusp_mge_log_nu(row, mges, gamma, float(cfg.get("r_break_factor", 1.0)))
    else:
        log_nu = tracer_log_density(str(cfg.get("tracer", "mge")), mges["stars"], gamma)
    tab = radial_tables(row, mges, log_nu, cfg.get("r_tidal", R_TIDAL_DEFAULT))
    if cfg.get("df") == "eddington":
        tab["edd"] = edd_tables(tab, cfg.get("v_cut"))
    centre = cfg.get("centre", (0.0, 0.0))
    cx, cy, lwc = centre_grid(centre, cfg.get("centre_sigma", 0.5), int(cfg.get("n_centre", 21)))
    cx, cy = np.append(cx, centre[0]), np.append(cy, centre[1])  # last node = prior mean, for the per-star table
    per = [star_logs(tab, {k: v[i] for k, v in stars.items()}, cx, cy, **cfg) for i in range(len(stars["label"]))]
    return summarise(per, lwc, [str(lb) for lb in stars["label"]])


def summarise(per: list[dict], lwc: np.ndarray, labels: list[str]) -> dict:
    """Centre-marginalised -2 ln L per term (acc_given_bound = joint - bound) and per star at the prior-mean centre."""

    def tot(key: str, *, minus_sel: bool = False) -> float:
        s = sum(p[key][:-1] - (p["sel"][:-1] if minus_sel else 0.0) for p in per)
        return -2.0 * float(logsumexp(s + lwc))

    terms = {k: tot(k) for k in ("bound", "joint", "acc_only")}
    terms["acc_given_bound"] = terms["joint"] - terms["bound"]
    terms["bound_sel"], terms["joint_sel"] = tot("bound", minus_sel=True), tot("joint", minus_sel=True)
    post = sum(p["joint"][:-1] for p in per) + lwc
    per_star = {
        lb: {k: -2.0 * float(p[k][-1]) for k in ("bound", "joint", "acc_only", "sel")}
        for lb, p in zip(labels, per, strict=True)
    }
    for v in per_star.values():
        v["acc_given_bound"] = v["joint"] - v["bound"]
    return {
        "total": terms["joint"],
        "terms": terms,
        "per_star_at_prior_mean": per_star,
        "centre_map_index": int(np.argmax(post)),
    }
