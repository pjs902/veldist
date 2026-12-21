"""Spherical mass model, anisotropic Jeans projections (PM radial/tangential) and isotropic Eddington DF for omega Cen.

Units: r in pc, velocities km/s, masses Msun, G = 4.3009e-3 pc (km/s)^2 / Msun. Tracer = production MGE light,
circularised (sigma * sqrt(q)) as in doc 01 py3. Mass = ups * L(<r) + point mass (IMBH) + sum_j m_j Plummer(a_j):
the dark part is free-form (7 Plummer shells, a_j = 0.1 ... 6.4 pc = 3.75 ... 240"), so a compact dark cluster
(a = 0.1-0.2 pc) and the extended sBH-like mass are both inside the nuisance space. The Jeans dispersions are linear
in the mass profile at fixed anisotropy, which the fits exploit (NNLS on the component tables).
Anisotropy beta(r): linear in log r between nodes at BN = 3, 15, 60, 200" (clamped outside).
Per-star quantities are point values at the star's R (a dispersion or a density), never a cell mass.
"""
import numpy as np
from scipy.special import erf, i0e

PC = 5494 / 206264.806  # pc per arcsec
G = 4.3009e-3
KMS_YR = 3.15576e7 / 3.0857e13  # (km/s)^2/pc -> km/s/yr
W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
_L = [ln for ln in open(W + "/dr4std/pack_v2_gg_floor/mge.ecsv") if not ln.startswith("#")][1:]
_I, _S, _Q = (np.array([float(ln.split()[k]) for ln in _L]) for k in range(3))
SP = _S * PC * np.sqrt(_Q)
LJ = 2 * np.pi * _I * (_S * PC) ** 2 * _Q
RG = np.logspace(-4.5, np.log10(600), 3000)  # 3D radius grid (pc)
AJ = np.array([0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4])  # dark Plummer scales (pc)
BN = np.log(np.array([3.0, 15.0, 60.0, 200.0]) * PC)  # beta nodes (ln pc)


def nu(r):
    return np.sum(LJ[:, None] / ((2 * np.pi) ** 1.5 * SP[:, None] ** 3) * np.exp(-r[None, :] ** 2 / (2 * SP[:, None] ** 2)), 0)


def lum(r):
    x = r[None, :] / SP[:, None]
    return np.sum(LJ[:, None] * (erf(x / np.sqrt(2)) - np.sqrt(2 / np.pi) * x * np.exp(-x ** 2 / 2)), 0)


NU, LUM = nu(RG), lum(RG)


def plum(m, a, r):
    return m * r ** 3 / (r ** 2 + a ** 2) ** 1.5


# unit mass profiles of the linear components: [stars (per unit ups), point mass, dark_j]
BASIS = np.vstack([LUM, np.ones_like(RG), *[plum(1.0, a, RG) for a in AJ]])
NCOMP = BASIS.shape[0]


def coef(p):
    return np.concatenate([[p["ups"], p["mbh"]], p["md"]])


def mass(p, r=None):
    M = coef(p) @ BASIS
    return M if r is None else np.interp(np.log(r), np.log(RG), M)


def beta(b, r):
    return np.interp(np.log(r), BN, b)


def _cumtail(y, x):
    c = np.concatenate([[0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])
    return c[-1] - c


RPROJ = np.logspace(np.log10(0.03), np.log10(250), 110)  # projected radii (arcsec) for the tables
_U = np.linspace(0, 1, 500)
_R = RPROJ[:, None] * PC
_UMAX = np.arcsinh(RG[-1] / _R)
_u = _U[None, :] * _UMAX
_z = _R * np.sinh(_u)
_w = _R * np.cosh(_u) * _UMAX / (len(_U) - 1)
_w[:, 0] *= 0.5
_w[:, -1] *= 0.5
_r = np.sqrt(_R ** 2 + _z ** 2)
_lr = np.log(_r)
_N = np.exp(np.interp(_lr, np.log(RG), np.log(NU)))
_SIG = 2 * np.sum(_N * _w, 1)


def project_basis(b):
    """(NCOMP, 2, len(RPROJ)) projected sigma_R^2, sigma_T^2 per unit coefficient of each component, anisotropy b."""
    bet = beta(b, RG)
    lng = 2 * np.concatenate([[0], np.cumsum(0.5 * (bet[1:] + bet[:-1]) * np.diff(np.log(RG)))])
    g = np.exp(lng - lng.max())
    br = beta(b, _r)
    kR = (1 - br + br * (_R / _r) ** 2) * _w
    kT = (1 - br) * _w
    out = np.empty((NCOMP, 2, len(RPROJ)))
    for c in range(NCOMP):
        prs = _cumtail(g * NU * G * BASIS[c] / RG ** 2, RG) / g
        P = np.interp(_lr, np.log(RG), prs)
        out[c, 0] = 2 * np.sum(kR * P, 1) / _SIG
        out[c, 1] = 2 * np.sum(kT * P, 1) / _SIG
    return out


def interp_tab(tab, Rarc):
    """tab (..., 2, len(RPROJ)) -> (..., 2, len(Rarc)) by linear interpolation in ln R."""
    lx = np.log(np.clip(Rarc, RPROJ[0], RPROJ[-1]))
    i = np.clip(np.searchsorted(np.log(RPROJ), lx) - 1, 0, len(RPROJ) - 2)
    t = (lx - np.log(RPROJ)[i]) / (np.log(RPROJ)[i + 1] - np.log(RPROJ)[i])
    return tab[..., i] * (1 - t) + tab[..., i + 1] * t


# ---------------- isotropic Eddington DF and projected 2D PM distributions ----------------
WV = np.arange(0, 230.01, 0.5)  # |v_perp| grid (km/s)


def potential(p):
    M = mass(p)
    return _cumtail(G * M / RG ** 2, RG) + G * M[-1] / RG[-1]


def eddington(p, n_eps=900, n_t=400):
    """f(eps) (isotropic; tracer = MGE light in the potential of p) and h(u) = int dv_z f(u - v_z^2/2)."""
    psi = potential(p)
    ps, nus = psi[::-1], NU[::-1]
    dnu = np.clip(np.gradient(nus, ps), 1e-300, None)
    eps = np.logspace(np.log10(ps[0] * 1.0001), np.log10(ps[-1]), n_eps)
    t = np.linspace(0, 1, n_t)[None, :]
    st = np.sqrt(eps - ps[0])[:, None] * t
    x = eps[:, None] - st ** 2
    dn = np.exp(np.interp(np.log(np.clip(x, ps[0], None)), np.log(ps), np.log(dnu)))
    Gv = 2 * np.trapezoid(dn, st, axis=1)
    f = np.gradient(Gv, eps) / (np.sqrt(8) * np.pi ** 2)
    fpos = np.clip(f, 0, None)
    su = np.sqrt(eps - eps[0])[:, None] * t
    fv = np.interp(eps[:, None] - su ** 2, eps, fpos, left=0.0)
    h = np.sqrt(2) * 2 * np.trapezoid(fv, su, axis=1)
    return dict(psi=psi, eps=eps, f=f, h=h, neg_frac=float(np.sum(np.clip(-f, 0, None)) / np.sum(np.abs(f))))


def pm_dist(df, Rarc, err=0.0, n_u=500):
    """2D PM density p(w) per (km/s)^2 (isotropic in the sky plane) at projected R (arcsec), optional Gaussian err."""
    R = Rarc * PC
    u = np.linspace(0, np.arcsinh(RG[-1] / R), n_u)
    z = R * np.sinh(u)
    dz = R * np.cosh(u) * (u[1] - u[0])
    r = np.sqrt(R ** 2 + z ** 2)
    psi = np.interp(np.log(r), np.log(RG), df["psi"])
    uarg = psi[:, None] - 0.5 * WV[None, :] ** 2
    hv = np.interp(uarg, df["eps"], df["h"], left=0.0) * (uarg > df["eps"][0])
    p = np.sum(hv * dz[:, None], 0)
    p = p / np.trapezoid(2 * np.pi * WV * p, WV)
    if err > 0:
        a = WV[:, None] * WV[None, :] / err ** 2
        K = i0e(a) * np.exp(a - (WV[:, None] ** 2 + WV[None, :] ** 2) / (2 * err ** 2)) / (2 * np.pi * err ** 2)
        p = (K * (2 * np.pi * WV * p)[None, :]).sum(1) * (WV[1] - WV[0])
        p = p / np.trapezoid(2 * np.pi * WV * p, WV)
    return p
