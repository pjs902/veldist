"""Elliptical Gaia-DR4 mean-PM add-back model for the omega Cen HST pack.

Implements the nested elliptical rotation field from doc 14 (§2, §3, §5):
  - Sky frame: tangent-plane (x_east, y_north) in arcsec about AvdM10,
    proper motions (mu_east, mu_north) in mas/yr.
  - Kinematic frame: X' along receding major axis at sky PA_k (deg, N through E),
    Y' rotated +90 deg CCW in the x-West (vdV06) frame.
  - Elliptical radius m = hypot(X', Y' / q_k); at q_k = 1 reduces identically
    to the circular field for any PA_k.
  - Field: mu(X', Y') = Omega(m) * (-Y' / q_k, q_k * X'), Omega(m) = V(m) / m.
  - Gaussian star-level ML fit with full per-star covariance C_DR4 + C_HST + s^2 I,
    Laplace/Fisher covariance, spatial k-fold CV, and mock recovery.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import BSpline
from scipy.optimize import minimize

# Shared omega Cen astrometric constants (matches centre.py and gaia_dr4_veldist.ipynb)
RA0_DEG: float = 201.696833
DEC0_DEG: float = -47.479569
D_KPC: float = 5.494
V_SYS_LOS_KMS: float = 232.9
MU_BULK_EAST: float = -3.2490
MU_BULK_NORTH: float = -6.7217
PA_KIN_DEG: float = 104.3
KMS_PER_MASYR: float = 4.740470 * D_KPC
ARCSEC_PER_RAD: float = 206264.80624709636
PERSP_FACTOR: float = -6.1363e-5  # van de Ven+2006 eq. 6, mas/yr per (arcmin * km/s / kpc)
R_SCALE_ARCSEC: float = 300.0
PIXEL_SCALE_ARCSEC: float = 0.04
PIXEL_CENTER: float = 15000.0

# Exact coefficients in legacy rotation_corrected_proper_motions.fits (for Gate 1)
LEGACY_POLY_COEFFS: tuple[float, ...] = (
    6.85398907210624140e-15,
    -1.92251727805200644e-11,
    2.14333919969706925e-08,
    -1.18806490181760905e-05,
    2.99694278742566704e-03,
)

FloatArray = NDArray[np.float64]


def radec_to_east_north(
    ra_deg: FloatArray,
    dec_deg: FloatArray,
    ra0_deg: float = RA0_DEG,
    dec0_deg: float = DEC0_DEG,
) -> tuple[FloatArray, FloatArray]:
    """Orthographic tangent-plane offsets (x_east, y_north) in arcsec about (ra0, dec0)."""
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    r0 = np.radians(ra0_deg)
    d0 = np.radians(dec0_deg)
    x_east = np.cos(dec) * np.sin(ra - r0) * ARCSEC_PER_RAD
    y_north = (np.sin(dec) * np.cos(d0) - np.cos(dec) * np.sin(d0) * np.cos(ra - r0)) * ARCSEC_PER_RAD
    return x_east, y_north


def pmradec_to_east_north_and_cov(
    pmra: FloatArray,
    pmdec: FloatArray,
    ra_deg: FloatArray,
    dec_deg: FloatArray,
    e_pmra: FloatArray | None = None,
    e_pmdec: FloatArray | None = None,
    corr: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray | None]:
    """Project (pmra, pmdec) and optional covariance onto tangent-plane (mu_east, mu_north).

    Exact East-positive counterpart of kinutils.pmradec_to_cart (mu_east = -mu_x_west).
    """
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    r0 = np.radians(RA0_DEG)
    d0 = np.radians(DEC0_DEG)
    dra = ra - r0
    c_dra, s_dra = np.cos(dra), np.sin(dra)
    j00 = c_dra
    j01 = -np.sin(dec) * s_dra
    j10 = np.sin(d0) * s_dra
    j11 = np.cos(dec) * np.cos(d0) + np.sin(dec) * np.sin(d0) * c_dra
    mu_east = j00 * pmra + j01 * pmdec
    mu_north = j10 * pmra + j11 * pmdec
    if e_pmra is None or e_pmdec is None:
        return mu_east, mu_north, None
    c11 = e_pmra**2
    c22 = e_pmdec**2
    c12 = np.zeros_like(c11) if corr is None else np.nan_to_num(corr, nan=0.0) * e_pmra * e_pmdec
    cov = np.empty((len(pmra), 2, 2), dtype=np.float64)
    cov[:, 0, 0] = j00**2 * c11 + 2.0 * j00 * j01 * c12 + j01**2 * c22
    cov[:, 1, 1] = j10**2 * c11 + 2.0 * j10 * j11 * c12 + j11**2 * c22
    cov[:, 0, 1] = j00 * j10 * c11 + (j00 * j11 + j01 * j10) * c12 + j01 * j11 * c22
    cov[:, 1, 0] = cov[:, 0, 1]
    return mu_east, mu_north, cov


def perspective_pm_east_north(
    x_east: FloatArray,
    y_north: FloatArray,
    d_kpc: float = D_KPC,
    v_sys_los_kms: float = V_SYS_LOS_KMS,
) -> tuple[FloatArray, FloatArray]:
    """Analytic perspective expansion in mas/yr (van de Ven+2006 eq. 6, matches gaia_dr4_veldist)."""
    scale = PERSP_FACTOR * (v_sys_los_kms / d_kpc) / 60.0
    return scale * x_east, scale * y_north


def poly_v(m_arcsec: FloatArray, coeffs_scaled: FloatArray, r_scale: float = R_SCALE_ARCSEC) -> FloatArray:
    """5-term polynomial through origin V(m) = sum_{k=1}^5 c_k (m / r_scale)^k."""
    u = m_arcsec / r_scale
    val = np.zeros_like(u, dtype=np.float64)
    uk = u
    for c in coeffs_scaled:
        val = val + c * uk
        uk = uk * u
    return val


def legacy_to_scaled_coeffs(
    legacy_abcde: tuple[float, ...] | FloatArray, r_scale: float = R_SCALE_ARCSEC
) -> FloatArray:
    """Convert legacy descending (a, b, c, d, e) for a*r^5+...+e*r to scaled ascending (c1..c5)."""
    a, b, c, d, e = legacy_abcde
    return np.array(
        [e * r_scale, d * r_scale**2, c * r_scale**3, b * r_scale**4, a * r_scale**5],
        dtype=np.float64,
    )


def scaled_to_legacy_coeffs(coeffs_scaled: FloatArray, r_scale: float = R_SCALE_ARCSEC) -> FloatArray:
    """Convert scaled ascending (c1..c5) to legacy descending (a, b, c, d, e) for a*r^5+...+e*r."""
    c1, c2, c3, c4, c5 = coeffs_scaled
    return np.array(
        [c5 / r_scale**5, c4 / r_scale**4, c3 / r_scale**3, c2 / r_scale**2, c1 / r_scale],
        dtype=np.float64,
    )


def eval_elliptical_field_west(
    x_west: FloatArray,
    y_north: FloatArray,
    coeffs_scaled: FloatArray,
    q_k: float,
    pa_k_deg: float,
    r_scale: float = R_SCALE_ARCSEC,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Evaluate mu(X', Y') = Omega(m) * (-Y'/q_k, q_k*X') in x-West frame.

    Returns (d_pmx_west, d_pmy_north, m_arcsec).
    At q_k = 1 and any pa_k_deg, reproduces (-V(r)*sin(alpha), +V(r)*cos(alpha))
    to machine round-off.
    """
    pa_rad = np.radians(pa_k_deg)
    ux = -np.sin(pa_rad)
    uy = np.cos(pa_rad)
    xp = ux * x_west + uy * y_north
    yp = -uy * x_west + ux * y_north
    m = np.hypot(xp, yp / q_k)
    v_m = poly_v(m, coeffs_scaled, r_scale=r_scale)
    omega = np.divide(v_m, m, out=np.zeros_like(m), where=m > 0.0)
    mu_xp = -omega * (yp / q_k)
    mu_yp = omega * (q_k * xp)
    d_pmx_west = ux * mu_xp - uy * mu_yp
    d_pmy_north = uy * mu_xp + ux * mu_yp
    return d_pmx_west, d_pmy_north, m


def eval_elliptical_field_east(
    x_east: FloatArray,
    y_north: FloatArray,
    coeffs_scaled: FloatArray,
    q_k: float,
    pa_k_deg: float,
    r_scale: float = R_SCALE_ARCSEC,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Evaluate the elliptical rotation field in native sky (x_east, y_north) frame.

    Returns (d_pmra_east, d_pmdec_north, m_arcsec).
    """
    d_pmx_west, d_pmy_north, m = eval_elliptical_field_west(
        -x_east,
        y_north,
        coeffs_scaled=coeffs_scaled,
        q_k=q_k,
        pa_k_deg=pa_k_deg,
        r_scale=r_scale,
    )
    return -d_pmx_west, d_pmy_north, m


def eval_field_with_nuisance_east(
    x_east: FloatArray,
    y_north: FloatArray,
    params: FloatArray,
    *,
    circular: bool = False,
    include_radial: bool = False,
    include_q_slope: bool = False,
    is_cf: NDArray[np.bool_] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate model prediction (mu_east, mu_north) including bulk offset and optional nuisances.

    Parameter layout:
      - circular=True:  [c1..c5, bulk_e, bulk_n, log_s, (alpha_rad), (cf_de, cf_dn)]
      - circular=False: [c1..c5, q_k, pa_k_deg, bulk_e, bulk_n, log_s, (alpha_rad), (q_slope), (cf_de, cf_dn)]
    """
    coeffs = params[:5]
    idx = 5
    if circular:
        q_k = 1.0
        pa_k = PA_KIN_DEG
    else:
        q_k = float(params[idx])
        pa_k = float(params[idx + 1])
        idx += 2
    bulk_e = float(params[idx])
    bulk_n = float(params[idx + 1])
    idx += 3  # skip log_s
    alpha_rad = float(params[idx]) if include_radial else 0.0
    if include_radial:
        idx += 1
    q_slope = float(params[idx]) if (include_q_slope and not circular) else 0.0
    if include_q_slope and not circular:
        idx += 1
    cf_de = float(params[idx]) if is_cf is not None else 0.0
    cf_dn = float(params[idx + 1]) if is_cf is not None else 0.0

    if q_slope == 0.0:
        mu_e, mu_n, _ = eval_elliptical_field_east(x_east, y_north, coeffs, q_k, pa_k)
    else:
        r = np.hypot(x_east, y_north)
        q_eff = np.clip(q_k + q_slope * (r / R_SCALE_ARCSEC), 0.3, 1.5)
        pa_rad = np.radians(pa_k)
        ux, uy = -np.sin(pa_rad), np.cos(pa_rad)
        xw = -x_east
        xp = ux * xw + uy * y_north
        yp = -uy * xw + ux * y_north
        m = np.hypot(xp, yp / q_eff)
        v_m = poly_v(m, coeffs)
        omega = np.divide(v_m, m, out=np.zeros_like(m), where=m > 0.0)
        mu_xp = -omega * (yp / q_eff)
        mu_yp = omega * (q_eff * xp)
        mu_e = -(ux * mu_xp - uy * mu_yp)
        mu_n = uy * mu_xp + ux * mu_yp

    if alpha_rad != 0.0:
        mu_e = mu_e + alpha_rad * (x_east / R_SCALE_ARCSEC)
        mu_n = mu_n + alpha_rad * (y_north / R_SCALE_ARCSEC)
    mu_e = mu_e + bulk_e
    mu_n = mu_n + bulk_n
    if is_cf is not None:
        mu_e = mu_e + np.where(is_cf, cf_de, 0.0)
        mu_n = mu_n + np.where(is_cf, cf_dn, 0.0)
    return mu_e, mu_n


def gaussian_nll_2d(
    dmu_e: FloatArray,
    dmu_n: FloatArray,
    pred_e: FloatArray,
    pred_n: FloatArray,
    cov_tot: FloatArray,
    jitter_s: float,
) -> float:
    """Exact 2D Gaussian negative log-likelihood sum over stars with per-star cov + s^2 I."""
    r0 = dmu_e - pred_e
    r1 = dmu_n - pred_n
    s2 = jitter_s * jitter_s
    a = cov_tot[:, 0, 0] + s2
    d = cov_tot[:, 1, 1] + s2
    b = cov_tot[:, 0, 1]
    det = a * d - b * b
    if np.any(det <= 0.0):
        return 1e30
    quad = (d * r0 * r0 - 2.0 * b * r0 * r1 + a * r1 * r1) / det
    return float(0.5 * np.sum(quad + np.log(det) + 2.0 * np.log(2.0 * np.pi)))


def mahalanobis_sq_2d(
    dmu_e: FloatArray,
    dmu_n: FloatArray,
    pred_e: FloatArray,
    pred_n: FloatArray,
    cov_tot: FloatArray,
    jitter_s: float,
) -> FloatArray:
    """Per-star squared Mahalanobis distance (r^T (C + s^2 I)^-1 r)."""
    r0 = dmu_e - pred_e
    r1 = dmu_n - pred_n
    s2 = jitter_s * jitter_s
    a = cov_tot[:, 0, 0] + s2
    d = cov_tot[:, 1, 1] + s2
    b = cov_tot[:, 0, 1]
    det = a * d - b * b
    return (d * r0 * r0 - 2.0 * b * r0 * r1 + a * r1 * r1) / det


@dataclass
class FitResult:
    """Container for an ML add-back fit."""

    names: list[str]
    popt: FloatArray
    pcov: FloatArray
    nll: float
    n_stars: int
    circular: bool
    include_radial: bool
    include_q_slope: bool
    success: bool
    message: str

    @property
    def jitter_s(self) -> float:
        idx = self.names.index("log_s")
        return float(np.exp(self.popt[idx]))

    @property
    def coeffs_scaled(self) -> FloatArray:
        return self.popt[:5].copy()

    @property
    def q_k(self) -> float:
        return 1.0 if self.circular else float(self.popt[5])

    @property
    def pa_k_deg(self) -> float:
        return PA_KIN_DEG if self.circular else float(self.popt[6])


def _param_spec(
    *,
    circular: bool,
    include_radial: bool,
    include_q_slope: bool,
    include_cf_offset: bool = False,
) -> tuple[list[str], FloatArray, list[tuple[float | None, float | None]]]:
    """Build parameter names, initial guess, and L-BFGS-B bounds."""
    c0 = legacy_to_scaled_coeffs(LEGACY_POLY_COEFFS)
    names = ["c1", "c2", "c3", "c4", "c5"]
    p0: list[float] = list(c0)
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * 5
    if not circular:
        names += ["q_k", "pa_k_deg"]
        p0 += [0.78, PA_KIN_DEG]
        bounds += [(0.35, 1.35), (0.0, 220.0)]
    names += ["bulk_e", "bulk_n", "log_s"]
    p0 += [0.0, 0.0, np.log(0.05)]
    bounds += [(-0.5, 0.5), (-0.5, 0.5), (np.log(1e-4), np.log(1.0))]
    if include_radial:
        names.append("alpha_rad")
        p0.append(0.0)
        bounds.append((-0.5, 0.5))
    if include_q_slope and not circular:
        names.append("q_slope")
        p0.append(0.0)
        bounds.append((-0.5, 0.5))
    if include_cf_offset:
        names += ["cf_de", "cf_dn"]
        p0 += [0.0, 0.0]
        bounds += [(-0.5, 0.5), (-0.5, 0.5)]
    return names, np.array(p0, dtype=np.float64), bounds


def _numerical_hessian(fn: Any, x: FloatArray) -> FloatArray:
    """Central-difference Hessian of scalar objective fn at x."""
    n = len(x)
    step = np.maximum(1e-4 * np.abs(x), 1e-5)
    hess = np.zeros((n, n), dtype=np.float64)
    f0 = float(fn(x))
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = step[i]
        hess[i, i] = (fn(x + ei) - 2.0 * f0 + fn(x - ei)) / (step[i] ** 2)
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = step[j]
            val = (fn(x + ei + ej) - fn(x + ei - ej) - fn(x - ei + ej) + fn(x - ei - ej)) / (4.0 * step[i] * step[j])
            hess[i, j] = val
            hess[j, i] = val
    return hess


def fit_addback_ml(
    x_east: FloatArray,
    y_north: FloatArray,
    dmu_e: FloatArray,
    dmu_n: FloatArray,
    cov_tot: FloatArray,
    *,
    circular: bool = False,
    include_radial: bool = False,
    include_q_slope: bool = False,
    is_cf: NDArray[np.bool_] | None = None,
    p0_override: FloatArray | None = None,
) -> FitResult:
    """Maximum-likelihood fit with per-star covariance + free isotropic jitter s."""
    names, p0, bounds = _param_spec(
        circular=circular,
        include_radial=include_radial,
        include_q_slope=include_q_slope,
        include_cf_offset=(is_cf is not None),
    )
    if p0_override is not None:
        p0 = np.asarray(p0_override, dtype=np.float64)
    log_s_idx = names.index("log_s")

    def obj(p: FloatArray) -> float:
        pred_e, pred_n = eval_field_with_nuisance_east(
            x_east,
            y_north,
            p,
            circular=circular,
            include_radial=include_radial,
            include_q_slope=include_q_slope,
            is_cf=is_cf,
        )
        return gaussian_nll_2d(dmu_e, dmu_n, pred_e, pred_n, cov_tot, float(np.exp(p[log_s_idx])))

    res = minimize(obj, p0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 2000})
    popt = res.x.copy()
    if not circular:
        pa_idx = names.index("pa_k_deg")
        popt[pa_idx] = popt[pa_idx] % 180.0
    hess = _numerical_hessian(obj, popt)
    pcov = np.linalg.pinv(hess)
    return FitResult(
        names=names,
        popt=popt,
        pcov=pcov,
        nll=float(res.fun),
        n_stars=int(len(x_east)),
        circular=circular,
        include_radial=include_radial,
        include_q_slope=include_q_slope,
        success=bool(res.success),
        message=str(res.message),
    )


def eval_bspline_v(
    m_arcsec: FloatArray, coeffs: FloatArray, knots_internal: FloatArray, r_max: float = 420.0
) -> FloatArray:
    """Cubic B-spline V(m) anchored at V(0) = 0."""
    knots = np.concatenate([np.zeros(4), knots_internal, np.full(4, r_max)])
    full_c = np.concatenate([[0.0], coeffs])
    spl = BSpline(knots, full_c, 3, extrapolate=True)
    return np.asarray(spl(m_arcsec), dtype=np.float64)


def fit_bspline_ml(
    x_east: FloatArray,
    y_north: FloatArray,
    dmu_e: FloatArray,
    dmu_n: FloatArray,
    cov_tot: FloatArray,
    *,
    circular: bool = False,
    knots_internal: FloatArray | None = None,
    r_max: float = 420.0,
) -> dict[str, Any]:
    """Fallback cubic B-spline fit (~6 internal knots on 0-420\") to test polynomial adequacy."""
    if knots_internal is None:
        knots_internal = np.array([40.0, 90.0, 150.0, 220.0, 300.0, 370.0], dtype=np.float64)
    n_c = len(knots_internal) + 3  # degree 3 B-spline has n_int + 4 basis funcs; 1st fixed to 0 so V(0)=0
    p0_c = np.full(n_c, 0.25, dtype=np.float64)
    p0_c[0] = 0.08
    if circular:
        p0 = np.concatenate([p0_c, [0.0, 0.0, np.log(0.05)]])
        bounds = [(None, None)] * n_c + [(-0.5, 0.5), (-0.5, 0.5), (np.log(1e-4), np.log(1.0))]
    else:
        p0 = np.concatenate([p0_c, [0.78, PA_KIN_DEG, 0.0, 0.0, np.log(0.05)]])
        bounds = [(None, None)] * n_c + [
            (0.35, 1.35),
            (0.0, 220.0),
            (-0.5, 0.5),
            (-0.5, 0.5),
            (np.log(1e-4), np.log(1.0)),
        ]

    def obj(p: FloatArray) -> float:
        c_spl = p[:n_c]
        if circular:
            q_k, pa_k = 1.0, PA_KIN_DEG
            bulk_e, bulk_n, log_s = float(p[n_c]), float(p[n_c + 1]), float(p[n_c + 2])
        else:
            q_k, pa_k = float(p[n_c]), float(p[n_c + 1])
            bulk_e, bulk_n, log_s = float(p[n_c + 2]), float(p[n_c + 3]), float(p[n_c + 4])
        pa_rad = np.radians(pa_k)
        ux, uy = -np.sin(pa_rad), np.cos(pa_rad)
        xw = -x_east
        xp = ux * xw + uy * y_north
        yp = -uy * xw + ux * y_north
        m = np.hypot(xp, yp / q_k)
        v_m = eval_bspline_v(m, c_spl, knots_internal, r_max=r_max)
        omega = np.divide(v_m, m, out=np.zeros_like(m), where=m > 0.0)
        mu_xp = -omega * (yp / q_k)
        mu_yp = omega * (q_k * xp)
        pred_e = -(ux * mu_xp - uy * mu_yp) + bulk_e
        pred_n = (uy * mu_xp + ux * mu_yp) + bulk_n
        return gaussian_nll_2d(dmu_e, dmu_n, pred_e, pred_n, cov_tot, float(np.exp(log_s)))

    res = minimize(obj, p0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 2000})
    return {
        "popt": res.x,
        "nll": float(res.fun),
        "n_params": len(p0),
        "knots_internal": knots_internal,
        "r_max": r_max,
        "circular": circular,
        "success": bool(res.success),
    }


def spatial_kfold_assign(x_east: FloatArray, y_north: FloatArray, n_folds: int = 8) -> NDArray[np.int64]:
    """Assign stars to contiguous angular-wedge spatial folds (8 equal-angle wedges)."""
    phi = np.mod(np.arctan2(y_north, x_east), 2.0 * np.pi)
    return np.floor(phi / (2.0 * np.pi) * n_folds).astype(np.int64) % n_folds


def spatial_kfold_cv(
    x_east: FloatArray,
    y_north: FloatArray,
    dmu_e: FloatArray,
    dmu_n: FloatArray,
    cov_tot: FloatArray,
    *,
    n_folds: int = 8,
    is_cf: NDArray[np.bool_] | None = None,
    p0_ell: FloatArray | None = None,
    p0_circ: FloatArray | None = None,
) -> dict[str, Any]:
    """Compare elliptical (q_k free) vs circular (q_k = 1) on held-out spatial folds."""
    folds = spatial_kfold_assign(x_east, y_north, n_folds=n_folds)
    ll_ell = np.zeros(n_folds, dtype=np.float64)
    ll_circ = np.zeros(n_folds, dtype=np.float64)
    n_val = np.zeros(n_folds, dtype=np.int64)
    for k in range(n_folds):
        val = folds == k
        trn = ~val
        n_val[k] = int(val.sum())
        cf_trn = None if is_cf is None else is_cf[trn]
        cf_val = None if is_cf is None else is_cf[val]
        for circular, arr, p0 in ((False, ll_ell, p0_ell), (True, ll_circ, p0_circ)):
            fit = fit_addback_ml(
                x_east[trn],
                y_north[trn],
                dmu_e[trn],
                dmu_n[trn],
                cov_tot[trn],
                circular=circular,
                is_cf=cf_trn,
                p0_override=p0,
            )
            pe, pn = eval_field_with_nuisance_east(x_east[val], y_north[val], fit.popt, circular=circular, is_cf=cf_val)
            arr[k] = -gaussian_nll_2d(dmu_e[val], dmu_n[val], pe, pn, cov_tot[val], fit.jitter_s)
    diff = ll_ell - ll_circ  # positive => elliptical wins out of sample
    return {
        "n_folds": n_folds,
        "n_val": n_val.tolist(),
        "ll_ell": ll_ell.tolist(),
        "ll_circ": ll_circ.tolist(),
        "delta_ll_folds": diff.tolist(),
        "delta_ll_total": float(np.sum(diff)),
        "delta_2lnL_total": float(2.0 * np.sum(diff)),
        "folds_ell_wins": int(np.sum(diff > 0.0)),
    }


def elliptical_coords_and_components(
    x_east: FloatArray,
    y_north: FloatArray,
    mu_e: FloatArray,
    mu_n: FloatArray,
    q_k: float,
    pa_k_deg: float,
) -> dict[str, FloatArray]:
    """Compute elliptical coordinates (m, psi) and radial/tangential PMs along ellipses.

    In the x-West kinematic frame (X', Y'):
      X' = m cos(psi),  Y' = q_k m sin(psi).
      Unit tangent to ellipse: t_hat = (-sin(psi), q_k cos(psi)) / norm (CCW in x-West).
      Unit outward normal (perp to t_hat): n_hat = (q_k cos(psi), sin(psi)) / norm.
    Returns dict with m, psi, mu_R_ell, mu_T_ell, mu_R_circ, mu_T_circ.
    """
    pa_rad = np.radians(pa_k_deg)
    ux, uy = -np.sin(pa_rad), np.cos(pa_rad)
    xw = -x_east
    mu_w = -mu_e
    xp = ux * xw + uy * y_north
    yp = -uy * xw + ux * y_north
    mu_xp = ux * mu_w + uy * mu_n
    mu_yp = -uy * mu_w + ux * mu_n

    m = np.hypot(xp, yp / q_k)
    psi = np.arctan2(yp / q_k, xp)
    tx, ty = -np.sin(psi), q_k * np.cos(psi)
    tnorm = np.hypot(tx, ty)
    tx, ty = tx / tnorm, ty / tnorm
    nx, ny = ty, -tx  # outward normal to ellipse in (X', Y')

    r = np.hypot(xw, y_north)
    r_safe = np.where(r > 0.0, r, 1.0)
    mu_r_circ = (xw * mu_w + y_north * mu_n) / r_safe
    mu_t_circ = (xw * mu_n - y_north * mu_w) / r_safe  # CCW in x-West (>0 for omega Cen)
    return {
        "m": m,
        "psi": psi,
        "mu_R_ell": mu_xp * nx + mu_yp * ny,
        "mu_T_ell": mu_xp * tx + mu_yp * ty,
        "mu_R_circ": mu_r_circ,
        "mu_T_circ": mu_t_circ,
    }


def fourier_m2_amplitude(
    phi: FloatArray,
    y: FloatArray,
    err: FloatArray,
) -> dict[str, float]:
    """Weighted linear fit y = a0 + c1 cos(phi) + s1 sin(phi) + c2 cos(2phi) + s2 sin(2phi)."""
    design = np.column_stack([np.ones_like(phi), np.cos(phi), np.sin(phi), np.cos(2.0 * phi), np.sin(2.0 * phi)])
    w = 1.0 / np.maximum(err, 1e-6)
    xw = design * w[:, None]
    yw = y * w
    coef, *_ = np.linalg.lstsq(xw, yw, rcond=None)
    cov = np.linalg.pinv(xw.T @ xw)
    c2, s2 = float(coef[3]), float(coef[4])
    ec2, es2 = float(np.sqrt(cov[3, 3])), float(np.sqrt(cov[4, 4]))
    amp2 = float(np.hypot(c2, s2))
    cov2 = cov[3:5, 3:5]
    # Exact propagated uncertainty on amp2 and chi2 for (c2, s2) == (0, 0)
    chi2_m2 = float(np.array([c2, s2]) @ np.linalg.pinv(cov2) @ np.array([c2, s2]))
    e_amp2 = float(
        np.sqrt(max((c2**2 * cov2[0, 0] + 2 * c2 * s2 * cov2[0, 1] + s2**2 * cov2[1, 1]) / max(amp2**2, 1e-18), 0.0))
    )
    return {
        "a0": float(coef[0]),
        "c2": c2,
        "s2": s2,
        "ec2": ec2,
        "es2": es2,
        "amp2": amp2,
        "e_amp2": e_amp2,
        "snr_m2": float(np.sqrt(max(chi2_m2, 0.0))),
        "chi2_m2_2dof": chi2_m2,
    }


def code_sha256(path: Path | None = None) -> str:
    """Short SHA-256 hash of this module for provenance stamping."""
    target = Path(__file__) if path is None else path
    return hashlib.sha256(target.read_bytes()).hexdigest()[:16]
