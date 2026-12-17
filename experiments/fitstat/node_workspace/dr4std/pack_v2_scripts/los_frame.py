"""Shared LOS perspective-rotation correction and systemic-velocity fit for omega Cen.

Single authority for the astrometric constants and perspective formulas shared across
LOS datasets (Gaia DR4 RVS, MUSE, LVM) and PM datasets (Gaia DR4 PM, HST add-back),
so bulk PM, centre, and distance cannot drift apart.

Conventions:
  - Centre: AvdM10 (``centre.py``): RA0 = 201.696833 deg, DEC0 = -47.479569 deg.
  - Distance: D = 5.494 kpc (``centre.py``); K = 4.740470 * D = 26.04414 km/s per (mas/yr).
  - Bulk PM (Gaia DR4): mu_ra* = -3.2490 mas/yr (East-positive), mu_dec = -6.7217 mas/yr.
  - LOS perspective term (van de Ven et al. 2006 / geometric v_los = v_z + rho . v_t):
        Delta v_los = 4.740470 * D * (mu_ra* * xi + mu_dec * eta)   [km/s],
    where (xi, eta) are tangent-plane sky offsets in radians with xi EAST-positive
    and eta NORTH-positive. Subtract Delta v_los from observed RVel to remove the
    apparent perspective rotation before fitting v_sys or binning.
  - In omegaCen notebooks, ``x_cart`` is WEST-positive (``xi = -x_cart / 206264.806``).
    Use ``los_perspective_from_west`` or ``los_perspective_from_radec`` to avoid sign bugs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from centre import D_KPC, DEC0, RA0

ARCSEC_PER_RAD: float = 206264.80624709636
K_KM_S_PER_MASYR: float = 4.740470 * D_KPC  # 26.04414218 km/s per (mas/yr)
MU_RA_BULK_MASYR: float = -3.2490  # East-positive (Gaia DR4 bulk PM)
MU_DEC_BULK_MASYR: float = -6.7217  # North-positive (Gaia DR4 bulk PM)
PA_KIN_DEG: float = 104.3


@dataclass(frozen=True)
class SystemicFitResult:
    """Result of the joint monopole (v_sys) + ring-wise m=1 dipole fit."""

    v_sys: float
    e_v_sys: float
    n_stars: int
    n_rings: int
    median_v: float
    ring_edges_arcsec: tuple[float, ...]
    ring_v_rot: tuple[float, ...]
    ring_pa_kin_deg: tuple[float, ...]


def radec_to_tangent_arcsec(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    *,
    x_east: bool = False,
    ra0_deg: float = RA0,
    dec0_deg: float = DEC0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert (RA, Dec) [deg] to orthographic tangent-plane offsets [arcsec].

    Matches the ``radec_to_cart`` projection used by the veldist notebooks.
    When ``x_east=False`` (default), x increases West (repo convention).
    When ``x_east=True``, x increases East (DYNAMITE / standard sky tangent plane).
    """
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    ra0 = np.radians(ra0_deg)
    dec0 = np.radians(dec0_deg)
    dra = ra - ra0
    x_e = np.cos(dec) * np.sin(dra) * ARCSEC_PER_RAD
    y_n = (np.sin(dec) * np.cos(dec0) - np.cos(dec) * np.sin(dec0) * np.cos(dra)) * ARCSEC_PER_RAD
    return (x_e, y_n) if x_east else (-x_e, y_n)


def los_perspective_term(
    x_east_arcsec: np.ndarray,
    y_north_arcsec: np.ndarray,
    *,
    mu_ra_masyr: float = MU_RA_BULK_MASYR,
    mu_dec_masyr: float = MU_DEC_BULK_MASYR,
    d_kpc: float = D_KPC,
) -> np.ndarray:
    """Compute LOS perspective velocity Delta v_los [km/s] from East/North offsets [arcsec].

    Subtract the returned array from observed line-of-sight velocities:
        v_corr = v_obs - los_perspective_term(x_east, y_north)
    """
    xi = np.asarray(x_east_arcsec, dtype=np.float64) / ARCSEC_PER_RAD
    eta = np.asarray(y_north_arcsec, dtype=np.float64) / ARCSEC_PER_RAD
    return (4.740470 * d_kpc) * (mu_ra_masyr * xi + mu_dec_masyr * eta)


def los_perspective_from_west(
    x_west_arcsec: np.ndarray,
    y_north_arcsec: np.ndarray,
    *,
    mu_ra_masyr: float = MU_RA_BULK_MASYR,
    mu_dec_masyr: float = MU_DEC_BULK_MASYR,
    d_kpc: float = D_KPC,
) -> np.ndarray:
    """Compute LOS perspective velocity Delta v_los [km/s] from repo x-West offsets [arcsec]."""
    return los_perspective_term(
        -np.asarray(x_west_arcsec, dtype=np.float64),
        y_north_arcsec,
        mu_ra_masyr=mu_ra_masyr,
        mu_dec_masyr=mu_dec_masyr,
        d_kpc=d_kpc,
    )


def los_perspective_from_radec(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    *,
    mu_ra_masyr: float = MU_RA_BULK_MASYR,
    mu_dec_masyr: float = MU_DEC_BULK_MASYR,
    d_kpc: float = D_KPC,
    ra0_deg: float = RA0,
    dec0_deg: float = DEC0,
) -> np.ndarray:
    """Compute LOS perspective velocity Delta v_los [km/s] directly from (RA, Dec) [deg]."""
    x_e, y_n = radec_to_tangent_arcsec(ra_deg, dec_deg, x_east=True, ra0_deg=ra0_deg, dec0_deg=dec0_deg)
    return los_perspective_term(x_e, y_n, mu_ra_masyr=mu_ra_masyr, mu_dec_masyr=mu_dec_masyr, d_kpc=d_kpc)


def pm_perspective_expected(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    *,
    v_sys_kms: float = 232.9,
    mu_ra_masyr: float = MU_RA_BULK_MASYR,
    mu_dec_masyr: float = MU_DEC_BULK_MASYR,
    d_kpc: float = D_KPC,
    ra0_deg: float = RA0,
    dec0_deg: float = DEC0,
) -> tuple[np.ndarray, np.ndarray]:
    """Expected bulk + perspective proper motion (mu_ra*, mu_dec) [mas/yr] from 3D centre velocity.

    Exact spherical geometry matching ``gaia_dr4/analysis/membership_v2.py``.
    """
    k_vel = 4.740470 * d_kpc
    a0, d0 = np.radians(ra0_deg), np.radians(dec0_deg)
    n0 = np.array([np.cos(d0) * np.cos(a0), np.cos(d0) * np.sin(a0), np.sin(d0)])
    e0 = np.array([-np.sin(a0), np.cos(a0), 0.0])
    no0 = np.array([-np.sin(d0) * np.cos(a0), -np.sin(d0) * np.sin(a0), np.cos(d0)])
    v_vec = v_sys_kms * n0 + k_vel * mu_ra_masyr * e0 + k_vel * mu_dec_masyr * no0

    a = np.radians(np.asarray(ra_deg, dtype=np.float64))
    d = np.radians(np.asarray(dec_deg, dtype=np.float64))
    e = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], axis=-1)
    no = np.stack([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)], axis=-1)
    return (e @ v_vec) / k_vel, (no @ v_vec) / k_vel


def _ring_dispersions(v_resid: np.ndarray, err: np.ndarray, ring_id: np.ndarray, n_rings: int) -> np.ndarray:
    """Robust per-ring intrinsic dispersion floor [km/s] for inverse-variance weighting."""
    sig_int = np.empty(n_rings, dtype=np.float64)
    for b in range(n_rings):
        m = ring_id == b
        if m.sum() >= 5:
            vr = v_resid[m]
            s_tot = 1.4826 * float(np.median(np.abs(vr - np.median(vr))))
            e_med = float(np.median(err[m]))
            sig_int[b] = max(float(np.sqrt(max(s_tot**2 - e_med**2, 1.0))), 2.0)
        else:
            sig_int[b] = 10.0
    return sig_int


def _build_ring_edges(r_arcsec: np.ndarray, n_rings: int) -> np.ndarray:
    """Equal-count radial ring edges covering all finite radii."""
    if n_rings <= 1:
        return np.array([0.0, float(np.max(r_arcsec)) + 1.0], dtype=np.float64)
    qs = np.linspace(0.0, 100.0, n_rings + 1)
    edges = np.percentile(r_arcsec, qs)
    edges[0] = 0.0
    edges[-1] = float(np.max(r_arcsec)) + 1.0
    return np.unique(edges)


def fit_systemic_velocity(
    x_east_arcsec: np.ndarray,
    y_north_arcsec: np.ndarray,
    v_corr_kms: np.ndarray,
    err_kms: np.ndarray,
    *,
    n_rings: int = 6,
    n_iter: int = 3,
) -> SystemicFitResult:
    """Joint GLS fit of global v_sys (m=0) + ring-wise rotation dipoles (m=1).

    Model:
        v_i = v_sys + sum_{b=1}^{B} (A_b * sin(PA_i) + B_b * cos(PA_i)) * 1[i in ring b]
    with inverse-variance weights w_i = 1 / (sigma_int(ring_i)^2 + err_i^2).

    Separating m=0 from ring-wise m=1 rotation prevents asymmetric spatial coverage
    from biasing v_sys while making no assumption about the radial shape of V_rot(R)
    or the kinematic PA.
    """
    x_e = np.asarray(x_east_arcsec, dtype=np.float64)
    y_n = np.asarray(y_north_arcsec, dtype=np.float64)
    v = np.asarray(v_corr_kms, dtype=np.float64)
    err = np.asarray(err_kms, dtype=np.float64)
    ok = np.isfinite(x_e) & np.isfinite(y_n) & np.isfinite(v) & np.isfinite(err) & (err >= 0.0)
    x_e, y_n, v, err = x_e[ok], y_n[ok], v[ok], err[ok]
    n_stars = len(v)
    if n_stars < 10:
        msg = f"Need >= 10 valid stars to fit systemic velocity, got {n_stars}"
        raise ValueError(msg)

    r = np.hypot(x_e, y_n)
    actual_rings = min(max(int(n_rings), 1), max(n_stars // 30, 1))
    edges = _build_ring_edges(r, actual_rings)
    n_r = len(edges) - 1
    ring_id = np.clip(np.searchsorted(edges, r, side="right") - 1, 0, n_r - 1)

    sin_pa = np.where(r > 0.0, x_e / r, 0.0)
    cos_pa = np.where(r > 0.0, y_n / r, 0.0)
    design = np.zeros((n_stars, 1 + 2 * n_r), dtype=np.float64)
    design[:, 0] = 1.0
    for b in range(n_r):
        m = ring_id == b
        design[m, 1 + 2 * b] = sin_pa[m]
        design[m, 2 + 2 * b] = cos_pa[m]

    resid = v - float(np.median(v))
    beta = np.zeros(1 + 2 * n_r, dtype=np.float64)
    cov = np.eye(1 + 2 * n_r, dtype=np.float64)
    for _ in range(max(n_iter, 1)):
        sig_ring = _ring_dispersions(resid, err, ring_id, n_r)
        var = sig_ring[ring_id] ** 2 + err**2
        sw = 1.0 / np.sqrt(var)
        aw = design * sw[:, None]
        cov = np.linalg.pinv(aw.T @ aw)
        beta = cov @ (aw.T @ (v * sw))
        resid = v - design @ beta

    v_rots = tuple(float(np.hypot(beta[1 + 2 * b], beta[2 + 2 * b])) for b in range(n_r))
    pas = tuple(float(np.degrees(np.arctan2(beta[1 + 2 * b], beta[2 + 2 * b])) % 360.0) for b in range(n_r))
    return SystemicFitResult(
        v_sys=float(beta[0]),
        e_v_sys=float(np.sqrt(max(cov[0, 0], 0.0))),
        n_stars=n_stars,
        n_rings=n_r,
        median_v=float(np.median(v)),
        ring_edges_arcsec=tuple(float(e) for e in edges),
        ring_v_rot=v_rots,
        ring_pa_kin_deg=pas,
    )
