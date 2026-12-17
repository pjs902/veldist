"""Unit tests and Gate 1 regression test for elliptical_addback.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

import elliptical_addback as ea

OMEGACEN_ROOT = Path("/Users/pesmith/research/omegaCen")
ASTRO_PATH = OMEGACEN_ROOT / "oMEGACat/HST/fits/astrometry.fits"
LEGACY_ROT_PATH = OMEGACEN_ROOT / "HST_rotation/rotation_corrected_proper_motions.fits"


def test_thin_disc_ellipse_tangency() -> None:
    """Elliptical field must be everywhere tangent to X'^2 + (Y'/q_k)^2 = m^2."""
    rng = np.random.default_rng(42)
    x_e = rng.uniform(-350.0, 350.0, 500)
    y_n = rng.uniform(-350.0, 350.0, 500)
    coeffs = ea.legacy_to_scaled_coeffs(ea.LEGACY_POLY_COEFFS)
    q_k = 0.72
    pa_k = 104.3
    mu_e, mu_n, m = ea.eval_elliptical_field_east(x_e, y_n, coeffs, q_k, pa_k)
    comp = ea.elliptical_coords_and_components(x_e, y_n, mu_e, mu_n, q_k, pa_k)
    assert np.allclose(comp["m"], m, atol=1e-13)
    assert np.max(np.abs(comp["mu_R_ell"])) < 1e-14
    assert np.all(comp["mu_T_ell"] > 0.0)


def test_q1_invariance_over_pa() -> None:
    """At q_k = 1, the field must be independent of PA_k to machine precision."""
    rng = np.random.default_rng(7)
    x_w = rng.uniform(-350.0, 350.0, 300)
    y_n = rng.uniform(-350.0, 350.0, 300)
    coeffs = ea.legacy_to_scaled_coeffs(ea.LEGACY_POLY_COEFFS)
    ref_x, ref_y, ref_m = ea.eval_elliptical_field_west(x_w, y_n, coeffs, 1.0, 0.0)
    for pa in (14.3, 37.0, 104.3, 179.9):
        dx, dy, m = ea.eval_elliptical_field_west(x_w, y_n, coeffs, 1.0, pa)
        assert np.max(np.abs(dx - ref_x)) < 1e-15
        assert np.max(np.abs(dy - ref_y)) < 1e-15
        assert np.max(np.abs(m - ref_m)) < 1e-12


def test_gate1_legacy_regression() -> None:
    """Gate 1: q_k = 1 with old polynomial coefficients reproduces legacy d_pmra/d_pmdec to round-off."""
    if not ASTRO_PATH.exists() or not LEGACY_ROT_PATH.exists():
        pytest.skip("Local oMEGACat/HST_rotation FITS files not present")
    t_ast = Table.read(ASTRO_PATH, memmap=True)
    t_rot = Table.read(LEGACY_ROT_PATH, memmap=True)
    x_w = ea.PIXEL_SCALE_ARCSEC * (np.asarray(t_ast["x"], float) - ea.PIXEL_CENTER)
    y_n = ea.PIXEL_SCALE_ARCSEC * (np.asarray(t_ast["y"], float) - ea.PIXEL_CENTER)
    ref_x = np.asarray(t_rot["d_pmra"], float)
    ref_y = np.asarray(t_rot["d_pmdec"], float)
    fin = np.isfinite(ref_x) & np.isfinite(x_w)
    coeffs = ea.legacy_to_scaled_coeffs(ea.LEGACY_POLY_COEFFS)
    for pa_k in (0.0, 37.0, ea.PA_KIN_DEG):
        dx, dy, _ = ea.eval_elliptical_field_west(x_w[fin], y_n[fin], coeffs, 1.0, pa_k)
        assert np.max(np.abs(dx - ref_x[fin])) < 1e-14
        assert np.max(np.abs(dy - ref_y[fin])) < 1e-14


def test_perspective_and_projection_sign() -> None:
    """Check tangent-plane projection, covariance propagation, and perspective expansion signs."""
    ra = np.array([ea.RA0_DEG, ea.RA0_DEG + 0.1 / np.cos(np.radians(ea.DEC0_DEG)), ea.RA0_DEG])
    dec = np.array([ea.DEC0_DEG, ea.DEC0_DEG, ea.DEC0_DEG + 0.1])
    x_e, y_n = ea.radec_to_east_north(ra, dec)
    assert np.isclose(x_e[0], 0.0) and np.isclose(y_n[0], 0.0)
    assert np.isclose(x_e[1], 360.0, rtol=1e-4) and abs(y_n[1]) < 0.5
    assert abs(x_e[2]) < 1e-9 and np.isclose(y_n[2], 360.0, rtol=1e-4)
    pe, pn = ea.perspective_pm_east_north(x_e, y_n)
    # Receding cluster (v_sys > 0) exhibits apparent contraction (perspective PM inward)
    assert pe[1] < 0.0 and pn[2] < 0.0
    pm_e, pm_n, cov = ea.pmradec_to_east_north_and_cov(
        np.array([1.0, 1.0, 1.0]),
        np.array([2.0, 2.0, 2.0]),
        ra,
        dec,
        e_pmra=np.array([0.1, 0.1, 0.1]),
        e_pmdec=np.array([0.2, 0.2, 0.2]),
        corr=np.array([0.3, 0.3, 0.3]),
    )
    assert cov is not None
    assert np.isclose(pm_e[0], 1.0) and np.isclose(pm_n[0], 2.0)
    assert np.isclose(cov[0, 0, 0], 0.01) and np.isclose(cov[0, 1, 1], 0.04)
    assert np.isclose(cov[0, 0, 1], 0.3 * 0.1 * 0.2)


def test_ml_synthetic_recovery() -> None:
    """ML fitter recovers injected (q_k, PA_k, V(m), bulk, jitter) accurately."""
    rng = np.random.default_rng(123)
    n = 3000
    r = np.sqrt(rng.uniform(15.0**2, 360.0**2, n))
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    x_e, y_n = r * np.cos(phi), r * np.sin(phi)
    c_true = ea.legacy_to_scaled_coeffs(ea.LEGACY_POLY_COEFFS)
    q_true, pa_true, s_true = 0.75, 108.0, 0.03
    p_true = np.concatenate([c_true, [q_true, pa_true, 0.005, -0.004, np.log(s_true)]])
    mu_e, mu_n = ea.eval_field_with_nuisance_east(x_e, y_n, p_true, circular=False)
    err = rng.uniform(0.03, 0.08, n)
    cov = np.zeros((n, 2, 2))
    cov[:, 0, 0] = err**2
    cov[:, 1, 1] = err**2
    noise = rng.normal(0.0, np.hypot(err, s_true)[:, None], size=(n, 2))
    fit_ell = ea.fit_addback_ml(x_e, y_n, mu_e + noise[:, 0], mu_n + noise[:, 1], cov, circular=False)
    fit_circ = ea.fit_addback_ml(x_e, y_n, mu_e + noise[:, 0], mu_n + noise[:, 1], cov, circular=True)
    assert fit_ell.success and fit_circ.success
    assert abs(fit_ell.q_k - q_true) < 0.04
    assert abs(fit_ell.pa_k_deg - pa_true) < 5.0
    assert abs(fit_ell.jitter_s - s_true) < 0.01
    assert 2.0 * (fit_circ.nll - fit_ell.nll) > 25.0
