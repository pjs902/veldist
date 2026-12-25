"""Analytic checks for fast_star_lik (point-mass limit, acceleration direction, z normalisation, P_bound)."""

import numpy as np
import pytest
from fast_star_bounds import G_KMS, PC_PER_ARCSEC, log_p_bound_per_star
from fast_star_lik import (
    R_GRID,
    V_CUT,
    YR_PER_PC_PER_KMS,
    Z_GRID,
    edd_moments,
    edd_tables,
    fast_star_m2lnl,
    log_p_bound,
    log_v_uniform_sphere,
    model_accel,
    radial_tables,
    stars_table,
    tracer_log_density,
    z_log_weights,
)

MBH = 4.0e4
POINT = {"m_bh": MBH, "ml": 0.0, "mscale_sbh": 0.0, "rscale_sbh": 1.0, "q": 0.42, "p": 0.99, "family": None}
MGES = {"stars": (np.array([1.0]), np.array([2.0]), np.array([0.9999]))}


def _tab() -> dict:
    return radial_tables(POINT, MGES, tracer_log_density("cusp", None), r_tidal=None)


def test_point_mass_g_and_vesc() -> None:
    tab, rp = _tab(), R_GRID * PC_PER_ARCSEC
    sel = (R_GRID > 0.3) & (R_GRID < 30.0)
    np.testing.assert_allclose(tab["g"][sel], G_KMS * MBH / rp[sel] ** 2, rtol=2e-3)
    np.testing.assert_allclose(tab["ve"][sel], np.sqrt(2 * G_KMS * MBH / rp[sel]), rtol=1e-3)


def test_point_mass_jeans_cusp() -> None:
    """Isotropic Jeans in a point mass with nu ~ r^-1.5: sigma^2 = G M / (2.5 r)."""
    tab, rp = _tab(), R_GRID * PC_PER_ARCSEC
    sel = (R_GRID > 0.3) & (R_GRID < 30.0)
    np.testing.assert_allclose(tab["sig"][sel] ** 2, G_KMS * MBH / (2.5 * rp[sel]), rtol=5e-3)


def test_acceleration_direction_and_scale() -> None:
    """Points at the centre; Haeberle+24: 4e4 Msun at 0.026 pc gives ~0.25 km/s/yr."""
    r_pc = 0.026
    g = G_KMS * 4.0e4 / r_pc**2
    assert g / YR_PER_PC_PER_KMS == pytest.approx(0.25, rel=0.06)
    ax, ay = model_accel(np.array(g), np.array(0.6), np.array(-0.8), np.array(1.0))
    assert ax < 0 < ay
    assert ay / ax == pytest.approx(-0.8 / 0.6)


def test_z_weights_normalised_and_gaussian() -> None:
    sig = 0.84
    lw = z_log_weights(-0.5 * (np.hypot(0.5, Z_GRID) / sig) ** 2)
    w = np.exp(lw)
    assert w.sum() == pytest.approx(1.0)
    # half-normal in z: P(z < sig) = 0.6827
    assert w[sig > Z_GRID].sum() == pytest.approx(0.6827, abs=0.02)


@pytest.mark.parametrize("ve", [60.0, 75.0, 100.0, 140.0])
def test_log_p_bound_matches_reference(ve: float) -> None:
    ref = log_p_bound_per_star(np.array([ve]), np.array([70.0]), np.array([1.0]), np.array([28.9]), np.array([2.7]))
    new = log_p_bound(np.array([ve]), 70.0, 1.0, 28.9, 2.7)
    np.testing.assert_allclose(new, ref, rtol=1e-4, atol=2e-3)
    ref2 = log_p_bound_per_star(
        np.array([ve]), np.array([70.0]), np.array([1.0]), np.array([np.nan]), np.array([np.nan])
    )
    np.testing.assert_allclose(log_p_bound(np.array([ve]), 70.0, 1.0, 0.0, 0.0), ref2, atol=1e-4)
    ref3 = log_p_bound_per_star(np.array([ve]), np.array([70.0]), np.array([1.0]), np.array([0.0]), np.array([30.0]))
    np.testing.assert_allclose(log_p_bound(np.array([ve]), 70.0, 1.0, 0.0, 30.0), ref3, rtol=1e-3, atol=3e-3)


def test_uniform_sphere_vz_marginal() -> None:
    """No-RV marginal of the escape sphere: int dv_z 1[v_z^2 < ve^2 - v2d^2] = 2 sqrt(ve^2 - v2d^2) for tiny errors."""
    ve = np.array([80.0, 120.0])
    np.testing.assert_allclose(np.exp(log_v_uniform_sphere(ve, 70.0, 0.01)), 2 * np.sqrt(ve**2 - 70.0**2), rtol=3e-3)


def test_end_to_end_point_mass_prefers_imbh() -> None:
    cfg = {"tracer": "cusp", "centre": (0.05, 0.44), "centre_sigma": 0.0, "r_tidal": None}
    st = stars_table()
    lo = fast_star_m2lnl({**POINT, "m_bh": 5e3}, mges=MGES, stars=st, **cfg)["total"]
    mid = fast_star_m2lnl({**POINT, "m_bh": 4.5e4}, mges=MGES, stars=st, **cfg)["total"]
    assert lo - mid > 20.0


def test_eddington_kepler_cusp_is_hb26_constant_f() -> None:
    """nu ~ r^-1.5 around a point mass: Eddington f = const (HB26 eq. B2) and n_rec = n (DF normalisation)."""
    tab = _tab()
    et = edd_tables(tab, V_CUT)
    f, eps = et["df"]["f"], et["df"]["eps"]
    mid = (eps > 1e-4 * eps[-1]) & (eps < 1e-2 * eps[-1])
    assert np.ptp(f[mid]) / f[mid].mean() < 0.01
    n = np.exp(tab["log_nu"] - tab["log_nu"].max())
    sel = (R_GRID > 0.03) & (R_GRID < 10.0)  # ~2% edge error from the R_GRID end (3000") by 30"
    np.testing.assert_allclose(et["n_rec"][sel], n[sel], rtol=0.01)
    # selected fraction of a constant-f sphere: (1 - v_cut^2 / v_esc^2)^(3/2)
    ve = tab["ve"][sel]
    ref = np.clip(1.0 - (V_CUT / ve) ** 2, 0.0, None) ** 1.5
    np.testing.assert_allclose(np.exp(et["lsel"][sel]), ref, atol=3e-3)


def test_eddington_cluster_only_matches_jeans() -> None:
    """Cluster only (Gaussian MGE stars x ml, no IMBH), tracer = the same MGE: Eddington sigma = isotropic Jeans sigma."""
    row = {**POINT, "m_bh": 0.0, "ml": 1.0e5}
    log_nu = tracer_log_density("mge", MGES["stars"])
    tab = radial_tables(row, MGES, log_nu, r_tidal=None)
    et = edd_tables(tab, None)
    assert et["df"]["neg_frac"] == 0.0
    n_rec, s2 = edd_moments(et["df"], et["psi"])
    sel = (R_GRID > 0.1) & (R_GRID < 5.0)
    np.testing.assert_allclose(n_rec[sel], np.exp(log_nu - log_nu.max())[sel], rtol=0.01)
    np.testing.assert_allclose(np.sqrt(s2[sel]), tab["sig"][sel], rtol=0.01)


def test_eddington_reproduces_uniform_in_point_mass() -> None:
    """df="eddington" with the Kepler r^-1.5 cusp is HB26's constant-f prior: same -2 ln L as df="uniform"."""
    cfg = {"tracer": "cusp", "centre": (0.05, 0.44), "centre_sigma": 0.0, "r_tidal": None, "v_cut": V_CUT}
    st = stars_table()
    for m in (4e4, 6e4):  # all stars bound somewhere on the LOS (beyond +-5 sigma eddington floors at 1e-300)
        u = fast_star_m2lnl({**POINT, "m_bh": m}, mges=MGES, stars=st, df="uniform", **cfg)["terms"]["joint_sel"]
        e = fast_star_m2lnl({**POINT, "m_bh": m}, mges=MGES, stars=st, df="eddington", **cfg)["terms"]["joint_sel"]
        assert e == pytest.approx(u, abs=0.2)
