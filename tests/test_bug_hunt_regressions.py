"""Focused fast regression tests for Bug Hunter 1 fixes (no slow MCMC)."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from astropy.table import Table
from scipy import stats
from scipy.special import ndtr

import veldist.calibration as cal1d
import veldist.calibration2d as cal2d
from veldist.analysis import bimodality_score, compute_percentile_summary, compute_summary, tail_weight
from veldist.baseline import gaussian_mle
from veldist.binning import make_ivar_sn_func, target_ivar
from veldist.calibration import CalibrationResult, OMEGACAT, ObservingProfile
from veldist.calibration2d import _cramer_rao_2d
from veldist.dynamite2d import write_dynamite_kinematics_2d
from veldist.fitstat import (
    expected_terms,
    laplace_terms,
    pack_terms,
    profile_shift,
    sharpen_matrix,
    shift_matrix,
)
from veldist.veldist import (
    KinematicSolver,
    _cell_mass_correction,
    _null_space_basis,
    _rw_deviation_scale,
    _snap_grid,
    aggregate_to_output_grid,
    apply_multinomial_floor,
    fit_all_bins,
    precompute_design_matrix,
    write_dynamite_kinematics,
)
from veldist.veldist2d import (
    KinematicSolver2D,
    _bvn_cdf_std,
    _fit_one_bin_2d,
    _null_space_basis_2d,
    _open,
    precompute_design_matrix_2d,
    setup_grid_2d,
)


def _simple_meta(n_bins: int = 1, *, include_flux: bool = True) -> dict:
    bins = [{"xbin": float(i), "ybin": 0.0, **({"bin_flux": 5.0} if include_flux else {})} for i in range(n_bins)]
    return {
        "bins": bins,
        "aperture": {
            "x_start": -5.0,
            "y_start": -5.0,
            "x_size": 10.0,
            "y_size": 10.0,
            "angle_deg": 0.0,
            "nx": n_bins,
            "ny": 1,
        },
        "pixel_bin_ids": np.arange(1, n_bins + 1, dtype=int).reshape(1, n_bins),
    }


# ---------------------------------------------------------------------------
# C1: precompute_design_matrix (list bin_centers + cancellation-free erfc)
# ---------------------------------------------------------------------------


def test_c1_precompute_design_matrix_list_and_far_tails() -> None:
    centers = [-10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    m_mat = np.asarray(precompute_design_matrix([0.0], [1.0], centers), dtype=np.float64)
    assert m_mat.shape == (1, len(centers))
    # Far right/left tail cell [7, 9] is 7-9 sigma away: erf(z) rounds to 1.0 in float32,
    # whereas erfc stays accurate well past 6 sigma (mass ~ 1.28e-12 > 1e-30 floor).
    expected_right = float(ndtr(9.0) - ndtr(7.0))
    expected_left = float(ndtr(-7.0) - ndtr(-9.0))
    assert m_mat[0, -2] == pytest.approx(expected_right, rel=1e-4)
    assert m_mat[0, 1] == pytest.approx(expected_left, rel=1e-4)


# ---------------------------------------------------------------------------
# C2: fit_all_bins with match_grid avoids double cell-mass correction
# ---------------------------------------------------------------------------


def test_c2_fit_all_bins_match_grid_no_double_correction(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    vel = rng.normal(0.0, 8.0, size=40)
    err = np.full(40, 2.0)

    def _fake_run(self: KinematicSolver, **_kwargs: object) -> dict[str, np.ndarray]:
        c = self.grid["centers"]
        base = np.exp(-0.5 * (c / 8.0) ** 2)
        base /= base.sum()
        draws = np.tile(base, (20, 1))
        draws += rng.normal(0.0, 1e-4, size=draws.shape)
        draws = np.clip(draws, 1e-9, None)
        draws /= draws.sum(axis=1, keepdims=True)
        self.samples = {"intrinsic_pdf": draws}
        self._raw_injected = draws.copy()
        return self.samples

    monkeypatch.setattr(KinematicSolver, "run", _fake_run)
    grid_kwargs = {"center": 0.0, "width": 200.0, "n_bins": 40}
    (solver,) = fit_all_bins(
        [{"vel": vel, "err": err}],
        grid_kwargs=grid_kwargs,
        match_grid=OMEGACAT,
        show_progress=False,
        thin=0,
        multinomial_floor=False,
    )
    assert solver is not None
    assert solver.fitted_grid is not None
    out_edges = solver.grid["edges"]
    raw_expected = aggregate_to_output_grid(solver._raw_injected, solver.fitted_grid["edges"], out_edges)
    corr_expected = aggregate_to_output_grid(
        _cell_mass_correction(solver._raw_injected, (solver.fitted_grid["n_bins"],)),
        solver.fitted_grid["edges"],
        out_edges,
    )
    # solver.samples stores RAW aggregated draws; clipped_samples stores CORRECTED summary.
    np.testing.assert_allclose(solver.samples["intrinsic_pdf"], raw_expected, rtol=1e-12)
    np.testing.assert_allclose(
        solver.clipped_samples["losvd_median"],
        np.percentile(corr_expected, 50, axis=0),
        rtol=1e-12,
    )


# ---------------------------------------------------------------------------
# C3: multinomial_floor mismatch detection in 1D and 2D writers
# ---------------------------------------------------------------------------


def test_c3_multinomial_floor_flag_and_mismatch_1d(tmp_path) -> None:
    s = KinematicSolver()
    s.setup_grid(center=0.0, width=100.0, n_bins=11)
    s.n_stars = 100
    c = s.grid["centers"]
    base = np.exp(-0.5 * (c / 15.0) ** 2)
    base /= base.sum()
    rng = np.random.default_rng(1)
    draws = np.clip(base[None, :] * (1.0 + rng.normal(0.0, 1e-4, size=(40, 11))), 1e-12, None)
    draws /= draws.sum(axis=1, keepdims=True)
    s.samples = {"intrinsic_pdf": draws}

    s.clip_uncertainties(multinomial_floor=True)
    assert s.clipped_samples["multinomial_floor"] is True
    floored_unc = s.clipped_samples["losvd_uncertainty"].copy()

    # Requesting multinomial_floor=False with samples present recomputes unfloored uncertainties.
    write_dynamite_kinematics([s], tmp_path / "off", _simple_meta(1), multinomial_floor=False)
    tbl = Table.read(tmp_path / "off" / "bayes_losvd_kins.ecsv")
    written_unc = np.array([float(tbl[f"dlosvd_{j}"][0]) for j in range(11)])
    assert s.clipped_samples["multinomial_floor"] is False
    assert np.all(written_unc < floored_unc)

    # Without samples, mismatched multinomial_floor=True vs False raises ValueError.
    s.clip_uncertainties(multinomial_floor=True)
    s.samples = None
    with pytest.raises(ValueError, match="multinomial_floor=True"):
        write_dynamite_kinematics([s], tmp_path / "fail", _simple_meta(1), multinomial_floor=False)


def test_c3_multinomial_floor_flag_and_mismatch_2d(tmp_path) -> None:
    s = KinematicSolver2D()
    s.setup_grid(center=(0.0, 0.0), width=(90.0, 90.0), n_bins=9)
    s.n_stars = 200
    c2 = s.grid["centers_2d"]
    base = np.exp(-0.5 * (c2[:, 0] ** 2 + c2[:, 1] ** 2) / 14.0**2)
    base /= base.sum()
    rng = np.random.default_rng(2)
    draws = np.clip(base[None, :] * (1.0 + rng.normal(0.0, 1e-4, size=(30, 81))), 1e-12, None)
    draws /= draws.sum(axis=1, keepdims=True)
    s.samples = {"intrinsic_pdf": draws}

    s.clip_uncertainties(multinomial_floor=True)
    assert s.clipped_samples["multinomial_floor"] is True
    floored_unc = s.clipped_samples["pdf_uncertainty"].copy()

    write_dynamite_kinematics_2d([s], tmp_path / "off", _simple_meta(1), multinomial_floor=False)
    z = np.load(tmp_path / "off" / "pm_2dhist.npz")
    assert s.clipped_samples["multinomial_floor"] is False
    assert np.all(z["PM_2dhist_sigma"].ravel() < floored_unc)

    s.clip_uncertainties(multinomial_floor=True)
    s.samples = None
    with pytest.raises(ValueError, match="multinomial_floor=True"):
        write_dynamite_kinematics_2d([s], tmp_path / "fail", _simple_meta(1), multinomial_floor=False)


# ---------------------------------------------------------------------------
# C4 + B3: _laplace_export sharpened_rows fallback, rectangular sharpen_matrix, empty stars
# ---------------------------------------------------------------------------


def test_c4_rectangular_sharpen_matrix() -> None:
    kx, ky = 7, 11
    s_mat = sharpen_matrix((kx, ky))
    assert s_mat.shape == (kx * ky, kx * ky)
    cx = (np.arange(kx) - kx // 2) * 2.0
    cy = (np.arange(ky) - ky // 2) * 3.0
    hx = np.array([0.0, 0.0, 0.2, 0.6, 0.2, 0.0, 0.0])
    hy = np.array([0.0, 0.0, 0.0, 0.1, 0.2, 0.4, 0.2, 0.1, 0.0, 0.0, 0.0])
    h2 = np.outer(hx, hy)
    hs = (s_mat @ h2.ravel()).reshape(kx, ky)
    np.testing.assert_allclose(hs.sum(), 1.0, rtol=1e-12)
    var_x_before = float(h2.sum(1) @ cx**2)
    var_x_after = float(hs.sum(1) @ cx**2)
    var_y_before = float(h2.sum(0) @ cy**2)
    var_y_after = float(hs.sum(0) @ cy**2)
    np.testing.assert_allclose(var_x_after, var_x_before - 2.0**2 / 6.0, rtol=1e-12)
    np.testing.assert_allclose(var_y_after, var_y_before - 3.0**2 / 6.0, rtol=1e-12)


def test_c4_and_b3_laplace_export_sharpen_fallback_and_empty_stars(tmp_path) -> None:
    s = KinematicSolver()
    s.setup_grid(center=0.0, width=168.0, n_bins=21)
    s.n_stars = 10
    # Narrow Gaussian so a far-tail star triggers negative M @ S @ h0 without fallback.
    c = s.grid["centers"]
    p = np.exp(-0.5 * (c / 8.0) ** 2)
    p /= p.sum()
    s.samples = {"intrinsic_pdf": np.tile(p, (20, 1))}
    s.clip_uncertainties()

    star_data = [{"vel": np.array([0.0, 5.0, 68.0]), "err": np.array([1.0, 1.0, 1.0])}]
    write_dynamite_kinematics([s], tmp_path / "sharp", _simple_meta(1), star_data=star_data, sharpen=True)
    z = np.load(tmp_path / "sharp" / "bayes_losvd_kins_stars.npz")
    h0 = z["LOS_lap_h0"][0]
    ptr, cell, mass = z["LOS_star_indptr"], z["LOS_star_cell"], z["LOS_star_mass"]
    for r in range(len(ptr) - 1):
        row_prob = float(np.sum(mass[ptr[r] : ptr[r + 1]] * h0[cell[ptr[r] : ptr[r + 1]]]))
        assert row_prob > 0.0

    # B3: all stars off-grid -> 0 surviving stars, no crash on np.concatenate([])
    empty_stars = [{"vel": np.array([1e4, -1e4]), "err": np.array([1.0, 1.0])}]
    write_dynamite_kinematics([s], tmp_path / "empty", _simple_meta(1), star_data=empty_stars, sharpen=True)
    ze = np.load(tmp_path / "empty" / "bayes_losvd_kins_stars.npz")
    assert ze["LOS_star_cell"].size == 0
    assert ze["LOS_star_mass"].size == 0
    assert ze["LOS_star_aperture"].size == 0


# ---------------------------------------------------------------------------
# C5: shift_matrix & profile_shift
# ---------------------------------------------------------------------------


def test_c5_shift_matrix_large_shifts_no_explosion() -> None:
    edges = np.linspace(-82.8, 82.8, 24)
    for m in (7.2, 10.0, 17.0, 50.0, -50.0, 200.0):
        s_mat = shift_matrix(edges, m)
        assert np.all(np.isfinite(s_mat))
        assert np.max(np.abs(s_mat)) < 2.0
        # Out-of-range columns are zeroed rather than amplifying spline noise.
        src = edges - m
        off = (src[1:] <= edges[0]) | (src[:-1] >= edges[-1])
        if np.any(off):
            np.testing.assert_array_equal(s_mat[:, off], 0.0)


def test_c5_profile_shift_respects_cap_and_never_worsens() -> None:
    edges = np.linspace(-40.0, 40.0, 10)
    h = np.diff(ndtr(edges / 10.0))
    h2 = np.outer(h, h).ravel()
    # Objective that worsens right near the cap boundary (r=1) but drops far outside (r=5):
    # an unconstrained optimiser would jump to r=5 and project back to r=1 with f(s) > f(0).
    centers = 0.5 * (edges[:-1] + edges[1:])
    cx, cy = np.meshgrid(centers, centers, indexing="ij")

    def weird_stat(hh: np.ndarray) -> float:
        mx = float(hh @ cx.ravel())
        my = float(hh @ cy.ravel())
        r = float(np.hypot(mx, my))
        return 10.0 * r**2 if r < 2.5 else -100.0

    s_opt, val = profile_shift(weird_stat, h2, edges, edges, cap=1.0)
    f0 = weird_stat(h2)
    assert np.hypot(*s_opt) <= 1.0 + 1e-12
    assert val <= f0 + 1e-12


# ---------------------------------------------------------------------------
# C6 + B2 + B7 + B8: analysis.py
# ---------------------------------------------------------------------------


def test_c6_tail_weight_continuous_cdf() -> None:
    # Single uniform cell: exact analytic tail weight is 1 - 1/sqrt(3)
    centers = np.array([-2.0, 0.0, 2.0])
    pmf = np.array([[0.0, 1.0, 0.0]])
    sigma = np.array([2.0 / np.sqrt(12.0)])
    tw = tail_weight(pmf, centers, np.array([0.0]), sigma)
    assert tw[0] == pytest.approx(1.0 - 1.0 / np.sqrt(3.0), rel=1e-12)

    # Coarse 15-bin Gaussian matches continuous value closely (~0.3173)
    edges = np.linspace(-45.0, 45.0, 16)
    c = 0.5 * (edges[:-1] + edges[1:])
    p = np.diff(stats.norm(0.0, 10.0).cdf(edges))
    p = (p / p.sum())[None, :]
    tw_coarse = compute_summary(p, c)["tail_weight"][0]
    assert tw_coarse == pytest.approx(2.0 * ndtr(-1.0), abs=0.02)


def test_b2_compute_summary_docstring_gh_conversion() -> None:
    doc = compute_summary.__doc__ or ""
    assert "4 * sqrt(3)" in doc
    assert "8 * sqrt(6)" in doc
    assert "-skewness / sqrt(6)" not in doc


def test_b7_bimodality_score_even_grid_and_flat_top() -> None:
    # Symmetric Gaussian on an EVEN-bin grid (20 bins) has two tied center bins.
    edges = np.linspace(-50.0, 50.0, 21)
    p_even = np.diff(stats.norm(0.0, 10.0).cdf(edges))
    p_even = (p_even / p_even.sum())[None, :]
    assert bimodality_score(p_even) == 1

    # Explicit flat-top plateau
    flat = np.array([[0.01, 0.05, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.05, 0.01]])
    assert bimodality_score(flat / flat.sum()) == 1

    # Two flat-top peaks
    bimod = np.array([[0.01, 0.1, 0.1, 0.1, 0.02, 0.01, 0.02, 0.1, 0.1, 0.1, 0.01]])
    assert bimodality_score(bimod / bimod.sum()) == 2


def test_b8_compute_percentile_summary_zero_iqr() -> None:
    # Degenerate zero-width samples: CDF jumps at a single point -> iqr == 0.
    centers = np.linspace(-10.0, 10.0, 5)
    # All mass in zero-width? Wait: on uniform grid a single cell has iqr = h/2 > 0;
    # test exact degenerate zero-mass rows where cdf stays 0 so all quantiles equal edges[0] -> iqr == 0.
    zero_pmf = np.zeros((5, 5))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = compute_percentile_summary(zero_pmf, centers)
    assert np.isnan(res["skew_pct"][0]) and np.isnan(res["skew_pct"][1])
    assert np.isnan(res["kurtosis_pct"][0]) and np.isnan(res["kurtosis_pct"][1])
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


# ---------------------------------------------------------------------------
# C7: error-aware Cramer-Rao bound in calibration2d
# ---------------------------------------------------------------------------


def test_c7_cramer_rao_2d_zero_and_noisy_limits() -> None:
    n_stars = 400
    sx, sy, rho = 15.0, 10.0, 0.4
    cr0 = _cramer_rao_2d(sx, sy, rho, np.zeros((n_stars, 2, 2)))
    assert cr0["mean_x"] == pytest.approx(sx / np.sqrt(n_stars), rel=1e-12)
    assert cr0["mean_y"] == pytest.approx(sy / np.sqrt(n_stars), rel=1e-12)
    assert cr0["sigma_x"] == pytest.approx(sx / np.sqrt(2 * n_stars), rel=1e-12)
    assert cr0["sigma_y"] == pytest.approx(sy / np.sqrt(2 * n_stars), rel=1e-12)
    assert cr0["rho"] == pytest.approx((1.0 - rho**2) / np.sqrt(n_stars), rel=1e-12)

    # Uncorrelated heterogeneous errors match exact 1D Fisher information per axis.
    rng = np.random.default_rng(11)
    ex = rng.uniform(1.0, 12.0, size=n_stars)
    ey = rng.uniform(2.0, 15.0, size=n_stars)
    cov = np.zeros((n_stars, 2, 2))
    cov[:, 0, 0] = ex**2
    cov[:, 1, 1] = ey**2
    cr_het = _cramer_rao_2d(sx, sy, 0.0, cov)
    vx = sx**2 + ex**2
    vy = sy**2 + ey**2
    assert cr_het["mean_x"] == pytest.approx(1.0 / np.sqrt(np.sum(1.0 / vx)), rel=1e-12)
    assert cr_het["mean_y"] == pytest.approx(1.0 / np.sqrt(np.sum(1.0 / vy)), rel=1e-12)
    assert cr_het["sigma_x"] == pytest.approx(1.0 / np.sqrt(np.sum(2.0 * sx**2 / vx**2)), rel=1e-12)
    assert cr_het["sigma_y"] == pytest.approx(1.0 / np.sqrt(np.sum(2.0 * sy**2 / vy**2)), rel=1e-12)
    assert cr_het["rho"] > 1.0 / np.sqrt(n_stars)


# ---------------------------------------------------------------------------
# C8 + C9 + B1 + B3 + B12: veldist2d.py
# ---------------------------------------------------------------------------


def test_c8_dimensionless_is_diag() -> None:
    # Scale everything down by 1e-7 so |cov[0,1]| = 7e-15 << 1e-12, yet rho = 0.7!
    scale = 1e-7
    grid = setup_grid_2d((0.0, 0.0), (10.0 * scale, 10.0 * scale), 5)
    cov_corr = np.array([[[scale**2, 0.7 * scale**2], [0.7 * scale**2, scale**2]]])
    cov_diag = np.array([[[scale**2, 0.0], [0.0, scale**2]]])
    m_corr = precompute_design_matrix_2d([0.0], [0.0], cov_corr, grid)
    m_diag = precompute_design_matrix_2d([0.0], [0.0], cov_diag, grid)
    assert not np.allclose(m_corr, m_diag, rtol=1e-2)


def test_c9_validate_2d_inputs() -> None:
    grid = setup_grid_2d((0.0, 0.0), (20.0, 20.0), 5)
    good_cov = np.tile(np.eye(2), (2, 1, 1))
    with pytest.raises(ValueError, match="1D"):
        precompute_design_matrix_2d(np.zeros((2, 1)), np.zeros((2, 1)), good_cov, grid)
    with pytest.raises(ValueError, match="match"):
        precompute_design_matrix_2d(np.zeros(2), np.zeros(3), good_cov, grid)
    with pytest.raises(ValueError, match="cov must have shape"):
        precompute_design_matrix_2d(np.zeros(2), np.zeros(2), np.eye(2), grid)
    asym = np.array([[[1.0, 0.3], [0.0, 1.0]]])
    with pytest.raises(ValueError, match="symmetric"):
        precompute_design_matrix_2d([0.0], [0.0], asym, grid)
    neg_c11 = np.array([[[1.0, 0.0], [0.0, -1.0]]])
    with pytest.raises(ValueError, match="positive definite"):
        precompute_design_matrix_2d([0.0], [0.0], neg_c11, grid)
    singular = np.array([[[1.0, 1.0], [1.0, 1.0]]])
    with pytest.raises(ValueError, match="positive definite"):
        precompute_design_matrix_2d([0.0], [0.0], singular, grid)


def test_b1_b3_b12_veldist2d_edge_cases(tmp_path) -> None:
    # B1: _null_space_basis_2d requires kx >= 3 and ky >= 3
    with pytest.raises(ValueError, match="kx >= 3"):
        _null_space_basis_2d((2, 5))
    with pytest.raises(ValueError, match="kx >= 3"):
        _null_space_basis_2d(2)

    # B3: empty input returns (0, n_cells)
    grid = setup_grid_2d((0.0, 0.0), (20.0, 20.0), 5)
    m_empty = precompute_design_matrix_2d([], [], np.empty((0, 2, 2)), grid)
    assert m_empty.shape == (0, 25)

    # B12a: _open anchored to edges[0] - big, edges[-1] + big
    far_edges = np.array([1e9, 1e9 + 5.0, 1e9 + 10.0])
    opened = _open(far_edges, 1e6)
    assert opened[0] < opened[1] < opened[-1]
    assert opened[0] == pytest.approx(1e9 - 1e6)
    assert opened[-1] == pytest.approx(1e9 + 10.0 + 1e6)

    # B12b: _bvn_cdf_std handles tiny same-sign h, k whose product underflows to 0
    cdf_val = float(_bvn_cdf_std(np.array(1e-200), np.array(1e-200), np.array(0.5)))
    expected = 0.25 + np.arcsin(0.5) / (2.0 * np.pi)
    assert cdf_val == pytest.approx(expected, abs=1e-10)

    # B12c: _fit_one_bin_2d logs malformed 2D cov without IndexError
    log_path = tmp_path / "fail2d.jsonl"
    with pytest.warns(UserWarning, match="failed"):
        idx, solver, skipped = _fit_one_bin_2d(
            0,
            np.zeros(12),
            np.zeros(12),
            np.ones((12, 2)),  # malformed 2D cov
            {"center": (0.0, 0.0), "width": (20.0, 20.0), "n_bins": 5},
            {},
            seed=1,
            min_stars=10,
            failure_log_path=log_path,
        )
    assert idx == 0 and solver is None and skipped is False
    rec = json.loads(log_path.read_text().strip())
    assert rec["cov00_stats"] == {"shape": [12, 2]}


# ---------------------------------------------------------------------------
# B1, B3, B4, B5, B6, B9, B10, B11, S6
# ---------------------------------------------------------------------------


def test_b1_snap_grid_and_rw_scale_validation() -> None:
    with pytest.raises(ValueError, match="n_bins must be > rw_order"):
        _rw_deviation_scale(3, order=3)
    with pytest.raises(ValueError, match="n_bins must be > rw_order"):
        _null_space_basis(3, order=3)

    edges = np.linspace(-50.0, 50.0, 21)
    for center in (-49.0, 0.0, 49.0):
        kw = _snap_grid(center=center, width=1.0, output_edges=edges)
        assert kw["n_bins"] >= 5

    with pytest.raises(ValueError, match="at least 5"):
        _snap_grid(center=0.0, width=1.0, output_edges=np.linspace(-10.0, 10.0, 5))


def test_b3_b4_fitstat_empty_p0_and_custom_h0_norm() -> None:
    edges = np.linspace(-20.0, 20.0, 6)
    h0 = np.full(5, 0.2)

    # Empty M in expected_terms and laplace_terms
    f_exp, g_exp = expected_terms(np.empty((0, 5)), h0, np.empty(0), edges)
    np.testing.assert_array_equal(f_exp, np.zeros((5, 5)))
    np.testing.assert_array_equal(g_exp, np.zeros(5))

    f_lap, g_lap = laplace_terms(np.empty((0, 5)), h0, n_stars=0, mass=1.0)
    np.testing.assert_array_equal(f_lap, np.zeros((5, 5)))
    np.testing.assert_array_equal(g_lap, np.zeros(5))

    # Non-positive p0 in laplace_terms raises
    with pytest.raises(ValueError, match="non-positive"):
        laplace_terms(np.zeros((2, 5)), h0, n_stars=2, mass=1.0)

    # B4: pack_terms normalises unnormalised custom h0 and rejects bad h0
    from tests.test_fitstat import _synthetic_pack

    pack, prefix, pack_edges, *_ = _synthetic_pack(1, n_ap=2, seed=9)
    h0_unit = pack[f"{prefix}_lap_h0"].copy()
    h0_unit = h0_unit / h0_unit.sum(axis=1, keepdims=True)
    res_unit = list(pack_terms(pack, prefix, pack_edges, h0=h0_unit))
    res_scaled = list(pack_terms(pack, prefix, pack_edges, h0=5.0 * h0_unit))
    for (f1, g1, y1), (f2, g2, y2) in zip(res_unit, res_scaled):
        np.testing.assert_allclose(y2, y1, rtol=1e-14)
        np.testing.assert_allclose(f2, f1, rtol=1e-12)
        np.testing.assert_allclose(g2, g1, rtol=1e-12)

    with pytest.raises(ValueError, match="positive sum"):
        next(pack_terms(pack, prefix, pack_edges, h0=np.zeros_like(h0_unit)))
    bad_neg = h0_unit.copy()
    bad_neg[0, 0] = -0.1
    with pytest.raises(ValueError, match="non-negative"):
        next(pack_terms(pack, prefix, pack_edges, h0=bad_neg))


def test_b5_custom_bin_flux_requires_key(tmp_path) -> None:
    s = KinematicSolver()
    s.setup_grid(center=0.0, width=40.0, n_bins=7)
    s.n_stars = 20
    s.clipped_samples = {"losvd_median": np.full(7, 1.0 / 7.0), "losvd_uncertainty": np.full(7, 0.05)}
    with pytest.raises(KeyError, match="bin_flux"):
        write_dynamite_kinematics([s], tmp_path, _simple_meta(1, include_flux=False), bin_flux_mode="custom")


def test_b6_fit_all_bins_rechecks_min_ivar_after_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    # 10 noisy on-grid stars + 10 very precise off-grid stars:
    # Total ivar before dropping > 0.09, kept-star ivar after dropping < 0.01.
    vel = np.concatenate([np.zeros(10), np.full(10, 1e4)])
    err = np.concatenate([np.full(10, 40.0), np.full(10, 1.0)])

    def _never_run(self: KinematicSolver, **_kwargs: object) -> dict:
        msg = "run() should not be reached after min_ivar post-drop rejection"
        raise AssertionError(msg)

    monkeypatch.setattr(KinematicSolver, "run", _never_run)
    with pytest.warns(UserWarning, match="keeps information content"):
        solvers = fit_all_bins(
            [{"vel": vel, "err": err}],
            grid_kwargs={"center": 0.0, "width": 200.0, "n_bins": 20},
            min_stars=10,
            min_ivar=0.05,
            sigma_ref=10.0,
            show_progress=False,
        )
    assert solvers == [None]


def test_b9_calibration_result_dynamic_band() -> None:
    cov = {"gaussian": {"v_mean": 0.50}}
    res_25 = CalibrationResult(OMEGACAT, 22.0, cov, {"gaussian": {"v_mean": [0.0] * 25}}, {})
    res_200 = CalibrationResult(OMEGACAT, 22.0, cov, {"gaussian": {"v_mean": [0.0] * 200}}, {})
    # 0.50 is inside the 99% band of binom(25, 0.68) = [0.44, 0.92],
    # but OUTSIDE the 99% band of binom(200, 0.68) = [0.595, 0.765].
    assert res_25.score()["in_band"] == 1
    assert res_200.score()["in_band"] == 0


def test_b10_observing_profile_from_data_filters_kept_bins() -> None:
    rng = np.random.default_rng(42)
    vel = np.concatenate([rng.normal(0.0, 12.0, 40), rng.normal(5.0, 15.0, 40), np.array([0.0, 1.0, 2.0])])
    err = np.concatenate([np.full(40, 2.0), np.full(40, 2.0), np.full(3, 500.0)])
    bin_ids = np.concatenate([np.zeros(40, dtype=int), np.ones(40, dtype=int), np.full(3, 99, dtype=int)])
    prof = ObservingProfile.from_data(vel, err, bin_ids, min_stars=10)
    assert prof.err_median == pytest.approx(2.0)
    assert prof.err_log_sigma == pytest.approx(0.0, abs=1e-12)


def test_b11_nan_inf_safe_positive_checks() -> None:
    h = np.array([0.5, np.nan])
    s = np.array([0.1, 0.1])
    with pytest.raises(ValueError, match="positive sum"):
        apply_multinomial_floor(h, s, 50.0)
    with pytest.raises(ValueError, match="positive sum"):
        apply_multinomial_floor(np.array([0.5, np.inf]), s, 50.0)

    with pytest.raises(ValueError, match="finite"):
        gaussian_mle(np.array([0.0, np.nan]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="positive"):
        gaussian_mle(np.array([0.0, 1.0]), np.array([1.0, np.nan]))
    with pytest.raises(ValueError, match="positive"):
        gaussian_mle(np.array([0.0, 1.0]), np.array([1.0, np.inf]))

    for bad in (float("nan"), float("inf"), -1.0, 0.0):
        with pytest.raises(ValueError, match="positive"):
            make_ivar_sn_func(bad)
        with pytest.raises(ValueError, match="positive"):
            target_ivar(bad)


def test_s6_all_exports() -> None:
    assert "OMEGACAT_MEASURED" in cal1d.__all__
    for name in ("GAIA_OUTER_MEASURED", "HST_MEASURED", "GAIA_PM_ERR_CEILING_KMS", "square_cell_grid"):
        assert name in cal2d.__all__
