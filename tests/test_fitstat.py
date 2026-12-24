"""veldist.fitstat: reference statistics for scoring model PM histograms."""

import numpy as np
import pytest

from veldist.fitstat import (
    error_blur,
    expected_terms,
    laplace_rows,
    laplace_terms,
    pooled_h0,
    profile_shift,
    shift_hist,
    sharpen_matrix,
    sharpened_rows,
    shift_matrix,
    stat_exact,
    stat_laplace,
    stretch_matrix,
)
from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

from scipy.special import ndtr

HST = dict(K=23, half=82.80638794003434)
GAIA = dict(K=17, half=56.45657373000141)


def _gauss_mass(edges, s, m=(0.0, 0.0)):
    """Open-border cell masses of an isotropic Gaussian (sums to 1)."""
    e = np.array(edges, float)
    e[0], e[-1] = -np.inf, np.inf
    cx = np.diff(ndtr((e - m[0]) / s))
    cy = np.diff(ndtr((e - m[1]) / s))
    return np.outer(cx, cy).ravel()


def _aperture(n, err, regime, seed=0, shift=(0.0, 0.0)):
    rng = np.random.default_rng(seed)
    g = setup_grid_2d(center=(0.0, 0.0), width=(2 * regime["half"],) * 2, n_bins=regime["K"])
    v = rng.normal(0, 17.0, (n, 2)) + rng.normal(0, err, (n, 2)) + np.asarray(shift)
    cov = np.tile(np.eye(2) * err**2, (n, 1, 1))
    M = precompute_design_matrix_2d(v[:, 0], v[:, 1], cov, g, open_edges=True).astype(float)
    return g, M


@pytest.mark.parametrize("n", [176, 430, 700])
@pytest.mark.parametrize("err,regime", [(1.5, HST), (20.0, GAIA)])
def test_laplace_matches_exact_near_h0(n, err, regime):
    g, M = _aperture(n, err, regime)
    e = g["edges_x"]
    k2 = regime["K"] ** 2
    h0 = 0.99 * _gauss_mass(e, 17.0) + 0.01 / k2
    F, gr = laplace_terms(M, h0, n_stars=n, mass=1.0)
    Lt, target = laplace_rows(F, gr, h0, n_stars=n)
    base_lap = stat_laplace(h0, Lt, target)
    base_ex = stat_exact(h0, M, n, 1.0)
    # A quadratic expansion: its error grows as the cube of the distance from h0
    # (about 10-25% of Delta at +-10% in sigma). This pins correctness at +-2%.
    for s in (17.0 * 0.98, 17.0 * 1.02):
        for scale in (0.98, 1.0, 1.02):
            h = scale * (0.99 * _gauss_mass(e, s) + 0.01 / k2)
            d_ex = stat_exact(h, M, n, 1.0) - base_ex
            d_lap = stat_laplace(h, Lt, target) - base_lap
            assert abs(d_lap - d_ex) < 0.05 * max(1.0, abs(d_ex)), (s, scale, d_ex, d_lap)


def test_laplace_rows_equal_quadratic_plus_linear():
    g, M = _aperture(430, 1.5, HST)
    h0 = 0.99 * _gauss_mass(g["edges_x"], 17.0) + 0.01 / 529
    F, gr = laplace_terms(M, h0, n_stars=430, mass=1.0)
    delta = 1e-3 * 430
    Lt, target = laplace_rows(F, gr, h0, delta=delta)
    rng = np.random.default_rng(1)
    c0 = stat_laplace(h0, Lt, target)
    for _ in range(3):
        dh = 1e-3 * rng.normal(size=529)
        lhs = stat_laplace(h0 + dh, Lt, target) - c0
        rhs = dh @ F @ dh + 2 * gr @ dh + delta * dh @ dh
        assert lhs == pytest.approx(rhs, rel=1e-7, abs=1e-8)


def test_laplace_terms_formula():
    g, M = _aperture(200, 1.5, HST)
    h0 = 0.99 * _gauss_mass(g["edges_x"], 17.0) + 0.01 / 529
    F, gr = laplace_terms(M, h0, n_stars=200, mass=2.0)
    p0 = M @ h0
    np.testing.assert_allclose(F, M.T @ ((1 / p0**2)[:, None] * M), rtol=1e-12)
    np.testing.assert_allclose(gr, 100.0 - M.T @ (1 / p0), rtol=1e-12)


def test_shift_matrix_matches_dynamite():
    # DYNAMITE kinematics.pm_shift_matrix at fork commit c1b0acb
    S = shift_matrix(np.linspace(-82.8, 82.8, 24), 3.1)
    ref = np.array([
        [-0.13496453185137933, 0.6883554389988454, 0.5087317932288252,
         -0.11492791252065589, 0.03079483160395251],
        [0.03616363731652525, -0.1349667504344979, 0.6883524071083844,
         0.5087323936259143, -0.11492787615602265],
        [-0.00969001741472312, 0.03616423178542595, -0.13496615597335287,
         0.6883532195210932, 0.5087322326725146]])
    np.testing.assert_allclose(S[10:13, 9:14], ref, rtol=1e-12)
    np.testing.assert_allclose(S[0, :3], [1.1325948432781725, 0.5991364276846846,
                                          -0.2874764405822928], rtol=1e-12)
    np.testing.assert_allclose(S[-1, -3:], [0.11916249556318158, -0.29068931309306506,
                                            0.7661532603117801], rtol=1e-12)


def test_shift_hist_conserves_mass():
    e = np.linspace(-82.8, 82.8, 24)
    h = _gauss_mass(e, 17.0)
    np.testing.assert_allclose(shift_hist(h, e, e, (2.0, -1.0)).sum(), h.sum(), rtol=1e-10)


def test_profile_shift_recovers_offset():
    g, M = _aperture(2000, 1.5, HST, shift=(2.0, -1.0))
    e = g["edges_x"]
    h = 0.99 * _gauss_mass(e, 17.0) + 0.01 / 529
    s, _ = profile_shift(lambda hh: stat_exact(hh, M, 2000, 1.0), h, e, e, cap=3.6)
    np.testing.assert_allclose(s, [2.0, -1.0], atol=0.6)  # sampling noise of 2000 stars at sigma 17: ~0.4


def test_finite_with_empty_cells():
    g, M = _aperture(176, 1.5, HST)
    h0 = 0.99 * _gauss_mass(g["edges_x"], 17.0) + 0.01 / 529
    F, gr = laplace_terms(M, h0, n_stars=176, mass=1.0)
    Lt, target = laplace_rows(F, gr, h0, n_stars=176)
    assert np.all(np.isfinite(Lt)) and np.all(np.isfinite(target))


def test_stat_laplace_offset_free_equals_difference():
    g, M = _aperture(430, 1.5, HST, seed=3)
    h0 = 0.99 * _gauss_mass(g["edges_x"], 17.0) + 0.01 / HST["K"] ** 2
    F, gr = laplace_terms(M, h0, len(M), 1.0)
    Lt, tg = laplace_rows(F, gr, h0, n_stars=len(M))
    h = _gauss_mass(g["edges_x"], 18.0, (0.5, 0.0))
    full = stat_laplace(h, Lt, tg) - stat_laplace(h0, Lt, tg)
    free = stat_laplace(h, Lt, tg, h0=h0)
    assert stat_laplace(h0, Lt, tg) > 1e5 * abs(free)  # the constant dwarfs the signal
    np.testing.assert_allclose(free, full, rtol=1e-6)
    assert stat_laplace(h0, Lt, tg, h0=h0) == 0.0


def test_sharpen_matrix_removes_flat_cell_variance():
    K, w = 21, 2.0
    S = sharpen_matrix(K)
    assert S.shape == (K * K, K * K)
    c = (np.arange(K) - K // 2) * w
    h = np.zeros((K, K))
    h[K // 2 - 3:K // 2 + 4, K // 2] = [1, 3, 6, 8, 6, 3, 1]  # interior, along axis 0
    hs = (S @ h.ravel()).reshape(K, K)
    np.testing.assert_allclose(hs.sum(), h.sum(), rtol=1e-12)
    var = lambda a: (a.sum(1) @ c**2) / a.sum() - ((a.sum(1) @ c) / a.sum()) ** 2
    np.testing.assert_allclose(var(hs), var(h) - w**2 / 6, rtol=1e-12)
    assert (hs.sum(0) @ c) == pytest.approx(0.0, abs=1e-12)  # no cross-axis spread of the mean


def test_sharpened_exact_recovers_sigma():
    # flat-in-cell M makes model cell masses look h^2/6 wider: exact fits sigma low.
    from scipy.optimize import minimize_scalar
    g, M = _aperture(20000, 1.5, HST, seed=5)
    e = np.asarray(g["edges_x"], float)
    MS = M @ sharpen_matrix(HST["K"])
    fit = lambda MM: minimize_scalar(lambda s: stat_exact(_gauss_mass(e, s), MM, len(MM), 1.0),
                                     bounds=(14, 20), method="bounded").x
    assert fit(M) < 17.0 - 0.15
    assert fit(MS) == pytest.approx(17.0, abs=0.08)


def test_sharpen_matrix_1d_removes_flat_cell_variance():
    K, w = 21, 2.0
    S = sharpen_matrix(K, ndim=1)
    assert S.shape == (K, K)
    c = (np.arange(K) - K // 2) * w
    h = np.zeros(K)
    h[K // 2 - 3:K // 2 + 4] = [1, 3, 6, 8, 6, 3, 1]
    hs = S @ h
    np.testing.assert_allclose(hs.sum(), h.sum(), rtol=1e-12)
    var = lambda a: (a @ c**2) / a.sum() - ((a @ c) / a.sum()) ** 2
    np.testing.assert_allclose(var(hs), var(h) - w**2 / 6, rtol=1e-12)
    np.testing.assert_array_equal(sharpen_matrix(K), sharpen_matrix(K, ndim=2))


def test_sharpened_exact_recovers_sigma_1d():
    from scipy.optimize import minimize_scalar
    from veldist.veldist import precompute_design_matrix
    K, half, s0, err = 22, 88.0, 15.0, 4.0
    e = np.linspace(-half, half, K + 1)
    cen, w = 0.5 * (e[:-1] + e[1:]), e[1] - e[0]
    rng = np.random.default_rng(5)
    v = rng.normal(0, s0, 200000) + rng.normal(0, err, 200000)
    M = np.asarray(precompute_design_matrix(v, np.full(len(v), err), cen, bin_width=w), float)
    M = M[M.sum(axis=1) >= 1e-3]
    MS = M @ sharpen_matrix(K, ndim=1)
    mass = lambda s: (lambda h: h / h.sum())(np.diff(ndtr(e / s)))
    fit = lambda MM: minimize_scalar(lambda s: stat_exact(mass(s), MM, len(MM), 1.0),
                                     bounds=(11, 19), method="bounded").x
    assert fit(M) < s0 - 0.15
    assert fit(MS) == pytest.approx(s0, abs=0.08)


def test_error_blur_matches_drawn_stars():
    e, s = np.linspace(-60, 60, 13), 7.0
    rng = np.random.default_rng(1)
    B = error_blur(e, s)
    for j in (0, 6):
        v = rng.uniform(e[j], e[j + 1], 400000) + rng.normal(0, s, 400000)
        np.testing.assert_allclose(B[:, j], np.histogram(v, e)[0] / len(v), atol=4e-3)
    np.testing.assert_allclose(B[:, 6].sum(), 1, atol=1e-10)


def test_stretch_matrix_scales_the_dispersion():
    e = np.linspace(-90, 90, 181)
    c, h = (e[1:] + e[:-1]) / 2, np.diff(ndtr(e / 15.0))
    x = stretch_matrix(e, 1.2) @ h
    np.testing.assert_allclose(x.sum(), h.sum(), rtol=1e-6)
    assert np.sqrt(x @ c**2 / x.sum()) == pytest.approx(18.0, abs=0.02)
    np.testing.assert_allclose(stretch_matrix(e, 1.0), np.eye(180), atol=1e-12)


def test_pooled_h0_leaves_out_the_aperture_itself():
    xy = np.arange(5.0)[:, None] * [1, 0]
    h = np.eye(5) * 3.0
    p = pooled_h0(h, np.array([1.0, 2, 3, 4, 5]), xy, k=2)
    np.testing.assert_allclose(p.sum(1), 1)
    assert np.all(np.diag(p) == 0)
    np.testing.assert_allclose(p[2, [1, 3]], [2 / 6, 4 / 6])
    with pytest.raises(ValueError, match="apertures"):
        pooled_h0(h, np.ones(5), xy, k=5)


@pytest.mark.parametrize("ndim", [1, 2])
def test_expected_terms_match_observed_ones(ndim):
    """Stars drawn from h0: same gradient as laplace_terms; mean curvature for a change of dispersion up to 7% lower.

    The loss is real: the expected form knows only the cell of a star, not its place inside it (4% for these cells and errors).
    """
    from veldist.veldist import precompute_design_matrix
    K, half, err, n = 15, 75.0, 5.0, 5000
    e = np.linspace(-half, half, K + 1)
    mass = lambda s: np.diff(ndtr(e / s)) if ndim == 1 else _gauss_mass(e, s)
    h0 = mass(18.0) / mass(18.0).sum()
    d = mass(19.0) / mass(19.0).sum() - h0
    ratio = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        cell = np.stack(np.unravel_index(rng.choice(len(h0), n, p=h0), (K,) * ndim), 1)
        v = e[cell] + rng.uniform(0, e[1] - e[0], (n, ndim)) + rng.normal(0, err, (n, ndim))
        v = v[(np.abs(v) < half).all(1)]
        if ndim == 1:
            M = np.asarray(precompute_design_matrix(v[:, 0], np.full(len(v), err), (e[1:] + e[:-1]) / 2, bin_width=e[1] - e[0]), float)
        else:
            grid = setup_grid_2d((0.0, 0.0), (2 * half,) * 2, (K, K))
            M = precompute_design_matrix_2d(v[:, 0], v[:, 1], np.tile(np.eye(2) * err**2, (len(v), 1, 1)), grid).astype(float)
        F, g = expected_terms(M, h0, np.full((len(M), ndim), err), e)
        Fo, go = laplace_terms(M, h0, len(M), 1.0)
        np.testing.assert_allclose(g, go, rtol=1e-6, atol=1e-6 * len(M))
        ratio.append((d @ F @ d) / (d @ Fo @ d))
    assert 0.93 < np.mean(ratio) < 1.01


def test_sharpened_rows_fall_back_in_the_tails():
    e = np.linspace(-84, 84, 22)
    h = np.diff(ndtr(e / 14.0))
    M, S = error_blur(e, 1.0), sharpen_matrix(21, ndim=1)
    assert (M @ S @ h).min() < 0  # the plain use of the correction fails 6 sigma out
    R = sharpened_rows(M, h, S)
    assert (R @ h).min() > 0
    np.testing.assert_array_equal(R[8:13], (M @ S)[8:13])


def test_expected_terms_refuses_impossible_stars():
    e = np.linspace(-10, 10, 5)
    with pytest.raises(ValueError, match="probability"):
        expected_terms(np.zeros((3, 4)), np.full(4, 0.25), np.ones(3), e)
