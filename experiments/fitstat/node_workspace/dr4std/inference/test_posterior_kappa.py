"""Unit tests of the numpy core of posterior_kappa.py (no torch, no node data; seconds).

Run: uv run pytest experiments/fitstat/node_workspace/dr4std/inference/test_posterior_kappa.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posterior_kappa as pk  # noqa: E402


def test_pooled_sigma_mc_exact():
    out = pk.pooled_sigma_mc([[0.0, 2.0], [10.0, 14.0], [5.0]])  # singleton carries no dof
    assert out["dof"] == 2
    assert out["sigma_mc"] == pytest.approx(np.sqrt((2.0 + 8.0) / 2))


def test_rerun_groups_drops_reproductions_and_matches_by_value():
    ref = np.array([[16498.3, 2.9081], [12287.2, 2.9149], [10315.4, 2.8834]])
    kin = np.array([553257.75, 554663.03, 555247.95])
    rep = np.array([[16498.3, 2.9081], [16498.3, 2.9081 * (1 + 1e-6)], [12287.2, 2.9149], [9999.0, 3.0]])
    rkin = np.array([553257.75, 553494.79, 554334.13, 1.0])  # first = same-seed reproduction, last unmatched
    groups, unmatched, repro, identical, kept = pk.rerun_groups(ref, kin, rep, rkin)
    assert kept == [1, 2]
    assert (unmatched, repro, identical) == (1, 1, 2)  # the ml-perturbed replica is not seed-only
    assert sorted(map(tuple, groups)) == [(553257.75, 553494.79), (554663.03, 554334.13)]


def _scorecard(kappa=4.7, c=100.0):
    rng = np.random.default_rng(0)
    sc = {}
    for i in range(5):
        hst, gaia = 5.4e6 + rng.normal(0, 3e3), 1e5 + rng.normal(0, 50)
        lvm = 3.5e4 + rng.normal(0, 100)
        sc[f"orblib_000_00{i}"] = {
            "model": f"orblib_00{i}_000/ml02.90/",
            "datasets": {
                "hst_pm": {"chi2_unw": [kappa * hst + c], "nll_exact_shape": [hst]},
                "gaia_pm": {"chi2_unw": [kappa * gaia], "nll_exact_shape": [gaia]},
                "lvm": {"chi2_unw": [lvm]},
            },
        }
    return sc


def test_fit_kappa_recovers_slope_and_checks_kinchi2():
    sc = _scorecard()
    kin = {e["model"]: sum(v["chi2_unw"][0] for v in e["datasets"].values()) for e in sc.values()}
    out = pk.fit_kappa(sc, "nll_exact_shape", kin)
    assert out["datasets"] == ["gaia_pm", "hst_pm"]  # LVM has no exact term
    assert out["kappa"] == pytest.approx(4.7, rel=1e-6)
    assert max(abs(v) for v in out["kinchi2_check"].values()) < 1e-6
    with pytest.raises(KeyError):
        pk.fit_kappa(sc, "nll_exact_shape", {"orblib_999_000/ml02.90/": 0.0})


def test_data_limited_width_scales_as_sqrt_kappa():
    x = np.linspace(-1, 1, 20001)
    a = 1e4
    for kappa in (1.0, 4.7, 40.0):
        w, ess = pk.draw_posterior((a * x**2)[None, :], kappa)
        sd = np.sqrt(np.sum(w * x**2))
        assert sd == pytest.approx(np.sqrt(kappa / a), rel=1e-3)
        assert ess[0] > 100


def test_surrogate_limited_posterior_is_minimiser_spread():
    x = np.linspace(-1, 1, 4001)
    shifts = np.random.default_rng(1).normal(0, 0.2, 400)
    f = 1e6 * (x[None, :] - shifts[:, None]) ** 2  # each draw's posterior is a spike at its own minimiser
    w, ess = pk.draw_posterior(f, 1.0)
    q16, _, q84 = pk.wquantiles(x, w)
    assert np.median(ess) < pk.ESS_RESOLVED
    assert (q84 - q16) / 2 == pytest.approx(np.std(shifts), rel=0.15)


def test_laplace_sd_quadratic():
    a, b, span = 3e4, 1e4, 1.5
    fun = lambda z: a * (z[0] - 0.5) ** 2 + b * (z[1] - 0.4) ** 2  # noqa: E731
    out = pk.laplace_sd(fun, np.array([0.5, 0.4]), [0, 1], [1.0, 4.7], 0, span)
    assert out["4.7"] == pytest.approx(np.sqrt(2 * 4.7 / (2 * a)) * span, rel=1e-6)
    assert pk.laplace_sd(fun, np.array([0.5, 0.4]), [1], [1.0], 0, span) == {"1.0": None}


def test_extrapolation_flags_fire_on_far_mass():
    train = np.array([[0.5, 0.5], [0.6, 0.5]])
    cand = np.array([[0.55, 0.5], [0.99, 0.05]])
    nn = pk.nn_scaled_distance(cand, train, np.array([0.1, 0.1]))
    assert nn[0] < 1.0 < nn[1]
    flags = pk.extrapolation_flags(np.array([0.3, 0.7]), nn, np.array([10.0, 900.0]), 200.0, cand, ["m", "q"])
    assert flags["mass_beyond_nn_thr"] == pytest.approx(0.7)
    assert pk.train_nn_threshold(train, np.array([0.1, 0.1])) == pytest.approx(1.0)
    assert flags["mass_epi_gt_2sigma_mc"] == pytest.approx(0.7)
    assert flags["mass_within_2pct_of_bound"] == {"m": pytest.approx(0.7), "q": 0.0}


def test_mixture_candidates_importance_weights_are_unbiased():
    rng = np.random.default_rng(3)
    centres = np.array([[0.02, 0.5], [0.7, 0.98]])  # boxes clipped at the bounds
    u, log_q = pk.mixture_candidates(rng, 200_000, centres, 0.05, 0.3)
    w = np.exp(-log_q)  # uniform prior on the unit box
    assert np.mean(w) == pytest.approx(1.0, rel=0.02)  # E_q[p/q] = 1
    assert np.sum(w * u[:, 0]) / np.sum(w) == pytest.approx(0.5, abs=0.01)  # prior mean recovered


def test_minimum_on_a_bound_is_recovered():
    # f has its minimum on the upper bound of u0 (as mscale/u do in the grid); the mixture with a box centred
    # there must reproduce the exact (truncated) posterior mean of u0 computed on a fine grid.
    rng = np.random.default_rng(5)
    a, kappa = 2e5, 4.7
    f = lambda u: a * ((u[:, 0] - 1.0) ** 2 + (u[:, 1] - 0.3) ** 2)  # noqa: E731
    centres = np.array([[0.2, 0.8], [0.5, 0.5], [1.0, 0.3]])  # last = GP-mean minimiser on the bound
    u, log_q = pk.mixture_candidates(rng, 400_000, centres, 0.05, 0.5)
    w, _ = pk.draw_posterior(f(u)[None, :], kappa, -log_q)
    g = np.linspace(0, 1, 200_001)
    wg = np.exp(-a * (g - 1.0) ** 2 / (2 * kappa))
    exact = np.sum(wg * g) / np.sum(wg)  # 1 - sd*sqrt(2/pi), sd = sqrt(kappa/a)
    assert np.sum(w * u[:, 0]) == pytest.approx(exact, abs=2e-4)
    assert np.sum(w * u[:, 1]) == pytest.approx(0.3, abs=1e-3)


def test_stratified_cap_keeps_best_and_is_unbiased():
    rng = np.random.default_rng(7)
    idx = np.arange(10_000)
    score = rng.random(10_000)
    keep, log_incl = pk.stratified_cap(idx, score, 1000, rng)
    assert len(keep) == 1000
    assert np.argmin(score) in keep[:500]
    assert np.sum(np.exp(log_incl)) == pytest.approx(10_000)  # Horvitz-Thompson total recovers N


def test_stratified_cap_keeps_mu_min_and_collapses_at_small_kappa():
    """Even when thousands of far-field high-sd points beat min(mu) on LCB, kappa->0 collapses onto min(mu)."""
    rng = np.random.default_rng(11)
    n = 10_000
    x = rng.random(n)
    # True GP-mean minimum at index 0 (x=0.42, small sd); 4,000 distractors have huge sd so mu - 2*sd is much lower
    x[0] = 0.42
    mu = 5000.0 * (x - 0.42) ** 2
    sd = np.full(n, 50.0)
    sd[1000:5000] = 20_000.0
    mu[0] = 0.0
    train_nearest = np.array([10, 20, 30])

    keep, log_incl = pk.stratified_cap(
        np.arange(n), mu - 2.0 * sd, 1000, rng, extra_scores=(mu,), must_keep=train_nearest
    )
    assert len(keep) == 1000
    assert 0 in keep
    assert log_incl[np.where(keep == 0)[0][0]] == 0.0
    for ti in train_nearest:
        assert ti in keep
        assert log_incl[np.where(keep == ti)[0][0]] == 0.0
    assert np.sum(np.exp(log_incl)) == pytest.approx(n)

    # At small kappa, the GP-mean posterior collapses onto min(mu)
    w_mean, _ = pk.draw_posterior(mu[keep][None, :], kappa=1e-3, extra_lp=log_incl)
    q16, q50, q84 = pk.wquantiles(x[keep], w_mean)
    assert q50 == pytest.approx(0.42, abs=1e-3)
    assert q84 - q16 < 1e-2


def test_extra_boxes_unbiased_and_resolves_7d_corner_minimum():
    """Multi-scale extra_boxes around z0 stays unbiased and resolves a 7D corner minimum at small kappa."""
    rng = np.random.default_rng(19)
    z0 = np.array([0.4, 0.5, 0.99, 1.0, 0.5, 1.0, 0.5])
    centres = np.vstack([rng.random((150, 7)), z0[None, :]])
    extra_boxes = ((z0, 0.05, 0.10), (z0, 0.01, 0.10))
    u, log_q = pk.mixture_candidates(rng, 20_000, centres, 0.05, 0.4, extra_boxes=extra_boxes)
    # Importance weight unbiasedness: E_q[1/q] == 1
    assert np.mean(np.exp(-log_q)) == pytest.approx(1.0, rel=0.05)
    # Steep 7D quadratic centred at z0: at small kappa, GP-mean posterior collapses onto z0[0]
    mu = 5e5 * np.sum((u - z0[None, :]) ** 2, axis=1)
    sd = np.full(len(u), 200.0)
    keep, log_incl = pk.stratified_cap(np.arange(len(u)), mu - 2.0 * sd, 3000, rng, extra_scores=(mu,))
    w_mean, _ = pk.draw_posterior(mu[keep][None, :], kappa=1.0, extra_lp=-log_q[keep] + log_incl)
    q16, q50, q84 = pk.wquantiles(u[keep, 0], w_mean)
    assert q50 == pytest.approx(z0[0], abs=0.015)
    assert q84 - q16 < 0.03


def test_load_rows_keeps_replicas_and_filters_min_iter(tmp_path):
    """load_rows keeps duplicate-parameter replicas (fixed noise) and honours --min-iter."""
    from astropy.table import Table

    tbl = Table(
        {
            "p0": [1.0, 2.0, 2.0, 3.0],
            "all_done": [True, True, True, True],
            "kinchi2": [100.0, 50.0, 55.0, 60.0],
            "which_iter": [2, 6, 7, 8],
            "directory": ["m0", "m1a", "m1b", "m2"],
        }
    )
    p = tmp_path / "all_models.ecsv"
    tbl.write(p, format="ascii.ecsv")

    class FakeAdapter:
        @staticmethod
        def row_to_theta(r):
            return np.array([float(r["p0"])])

    out_turbo = pk.load_rows([str(p)], FakeAdapter(), min_iter=6)
    assert len(out_turbo["y"]) == 3  # dropped iter=2, kept both p0=2.0 replicas
    assert out_turbo["n_repeated_parameter_rows"] == 1
    out_all = pk.load_rows([str(p)], FakeAdapter(), min_iter=0)
    assert len(out_all["y"]) == 4
