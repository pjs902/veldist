"""Unit tests for prior='gg_core', exact GMRF B-transform, padded NUTS, and multinomial floor."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.table import Table
from numpyro.handlers import seed as np_seed
from numpyro.handlers import substitute, trace
from scipy.special import gamma

from veldist.dynamite2d import write_dynamite_kinematics_2d
from veldist.veldist import (
    KinematicSolver,
    _core_bin_log_mass_1d,
    _gg_second_moment_scale_1d,
    apply_multinomial_floor,
    fit_all_bins,
    write_dynamite_kinematics,
)
from veldist.veldist2d import (
    KinematicSolver2D,
    _core_cell_log_mass_2d,
    _gg_second_moment_scale,
    _gmrf_deviation_scale_2d,
    _null_space_basis_2d,
    _pad_design_matrix_2d,
    build_gmrf_precision,
    build_gmrf_transform_2d,
    fit_all_bins_2d,
    model_gg_core_2d,
    setup_grid_2d,
)


def test_gg_core_nests_gaussian_core_identically_at_beta_1() -> None:
    """At beta = 1, kappa(1) = 1 and softmax(gg_core) == softmax(gaussian_core) to <1e-13."""
    assert abs(float(_gg_second_moment_scale(jnp.asarray(1.0))) - 1.0) < 1e-14

    for shape in (11, (9, 13)):
        grid = setup_grid_2d((0.0, 0.0), (120.0, 100.0), shape)
        c2d = jnp.asarray(grid["centers_2d"], dtype=jnp.float64)
        ell = (
            jnp.asarray(2.5),
            jnp.asarray(-1.8),
            jnp.asarray(17.2),
            jnp.asarray(13.4),
            jnp.asarray(0.35),
        )
        lp_gauss = _core_cell_log_mass_2d(grid["shape"], c2d, ell, beta=None)
        lp_gg1 = _core_cell_log_mass_2d(grid["shape"], c2d, ell, beta=jnp.asarray(1.0))
        p_gauss = np.asarray(jax.nn.softmax(lp_gauss))
        p_gg1 = np.asarray(jax.nn.softmax(lp_gg1))
        assert np.max(np.abs(p_gauss - p_gg1)) < 1e-13


def test_gg_core_orthogonal_dispersion_and_kurtosis_curve() -> None:
    """kappa(beta) preserves dispersion s0 across beta while smoothly varying 2D kurtosis."""
    grid = setup_grid_2d((0.0, 0.0), (200.0, 200.0), 41)
    c2d = jnp.asarray(grid["centers_2d"], dtype=jnp.float64)
    r2 = np.asarray(grid["centers_2d"][:, 0] ** 2 + grid["centers_2d"][:, 1] ** 2)
    s0 = 16.0
    ell = (jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(s0), jnp.asarray(s0), jnp.asarray(0.0))

    for beta_val in (0.7, 1.0, 1.4, 2.0):
        lp = _core_cell_log_mass_2d(grid["shape"], c2d, ell, beta=jnp.asarray(beta_val))
        h = np.asarray(jax.nn.softmax(lp))
        sig_1d = float(np.sqrt(0.5 * (h @ r2)))
        kurt = float((h @ (r2**2)) / (h @ r2) ** 2)
        kurt_exact = float(gamma(3.0 / beta_val) * gamma(1.0 / beta_val) / (gamma(2.0 / beta_val) ** 2))
        # Fine grid discretization adds h^2/12 ~ 0.05 km/s; agree within 2%
        assert abs(sig_1d - s0) / s0 < 0.02
        assert abs(kurt - kurt_exact) < 0.04


@pytest.mark.parametrize("shape", [(9, 9), (7, 11)])
def test_gmrf_transform_matches_solve_triangular_to_machine_precision(shape: tuple[int, int]) -> None:
    """Precomputed B @ z matches solve_triangular(L.T, z) + null-space projection to <= 1e-13."""
    _, q_reg = build_gmrf_precision(shape)
    l_mat = np.linalg.cholesky(q_reg)
    z = np.random.default_rng(123).normal(size=shape[0] * shape[1])

    # Projected (gaussian_core / gg_core)
    b_proj = build_gmrf_transform_2d(shape, l_mat, project_null=True)
    w_ref = _gmrf_deviation_scale_2d(shape) * np.asarray(
        jax.scipy.linalg.solve_triangular(jnp.asarray(l_mat.T), jnp.asarray(z), lower=False)
    )
    q_ns = _null_space_basis_2d(shape)
    dev_ref = w_ref - q_ns @ (q_ns.T @ w_ref)
    assert np.max(np.abs(b_proj @ z - dev_ref)) < 1e-13

    # Unprojected (gmrf)
    b_raw = build_gmrf_transform_2d(shape, l_mat, project_null=False)
    raw_ref = np.asarray(jax.scipy.linalg.solve_triangular(jnp.asarray(l_mat.T), jnp.asarray(z), lower=False))
    assert np.max(np.abs(b_raw @ z - raw_ref)) < 1e-13


def test_padded_gg_core_matches_unpadded_log_joint_identically() -> None:
    """Masked padded design matrix yields identical obs_log_lik to exact unpadded matrix."""
    grid = setup_grid_2d((0.0, 0.0), (100.0, 100.0), 9)
    _, q_reg = build_gmrf_precision(grid["shape"])
    l_mat = np.linalg.cholesky(q_reg)
    b_proj = build_gmrf_transform_2d(grid["shape"], l_mat, project_null=True)

    rng = np.random.default_rng(7)
    mat = rng.uniform(0.01, 1.0, size=(37, grid["n_cells"])).astype(np.float32)
    mat /= mat.sum(axis=1, keepdims=True)
    m_pad, mask, n_pad = _pad_design_matrix_2d(mat, pad_bucket=32)
    assert n_pad == 64

    params = {
        "v0x": jnp.asarray(1.2),
        "v0y": jnp.asarray(-0.8),
        "s0x": jnp.asarray(16.0),
        "s0y": jnp.asarray(14.5),
        "rho0": jnp.asarray(0.2),
        "log_beta": jnp.asarray(0.35),
        "sigma3": jnp.asarray(0.15),
        "z": jnp.asarray(rng.normal(size=grid["n_cells"])),
    }

    tr_unpad = trace(substitute(np_seed(model_gg_core_2d, 0), params)).get_trace(
        jnp.asarray(mat),
        grid["n_cells"],
        jnp.asarray(l_mat),
        jnp.asarray(grid["centers_2d"]),
        grid["shape"],
        deviation_transform=jnp.asarray(b_proj),
    )
    tr_pad = trace(substitute(np_seed(model_gg_core_2d, 0), params)).get_trace(
        jnp.asarray(m_pad),
        grid["n_cells"],
        jnp.asarray(l_mat),
        jnp.asarray(grid["centers_2d"]),
        grid["shape"],
        mask=jnp.asarray(mask),
        deviation_transform=jnp.asarray(b_proj),
    )

    ll_unpad = float(tr_unpad["obs_log_lik"]["fn"].log_prob(tr_unpad["obs_log_lik"]["value"]))
    ll_pad = float(tr_pad["obs_log_lik"]["fn"].log_prob(tr_pad["obs_log_lik"]["value"]))
    assert abs(ll_unpad - ll_pad) < 1e-11


def test_gg_core_nuts_smoke_and_batch_padded() -> None:
    """prior='gg_core' runs cleanly in both unpadded and padded NUTS + fit_all_bins_2d."""
    rng = np.random.default_rng(2026)
    # Platykurtic uniform-disk-like sample truncated at r < 40 km/s
    pts = []
    while sum(len(p) for p in pts) < 120:
        v = rng.uniform(-40.0, 40.0, size=(1000, 2))
        r2 = np.sum(v**2, axis=1)
        keep = rng.uniform(0.0, 1.0, size=1000) < np.where(
            r2 < 40.0**2, np.maximum(1.0 - r2 / 40.0**2, 0.0) ** 1.5, 0.0
        )
        pts.append(v[keep])
    v_obs = np.vstack(pts)[:120]
    cov = np.broadcast_to(np.diag([1.5**2, 1.5**2]), (120, 2, 2)).copy()

    solver = KinematicSolver2D()
    solver.setup_grid(center=(0.0, 0.0), width=(110.0, 110.0), n_bins=9)
    solver.add_data(v_obs[:, 0], v_obs[:, 1], cov)
    samples = solver.run(
        num_warmup=60,
        num_samples=80,
        seed=42,
        prior="gg_core",
        target_accept_prob=0.9,
        pad_bucket=64,
    )
    assert "beta" in samples
    assert float(np.median(np.asarray(samples["beta"]))) > 1.0
    solver.clip_uncertainties(multinomial_floor=True)
    assert solver.clipped_samples is not None
    h = solver.clipped_samples["pdf_median"]
    s = solver.clipped_samples["pdf_uncertainty"]
    h_norm = h / h.sum()
    s_norm = s / h.sum()
    expected_floor = np.sqrt(np.maximum(h_norm, 1.0 / 120.0) / 120.0)
    assert np.all(s_norm >= expected_floor * (1.0 - 1e-12))

    # End-to-end batch API with pad_bucket and multinomial_floor
    bin_list = [{"pm1": v_obs[:, 0], "pm2": v_obs[:, 1], "cov": cov}]
    solvers = fit_all_bins_2d(
        bin_list,
        grid_kwargs={"center": (0.0, 0.0), "width": (110.0, 110.0), "n_bins": 9},
        run_kwargs={"prior": "gg_core", "num_warmup": 50, "num_samples": 60, "target_accept_prob": 0.9},
        show_progress=False,
        failure_log_path=None,
        multinomial_floor=True,
        pad_bucket=64,
    )
    assert solvers[0] is not None
    assert solvers[0].clipped_samples is not None


def test_apply_multinomial_floor_units_invariance_and_edge_cases() -> None:
    """Multinomial floor is scale-invariant, idempotent, and handles 1D/2D/batched shapes."""
    h_1d = np.array([0.0, 0.002, 0.10, 0.50, 0.25, 0.018])  # sums to 0.87 (like marginal medians)
    s_1d = np.full_like(h_1d, 1e-4)
    n_s = 200.0

    fl = apply_multinomial_floor(h_1d, s_1d, n_s)
    # Exact scale invariance for arbitrary positive constant c
    c = 17.3
    fl_scaled = apply_multinomial_floor(c * h_1d, c * s_1d, n_s)
    assert np.allclose(fl_scaled, c * fl, rtol=1e-13)

    # Idempotency
    assert np.allclose(apply_multinomial_floor(h_1d, fl, n_s), fl, rtol=1e-13)

    # Empty cell hits exact 1/N floor in normalized mass space
    sc = float(h_1d.sum())
    assert np.isclose(fl[0] / sc, 1.0 / n_s, rtol=1e-13)
    # Peak cell hits sqrt(h_norm / N)
    assert np.isclose(fl[3] / sc, np.sqrt((h_1d[3] / sc) / n_s), rtol=1e-13)

    # Larger original uncertainty is preserved unchanged
    s_big = np.full_like(h_1d, 0.5)
    assert np.allclose(apply_multinomial_floor(h_1d, s_big, n_s), s_big, rtol=1e-13)

    # Batched 2D shape (n_ap, kx, ky) matches per-aperture scalar calls identically
    h_2d = np.stack([h_1d.reshape(2, 3), (2.5 * h_1d[::-1]).reshape(2, 3)], axis=0)
    s_2d = np.full_like(h_2d, 1e-4)
    n_arr = np.array([200.0, 430.0])
    fl_batch = apply_multinomial_floor(h_2d, s_2d, n_arr)
    for a in range(2):
        assert np.allclose(fl_batch[a], apply_multinomial_floor(h_2d[a], s_2d[a], n_arr[a]), rtol=1e-13)

    # Validation errors
    with pytest.raises(ValueError, match="strictly positive"):
        apply_multinomial_floor(h_1d, s_1d, 0.0)
    with pytest.raises(ValueError, match="shapes must match"):
        apply_multinomial_floor(h_1d, s_1d[:-1], n_s)


def test_1d_and_2d_dynamite_writers_multinomial_floor(tmp_path) -> None:
    """write_dynamite_kinematics (1D) and write_dynamite_kinematics_2d apply multinomial_floor cleanly."""
    # --- 1D writer check (both normalize_rows=False and True) ---
    s1 = KinematicSolver()
    s1.setup_grid(center=0.0, width=100.0, n_bins=11)
    s1.n_stars = 150
    h1 = np.exp(-0.5 * (s1.grid["centers"] / 15.0) ** 2)
    h1 = 0.90 * h1 / h1.sum()
    s1.clipped_samples = {"losvd_median": h1, "losvd_uncertainty": np.full(11, 1e-5)}
    meta = {
        "bins": [{"xbin": 0.0, "ybin": 0.0}],
        "aperture": {
            "x_start": -5.0,
            "y_start": -5.0,
            "x_size": 10.0,
            "y_size": 10.0,
            "angle_deg": 0.0,
            "nx": 1,
            "ny": 1,
        },
        "pixel_bin_ids": np.array([[1]]),
    }

    for norm_rows in (False, True):
        sub = tmp_path / f"d1_{norm_rows}"
        write_dynamite_kinematics([s1], sub, meta, normalize_rows=norm_rows, multinomial_floor=True)
        tbl = Table.read(sub / "bayes_losvd_kins.ecsv")
        l_out = np.array([float(tbl[f"losvd_{j}"][0]) for j in range(11)])
        d_out = np.array([float(tbl[f"dlosvd_{j}"][0]) for j in range(11)])
        ln = l_out / l_out.sum()
        dn = d_out / l_out.sum()
        expected = np.sqrt(np.maximum(ln, 1.0 / 150.0) / 150.0)
        assert np.allclose(dn, expected, rtol=1e-12)

    # --- 2D writer check ---
    s2 = KinematicSolver2D()
    s2.setup_grid(center=(0.0, 0.0), width=(100.0, 100.0), n_bins=9)
    s2.n_stars = 400
    c2 = s2.grid["centers_2d"]
    h2 = np.exp(-0.5 * (c2[:, 0] ** 2 + c2[:, 1] ** 2) / 16.0**2)
    h2 = 0.88 * h2 / h2.sum()
    s2.clipped_samples = {"pdf_median": h2, "pdf_uncertainty": np.full(81, 1e-6)}
    sub2 = tmp_path / "d2"
    write_dynamite_kinematics_2d([s2], sub2, meta, multinomial_floor=True)
    z = np.load(sub2 / "pm_2dhist.npz")
    pm = z["PM_2dhist"][0]
    pms = z["PM_2dhist_sigma"][0]
    pm_n = pm / pm.sum()
    pms_n = pms / pm.sum()
    expected2 = np.sqrt(np.maximum(pm_n, 1.0 / 400.0) / 400.0)
    assert np.allclose(pms_n, expected2, rtol=1e-12)


def test_1d_gg_core_nests_gaussian_core_and_preserves_dispersion() -> None:
    """1D gg_core identically nests gaussian_core at beta=1 and keeps E[d^2]=1 across beta."""
    assert abs(float(_gg_second_moment_scale_1d(jnp.asarray(1.0))) - 1.0) < 1e-14

    edges = np.linspace(-100.0, 100.0, 42)
    centers = jnp.asarray(0.5 * (edges[:-1] + edges[1:]), dtype=jnp.float64)
    width = float(edges[1] - edges[0])
    v0 = jnp.asarray(3.2)
    s0 = jnp.asarray(17.5)

    p_gauss = np.asarray(jax.nn.softmax(_core_bin_log_mass_1d(centers, width, v0, s0, beta=None)))
    p_gg1 = np.asarray(jax.nn.softmax(_core_bin_log_mass_1d(centers, width, v0, s0, beta=jnp.asarray(1.0))))
    assert np.max(np.abs(p_gauss - p_gg1)) < 1e-13

    # Verify E[d^2] == 1 and exact analytical 1D kurtosis curve across beta
    c_np = np.asarray(centers)
    for beta_val in (0.65, 1.0, 1.5, 2.0):
        h = np.asarray(
            jax.nn.softmax(
                _core_bin_log_mass_1d(centers, width, jnp.asarray(0.0), jnp.asarray(16.0), beta=jnp.asarray(beta_val))
            )
        )
        sig = float(np.sqrt(h @ (c_np**2)))
        kurt = float((h @ (c_np**4)) / (h @ (c_np**2)) ** 2)
        kurt_exact = float(gamma(2.5 / beta_val) * gamma(0.5 / beta_val) / (gamma(1.5 / beta_val) ** 2))
        assert abs(sig - 16.0) / 16.0 < 0.025
        assert abs(kurt - kurt_exact) / kurt_exact < 0.05


def test_1d_gg_core_nuts_smoke_and_batch() -> None:
    """1D KinematicSolver.run(prior='gg_core') and fit_all_bins work end-to-end."""
    rng = np.random.default_rng(1234)
    pts = []
    while sum(len(p) for p in pts) < 120:
        v = rng.uniform(-45.0, 45.0, size=1000)
        keep = rng.uniform(0.0, 1.0, size=1000) < np.maximum(1.0 - (v / 45.0) ** 2, 0.0) ** 2
        pts.append(v[keep])
    vel = np.concatenate(pts)[:120]
    err = rng.uniform(1.5, 3.0, size=120)

    solver = KinematicSolver()
    solver.setup_grid(center=0.0, width=130.0, n_bins=21)
    solver.add_data(vel, err)
    samples = solver.run(
        num_warmup=60,
        num_samples=80,
        num_chains=1,
        ncpu=None,
        seed=42,
        prior="gg_core",
        progress_bar=False,
    )
    assert "beta" in samples
    assert float(np.median(np.asarray(samples["beta"]))) > 1.0
    solver.clip_uncertainties(multinomial_floor=True)
    assert solver.clipped_samples is not None

    solvers = fit_all_bins(
        [{"vel": vel, "err": err}],
        grid_kwargs={"center": 0.0, "width": 130.0, "n_bins": 21},
        run_kwargs={
            "num_warmup": 50,
            "num_samples": 60,
            "num_chains": 1,
            "ncpu": None,
        },
        show_progress=False,
    )
    assert solvers[0] is not None
    assert solvers[0].clipped_samples is not None


def test_default_api_uses_gg_core_and_multinomial_floor(tmp_path) -> None:
    """Default API uses prior='gg_core' (1D & 2D) and multinomial_floor=True on writers/batch."""
    import inspect

    assert inspect.signature(KinematicSolver.run).parameters["prior"].default == "gg_core"
    assert inspect.signature(KinematicSolver2D.run).parameters["prior"].default == "gg_core"
    assert inspect.signature(fit_all_bins).parameters["multinomial_floor"].default is True
    assert inspect.signature(fit_all_bins_2d).parameters["multinomial_floor"].default is True
    assert inspect.signature(write_dynamite_kinematics).parameters["multinomial_floor"].default is True
    assert inspect.signature(write_dynamite_kinematics_2d).parameters["multinomial_floor"].default is True

    # Opt-out multinomial_floor=False preserves raw marginal uncertainties verbatim
    s2 = KinematicSolver2D()
    s2.setup_grid(center=(0.0, 0.0), width=(100.0, 100.0), n_bins=9)
    s2.n_stars = 400
    c2 = s2.grid["centers_2d"]
    h2 = np.exp(-0.5 * (c2[:, 0] ** 2 + c2[:, 1] ** 2) / 16.0**2)
    h2 = 0.88 * h2 / h2.sum()
    raw_sig = np.full(81, 1e-6)
    s2.clipped_samples = {"pdf_median": h2, "pdf_uncertainty": raw_sig}
    meta = {
        "bins": [{"xbin": 0.0, "ybin": 0.0}],
        "aperture": {
            "x_start": -5.0,
            "y_start": -5.0,
            "x_size": 10.0,
            "y_size": 10.0,
            "angle_deg": 0.0,
            "nx": 1,
            "ny": 1,
        },
        "pixel_bin_ids": np.array([[1]]),
    }

    # Default (multinomial_floor=True) floors sigma
    write_dynamite_kinematics_2d([s2], tmp_path / "default_on", meta)
    z_on = np.load(tmp_path / "default_on/pm_2dhist.npz")
    assert np.all(z_on["PM_2dhist_sigma"] > 1e-4)

    # Explicit opt-out (multinomial_floor=False) preserves raw sigma verbatim
    write_dynamite_kinematics_2d([s2], tmp_path / "opt_out", meta, multinomial_floor=False)
    z_off = np.load(tmp_path / "opt_out/pm_2dhist.npz")
    assert np.allclose(z_off["PM_2dhist_sigma"].ravel(), raw_sig, rtol=1e-13)
