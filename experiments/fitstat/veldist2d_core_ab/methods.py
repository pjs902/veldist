"""Principled 2D velocity-distribution estimators for the veldist2d core A/B study.

Implements five candidate estimators (plus fast parametric-core Laplace ablations
and a boundary-anchored GMRF check) on a shared 2D velocity grid and unsharpened
per-star design matrix M:

1. ``gaussian_core``   : current veldist2d default (bivariate Gaussian core + GMRF residual)
2. ``no_reg_em``       : unregularized non-negative EM / Richardson-Lucy deconvolution on M
3. ``gg_core``         : 1-parameter generalized-Gaussian core (beta) + GMRF residual
4. ``gh_core``         : generalized-Gaussian core + bounded 3rd/4th-order skew/azimuthal
                         modes + GMRF residual
5. ``gmrf``            : pure GMRF prior (existing veldist2d model_2d)
   ``gmrf_anchored``   : Dirichlet boundary-anchored GMRF (decaying outer ring)

Also provides fast MAP + Laplace solvers for pure parametric cores (``gg_param``,
``gh_param``) both as ablations and as smooth, data-driven variance denominators.
"""

from __future__ import annotations

import time
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import gammaln, logsumexp
from numpyro.infer import MCMC, NUTS
from scipy.optimize import minimize

from veldist.veldist import _cell_mass_correction
from veldist.veldist2d import (
    SIGMA3_RATE_2D,
    _as_kx_ky,
    _gauss_legendre_2x2_nodes,
    _gmrf_deviation_scale_2d,
    _null_space_basis_2d,
    build_gmrf_precision,
)

# ==============================================================================
# Shared Helpers & Summary Metrics
# ==============================================================================


def multinomial_floor(h: np.ndarray, sigma: np.ndarray, n_stars: float | np.ndarray) -> np.ndarray:
    """Zero-knob multinomial variance floor: max(sigma, sqrt(max(h, 1/N) / N))."""
    n_s = np.maximum(np.asarray(n_stars, dtype=np.float64), 1.0)
    if h.ndim == 2 and np.ndim(n_s) == 1:
        n_s = n_s[:, None]
    s_fl = np.sqrt(np.maximum(h, 1.0 / n_s) / n_s)
    return np.maximum(sigma, s_fl)


def summarise_draws(
    pdf_draws: np.ndarray,
    shape: tuple[int, int],
    *,
    cell_correction: bool = True,
    floor_fraction: float = 0.01,
    abs_floor: float = 1e-10,
) -> dict[str, np.ndarray]:
    """Summarise posterior PDF mass draws into normalised h_med, h_mean, and sigma."""
    draws = np.asarray(pdf_draws, dtype=np.float64)
    if cell_correction:
        draws = _cell_mass_correction(draws, shape)
    med = np.percentile(draws, 50, axis=0)
    p16 = np.percentile(draws, 16, axis=0)
    p84 = np.percentile(draws, 84, axis=0)
    mean = np.mean(draws, axis=0)
    raw_hw = 0.5 * (p84 - p16)
    rel_fl = floor_fraction * float(np.max(raw_hw))
    sig = np.maximum(np.maximum(raw_hw, rel_fl), abs_floor)
    # Normalise med and sigma together by sum(med) to match DYNAMITE ProperMotions.normalise()
    sc = float(np.sum(med))
    h_med_norm = med / max(sc, 1e-30)
    sig_norm = sig / max(sc, 1e-30)
    h_mean_norm = mean / max(float(np.sum(mean)), 1e-30)
    return {
        "h_med": h_med_norm,
        "h_mean": h_mean_norm,
        "sigma": sig_norm,
        "sigma_raw_unnorm": sig,
        "med_sum": np.asarray(sc, dtype=np.float64),
    }


def distribution_moments(h_norm: np.ndarray, centers_2d: np.ndarray) -> dict[str, float]:
    """Compute centered 1D dispersion, 2D kurtosis K = E[r^4]/E[r^2]^2, and P(v > 50)."""
    h = np.asarray(h_norm, dtype=np.float64)
    h = h / max(float(np.sum(h)), 1e-30)
    vx = centers_2d[:, 0]
    vy = centers_2d[:, 1]
    v2_origin = vx**2 + vy**2
    mx = float(h @ vx)
    my = float(h @ vy)
    r2_c = (vx - mx) ** 2 + (vy - my) ** 2
    e_r2 = float(h @ r2_c)
    e_r4 = float(h @ (r2_c**2))
    # Also compute uncentered (origin) kurtosis to match ab_hst_emp_vs_veldist.py
    e_v2 = float(h @ v2_origin)
    e_v4 = float(h @ (v2_origin**2))
    return {
        "mean_x": mx,
        "mean_y": my,
        "sig_1d": float(np.sqrt(max(e_r2, 1e-30) / 2.0)),
        "sig_1d_origin": float(np.sqrt(max(e_v2, 1e-30) / 2.0)),
        "kurt": float(e_r4 / max(e_r2**2, 1e-30)),
        "kurt_origin": float(e_v4 / max(e_v2**2, 1e-30)),
        "p_v_gt_50": float(np.sum(h[v2_origin > 50.0**2])),
        "peak": float(np.max(h)),
    }


# ==============================================================================
# Candidate 2: Unregularized EM / Richardson-Lucy Deconvolution
# ==============================================================================


def run_no_reg_em(
    matrix: np.ndarray,
    iters: tuple[int, ...] = (0, 1, 2, 5, 10, 25, 100),
) -> dict[int, np.ndarray]:
    """Unregularized non-negative EM deconvolution on unsharpened design matrix M.

    Starting from uniform h_init = 1 / n_cells:
      - 1 EM step from uniform gives the exact empirical histogram h_emp_unsh
        (labeled ``t = 0`` deconvolution steps beyond empirical binning).
      - Each subsequent step t -> t + 1 applies the exact monotonic EM update
        ``h <- h * (1/N) * M^T (1 / (M @ h))`` maximizing ``sum_i log((M @ h)_i)``.

    Parameters
    ----------
    matrix : np.ndarray, shape (N, n_cells)
        Non-negative unsharpened per-star design matrix.
    iters : tuple of int
        Extra EM iterations beyond h_emp_unsh (0 = h_emp_unsh).
    """
    m_mat = np.maximum(np.asarray(matrix, dtype=np.float64), 0.0)
    n_stars, n_cells = m_mat.shape
    row_sum = np.maximum(m_mat.sum(axis=1, keepdims=True), 1e-30)
    # t = 0: exact unsharpened empirical histogram (1 EM step from uniform)
    h = np.mean(m_mat / row_sum, axis=0)
    h = np.maximum(h, 1e-30)
    h /= h.sum()

    out: dict[int, np.ndarray] = {}
    max_it = max(iters)
    if 0 in iters:
        out[0] = h.copy()

    for step in range(1, max_it + 1):
        denom = np.maximum(m_mat @ h, 1e-30)
        h = h * ((m_mat.T @ (1.0 / denom)) / float(n_stars))
        h = np.maximum(h, 0.0)
        h /= max(float(h.sum()), 1e-30)
        if step in iters:
            out[step] = h.copy()
    return out


# ==============================================================================
# Parametric Core Building Blocks (GG and GH-extended)
# ==============================================================================


def _gg_kappa(beta: jnp.ndarray) -> jnp.ndarray:
    """Exact second-moment scale factor so E[r^2] = 2 for all beta > 0."""
    inv_b = 1.0 / beta
    return jnp.exp((inv_b - 1.0) * jnp.log(2.0) + gammaln(2.0 * inv_b) - gammaln(inv_b))


def _core_log_cell_mass(
    shape: tuple[int, int],
    centers_2d: jnp.ndarray,
    v0x: jnp.ndarray,
    v0y: jnp.ndarray,
    s0x: jnp.ndarray,
    s0y: jnp.ndarray,
    rho0: jnp.ndarray,
    beta: jnp.ndarray,
    gh_coeffs: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray] | None = None,
    eps: float = 1e-4,
) -> jnp.ndarray:
    """2x2 Gauss-Legendre integrated log cell mass for Gaussian / GG / GH cores.

    At beta = 1 and gh_coeffs = None, reduces identically (up to an additive
    constant cancelled by softmax) to veldist2d's bivariate Gaussian core.
    """
    kx, ky = _as_kx_ky(shape)
    cx = centers_2d[:, 0]
    cy = centers_2d[:, 1]
    span_x = jnp.max(cx) - jnp.min(cx)
    span_y = jnp.max(cy) - jnp.min(cy)
    hx = span_x / jnp.maximum(kx - 1, 1)
    hy = span_y / jnp.maximum(ky - 1, 1)

    sx_c = jnp.clip(s0x, 1e-3)
    sy_c = jnp.clip(s0y, 1e-3)
    dx = (cx - v0x) / sx_c
    dy = (cy - v0y) / sy_c
    omr2 = 1.0 - rho0**2
    inv_sqrt_omr2 = jax.lax.rsqrt(omr2)
    kap = _gg_kappa(beta)

    nodes, _ = _gauss_legendre_2x2_nodes()
    offs_x = 0.5 * hx * jnp.asarray(nodes)
    offs_y = 0.5 * hy * jnp.asarray(nodes)

    sub = []
    for ox in offs_x:
        for oy in offs_y:
            sdx = dx + ox / sx_c
            sdy = dy + oy / sy_c
            # Whitened coordinates (u, v) with r^2 = u^2 + v^2
            u = sdx
            v = (sdy - rho0 * sdx) * inv_sqrt_omr2
            r2 = u**2 + v**2
            lp = -0.5 * jnp.power(kap * r2 + eps, beta)
            if gh_coeffs is not None:
                c3x, c3y, c4c, c4s = gh_coeffs
                # Strictly bounded C^inf damped orthogonal 3rd/4th-order modes (R_d = 3)
                inv_d = 1.0 / (1.0 + r2 / 9.0)
                d3 = inv_d * jnp.sqrt(inv_d)
                d4 = inv_d * inv_d
                phi3 = d3 * ((r2 - 4.0) * (c3x * u + c3y * v)) / 2.5
                phi4 = d4 * (c4c * (u**4 - 6.0 * (u**2) * (v**2) + v**4) + c4s * 4.0 * u * v * (u**2 - v**2)) / 16.0
                lp = lp + phi3 + phi4
            sub.append(lp)
    return logsumexp(jnp.stack(sub, axis=0), axis=0)


# ==============================================================================
# NumPyro Models (Padded Mask Support -> Single JIT Compile Across Bins!)
# ==============================================================================


def _sample_core_ellipsoid(centers_2d: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
    cx = centers_2d[:, 0]
    cy = centers_2d[:, 1]
    span_x = jnp.max(cx) - jnp.min(cx)
    span_y = jnp.max(cy) - jnp.min(cy)
    mid_x = jnp.mean(cx)
    mid_y = jnp.mean(cy)

    v0x = numpyro.sample("v0x", dist.Normal(mid_x, span_x / 4.0))
    v0y = numpyro.sample("v0y", dist.Normal(mid_y, span_y / 4.0))
    s0x = numpyro.sample("s0x", dist.LogNormal(jnp.log(span_x / 6.0), 0.75))
    s0y = numpyro.sample("s0y", dist.LogNormal(jnp.log(span_y / 6.0), 0.75))
    rho0 = numpyro.sample("rho0", dist.Uniform(-0.95, 0.95))
    return v0x, v0y, s0x, s0y, rho0


def _sample_gmrf_deviation(b_mat: jnp.ndarray, rate: float = SIGMA3_RATE_2D) -> jnp.ndarray:
    n_cells = b_mat.shape[0]
    sigma3 = numpyro.sample("sigma3", dist.Exponential(rate))
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([n_cells]).to_event(1))
    return sigma3 * (b_mat @ z)


def _obs_factor(matrix: jnp.ndarray, mask: jnp.ndarray, field: jnp.ndarray) -> None:
    intrinsic_pdf = jax.nn.softmax(field)
    numpyro.deterministic("intrinsic_pdf", intrinsic_pdf)
    per_star_prob = jnp.dot(matrix, intrinsic_pdf)
    log_p = jnp.where(mask > 0.0, jnp.log(jnp.maximum(per_star_prob, 1e-30)), 0.0)
    numpyro.factor("obs_log_lik", jnp.sum(log_p))


def model_gaussian_core_masked(
    matrix: jnp.ndarray,
    mask: jnp.ndarray,
    b_mat: jnp.ndarray,
    centers_2d: jnp.ndarray,
    shape: tuple[int, int],
) -> None:
    """Candidate 1: current veldist2d gaussian_core (rate = 0.35)."""
    v0x, v0y, s0x, s0y, rho0 = _sample_core_ellipsoid(centers_2d)
    core = _core_log_cell_mass(shape, centers_2d, v0x, v0y, s0x, s0y, rho0, jnp.asarray(1.0), eps=0.0)
    dev = _sample_gmrf_deviation(b_mat, rate=SIGMA3_RATE_2D)
    _obs_factor(matrix, mask, core + dev)


def model_gg_core_masked(
    matrix: jnp.ndarray,
    mask: jnp.ndarray,
    b_mat: jnp.ndarray,
    centers_2d: jnp.ndarray,
    shape: tuple[int, int],
) -> None:
    """Candidate 3: 1-parameter generalized-Gaussian core + GMRF residual."""
    v0x, v0y, s0x, s0y, rho0 = _sample_core_ellipsoid(centers_2d)
    log_beta = numpyro.sample("log_beta", dist.Normal(0.0, 0.5))
    beta = jnp.exp(jnp.clip(log_beta, -1.2, 1.4))
    numpyro.deterministic("beta", beta)
    core = _core_log_cell_mass(shape, centers_2d, v0x, v0y, s0x, s0y, rho0, beta)
    dev = _sample_gmrf_deviation(b_mat, rate=SIGMA3_RATE_2D)
    _obs_factor(matrix, mask, core + dev)


def model_gh_core_masked(
    matrix: jnp.ndarray,
    mask: jnp.ndarray,
    b_mat: jnp.ndarray,
    centers_2d: jnp.ndarray,
    shape: tuple[int, int],
) -> None:
    """Candidate 4: GG core + bounded 3rd/4th-order skew & azimuthal modes + GMRF residual."""
    v0x, v0y, s0x, s0y, rho0 = _sample_core_ellipsoid(centers_2d)
    log_beta = numpyro.sample("log_beta", dist.Normal(0.0, 0.5))
    beta = jnp.exp(jnp.clip(log_beta, -1.2, 1.4))
    numpyro.deterministic("beta", beta)
    c3x = numpyro.sample("c3x", dist.Normal(0.0, 0.35))
    c3y = numpyro.sample("c3y", dist.Normal(0.0, 0.35))
    c4c = numpyro.sample("c4c", dist.Normal(0.0, 0.35))
    c4s = numpyro.sample("c4s", dist.Normal(0.0, 0.35))
    core = _core_log_cell_mass(shape, centers_2d, v0x, v0y, s0x, s0y, rho0, beta, gh_coeffs=(c3x, c3y, c4c, c4s))
    dev = _sample_gmrf_deviation(b_mat, rate=SIGMA3_RATE_2D)
    _obs_factor(matrix, mask, core + dev)


def model_gmrf_masked(
    matrix: jnp.ndarray,
    mask: jnp.ndarray,
    b_mat: jnp.ndarray,
    centers_2d: jnp.ndarray,
    shape: tuple[int, int],
) -> None:
    """Candidate 5: pure GMRF (existing veldist2d model_2d)."""
    del centers_2d, shape
    n_cells = b_mat.shape[0]
    smoothness_sigma = numpyro.sample("smoothness_sigma", dist.HalfNormal(3.0))
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([n_cells]).to_event(1))
    field = smoothness_sigma * (b_mat @ z)
    _obs_factor(matrix, mask, field)


def build_gmrf_transform(
    shape: tuple[int, int],
    *,
    project_null: bool = True,
    border_weight: float = 0.0,
) -> np.ndarray:
    """Precompute exact linear transform B mapping z ~ N(0, I) to GMRF field.

    When ``project_null=True``, computes ``scale * (I - Q_ns Q_ns^T) @ L^{-T}``,
    algebraically identical to veldist2d's ``solve_triangular`` + null-space
    projection (to <1e-14) but using a single BLAS matvec per leapfrog step.
    When ``border_weight > 0``, adds Dirichlet boundary precision on outer-ring cells.
    """
    kx, ky = _as_kx_ky(shape)
    q_mat, q_reg = build_gmrf_precision((kx, ky))
    if border_weight > 0.0:
        ix, iy = np.meshgrid(np.arange(kx), np.arange(ky), indexing="ij")
        is_bdy = ((ix == 0) | (ix == kx - 1) | (iy == 0) | (iy == ky - 1)).ravel().astype(np.float64)
        q_use = q_mat + border_weight * np.diag(is_bdy) + 1e-6 * np.mean(np.diag(q_mat)) * np.eye(kx * ky)
    else:
        q_use = q_reg
    l_mat = np.linalg.cholesky(q_use)
    l_inv_t = np.linalg.inv(l_mat.T)
    if project_null:
        q_ns = _null_space_basis_2d((kx, ky))
        scale = _gmrf_deviation_scale_2d((kx, ky))
        return scale * (l_inv_t - q_ns @ (q_ns.T @ l_inv_t))
    return l_inv_t


# ==============================================================================
# Padded-Matrix NUTS Runner (Reuses Compiled XLA Executable!)
# ==============================================================================


class ReusableNUTSRunner:
    """Runs NUTS with padded design matrices so JAX compiles once per model."""

    def __init__(
        self,
        model_name: str,
        grid: dict[str, Any],
        n_pad: int,
        *,
        num_warmup: int = 400,
        num_samples: int = 1200,
        target_accept_prob: float = 0.90,
        max_tree_depth: int = 10,
        border_weight: float = 1.0,
    ) -> None:
        self.model_name = model_name
        self.grid = grid
        self.shape = grid["shape"]
        self.n_pad = int(n_pad)
        self.centers_2d = jnp.asarray(grid["centers_2d"], dtype=jnp.float64)

        if model_name == "gmrf_anchored":
            b_np = build_gmrf_transform(self.shape, project_null=False, border_weight=border_weight)
            model_fn = model_gmrf_masked
        elif model_name == "gmrf":
            b_np = build_gmrf_transform(self.shape, project_null=False, border_weight=0.0)
            model_fn = model_gmrf_masked
        else:
            b_np = build_gmrf_transform(self.shape, project_null=True, border_weight=0.0)
            model_map = {
                "gaussian_core": model_gaussian_core_masked,
                "gg_core": model_gg_core_masked,
                "gh_core": model_gh_core_masked,
            }
            model_fn = model_map[model_name]

        self.B = jnp.asarray(b_np, dtype=jnp.float64)
        b_static = self.B
        c_static = self.centers_2d
        shape_static = self.shape

        def _bound_model(matrix: jnp.ndarray, mask: jnp.ndarray) -> None:
            model_fn(matrix, mask, b_static, c_static, shape_static)

        kernel = NUTS(
            _bound_model,
            target_accept_prob=target_accept_prob,
            dense_mass=False,
            max_tree_depth=max_tree_depth,
        )
        self.mcmc = MCMC(
            kernel,
            num_warmup=num_warmup,
            num_samples=num_samples,
            progress_bar=False,
            jit_model_args=True,
        )

    def fit(self, matrix: np.ndarray, seed: int = 0, *, cell_correction: bool = True) -> dict[str, Any]:
        """Fit a single bin (N <= n_pad) and return summary, scalar params, diagnostics."""
        t0 = time.perf_counter()
        n_stars, n_cells = matrix.shape
        if n_stars > self.n_pad:
            msg = f"n_stars={n_stars} exceeds n_pad={self.n_pad}"
            raise ValueError(msg)
        m_pad = np.zeros((self.n_pad, n_cells), dtype=np.float32)
        m_pad[:n_stars] = np.clip(matrix, 1e-30, None).astype(np.float32)
        mask = np.zeros(self.n_pad, dtype=np.float64)
        mask[:n_stars] = 1.0

        self.mcmc.run(
            jax.random.PRNGKey(int(seed)),
            matrix=jnp.asarray(m_pad),
            mask=jnp.asarray(mask),
            extra_fields=("diverging",),
        )
        samples = self.mcmc.get_samples()
        extra = self.mcmc.get_extra_fields()
        n_div = int(np.sum(np.asarray(extra["diverging"])))

        pdf_draws = np.asarray(samples["intrinsic_pdf"], dtype=np.float64)
        summary = summarise_draws(pdf_draws, self.shape, cell_correction=cell_correction)
        summary_nocorr = summarise_draws(pdf_draws, self.shape, cell_correction=False)

        scalars: dict[str, float] = {}
        for k in ("beta", "sigma3", "smoothness_sigma", "c3x", "c3y", "c4c", "c4s"):
            if k in samples:
                scalars[f"{k}_med"] = float(np.median(np.asarray(samples[k])))
                scalars[f"{k}_std"] = float(np.std(np.asarray(samples[k])))

        elapsed = time.perf_counter() - t0
        return {
            "h_med": summary["h_med"],
            "h_mean": summary["h_mean"],
            "sigma": summary["sigma"],
            "h_med_nocorr": summary_nocorr["h_med"],
            "sigma_nocorr": summary_nocorr["sigma"],
            "n_div": n_div,
            "elapsed_s": elapsed,
            "scalars": scalars,
        }


# ==============================================================================
# Fast Parametric-Core MAP + Exact Laplace (gg_param & gh_param)
# ==============================================================================


class ParametricLaplaceSolver:
    """Fast MAP + Laplace approximation for pure parametric cores (no GMRF).

    Solves the 6-parameter ``gg_param`` or 10-parameter ``gh_param`` posterior in
    unconstrained coordinates via JAX value_and_grad + L-BFGS-B, then draws posterior
    samples from the exact Laplace covariance H^{-1}.
    """

    def __init__(self, mode: str, grid: dict[str, Any], n_pad: int) -> None:
        if mode not in ("gauss_param", "gg_param", "gh_param"):
            raise ValueError(f"Unknown parametric mode: {mode}")
        self.mode = mode
        self.shape = grid["shape"]
        self.n_pad = int(n_pad)
        self.centers_2d = jnp.asarray(grid["centers_2d"], dtype=jnp.float64)

        cx = self.centers_2d[:, 0]
        cy = self.centers_2d[:, 1]
        self.span_x = float(jnp.max(cx) - jnp.min(cx))
        self.span_y = float(jnp.max(cy) - jnp.min(cy))
        self.mid_x = float(jnp.mean(cx))
        self.mid_y = float(jnp.mean(cy))

        def _pdf_from_theta(theta: jnp.ndarray) -> jnp.ndarray:
            v0x = theta[0]
            v0y = theta[1]
            s0x = jnp.exp(theta[2])
            s0y = jnp.exp(theta[3])
            rho0 = 0.95 * jnp.tanh(theta[4])
            if mode == "gauss_param":
                beta = jnp.asarray(1.0)
                gh = None
            elif mode == "gg_param":
                beta = jnp.exp(jnp.clip(theta[5], -1.2, 1.4))
                gh = None
            else:
                beta = jnp.exp(jnp.clip(theta[5], -1.2, 1.4))
                gh = (theta[6], theta[7], theta[8], theta[9])
            field = _core_log_cell_mass(self.shape, self.centers_2d, v0x, v0y, s0x, s0y, rho0, beta, gh_coeffs=gh)
            return jax.nn.softmax(field)

        def _neg_log_post(theta: jnp.ndarray, matrix: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
            pdf = _pdf_from_theta(theta)
            per_star = jnp.dot(matrix, pdf)
            ll = jnp.sum(jnp.where(mask > 0.0, jnp.log(jnp.maximum(per_star, 1e-30)), 0.0))

            # Unconstrained prior + Jacobian for s0x=exp(t2), s0y=exp(t3), rho0=0.95*tanh(t4)
            lp = (
                -0.5 * ((theta[0] - self.mid_x) / (self.span_x / 4.0)) ** 2
                - 0.5 * ((theta[1] - self.mid_y) / (self.span_y / 4.0)) ** 2
                - 0.5 * ((theta[2] - jnp.log(self.span_x / 6.0)) / 0.75) ** 2
                - 0.5 * ((theta[3] - jnp.log(self.span_y / 6.0)) / 0.75) ** 2
                + jnp.log(1.0 - jnp.tanh(theta[4]) ** 2 + 1e-12)
            )
            if mode in ("gg_param", "gh_param"):
                lp = lp - 0.5 * (theta[5] / 0.5) ** 2
            if mode == "gh_param":
                lp = lp - 0.5 * jnp.sum((theta[6:10] / 0.35) ** 2)
            return -(ll + lp)

        self._pdf_fn = jax.jit(_pdf_from_theta)
        self._vmap_pdf = jax.jit(jax.vmap(_pdf_from_theta))
        self._val_and_grad = jax.jit(jax.value_and_grad(_neg_log_post))
        self._hessian = jax.jit(jax.hessian(_neg_log_post))

    def fit(
        self,
        matrix: np.ndarray,
        seed: int = 0,
        n_draws: int = 800,
        *,
        cell_correction: bool = True,
    ) -> dict[str, Any]:
        """Fit MAP + Laplace covariance for a single bin."""
        t0 = time.perf_counter()
        n_stars, n_cells = matrix.shape
        m_pad = np.zeros((self.n_pad, n_cells), dtype=np.float32)
        m_pad[:n_stars] = np.clip(matrix, 1e-30, None).astype(np.float32)
        mask = np.zeros(self.n_pad, dtype=np.float64)
        mask[:n_stars] = 1.0
        m_jax = jnp.asarray(m_pad)
        mk_jax = jnp.asarray(mask)

        # Moment-based initialization
        h_emp = np.mean(matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1e-30), axis=0)
        c_np = np.asarray(self.centers_2d)
        mx = float(h_emp @ c_np[:, 0])
        my = float(h_emp @ c_np[:, 1])
        sx = max(float(np.sqrt(h_emp @ (c_np[:, 0] - mx) ** 2)), 1.0)
        sy = max(float(np.sqrt(h_emp @ (c_np[:, 1] - my) ** 2)), 1.0)
        if self.mode == "gauss_param":
            x0 = np.array([mx, my, np.log(sx), np.log(sy), 0.0], dtype=np.float64)
        elif self.mode == "gg_param":
            x0 = np.array([mx, my, np.log(sx), np.log(sy), 0.0, 0.2], dtype=np.float64)
        else:
            x0 = np.array([mx, my, np.log(sx), np.log(sy), 0.0, 0.2, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        def fun(x: np.ndarray) -> tuple[float, np.ndarray]:
            v, g = self._val_and_grad(jnp.asarray(x), m_jax, mk_jax)
            return float(v), np.asarray(g, dtype=np.float64)

        res = minimize(fun, x0, method="L-BFGS-B", jac=True, options={"ftol": 1e-11, "gtol": 1e-7})
        theta_hat = res.x
        hess = np.asarray(self._hessian(jnp.asarray(theta_hat), m_jax, mk_jax), dtype=np.float64)
        hess = 0.5 * (hess + hess.T)
        evals, evecs = np.linalg.eigh(hess)
        cov = (evecs / np.maximum(evals, 1e-6)) @ evecs.T

        rng = np.random.default_rng(seed)
        thetas = rng.multivariate_normal(theta_hat, cov, size=n_draws)
        pdf_draws = np.asarray(self._vmap_pdf(jnp.asarray(thetas)), dtype=np.float64)
        summary = summarise_draws(pdf_draws, self.shape, cell_correction=cell_correction)
        summary_nocorr = summarise_draws(pdf_draws, self.shape, cell_correction=False)
        h_map = np.asarray(self._pdf_fn(jnp.asarray(theta_hat)), dtype=np.float64)

        scalars: dict[str, float] = {"converged": float(res.success)}
        if self.mode in ("gg_param", "gh_param"):
            betas = np.exp(np.clip(thetas[:, 5], -1.2, 1.4))
            scalars["beta_med"] = float(np.median(betas))
            scalars["beta_std"] = float(np.std(betas))
        if self.mode == "gh_param":
            for idx, name in enumerate(("c3x", "c3y", "c4c", "c4s"), start=6):
                scalars[f"{name}_med"] = float(np.median(thetas[:, idx]))
                scalars[f"{name}_std"] = float(np.std(thetas[:, idx]))

        return {
            "h_med": summary["h_med"],
            "h_mean": summary["h_mean"],
            "h_map": h_map,
            "sigma": summary["sigma"],
            "h_med_nocorr": summary_nocorr["h_med"],
            "sigma_nocorr": summary_nocorr["sigma"],
            "elapsed_s": time.perf_counter() - t0,
            "scalars": scalars,
        }
