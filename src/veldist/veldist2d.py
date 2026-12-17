# file src/veldist/veldist2d.py
"""Bayesian Matrix-Based 2D (Proper-Motion) Kinematic Deconvolution
==================================================================

The 2D counterpart of ``veldist.py``. It infers the intrinsic bivariate
velocity distribution (for example over the proper-motion components
``pmra``/``pmdec``) from stars with individual 2x2 measurement covariances,
using a precomputed design matrix and a 2D Gauss-Markov random field (GMRF)
smoothness prior.

It is deliberately kept separate from ``veldist.py`` (``PLAN.md`` Part 3).
The two solvers share the overall approach (design matrix and a softmax of
a smooth latent field) but differ in enough details (grid flattening, box
versus quadrature integration, building the precision matrix) that merging
them would cost more than the duplication.

The GMRF, Cholesky and latent-field maths run in float64
(``jax.config.update("jax_enable_x64", True)``), while the design matrix
``M`` is stored as float32 to save memory. The mixed precision is
intentional; see the Gotchas in ``PLAN.md`` §3.1/§3.2.
"""

import contextlib
import hashlib
import io
import os
import pickle
import traceback
import warnings
from functools import cache
from pathlib import Path

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)  # noqa: FBT003 (jax's own API shape)

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import gammaln, logsumexp
from numpyro.infer import MCMC, NUTS
from scipy.special import ndtr, owens_t

from .veldist import (
    _cell_mass_correction,
    _drop_off_grid_stars,
    _log_bin_failure,
    apply_multinomial_floor,
    precompute_design_matrix,
)

__all__ = [
    "KinematicSolver2D",
    "setup_grid_2d",
    "precompute_design_matrix_2d",
    "build_gmrf_precision",
    "build_gmrf_transform_2d",
    "apply_multinomial_floor",
    "model_2d",
    "model_gaussian_core_2d",
    "model_gg_core_2d",
    "generate_gaussian_core_field_2d",
    "generate_gg_core_field_2d",
    "fit_all_bins_2d",
]

#: Rate of the Exponential prior on the non-Gaussian deviation scale. Starts
#: at the value 1D adopted after its regularisation campaign
#: (docs/superpowers/specs/2026-08-03-regularisation-decision.md). NOT yet
#: measured for 2D -- do not assume it transfers.
SIGMA3_RATE_2D = 0.35

#: Weakly informative Normal(0, scale^2) prior scale on log(beta) in the
#: generalized-Gaussian core (``prior="gg_core"``). Centered at beta = 1
#: (exact bivariate Gaussian), with 95% prior range beta in [0.37, 2.7].
GG_LOG_BETA_PRIOR_SCALE = 0.5

#: Numerical clipping bounds on log(beta) to keep gammaln(1/beta) well conditioned
#: (beta in [0.30, 4.05], spanning 2D kurtosis K in [1.41, 4.9]).
GG_LOG_BETA_CLIP = (-1.2, 1.4)

#: Tiny radial softening inside (kappa(beta) * r^2 + eps)^beta so gradients at
#: r = 0 remain C^infty for all beta > 0. At beta = 1 this contributes an
#: additive constant -eps/2 that cancels identically in softmax.
GG_CORE_EPS = 1e-4


# ==============================================================================
# Grid
# ==============================================================================


def _as_kx_ky(n_bins):
    """Turn a per-axis bin count into ``(kx, ky)``.

    Accepts a scalar (square grid, ``kx == ky``) or a 2-tuple ``(kx, ky)``
    (rectangular grid). This is the only place ``n_bins`` is interpreted;
    everything below that needs per-axis counts goes through it or receives
    ``(kx, ky)`` directly.
    """
    if np.isscalar(n_bins):
        kx = ky = int(n_bins)
    else:
        kx, ky = n_bins
        kx, ky = int(kx), int(ky)
    return kx, ky


def setup_grid_2d(center, width, n_bins):
    """Define a velocity grid over a 2D velocity space.

    ``n_bins`` is either a scalar ``K`` (a square ``K x K`` grid, the original
    behaviour) or a 2-tuple ``(kx, ky)`` (a rectangular grid). Rectangular grids
    were added on 2026-08-31 (see ``TASKS.md``) because a square grid forces
    both axes to share one resolution and one extent in units of sigma, which
    under-resolves or truncates whichever axis has the smaller dispersion.

    The grid is flattened in row-major (C) order, and every index conversion
    uses ``np.ravel_multi_index`` / ``np.unravel_index`` rather than
    hand-written arithmetic, to avoid the row/column transposition bug noted in
    ``PLAN.md`` §3.1. Cell ``(ix, iy)`` has flat index ``m = ix * ky + iy``,
    where ``ky`` is the count along the second axis (``m = ix * K + iy`` on a
    square grid).

    Parameters
    ----------
    center : (float, float)
        Grid centre, ``(cx, cy)``.
    width : (float, float)
        Total grid width, ``(wx, wy)``.
    n_bins : int or (int, int)
        Bins per axis: a scalar ``K`` (square, ``K**2`` cells) or
        ``(kx, ky)`` (rectangular, ``kx * ky`` cells).

    Returns
    -------
    grid : dict
        Keys: ``centers_x`` (kx,), ``centers_y`` (ky,), ``edges_x`` (kx+1,),
        ``edges_y`` (ky+1,), ``centers_2d`` (kx*ky, 2) [row-major flattened],
        ``width_x``, ``width_y``, ``area`` (= width_x * width_y),
        ``n_bins_x``, ``n_bins_y`` (per-axis counts), ``n_cells``
        (= kx * ky), ``shape`` (kx, ky).

        ``n_bins`` (the common per-axis count ``K``) is present **only for a
        square grid**. It is left out on purpose for rectangular grids, so
        code that still assumes one scalar count fails with a clear
        ``KeyError`` instead of silently using the wrong axis. New code should
        use ``n_bins_x`` / ``n_bins_y`` or ``shape``.
    """
    cx, cy = center
    wx, wy = width
    kx, ky = _as_kx_ky(n_bins)

    edges_x = np.linspace(cx - wx / 2, cx + wx / 2, kx + 1)
    edges_y = np.linspace(cy - wy / 2, cy + wy / 2, ky + 1)
    centers_x = 0.5 * (edges_x[:-1] + edges_x[1:])
    centers_y = 0.5 * (edges_y[:-1] + edges_y[1:])

    width_x = edges_x[1] - edges_x[0]
    width_y = edges_y[1] - edges_y[0]

    n_cells = kx * ky
    # Row-major (C order) meshgrid: flat index m = ix*ky + iy.
    ix_grid, iy_grid = np.meshgrid(np.arange(kx), np.arange(ky), indexing="ij")
    flat = np.ravel_multi_index((ix_grid.ravel(), iy_grid.ravel()), (kx, ky), order="C")
    # flat should just be 0..n_cells-1 in this order; assemble centers_2d to match.
    centers_2d = np.empty((n_cells, 2))
    centers_2d[flat, 0] = centers_x[ix_grid.ravel()]
    centers_2d[flat, 1] = centers_y[iy_grid.ravel()]

    grid = {
        "centers_x": centers_x,
        "centers_y": centers_y,
        "edges_x": edges_x,
        "edges_y": edges_y,
        "centers_2d": centers_2d,
        "width_x": float(width_x),
        "width_y": float(width_y),
        "area": float(width_x * width_y),
        "n_bins_x": kx,
        "n_bins_y": ky,
        "n_cells": n_cells,
        "shape": (kx, ky),
    }
    if kx == ky:
        grid["n_bins"] = kx
    return grid


# ==============================================================================
# Design Matrix
# ==============================================================================


def _gauss_legendre_2x2_nodes():
    """2-point Gauss-Legendre nodes/weights on [-1, 1], for sub-cell quadrature."""
    node = 1.0 / np.sqrt(3.0)
    nodes = np.array([-node, node])
    weights = np.array([1.0, 1.0])
    return nodes, weights


def precompute_design_matrix_2d(pm1, pm2, cov, grid, chunk_size=5000, open_edges=False):
    """Compute the 2D design matrix M, shape (N, n_cells).

    ``M[i, m]`` is the integral over cell ``m`` of
    ``N(mu=(pm1_i, pm2_i), Sigma=cov_i)``.

    Each star takes one of two paths:

    1. Diagonal ``cov_i`` (``cov_i[0,1] == 0``): exact box integration. The
       integral factorises into the outer product of two 1D erf/CDF
       integrals, reusing ``veldist.precompute_design_matrix`` on each axis.
    2. Correlated ``cov_i``: exact cell masses from four-corner differences
       of the bivariate normal CDF (Owen's T), valid for any Sigma and any
       error-to-cell-size ratio.

    Stars are processed in chunks (default 5000) to limit peak memory: JAX
    allocates intermediates, so building the full ``(N, n_cells)`` array at
    once can take 2-3 times its final size. All quadrature and erf maths is in
    float64; each chunk is cast to float32 only at the end.

    Parameters
    ----------
    pm1, pm2 : array-like (N,)
        The two observed velocity or proper-motion components of each star.
    cov : array-like (N, 2, 2)
        Per-star measurement covariance matrices.
    grid : dict
        Output of :func:`setup_grid_2d`.
    chunk_size : int
        Stars per chunk. Default 5000.
    open_edges : bool
        Default ``False``. ``True`` makes the border cells semi-infinite: each
        integrates its star's kernel out to +-infinity, so every row sums to 1.
        This matches DYNAMITE's orbit histograms, which pile out-of-range
        velocities into the border cells. Export only (the DYNAMITE Laplace
        statistic); the veldist fit keeps the closed grid.

    Returns
    -------
    M : np.ndarray (N, n_cells), float32
        Design matrix.
    """
    pm1 = np.asarray(pm1, dtype=np.float64)
    pm2 = np.asarray(pm2, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    n_stars = len(pm1)
    n_cells = grid["n_cells"]

    ex = grid["edges_x"]
    ey = grid["edges_y"]
    wx = grid["width_x"]
    wy = grid["width_y"]
    big = 1e6 * max(wx, wy)  # stands in for +-infinity in the bivariate CDF

    out_chunks = []

    for start in range(0, n_stars, chunk_size):
        end = min(start + chunk_size, n_stars)
        p1 = pm1[start:end]
        p2 = pm2[start:end]
        c = cov[start:end]  # (n, 2, 2)
        n = len(p1)

        sx = np.sqrt(c[:, 0, 0])
        sy = np.sqrt(c[:, 1, 1])
        rho_cov = c[:, 0, 1]
        is_diag = np.isclose(rho_cov, 0.0, atol=1e-12)

        chunk_M = np.zeros((n, n_cells), dtype=np.float64)

        # --- Path 1: diagonal covariance -> exact box integration, ---
        # --- factorised as an outer product of two 1D erf/CDF calls. ---
        if np.any(is_diag):
            idx = np.where(is_diag)[0]
            Mx = np.asarray(
                precompute_design_matrix(p1[idx], sx[idx], grid["centers_x"], bin_width=wx)
            )  # (n_diag, K)
            My = np.asarray(
                precompute_design_matrix(p2[idx], sy[idx], grid["centers_y"], bin_width=wy)
            )  # (n_diag, K)
            if open_edges:
                Mx = _add_border_tails(Mx, p1[idx], sx[idx], ex)
                My = _add_border_tails(My, p2[idx], sy[idx], ey)
            # Outer product per star, row-major flatten to match centers_2d.
            outer = Mx[:, :, None] * My[:, None, :]  # (n_diag, K, K)
            chunk_M[idx, :] = outer.reshape(len(idx), n_cells)

        # --- Path 2: correlated covariance -> exact bivariate-CDF differences ---
        if np.any(~is_diag):
            idx = np.where(~is_diag)[0]
            exc, eyc = (_open(ex, big), _open(ey, big)) if open_edges else (ex, ey)
            chunk_M[idx, :] = _design_matrix_correlated(p1[idx], p2[idx], c[idx], exc, eyc)

        # Same floor as the 1D path: CDF differences far from a star can land
        # slightly negative, and an exact 0 makes log-likelihood -inf.
        out_chunks.append(np.clip(chunk_M, 1e-30, None).astype(np.float32))

    return np.concatenate(out_chunks, axis=0)


def _open(edges, big):
    """Edges with the outer two moved to -+``big`` (semi-infinite border cells)."""
    e = np.array(edges, dtype=np.float64)
    e[0], e[-1] = -big, big
    return e


def _add_border_tails(M1, x, s, edges):
    """1D cell masses with the kernel mass beyond the grid added to the border cells."""
    M1 = np.array(M1, dtype=np.float64)
    M1[:, 0] += ndtr((edges[0] - x) / s)
    M1[:, -1] += ndtr((x - edges[-1]) / s)
    return M1


def _bvn_cdf_std(h, k, rho):
    """Standard bivariate normal CDF ``P(X < h, Y < k)`` with correlation ``rho``.

    Owen's T form, exact to float64 precision; broadcasts over all arguments.
    """
    # The formula divides by h and k; nudging exact zeros changes the CDF by ~1e-12.
    h = np.where(h == 0.0, 1e-12, h)
    k = np.where(k == 0.0, 1e-12, k)
    s = np.sqrt(1.0 - rho * rho)
    beta = np.where(h * k > 0.0, 0.0, 0.5)
    return (
        0.5 * (ndtr(h) + ndtr(k))
        - owens_t(h, (k - rho * h) / (h * s))
        - owens_t(k, (h - rho * k) / (k * s))
        - beta
    )


def _design_matrix_correlated(p1, p2, cov, edges_x, edges_y):
    """Exact cell masses of correlated bivariate Gaussians, shape (n, kx*ky).

    Each cell's mass is the four-corner difference of the bivariate normal
    CDF, so it stays exact however narrow the star is relative to a cell.
    """
    sx = np.sqrt(cov[:, 0, 0])[:, None, None]
    sy = np.sqrt(cov[:, 1, 1])[:, None, None]
    rho = (cov[:, 0, 1] / np.sqrt(cov[:, 0, 0] * cov[:, 1, 1]))[:, None, None]
    h = (edges_x[None, :, None] - p1[:, None, None]) / sx  # (n, kx+1, 1)
    k = (edges_y[None, None, :] - p2[:, None, None]) / sy  # (n, 1, ky+1)
    cdf = _bvn_cdf_std(h, k, rho)  # (n, kx+1, ky+1)
    mass = np.diff(np.diff(cdf, axis=1), axis=2)  # (n, kx, ky)
    return mass.reshape(len(p1), -1)


# ==============================================================================
# GMRF Prior
# ==============================================================================


def build_gmrf_precision(k, diag_weight=None, edge_weight=1.0, ridge_scale=1e-6):
    """Build an 8-neighbour intrinsic GMRF precision matrix Q for a kx x ky grid.

    ``Q = D - W``, where ``W`` is the symmetric adjacency-weight matrix, with
    weight ``edge_weight`` (default 1) for the 4 side neighbours and
    ``diag_weight`` (default ``1/sqrt(2)``) for the 4 diagonal neighbours, and
    ``D = diag(row sums of W)``.

    The adjacency is built from explicit ``np.ravel_multi_index`` neighbour
    lists, never from array shifts. Shifts silently wrap around at the grid
    boundary, giving a periodic grid by accident, which is the most dangerous
    failure mode here (``PLAN.md`` §3.2 gotchas).

    ``Q`` is singular by construction; its null space is the constant vector,
    which the softmax removes anyway. A ridge is added for the Cholesky
    factorisation, ``eps = ridge_scale * mean(diag(Q))``, scaled to the
    diagonal rather than absolute so that it keeps its meaning if the weights
    change.

    Open question, not addressed here: when the cells themselves are not
    square (``width_x/kx != width_y/ky``), the reasoning behind
    ``diag_weight = 1/sqrt(2)`` (the distance to a corner neighbour on a square
    lattice) no longer strictly holds. The weights are kept as for square
    cells; correcting for cell aspect ratio would be a separate decision.

    Parameters
    ----------
    k : int or (int, int)
        Grid size per axis: a scalar ``K`` (square, ``K**2`` cells) or
        ``(kx, ky)`` (rectangular, ``kx * ky`` cells).
    diag_weight : float
        Weight for diagonal neighbours. The default ``1/sqrt(2)`` weights by
        distance; 1.0 weights all 8 neighbours equally.
    edge_weight : float
        Weight for side neighbours. Default 1.0.
    ridge_scale : float
        Relative ridge added before the Cholesky:
        ``eps = ridge_scale * mean(diag(Q))``. Default 1e-6.

    Returns
    -------
    Q : np.ndarray (n_cells, n_cells)
    Q_reg : np.ndarray (n_cells, n_cells)
        Q with the ridge added.
    """
    if diag_weight is None:
        diag_weight = 1.0 / np.sqrt(2.0)

    kx, ky = _as_kx_ky(k)
    n_cells = kx * ky
    W = np.zeros((n_cells, n_cells))

    ix_grid, iy_grid = np.meshgrid(np.arange(kx), np.arange(ky), indexing="ij")
    ix_flat = ix_grid.ravel()
    iy_flat = iy_grid.ravel()

    # Edge neighbours: (dx, dy) in {(1,0), (-1,0), (0,1), (0,-1)}
    edge_offsets = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    diag_offsets = [(1, 1), (1, -1), (-1, 1), (-1, -1)]

    def add_offsets(offsets, weight):
        for dx, dy in offsets:
            nx = ix_flat + dx
            ny = iy_flat + dy
            valid = (nx >= 0) & (nx < kx) & (ny >= 0) & (ny < ky)
            src = np.ravel_multi_index((ix_flat[valid], iy_flat[valid]), (kx, ky), order="C")
            dst = np.ravel_multi_index((nx[valid], ny[valid]), (kx, ky), order="C")
            W[src, dst] += weight

    add_offsets(edge_offsets, edge_weight)
    add_offsets(diag_offsets, diag_weight)

    D = np.diag(W.sum(axis=1))
    Q = D - W

    eps = ridge_scale * np.mean(np.diag(Q))
    Q_reg = Q + eps * np.eye(n_cells)

    return Q, Q_reg


@cache
def _null_space_basis_2d(k):
    """Orthonormal basis of the bivariate-quadratic null space, (n_cells, 6).

    ``k`` is a scalar (square grid) or ``(kx, ky)`` (rectangular grid).

    The basis spans ``{1, x, y, x^2, xy, y^2}``, exactly the log-densities of
    bivariate Gaussians. The prior must leave these free so that the velocity
    ellipsoid is not shrunk.

    It is built from tensor-product Legendre polynomials of total degree <= 2
    rather than raw monomials, for conditioning (see
    ``veldist.py::_null_space_basis``); both span the same space, so the
    projector is the same. It also uses cell indices rather than physical
    centres, which again gives the same projector because the two differ by an
    affine map on a uniform grid, and ``setup_grid_2d`` only makes uniform
    grids.

    Flattened row-major (``m = ix*ky + iy``) to match ``centers_2d``. Cached:
    it needs an O(n_cells^2) QR, depends only on ``k``, and runs at JAX trace
    time, where the result is folded in as a constant.
    """
    kx, ky = _as_kx_ky(k)

    idx_x = np.arange(kx, dtype=float)
    ux = 2.0 * (idx_x - idx_x.mean()) / (kx - 1)  # -> [-1, 1]
    idx_y = np.arange(ky, dtype=float)
    uy = 2.0 * (idx_y - idx_y.mean()) / (ky - 1)  # -> [-1, 1]

    p0x, p1x, p2x = np.ones_like(ux), ux, 0.5 * (3.0 * ux**2 - 1.0)
    p0y, p1y, p2y = np.ones_like(uy), uy, 0.5 * (3.0 * uy**2 - 1.0)

    ix, iy = np.meshgrid(np.arange(kx), np.arange(ky), indexing="ij")
    ix, iy = ix.ravel(), iy.ravel()

    # Tensor products with total degree <= 2.
    cols = [
        p0x[ix] * p0y[iy],   # 1
        p1x[ix] * p0y[iy],   # x
        p0x[ix] * p1y[iy],   # y
        p2x[ix] * p0y[iy],   # x^2
        p1x[ix] * p1y[iy],   # xy
        p0x[ix] * p2y[iy],   # y^2
    ]
    q, _ = np.linalg.qr(np.stack(cols, axis=1))
    return q


@cache
def _gmrf_deviation_scale_2d(k):
    """Sørbye-Rue scaling constant for the null-space-projected 2D GMRF.

    Returns the factor that makes the generalised variance (the geometric mean
    of the per-cell marginal variances of the projected field) equal to 1, so
    that ``sigma3`` means "typical log-density departure from the Gaussian null
    space" at any grid resolution (Sørbye & Rue 2014, Spatial Statistics 8,
    39; the same as ``scale.model=TRUE`` in R-INLA).

    The constant drifts by about -12% from k=9 to k=21 (2.311 to 2.028).
    Applying it lets a tuned ``SIGMA3_RATE_2D`` carry over between grids. It is
    a correctness tidy-up, **not** the fix for the dispersion bias; an earlier
    claim that it was has been withdrawn.

    Cached: an O(k^6) pseudo-inverse that depends only on ``k``.
    """
    q_ns = _null_space_basis_2d(k)
    kx, ky = _as_kx_ky(k)
    proj = np.eye(kx * ky) - q_ns @ q_ns.T
    q_mat, _ = build_gmrf_precision(k)
    sigma = proj @ np.linalg.pinv(q_mat) @ proj.T
    var = np.clip(np.diag(sigma), 1e-300, None)
    return float(1.0 / np.sqrt(np.exp(np.mean(np.log(var)))))


def build_gmrf_transform_2d(
    shape: int | tuple[int, int],
    L: np.ndarray,
    *,
    project_null: bool = True,
) -> np.ndarray:
    """Precompute exact linear map ``B`` from standard normal ``z`` to the GMRF field.

    When ``project_null=True`` (used by ``gaussian_core`` and ``gg_core``),
    returns ``scale * (I - Q_ns Q_ns^T) @ L^{-T}``, algebraically identical
    (to ``<1e-13``) to ``scale * solve_triangular(L.T, z, lower=False)`` followed
    by projecting out the 6D quadratic null space. When ``project_null=False``
    (pure ``gmrf``), returns ``L^{-T}``. Replacing the triangular solve with a
    single BLAS matvec ``B @ z`` accelerates every NUTS leapfrog step.
    """
    l_arr = np.asarray(L, dtype=np.float64)
    l_inv_t = np.linalg.inv(l_arr.T)
    if not project_null:
        return l_inv_t
    q_ns = _null_space_basis_2d(shape)
    scale = _gmrf_deviation_scale_2d(shape)
    return scale * (l_inv_t - q_ns @ (q_ns.T @ l_inv_t))


def _gg_second_moment_scale(beta: jnp.ndarray) -> jnp.ndarray:
    """Analytical radial scale ``kappa(beta)`` so ``E[r^2] = 2`` for all ``beta > 0``.

    For ``p(r) propto exp(-0.5 * (kappa * r^2)^beta)`` in 2D polar coordinates,
    ``E[r^2] = (2^(1/beta) / kappa) * Gamma(2/beta) / Gamma(1/beta)``. Setting
    ``kappa(beta) = 2^(1/beta - 1) * Gamma(2/beta) / Gamma(1/beta)`` makes
    ``E[r^2] = 2`` identically (with ``kappa(1) = 1``), keeping ``(s0x, s0y, rho0)``
    orthogonally decoupled from ``beta``.
    """
    inv_b = 1.0 / beta
    return jnp.exp((inv_b - 1.0) * jnp.log(2.0) + gammaln(2.0 * inv_b) - gammaln(inv_b))


def _sample_core_ellipsoid_2d(centers_2d: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
    """Sample the 5 free velocity-ellipsoid core parameters ``(v0x, v0y, s0x, s0y, rho0)``."""
    cx = centers_2d[:, 0]
    cy = centers_2d[:, 1]
    span_x = jnp.max(cx) - jnp.min(cx)
    span_y = jnp.max(cy) - jnp.min(cy)
    mid_x = jnp.mean(cx)
    mid_y = jnp.mean(cy)

    v0x = jnp.asarray(numpyro.sample("v0x", dist.Normal(mid_x, span_x / 4.0)))
    v0y = jnp.asarray(numpyro.sample("v0y", dist.Normal(mid_y, span_y / 4.0)))
    s0x = jnp.asarray(numpyro.sample("s0x", dist.LogNormal(jnp.log(span_x / 6.0), 0.75)))
    s0y = jnp.asarray(numpyro.sample("s0y", dist.LogNormal(jnp.log(span_y / 6.0), 0.75)))
    rho0 = jnp.asarray(numpyro.sample("rho0", dist.Uniform(-0.95, 0.95)))
    return v0x, v0y, s0x, s0y, rho0


def _core_cell_log_mass_2d(
    shape: int | tuple[int, int],
    centers_2d: jnp.ndarray,
    ellipsoid: tuple[jnp.ndarray, ...],
    beta: jnp.ndarray | None = None,
    eps: float = GG_CORE_EPS,
) -> jnp.ndarray:
    """2x2 Gauss-Legendre integrated core log cell mass for Gaussian or GG cores."""
    kx, ky = _as_kx_ky(shape)
    v0x, v0y, s0x, s0y, rho0 = ellipsoid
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
    inv_omr2 = 1.0 / (1.0 - rho0**2)
    kap = None if beta is None else _gg_second_moment_scale(beta)

    nodes, _ = _gauss_legendre_2x2_nodes()
    offs_x = 0.5 * hx * jnp.asarray(nodes)
    offs_y = 0.5 * hy * jnp.asarray(nodes)

    sub = []
    for ox in offs_x:
        for oy in offs_y:
            sdx = dx + ox / sx_c
            sdy = dy + oy / sy_c
            r2 = inv_omr2 * (sdx**2 - 2.0 * rho0 * sdx * sdy + sdy**2)
            if beta is None:
                sub.append(-0.5 * r2)
            else:
                sub.append(-0.5 * jnp.power(kap * r2 + eps, beta))
    return logsumexp(jnp.stack(sub, axis=0), axis=0)


def _sample_gmrf_deviation_2d(
    shape: int | tuple[int, int],
    L: jnp.ndarray,
    deviation_transform: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Sample the null-space-projected non-Gaussian GMRF deviation field."""
    kx, ky = _as_kx_ky(shape)
    sigma3_raw = jnp.asarray(numpyro.sample("sigma3", dist.Exponential(SIGMA3_RATE_2D)))
    z = jnp.asarray(numpyro.sample("z", dist.Normal(0.0, 1.0).expand([kx * ky]).to_event(1)))
    if deviation_transform is not None:
        return sigma3_raw * (deviation_transform @ z)
    sigma3 = sigma3_raw * _gmrf_deviation_scale_2d(shape)
    w = sigma3 * jax.scipy.linalg.solve_triangular(L.T, z, lower=False)
    q_ns = jnp.asarray(_null_space_basis_2d(shape))
    return w - q_ns @ (q_ns.T @ w)


def _obs_log_lik_factor_2d(
    matrix: jnp.ndarray,
    field: jnp.ndarray,
    mask: jnp.ndarray | None = None,
) -> None:
    """Register ``intrinsic_pdf`` and add per-star log-likelihood factor."""
    intrinsic_pdf = jax.nn.softmax(field)
    numpyro.deterministic("intrinsic_pdf", intrinsic_pdf)
    per_star_prob = jnp.dot(matrix, intrinsic_pdf)
    if mask is None:
        log_prob = jnp.sum(jnp.log(per_star_prob))
    else:
        log_prob = jnp.sum(jnp.where(mask > 0.0, jnp.log(jnp.maximum(per_star_prob, 1e-30)), 0.0))
    numpyro.factor("obs_log_lik", log_prob)


# ==============================================================================
# Model Inference
# ==============================================================================


def model_2d(matrix, n_cells, L, *, mask=None, deviation_transform=None):
    """2D NumPyro model with the pure GMRF prior.

    Parameters
    ----------
    matrix : jnp.ndarray (N_stars, n_cells)
        Precomputed 2D design matrix.
    n_cells : int
        Number of grid cells.
    L : jnp.ndarray (n_cells, n_cells)
        Cholesky factor of the ridge-regularised GMRF precision Q. It is
        computed once outside the model and passed in, not recomputed at
        each NUTS step.
    mask : jnp.ndarray (N_stars,), optional
        Optional 0/1 star validity mask for padded-bucket JIT compilation.
    deviation_transform : jnp.ndarray (n_cells, n_cells), optional
        Optional precomputed ``L^{-T}`` from :func:`build_gmrf_transform_2d`.

    Notes
    -----
    The latent field is non-centred and fully generative: a real
    ``numpyro.sample`` site ``z`` followed by a deterministic transform, as
    recommended in ``PLAN.md`` §1.2/§3.2, and **not** a ``numpyro.factor``
    penalty on an unconstrained base measure. ``numpyro.infer.Predictive``
    only simulates through ``sample`` sites, so a factor-based version would
    silently break simulation-based calibration even though NUTS would still
    be correct.

    The transform is ``x = sigma * L^-T z``, i.e.
    ``jax.scipy.linalg.solve_triangular(L.T, z, lower=False)``, which solves the
    *upper*-triangular system ``L.T @ x = z``. Using ``L`` with ``lower=True``
    would give ``L^-1 z`` instead, which has the wrong covariance.
    ``tests/test_veldist2d.py::test_solve_triangular_direction`` checks this.
    """
    smoothness_sigma = jnp.asarray(numpyro.sample("smoothness_sigma", dist.HalfNormal(3.0)))

    z = jnp.asarray(numpyro.sample("z", dist.Normal(0.0, 1.0).expand([n_cells]).to_event(1)))
    if deviation_transform is not None:
        x = smoothness_sigma * (deviation_transform @ z)
    else:
        x = smoothness_sigma * jax.scipy.linalg.solve_triangular(L.T, z, lower=False)

    _obs_log_lik_factor_2d(matrix, x, mask=mask)


def generate_gaussian_core_field_2d(shape, centers_2d, L, *, deviation_transform=None):
    """Latent log-density field: a free bivariate-Gaussian core plus a penalised
    deviation.

    With infinite smoothing this prior gives a bivariate Gaussian, not a
    uniform distribution over the grid. That is its purpose. The pure GMRF
    prior in :func:`model_2d` tends to a uniform distribution with dispersion
    ``grid_width/sqrt(12)``, which is 34 km/s on a 119 km/s grid against a true
    17 km/s, so weakly constrained fits are pulled toward something much
    broader and every dispersion comes out too high.

    Parameters
    ----------
    shape : int or (int, int)
        Grid size per axis: a scalar ``K`` (square) or ``(kx, ky)``
        (rectangular).
    centers_2d : array-like, shape (kx*ky, 2)
        Cell centres in velocity, from :func:`setup_grid_2d`.
    L : jnp.ndarray, shape (kx*ky, kx*ky)
        Cholesky factor of the ridge-regularised GMRF precision.
    deviation_transform : jnp.ndarray, shape (kx*ky, kx*ky), optional
        Precomputed null-space-projected GMRF map from
        :func:`build_gmrf_transform_2d`.

    Returns
    -------
    field : jnp.ndarray, shape (kx*ky,)
        Latent log-density, to be passed through ``softmax``.
    """
    centers_arr = jnp.asarray(centers_2d)
    ellipsoid = _sample_core_ellipsoid_2d(centers_arr)
    core = _core_cell_log_mass_2d(shape, centers_arr, ellipsoid, beta=None)
    deviation = _sample_gmrf_deviation_2d(shape, L, deviation_transform=deviation_transform)
    return core + deviation


def generate_gg_core_field_2d(shape, centers_2d, L, *, deviation_transform=None):
    """Latent log-density field: a 1-parameter generalized-Gaussian core plus a
    penalised GMRF deviation.

    Replaces the Gaussian core's ``-0.5 * r^2`` with
    ``-0.5 * (kappa(beta) * r^2 + eps)^beta`` where
    ``kappa(beta) = 2^(1/beta - 1) * Gamma(2/beta) / Gamma(1/beta)`` keeps
    ``E[r^2] = 2`` identically across all ``beta > 0`` and ``log(beta) ~ Normal(0, 0.5)``.
    At ``beta = 1`` this nests :func:`generate_gaussian_core_field_2d` identically
    (after ``softmax``); ``beta > 1`` captures platykurtic / escape-truncated
    distributions (such as globular clusters) with 1 radial shape parameter instead
    of forcing the 523-DOF GMRF residual to fight Gaussian tails.

    Parameters
    ----------
    shape : int or (int, int)
        Grid size per axis: scalar ``K`` or ``(kx, ky)``.
    centers_2d : array-like, shape (kx*ky, 2)
        Cell centres in velocity, from :func:`setup_grid_2d`.
    L : jnp.ndarray, shape (kx*ky, kx*ky)
        Cholesky factor of the ridge-regularised GMRF precision.
    deviation_transform : jnp.ndarray, shape (kx*ky, kx*ky), optional
        Precomputed null-space-projected GMRF map from
        :func:`build_gmrf_transform_2d`.

    Returns
    -------
    field : jnp.ndarray, shape (kx*ky,)
        Latent log-density, to be passed through ``softmax``.
    """
    centers_arr = jnp.asarray(centers_2d)
    ellipsoid = _sample_core_ellipsoid_2d(centers_arr)
    log_beta = numpyro.sample("log_beta", dist.Normal(0.0, GG_LOG_BETA_PRIOR_SCALE))
    beta = jnp.exp(jnp.clip(log_beta, GG_LOG_BETA_CLIP[0], GG_LOG_BETA_CLIP[1]))
    numpyro.deterministic("beta", beta)
    core = _core_cell_log_mass_2d(shape, centers_arr, ellipsoid, beta=beta, eps=GG_CORE_EPS)
    deviation = _sample_gmrf_deviation_2d(shape, L, deviation_transform=deviation_transform)
    return core + deviation


def model_gaussian_core_2d(matrix, n_cells, L, centers_2d, shape, *, mask=None, deviation_transform=None):
    """2D NumPyro model with the Gaussian-core prior.

    Parameters
    ----------
    matrix : jnp.ndarray, shape (N_stars, kx*ky)
        Precomputed 2D design matrix.
    n_cells : int
        Number of grid cells, ``kx * ky``.
    L : jnp.ndarray, shape (n_cells, n_cells)
        Cholesky factor of the ridge-regularised GMRF precision.
    centers_2d : jnp.ndarray, shape (n_cells, 2)
        Cell centres in velocity.
    shape : int or (int, int)
        Per-axis grid size: scalar ``K`` or ``(kx, ky)``.
    mask : jnp.ndarray, shape (N_stars,), optional
        Optional 0/1 star validity mask for padded-bucket JIT compilation.
    deviation_transform : jnp.ndarray, shape (n_cells, n_cells), optional
        Precomputed null-space-projected GMRF map from
        :func:`build_gmrf_transform_2d`.
    """
    del n_cells
    field = generate_gaussian_core_field_2d(shape, centers_2d, L, deviation_transform=deviation_transform)
    _obs_log_lik_factor_2d(matrix, field, mask=mask)


def model_gg_core_2d(matrix, n_cells, L, centers_2d, shape, *, mask=None, deviation_transform=None):
    """2D NumPyro model with the 1-parameter generalized-Gaussian core + GMRF prior.

    Parameters
    ----------
    matrix : jnp.ndarray, shape (N_stars, kx*ky)
        Precomputed 2D design matrix.
    n_cells : int
        Number of grid cells, ``kx * ky``.
    L : jnp.ndarray, shape (n_cells, n_cells)
        Cholesky factor of the ridge-regularised GMRF precision.
    centers_2d : jnp.ndarray, shape (n_cells, 2)
        Cell centres in velocity.
    shape : int or (int, int)
        Per-axis grid size: scalar ``K`` or ``(kx, ky)``.
    mask : jnp.ndarray, shape (N_stars,), optional
        Optional 0/1 star validity mask for padded-bucket JIT compilation.
    deviation_transform : jnp.ndarray, shape (n_cells, n_cells), optional
        Precomputed null-space-projected GMRF map from
        :func:`build_gmrf_transform_2d`.
    """
    del n_cells
    field = generate_gg_core_field_2d(shape, centers_2d, L, deviation_transform=deviation_transform)
    _obs_log_lik_factor_2d(matrix, field, mask=mask)


# ==============================================================================
# Solver Class
# ==============================================================================


class KinematicSolver2D:
    """High-level interface for 2D (proper-motion) Bayesian deconvolution, with
    the same API as :class:`veldist.KinematicSolver`.

    Attributes
    ----------
    matrix : jnp.ndarray or None
        Design matrix, shape (N_stars, n_cells).
    grid : dict
        Grid metadata from :func:`setup_grid_2d`.
    Q, Q_reg, L : np.ndarray or None
        GMRF precision matrix, its ridge-regularised version, and the Cholesky
        factor of the latter. Built once by ``setup_grid`` and passed to the
        model.
    n_stars : int or None
        Number of stars kept by ``add_data`` (off-grid stars are dropped, so
        this can be below the number passed in). Written as ``nstarbin``.
    samples : dict or None
    clipped_samples : dict or None
        Per-cell median mass and floored uncertainties, set by
        ``clip_uncertainties``.
    """

    def __init__(self):
        self.matrix = None
        self.grid = {}
        self.Q = None
        self.Q_reg = None
        self.L = None
        self._B_proj = None
        self._B_raw = None
        self.n_stars = None
        self.samples = None
        self.clipped_samples = None

    def setup_grid(
        self, center, width, n_bins, diag_weight=None, edge_weight=1.0, ridge_scale=1e-6
    ):
        """Define the 2D velocity grid and build and factorise the GMRF precision.

        Parameters
        ----------
        center : (float, float)
        width : (float, float)
        n_bins : int or (int, int)
            Bins per axis: a scalar ``K`` (square, ``K**2`` cells) or
            ``(kx, ky)`` (rectangular, ``kx * ky`` cells).
        diag_weight, edge_weight, ridge_scale : float
            Passed to :func:`build_gmrf_precision`.

        Returns
        -------
        None
            Sets ``self.grid``, ``self.Q``, ``self.Q_reg`` and ``self.L``.
        """
        self.grid = setup_grid_2d(center, width, n_bins)
        shape = self.grid["shape"]

        Q, Q_reg = build_gmrf_precision(
            shape, diag_weight=diag_weight, edge_weight=edge_weight, ridge_scale=ridge_scale
        )
        self.Q = Q
        self.Q_reg = Q_reg

        L = np.linalg.cholesky(Q_reg)
        # Cholesky of a near-singular matrix returns NaNs silently (unlike
        # scipy, which raises); check immediately, per PLAN.md §3.2.
        if not np.all(np.isfinite(L)):
            msg = (
                "Cholesky factorisation of the ridge-regularised GMRF "
                "precision matrix produced non-finite values. This usually "
                "means the ridge (ridge_scale) is too small relative to the "
                "connectivity weights. Try increasing ridge_scale."
            )
            raise ValueError(msg)
        self.L = L
        self._B_proj = build_gmrf_transform_2d(shape, L, project_null=True)
        self._B_raw = build_gmrf_transform_2d(shape, L, project_null=False)

    def add_data(self, pm1, pm2, cov, chunk_size=5000):
        """Load observations and compute the 2D design matrix.

        Parameters
        ----------
        pm1, pm2 : array-like (N,)
            The two observed velocity or proper-motion components of each star.
        cov : array-like (N, 2, 2)
            Per-star measurement covariance,
            ``[[sigma_x**2, rho*sigma_x*sigma_y], [rho*sigma_x*sigma_y,
            sigma_y**2]]``. Catalogues such as Gaia give the *correlation*
            ``rho`` (e.g. ``pmra_pmdec_corr``), not the covariance; putting
            ``rho`` in the off-diagonal directly makes most matrices non-positive-
            definite.

        Returns
        -------
        None
            Sets ``self.matrix``.
        """
        if not self.grid:
            msg = "Run setup_grid() first."
            raise ValueError(msg)

        pm1 = np.asarray(pm1, dtype=float)
        pm2 = np.asarray(pm2, dtype=float)
        cov = np.asarray(cov, dtype=float)
        if not all(np.all(np.isfinite(a)) for a in (pm1, pm2, cov)):
            msg = "add_data: pm1, pm2 and cov must be finite."
            raise ValueError(msg)
        det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] * cov[:, 1, 0]
        if not (np.all(cov[:, 0, 0] > 0) and np.all(det > 0)):
            msg = "add_data: every cov must be positive definite (did you pass a correlation as the off-diagonal?)."
            raise ValueError(msg)
        print(f"Computing 2D Design Matrix for {len(pm1)} stars...")

        matrix = precompute_design_matrix_2d(pm1, pm2, cov, self.grid, chunk_size=chunk_size)
        self.matrix = _drop_off_grid_stars(matrix)
        self.n_stars = self.matrix.shape[0]
        print(f"Matrix ready. Shape: {self.matrix.shape}")

    def run(
        self,
        num_warmup=500,
        num_samples=3000,
        gpu=None,
        seed=5567,
        prior="gaussian_core",
        target_accept_prob=0.95,
        dense_mass=False,
        max_tree_depth=10,
        pad_bucket=None,
    ):
        """Sample the posterior with NUTS.

        Parameters
        ----------
        num_warmup : int
        num_samples : int
            **Default 3000.**
        gpu : bool or None
            See :meth:`veldist.KinematicSolver.run`.
        seed : int
        prior : {"gaussian_core", "gg_core", "gmrf"}
            ``"gaussian_core"`` (default for backwards compatibility) gives the
            latent field a free bivariate-Gaussian core plus a GMRF residual.
            ``"gg_core"`` (recommended for platykurtic / escape-truncated
            systems such as globular clusters) replaces the Gaussian core with a
            1-parameter generalized-Gaussian core ``beta`` that nests
            ``"gaussian_core"`` identically at ``beta = 1`` while eliminating
            Gaussian tail bias. ``"gmrf"`` is the pure GMRF prior.
        target_accept_prob : float
            NUTS target acceptance rate. Default 0.95.
        dense_mass : bool
            Use a full mass matrix instead of a diagonal one. Default False.
        max_tree_depth : int
            NUTS's limit on trajectory doubling. Default 10.
        pad_bucket : int or None
            Optional positive bucket size (e.g. ``256``). When set, the design
            matrix is zero-padded up to the next multiple of ``pad_bucket`` with
            a star validity mask and a process-local compiled ``MCMC`` object is
            reused across bins sharing the same bucket, avoiding per-bin XLA
            recompilation in batch runs. Default ``None`` (exact unpadded fit).

        Returns
        -------
        samples : dict
        """
        if self.matrix is None:
            msg = "No data added."
            raise ValueError(msg)
        if self.L is None:
            msg = "Run setup_grid() first."
            raise ValueError(msg)

        if prior not in ("gmrf", "gaussian_core", "gg_core"):
            msg = f"Unknown prior {prior!r}; expected 'gmrf', 'gaussian_core', or 'gg_core'."
            raise ValueError(msg)

        if gpu is True:
            numpyro.set_platform("gpu")
        elif gpu is False:
            numpyro.set_platform("cpu")

        print("Starting NUTS MCMC (2D)...")
        b_mat = self._get_deviation_transform(prior)
        if pad_bucket is not None:
            samples = _run_padded_nuts_2d(
                self.matrix,
                self.grid,
                self.L,
                b_mat,
                prior=prior,
                pad_bucket=int(pad_bucket),
                num_warmup=num_warmup,
                num_samples=num_samples,
                target_accept_prob=target_accept_prob,
                dense_mass=dense_mass,
                max_tree_depth=max_tree_depth,
                seed=seed,
            )
        else:
            samples = _run_unpadded_nuts_2d(
                self.matrix,
                self.grid,
                self.L,
                b_mat,
                prior=prior,
                num_warmup=num_warmup,
                num_samples=num_samples,
                target_accept_prob=target_accept_prob,
                dense_mass=dense_mass,
                max_tree_depth=max_tree_depth,
                seed=seed,
            )
            # Each unpadded run compiles afresh for its star count and JAX never frees it.
            jax.clear_caches()

        self.samples = samples
        # Invalidate any previously computed clipped summary when re-running.
        self.clipped_samples = None
        print("Inference Complete.")
        return self.samples

    def _get_deviation_transform(self, prior: str) -> np.ndarray:
        """Return cached precomputed GMRF linear transform for ``prior``."""
        assert self.L is not None
        if prior == "gmrf":
            if self._B_raw is None:
                self._B_raw = build_gmrf_transform_2d(self.grid["shape"], self.L, project_null=False)
            return self._B_raw
        if self._B_proj is None:
            self._B_proj = build_gmrf_transform_2d(self.grid["shape"], self.L, project_null=True)
        return self._B_proj

    def clip_uncertainties(
        self,
        floor_fraction=0.01,
        abs_floor=1e-10,
        cell_correction=True,
        multinomial_floor=False,
    ):
        """Summarise the posterior per cell and apply uncertainty floors.

        The 2D version of :meth:`veldist.KinematicSolver.clip_uncertainties`;
        see that method for the reasoning behind the floors and why the marginal
        medians do not sum to 1. The only real difference is naming: the result is
        a proper-motion distribution rather than an LOSVD, so the keys are
        ``pdf_median`` / ``pdf_uncertainty``.

        A post-processing step: ``self.samples`` is not changed.

        - ``pdf_median`` is the **marginal median** of each cell's mass. These
          usually **sum to 0.85-0.95**, not 1, which is expected.
        - ``pdf_uncertainty`` is the **half-width** of the 68% credible
          interval, ``(p84 - p16) / 2``, used as a symmetric error bar.

        Both are **dimensionless probability mass per cell**, not divided by the
        cell area.

        A zero uncertainty in any cell reaches Dynamite's NNLS matrices as an
        ``econ`` zero and breaks weight solving in large orbit-library runs. The
        relative floor (``floor_fraction * max_uncertainty``) is the main
        protection; the absolute floor is a numerical backstop.

        Parameters
        ----------
        floor_fraction : float
            Relative floor, as a fraction of the largest per-cell half-width.
            Default 0.01.
        abs_floor : float
            Absolute floor, applied after the relative one. Default 1e-10.
        cell_correction : bool
            Default ``True``: apply :func:`veldist.veldist._cell_mass_correction`
            along both axes of every draw first, so the summary describes the
            truth's cell masses (what DYNAMITE compares against). ``False``
            summarises the raw fitted histogram.

        Returns
        -------
        None
            Sets ``self.clipped_samples`` to a dict with:

            - ``'pdf_median'``: per-cell marginal median, probability mass;
              shape (n_cells,), flat row-major.
            - ``'pdf_uncertainty'``: floored 68% half-width, probability mass;
              shape (n_cells,), flat row-major.
        """
        if self.samples is None:
            msg = "No posterior samples found. Call run() before clip_uncertainties()."
            raise ValueError(msg)

        # Work in probability-mass space throughout.
        # self.samples["intrinsic_pdf"] has shape (n_samples, K**2);
        # each row is a valid probability mass function (sums to 1).
        pdf_mass = np.asarray(self.samples["intrinsic_pdf"])

        # Sanity check: the MEAN of valid mass samples must also sum to ~1.
        mean_mass = np.mean(pdf_mass, axis=0)
        mean_sum = np.sum(mean_mass)
        if not np.isclose(mean_sum, 1.0, rtol=1e-3):
            msg = (
                f"Posterior mean PM distribution sums to {mean_sum:.6f}, expected ~1.0. "
                "Check that self.samples['intrinsic_pdf'] contains valid probability "
                "mass functions (each row should sum to 1)."
            )
            raise ValueError(msg)

        if cell_correction:
            pdf_mass = _cell_mass_correction(pdf_mass, self.grid["shape"])

        # Per-cell marginal statistics.
        median_mass = np.percentile(pdf_mass, 50, axis=0)
        p16 = np.percentile(pdf_mass, 16, axis=0)
        p84 = np.percentile(pdf_mass, 84, axis=0)

        # Half-width of 68% CI (used as symmetric +/-uncertainty in Dynamite).
        raw_half_width = (p84 - p16) / 2.0

        # Relative floor: a fraction of the widest half-CI in this map.
        rel_floor = floor_fraction * np.max(raw_half_width)

        clipped = np.maximum(raw_half_width, rel_floor)
        clipped = np.maximum(clipped, abs_floor)
        if multinomial_floor:
            if self.n_stars is None:
                msg = "multinomial_floor=True requires self.n_stars (call add_data() first)."
                raise ValueError(msg)
            clipped = apply_multinomial_floor(median_mass, clipped, self.n_stars)

        self.clipped_samples = {
            "pdf_median": median_mass,
            "pdf_uncertainty": clipped,
        }


# ==============================================================================
# NUTS Helpers (Exact B-Transform & Optional Padded-Bucket Cache)
# ==============================================================================

_PADDED_MCMC_CACHE: dict[tuple, MCMC] = {}


def _select_model_2d(prior: str):
    """Map prior name to its NumPyro 2D model function."""
    models = {
        "gmrf": model_2d,
        "gaussian_core": model_gaussian_core_2d,
        "gg_core": model_gg_core_2d,
    }
    return models[prior]


def _run_unpadded_nuts_2d(
    matrix: np.ndarray,
    grid: dict,
    L: np.ndarray,
    b_mat: np.ndarray,
    *,
    prior: str,
    num_warmup: int,
    num_samples: int,
    target_accept_prob: float,
    dense_mass: bool,
    max_tree_depth: int,
    seed: int,
) -> dict:
    """Run NUTS on an exact unpadded design matrix using precomputed ``b_mat``."""
    model_fn = _select_model_2d(prior)
    model_kwargs = {
        "matrix": jnp.asarray(matrix),
        "n_cells": grid["n_cells"],
        "L": jnp.asarray(L),
        "deviation_transform": jnp.asarray(b_mat),
    }
    if prior != "gmrf":
        model_kwargs["centers_2d"] = jnp.asarray(grid["centers_2d"])
        model_kwargs["shape"] = grid["shape"]

    nuts_kernel = NUTS(
        model_fn,
        target_accept_prob=target_accept_prob,
        dense_mass=dense_mass,
        max_tree_depth=max_tree_depth,
    )
    mcmc = MCMC(nuts_kernel, num_warmup=num_warmup, num_samples=num_samples)
    mcmc.run(jax.random.PRNGKey(int(seed)), **model_kwargs)
    return mcmc.get_samples()


def _pad_design_matrix_2d(matrix: np.ndarray, pad_bucket: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Zero-pad ``matrix`` to the next multiple of ``pad_bucket`` with a 0/1 mask."""
    if pad_bucket <= 0:
        msg = f"pad_bucket must be a positive integer; got {pad_bucket}."
        raise ValueError(msg)
    n_stars, n_cells = matrix.shape
    n_pad = int(((n_stars + pad_bucket - 1) // pad_bucket) * pad_bucket)
    m_pad = np.zeros((n_pad, n_cells), dtype=np.float32)
    m_pad[:n_stars] = np.clip(matrix, 1e-30, None).astype(np.float32)
    mask = np.zeros(n_pad, dtype=np.float64)
    mask[:n_stars] = 1.0
    return m_pad, mask, n_pad


def _run_padded_nuts_2d(
    matrix: np.ndarray,
    grid: dict,
    L: np.ndarray,
    b_mat: np.ndarray,
    *,
    prior: str,
    pad_bucket: int,
    num_warmup: int,
    num_samples: int,
    target_accept_prob: float,
    dense_mass: bool,
    max_tree_depth: int,
    seed: int,
) -> dict:
    """Run NUTS via a process-local cached MCMC compiled once per bucket size."""
    m_pad, mask, n_pad = _pad_design_matrix_2d(matrix, pad_bucket)
    shape = grid["shape"]
    n_cells = int(grid["n_cells"])
    c2d_bytes = np.ascontiguousarray(grid["centers_2d"], dtype=np.float64).tobytes()
    b_bytes = np.ascontiguousarray(b_mat, dtype=np.float64).tobytes()
    cache_key = (
        prior,
        shape,
        n_pad,
        int(num_warmup),
        int(num_samples),
        float(target_accept_prob),
        bool(dense_mass),
        int(max_tree_depth),
        hashlib.sha256(c2d_bytes + b_bytes).hexdigest(),
    )
    mcmc = _PADDED_MCMC_CACHE.get(cache_key)
    if mcmc is None:
        model_fn = _select_model_2d(prior)
        l_jax = jnp.asarray(L)
        b_jax = jnp.asarray(b_mat)
        c2d_jax = jnp.asarray(grid["centers_2d"])

        def _bound_model(mat: jnp.ndarray, msk: jnp.ndarray) -> None:
            if prior == "gmrf":
                model_fn(mat, n_cells, l_jax, mask=msk, deviation_transform=b_jax)
            else:
                model_fn(mat, n_cells, l_jax, c2d_jax, shape, mask=msk, deviation_transform=b_jax)

        kernel = NUTS(
            _bound_model,
            target_accept_prob=target_accept_prob,
            dense_mass=dense_mass,
            max_tree_depth=max_tree_depth,
        )
        mcmc = MCMC(
            kernel,
            num_warmup=num_warmup,
            num_samples=num_samples,
            progress_bar=False,
            jit_model_args=True,
        )
        _PADDED_MCMC_CACHE[cache_key] = mcmc

    mcmc.run(jax.random.PRNGKey(int(seed)), mat=jnp.asarray(m_pad), msk=jnp.asarray(mask))
    return mcmc.get_samples()


# ==============================================================================
# Batch API
# ==============================================================================


def _array_stats(x):
    """Small numeric summary of an array for failure logs.

    Returns plain Python floats and ints so the result is always JSON-
    serialisable, whatever the input dtype.
    """
    x = np.asarray(x)
    if x.size == 0:
        return {"n": 0}
    return {
        "n": int(x.size),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "n_nan": int(np.sum(~np.isfinite(x))),
    }


def _fit_one_bin_2d(
    i,
    pm1,
    pm2,
    cov,
    grid_kwargs,
    run_kwargs,
    seed,
    min_stars,
    failure_log_path=None,
    thin=10,
    multinomial_floor=False,
):
    """Fit one bin. Defined at module level, not as a closure, so that it can be
    pickled for ``ProcessPoolExecutor`` (see ``n_jobs`` in
    :func:`fit_all_bins_2d`).

    If the MCMC fit raises (for example NumPyro's "Cannot find valid initial
    parameters", seen on real HST data on 2026-08-06), the error is caught,
    logged with enough context to investigate later, and the bin is returned
    as ``None``, instead of the exception killing every other bin of a
    multi-hour run. Skipping a bin below ``min_stars`` is normal and is not
    logged as a failure.

    Returns
    -------
    (int, KinematicSolver2D or None, bool)
        The bin index; the fitted solver, or ``None`` if the bin was skipped
        (fewer than ``min_stars`` stars, before or after off-grid stars are
        dropped) or the fit raised; and ``True`` for the ``min_stars`` skips.
    """
    if len(pm1) < min_stars:
        warnings.warn(
            f"Bin {i} has only {len(pm1)} star(s) (minimum is {min_stars}). "
            "Skipping. This bin will appear as None in the output list and "
            "should be masked in the Dynamite input files.",
            stacklevel=2,
        )
        return i, None, True

    solver = KinematicSolver2D()
    try:
        solver.setup_grid(**grid_kwargs)
        with contextlib.redirect_stdout(io.StringIO()):
            solver.add_data(pm1=pm1, pm2=pm2, cov=cov)
        # add_data drops off-grid stars, so re-check the count it kept.
        if solver.n_stars < min_stars:
            warnings.warn(
                f"Bin {i} keeps only {solver.n_stars} star(s) on the grid "
                f"(minimum is {min_stars}). Skipping.",
                stacklevel=2,
            )
            return i, None, True
        with contextlib.redirect_stdout(io.StringIO()):
            solver.run(seed=seed, **run_kwargs)
        solver.clip_uncertainties(multinomial_floor=multinomial_floor)
    except Exception as exc:  # noqa: BLE001 -- intentionally broad: any failure here must not kill the whole run
        failure = {
            "bin": i,
            "seed": seed,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
            "pm1_stats": _array_stats(pm1),
            "pm2_stats": _array_stats(pm2),
            "cov00_stats": _array_stats(cov[:, 0, 0]),
            "cov11_stats": _array_stats(cov[:, 1, 1]),
            "cov01_stats": _array_stats(cov[:, 0, 1]),
            "grid_kwargs": {k: (list(v) if isinstance(v, tuple) else v) for k, v in grid_kwargs.items()},
        }
        _log_bin_failure(failure_log_path, failure)
        warnings.warn(
            f"Bin {i} ({len(pm1)} stars) failed during the MCMC fit: "
            f"{type(exc).__name__}: {exc}. Skipping -- this bin will appear "
            "as None in the output list and should be masked in the "
            "Dynamite input files. Full diagnostics "
            + (f"logged to {failure_log_path}." if failure_log_path else "were NOT logged to disk (failure_log_path=None)."),
            stacklevel=2,
        )
        return i, None, False

    # ponytail: shrink the solver before it crosses the process boundary and
    # lands in fit_all_bins_2d's list. clip_uncertainties() above already ran
    # on the FULL draws, so nothing written to DYNAMITE changes.
    #
    # Why this is here and not in the caller: on the largest production set
    # (HST, 1415 bins, K=23 -> 529 cells, num_samples=3000) the untouched
    # solvers are ~26 MB each -- 36 GB in the returned list, which is the
    # whole machine. Post-hoc cleanup in a notebook is too late; peak RAM is
    # hit inside this function's callers.
    #
    #   samples["x"]  dropped outright: intrinsic_pdf is a deterministic
    #                 softmax of it (model_gaussian_core_2d), so x carries no
    #                 information the pdf does not.
    #   intrinsic_pdf thinned 10x and cast to float32: 12.7 MB -> 0.63 MB.
    #                 NUTS here runs ~31 leapfrog steps/sample, so draws are
    #                 already near-independent; 300 of 3000 against a measured
    #                 ESS of 830-1290 loses ESS, not correctness. float32 gives
    #                 ~1e-7 relative precision on values summing to 1.
    #
    # Set thin=1 to keep every draw (still float32 and still x-free).
    if thin and solver.samples is not None:
        solver.samples = {
            "intrinsic_pdf": np.asarray(solver.samples["intrinsic_pdf"][::thin], dtype=np.float32)
        }
    solver.matrix = None
    solver.Q = None
    solver.Q_reg = None
    solver.L = None
    solver._B_proj = None
    solver._B_raw = None

    return i, solver, False


def fit_all_bins_2d(
    bin_data_list,
    grid_kwargs,
    run_kwargs=None,
    min_stars=10,
    show_progress=True,
    n_jobs=1,
    failure_log_path="fit_all_bins_2d_failures.jsonl",
    thin=10,
    checkpoint_dir=None,
    multinomial_floor=False,
    pad_bucket=None,
):
    """Run the full inference pipeline on a list of spatial (Voronoi) bins.

    The 2D counterpart of :func:`veldist.fit_all_bins`. For each bin it runs
    ``setup_grid``, ``add_data``, ``run`` and ``clip_uncertainties``, and
    returns the fitted :class:`KinematicSolver2D` objects ready for the
    Dynamite writer. Bins with too few stars are returned as ``None`` so the
    writer can mask them.

    There is no ``match_grid`` option as in 1D, and there will not be one.
    Dynamite's 2D ``.npz`` format has a single ``vxrange``/``vyrange`` for the
    whole map, so a per-bin grid would have nowhere to go; every bin uses the
    shared ``grid_kwargs``.

    Bin ``i`` is seeded with ``base_seed + i`` so the chains of different bins
    are independent.

    Parameters
    ----------
    bin_data_list : list of dict
        One dict per Voronoi bin, with keys:

        - ``'pm1'``, ``'pm2'``: observed proper-motion components.
        - ``'cov'``: per-star 2x2 measurement covariance matrices.

        Other keys (spatial metadata, say) are ignored here; pass them to the
        output writer separately.
    grid_kwargs : dict
        Arguments for :meth:`KinematicSolver2D.setup_grid` (``center``,
        ``width``, ``n_bins``, ...), shared by all bins.
    run_kwargs : dict, optional
        Arguments for :meth:`KinematicSolver2D.run` (``num_warmup``,
        ``num_samples``, ``gpu``, ``prior``, ...). A ``seed`` here is the base
        seed; bin ``i`` gets ``seed + i``. Default ``{}``, i.e. ``run``'s
        defaults.
    min_stars : int
        Minimum number of stars needed to fit a bin. Smaller bins are skipped
        with a warning. Default 10.
    show_progress : bool
        Show one ``tqdm`` bar over bins. Default ``True``. This controls only
        the outer bar: ``KinematicSolver2D.run`` has no ``progress_bar``
        argument, and NumPyro's per-chain bars are always suppressed inside
        ``_fit_one_bin_2d``.
    n_jobs : int
        Number of bins to fit at once in a ``ProcessPoolExecutor``. Default 1
        (one after another). This parallelises over bins, **not** over chains
        within a bin. Workers are started with ``spawn``, not ``fork``,
        because JAX is not fork-safe once its backend is running. Each worker
        therefore compiles its own copy of every star-count shape it meets, so
        total compile work can exceed the sequential case, but it happens in
        parallel and wall time still drops. Reserving host devices in the
        parent process (for chain-level parallelism) has no effect on the
        workers, which start with a fresh JAX backend.
    failure_log_path : str or path-like or None
        File to which per-bin failure diagnostics are appended as JSON lines
        when a fit raises: bin index, seed, exception type, message and
        traceback, summary statistics of ``pm1``, ``pm2`` and the covariance,
        and ``grid_kwargs``. The failed bin is skipped rather than stopping a
        run that may take hours; on real HST data (2026-08-06), one bad bin
        raising "Cannot find valid initial parameters" killed an otherwise
        healthy run of about 1400 bins. Default
        ``'fit_all_bins_2d_failures.jsonl'`` in the working directory; ``None``
        disables the file (a warning is issued either way). Several workers can
        share the path, since each record is written with a single
        open-write-close.
    thin : int
        On each returned solver, keep every ``thin``-th draw of
        ``intrinsic_pdf`` as float32 and drop the latent ``x`` draws.
        Default 10. ``clip_uncertainties`` runs on the full draws first, so the
        Dynamite output is unaffected; this only limits the memory used by the
        returned list (see :func:`_fit_one_bin_2d`). ``thin=1`` keeps every
        draw, and ``thin=0`` leaves ``samples`` untouched.
    checkpoint_dir : str or path-like or None
        If set, each finished bin is saved there as ``bin_{i}.pkl`` as soon as
        it completes, and a re-run with the same directory loads those bins
        instead of fitting them again, so a run killed after hours (memory,
        sleep, a crash) resumes where it stopped. Failed bins are not saved,
        so they are retried. Each file records the bin's data and the
        settings; a mismatch raises, so use a fresh directory for a new
        configuration. Default ``None`` (no checkpoints).

    Returns
    -------
    solvers : list
        One entry per input bin: a fitted :class:`KinematicSolver2D` (with
        ``samples`` and ``clipped_samples`` set), or ``None`` for a skipped
        bin (too few stars, or a failed fit; check ``failure_log_path`` to
        tell which).
    """
    if run_kwargs is None:
        run_kwargs = {}

    # Extract the base seed so we can derive per-bin seeds.
    run_kwargs = dict(run_kwargs)
    base_seed = run_kwargs.pop("seed", 5567)
    if pad_bucket is not None:
        run_kwargs.setdefault("pad_bucket", int(pad_bucket))

    # Fresh log per call -- stale failures from a previous, now-superseded
    # run of this function (e.g. before a crash) would otherwise mix in
    # and misattribute which run a given bin's failure came from.
    if failure_log_path is not None:
        Path(failure_log_path).write_text("")

    n_total = len(bin_data_list)
    solvers = [None] * n_total
    below_min = [False] * n_total

    ckpt = None if checkpoint_dir is None else Path(checkpoint_dir)
    if ckpt is not None:
        ckpt.mkdir(parents=True, exist_ok=True)

    def _key(i, bin_data):
        h = hashlib.sha256()
        for name in ("pm1", "pm2", "cov"):
            h.update(np.ascontiguousarray(bin_data[name], dtype=float).tobytes())
        parts = (grid_kwargs, sorted(run_kwargs.items()), base_seed + i, min_stars, thin, h.hexdigest())
        if multinomial_floor:
            parts = (*parts, ("multinomial_floor", True))
        return repr(parts)

    def _store(i, solver, skipped):
        solvers[i], below_min[i] = solver, skipped
        if ckpt is not None and keys is not None and (solver is not None or skipped):  # failures are retried on resume
            tmp = ckpt / f"bin_{i}.pkl.tmp"
            with tmp.open("wb") as f:
                pickle.dump({"key": keys[i], "solver": solver, "skipped": skipped}, f)
            os.replace(tmp, ckpt / f"bin_{i}.pkl")  # atomic: a kill mid-write leaves no half file

    keys = [_key(i, b) for i, b in enumerate(bin_data_list)] if ckpt is not None else None
    todo = []
    for i in range(n_total):
        path = None if ckpt is None else ckpt / f"bin_{i}.pkl"
        if path is not None and keys is not None and path.exists():
            with path.open("rb") as f:
                rec = pickle.load(f)
            if rec["key"] != keys[i]:
                msg = (f"{path} was written for different data or settings; "
                       "use a fresh checkpoint_dir for a new configuration.")
                raise ValueError(msg)
            solvers[i], below_min[i] = rec["solver"], rec["skipped"]
        else:
            todo.append(i)
    if ckpt is not None and len(todo) < n_total:
        print(f"Resuming: {n_total - len(todo)}/{n_total} bins loaded from {ckpt}.")

    if n_jobs == 1:
        bin_iter = todo
        if show_progress:
            from tqdm.auto import tqdm

            bin_iter = tqdm(bin_iter, total=len(todo), desc="Fitting bins", unit="bin")

        for i in bin_iter:
            if not show_progress:
                print(f"Fitting bin {i + 1}/{n_total}...")
            bin_data = bin_data_list[i]
            _, solver, skipped = _fit_one_bin_2d(
                i,
                np.asarray(bin_data["pm1"]),
                np.asarray(bin_data["pm2"]),
                np.asarray(bin_data["cov"]),
                grid_kwargs,
                run_kwargs,
                base_seed + i,
                min_stars,
                failure_log_path,
                thin,
                multinomial_floor,
            )
            _store(i, solver, skipped)
    elif todo:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx) as executor:
            futures = {
                executor.submit(
                    _fit_one_bin_2d,
                    i,
                    np.asarray(bin_data_list[i]["pm1"]),
                    np.asarray(bin_data_list[i]["pm2"]),
                    np.asarray(bin_data_list[i]["cov"]),
                    grid_kwargs,
                    run_kwargs,
                    base_seed + i,
                    min_stars,
                    failure_log_path,
                    thin,
                    multinomial_floor,
                ): i
                for i in todo
            }
            completed = as_completed(futures)
            if show_progress:
                from tqdm.auto import tqdm

                completed = tqdm(completed, total=len(todo), desc="Fitting bins", unit="bin")
            for future in completed:
                i = futures[future]
                try:
                    _store(i, *future.result()[1:])
                except Exception as exc:  # noqa: BLE001 -- e.g. a worker killed for memory (BrokenProcessPool)
                    _log_bin_failure(
                        failure_log_path,
                        {"bin": i, "seed": base_seed + i, "error_type": type(exc).__name__, "error_message": str(exc)},
                    )
                    warnings.warn(f"Bin {i} lost: worker failed with {type(exc).__name__}: {exc}.", stacklevel=2)

    n_solved = sum(s is not None for s in solvers)
    n_below_min_stars = sum(below_min)
    n_failed = n_total - n_solved - n_below_min_stars
    summary = f"Done. {n_solved}/{n_total} bins solved"
    if n_below_min_stars:
        summary += f", {n_below_min_stars} below min_stars"
    if n_failed:
        summary += f", {n_failed} failed during fitting"
        if failure_log_path is not None:
            summary += f" (see {failure_log_path})"
    print(summary + ".")

    return solvers
