# file src/veldist/veldist.py
"""Bayesian Matrix-Based Kinematic Deconvolution
=============================================

Infers the intrinsic line-of-sight velocity distribution (LOSVD) from
discrete stellar velocities with individual measurement errors. The data
enter through a design matrix computed once up front; the LOSVD is a
histogram with a smoothness prior whose strength is inferred.

Precision: this module runs in JAX's default float32, but importing
:mod:`veldist.veldist2d` (or kinutils) turns on ``jax_enable_x64`` for the
whole process, after which 1D fits run in float64 (about 2x memory, slower).
Only precision and cost change, and which one you get depends on import order.
"""

import contextlib
import io
import json
import traceback
import warnings
from functools import cache
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
import matplotlib.pyplot as plt


__all__ = [
    "KinematicSolver",
    "precompute_design_matrix",
    "generate_smooth_curve",
    "generate_gaussian_core_curve",
    "generate_gg_core_curve",
    "apply_multinomial_floor",
    "model",
    "model_gaussian_core",
    "model_gg_core",
    "fit_all_bins",
    "write_dynamite_kinematics",
    "set_host_devices",
]

#: Weakly informative Normal(0, scale^2) prior scale on log(beta) in the
#: 1D generalized-Gaussian core (``prior="gg_core"``). Centered at beta = 1
#: (exact 1D Gaussian), matching the 2D solver.
GG_LOG_BETA_PRIOR_SCALE = 0.5

#: Clipping bounds on log(beta) keeping gammaln well conditioned
#: (beta in [0.30, 4.05], spanning 1D kurtosis K in [1.91, 14.5]).
GG_LOG_BETA_CLIP = (-1.2, 1.4)

#: Tiny radial softening inside (kappa_1d(beta) * d^2 + eps)^beta so gradients
#: at d = 0 remain C^infty for all beta > 0. Cancels identically in softmax at beta = 1.
GG_CORE_EPS = 1e-4

# Penalised-complexity prior rate for the Gaussian-core deviation scale.
# After Sorbye-Rue standardisation sigma3 is the typical log-density departure
# from a Gaussian LOSVD, so sigma3 = 1 means a departure of a factor ~e at
# typical velocities; this rate puts P(sigma3 > 1) = exp(-0.35) = 0.70.
#
# This is the loosest rate measured, and it is the right one *provided the
# sampler is configured for the funnel*, see ``target_accept_prob`` in
# KinematicSolver.run, which defaults to 0.95 for exactly this reason. At the
# NumPyro default of 0.8 this rate fails SBC (17% of simulations, all low ESS);
# at 0.95 it passes (1/100). Tightening the prior was an alternative way to
# make SBC pass, by removing the difficult geometry, but that also removes
# the shape information the geometry carries. Fixing the sampler is strictly
# better, and costs only about 2x wall time.
#
# Do NOT tighten this on the strength of moment coverage. Moments are lossy and
# hide the cost. What tightening costs, measured:
#
#   rate   per-bin coverage (informative bins, nominal 0.68)   h3/h4 coverage
#          gaussian  skew_normal_h3  student_t_h4             mean   above 0.30
#   0.35     0.724       0.710          0.709                 0.603     7/8
#   1.0      0.730       0.680          0.687                 0.570     7/8
#   5.0      0.716       0.609          0.646                 0.393     5/8
#   10.0       --          --             --                  0.312     2/8
#
# The 0.35 row is measured at the shipped target_accept_prob=0.95; the others
# at NumPyro's 0.8, which is the only setting at which they pass SBC at all.
#
# Every moment metric (coverage, efficiency, bias on v_mean and sigma) is flat
# across this whole range, which is why the cost went unnoticed for so long.
SIGMA3_RATE = 0.35  # Exp(0.35), see docs/superpowers/specs/2026-08-03-regularisation-decision.md

# NUTS target acceptance rate, which sets the adapted step size. Higher than
# NumPyro's 0.8 because sigma3 sits in a funnel; see KinematicSolver.run.
# Exported as a constant so that anything constructing its own NUTS kernel
# (notably the SBC harness in tests/test_calibration.py) validates the sampler
# configuration we actually ship. A calibration test that builds its own kernel
# at NumPyro's default is measuring something we do not run.
TARGET_ACCEPT_PROB = 0.95

# Adapt a full mass matrix, not NumPyro's default diagonal. The d3 components
# are correlated through the cumulative sum and the null-space projection, and
# a diagonal matrix cannot represent that. Measured (skew_normal_h3, 37 bins,
# 150 stars, 4 chains): min ESS on intrinsic_pdf 119 -> 1188, max r_hat
# 1.0161 -> 1.0015, in *less* wall time.
DENSE_MASS = True

# Multiple chains are the only way to get r_hat, and r_hat is what catches a
# chain settling into the wrong mode, a live risk when a bimodal LOSVD is one
# of the shapes we expect. With the diagonal mass matrix and a single chain,
# max r_hat was 1.0161 (above the usual 1.01 threshold) and nothing could see
# it. Sequential on a single-device CPU; numpyro.set_host_device_count(4) makes
# them parallel.
NUM_CHAINS = 4


def set_host_devices(ncpu=NUM_CHAINS):
    """Make ``ncpu`` CPU devices visible to JAX so that chains run in parallel.

    **Call this before any other JAX work**, ideally straight after importing
    veldist. It sets an XLA flag that JAX reads only when it starts its
    backend. After any array operation has run, including the design-matrix
    construction in :meth:`KinematicSolver.add_data`, the call silently does
    nothing.

    Without it, ``num_chains=4`` still gives the same results, but the chains
    run one after another and take about four times as long.

    Returns the number of devices available afterwards.
    """
    # Set unconditionally, and do NOT guard on jax.local_device_count() first:
    # querying the device count is itself enough to initialise the backend,
    # which would make this call a no-op. (That bug was written, measured, and
    # removed; do not reintroduce the guard.)
    numpyro.set_host_device_count(ncpu)
    return jax.local_device_count()


# ==============================================================================
# Design Matrix
# ==============================================================================


def precompute_design_matrix(obs_val, obs_err, bin_centers, bin_width=None):
    """Compute the design matrix M for 1D LOSVD inference.

    Each entry is the probability of a star's observed velocity given that its
    true velocity lies in a given bin, i.e. the star's Gaussian error kernel
    integrated over that bin. Computing this once turns the deconvolution into
    a single matrix-vector product per likelihood evaluation.

    Parameters
    ----------
    obs_val : array-like (N,)
        Observed velocities of individual stars.
    obs_err : array-like (N,)
        Measurement error (standard deviation) of each star.
    bin_centers : array-like (K,)
        Centres of the velocity bins.
    bin_width : float, optional
        Bin width. If None, it is inferred from the centres.

    Returns
    -------
    M : jnp.ndarray (N, K)
        ``M[i, j] = P(star i's observed velocity | true velocity in bin j)``.
    """
    # Reshape for broadcasting: (N, 1)
    y = jnp.array(obs_val)[:, None]
    sig = jnp.array(obs_err)[:, None]

    if bin_width is None:
        bin_width = bin_centers[1] - bin_centers[0]

    # Define bin edges (K+1 edges for K bins)
    edges = jnp.concatenate([bin_centers - bin_width / 2, jnp.array([bin_centers[-1] + bin_width / 2])])

    # --- Box Integration ---
    # Instead of evaluating a Gaussian PDF at the bin center, we integrate
    # the Gaussian over the full width of the bin.
    # This prevents aliasing when error < bin_width.

    # Calculate Z-scores at every bin edge
    # Broadcasting: (1, K+1) - (N, 1) -> (N, K+1)
    z = (edges[None, :] - y) / (sig * jnp.sqrt(2))

    # Error Function (CDF of Gaussian)
    cdf_values = 0.5 * (1 + jsp.erf(z))

    # The probability mass in Bin j is CDF(Right Edge) - CDF(Left Edge)
    prob_matrix = jnp.diff(cdf_values, axis=1)

    # Numerical stability. Two distinct hazards, and a small additive epsilon
    # only covers the second one:
    #
    # 1. For a bin many sigma from a star, both edge CDFs round to the same
    #    float and their difference suffers catastrophic cancellation, landing
    #    slightly *negative*, measured as low as -9e-8 in float32. A negative
    #    entry propagates into `matrix @ intrinsic_pdf`, and `log` of a
    #    non-positive number is NaN, which kills NUTS at initialisation. This
    #    caused ~13% of SBC simulations to fail with a bare
    #    "Unit distribution got invalid log_factor parameter", independent of
    #    the prior. Clipping is what fixes it; `+ 1e-30` is 22 orders of
    #    magnitude too small to repair a -9e-8 error.
    # 2. A bin that legitimately holds no mass gives exactly 0, and log(0) is
    #    -inf. The floor covers this too.
    #
    # The floor is tiny relative to any physically meaningful probability, so
    # it does not distort the likelihood; it only keeps it finite.
    return jnp.clip(prob_matrix, 1e-30, None)


def _drop_off_grid_stars(matrix, min_mass=1e-3):
    """Drop design-matrix rows with less than ``min_mass`` on the grid, with a warning.

    Such a star constrains nothing, but it still counts towards ``n_stars``
    (and so ``bin_flux``), and in 2D a row of floors can make the likelihood
    non-finite and kill the whole bin.
    """
    keep = matrix.sum(axis=1) >= min_mass
    if not np.all(keep):
        warnings.warn(
            f"Dropping {np.sum(~keep)} of {len(keep)} star(s) with < {min_mass:g} "
            "of their error kernel on the grid; widen the grid to keep them.",
            stacklevel=3,
        )
    if not np.any(keep):
        msg = "No star has its error kernel on the grid."
        raise ValueError(msg)
    return matrix[keep]


# ==============================================================================
# Smoothness Prior
# ==============================================================================


def generate_smooth_curve(N_bins, smoothness_sigma, bin_width=1.0):
    """Draw a latent log-density curve from an intrinsic RW1 (random-walk) prior.

    The prior treats every bin the same way. A plain cumulative sum would fix
    ``curve[0] = 0``, so the variance would grow from one edge of the grid to
    the other; because the curve then goes through a softmax, that asymmetry
    would bias the shape of the LOSVD toward one edge. Subtracting the mean
    removes the pinned bin, and ``Var(curve[k])`` becomes symmetric in ``k``
    (checked numerically) instead of growing as ``k * sigma^2``.

    The construction is generative. Every random quantity is a
    ``numpyro.sample`` site and the curve is a deterministic function of
    them::

        sigma_step = smoothness_sigma * sqrt(bin_width)
        step[i] ~ Normal(0, sigma_step),  i = 1 .. N_bins - 1
        raw = concat([0], cumsum(step))              # pinned at bin 0
        curve = raw - mean(raw)                       # remove the pin

    Do **not** replace this with a ``numpyro.factor`` penalty on an
    unconstrained base measure. NUTS would still see the right density, but
    ``numpyro.infer.Predictive`` only simulates through ``sample`` sites, so
    prior-predictive draws would come from the wrong distribution. Simulation-
    based calibration (``tests/test_calibration.py``) caught exactly this bug
    during development. With the construction above, the distribution of
    ``step`` is the prior, so NUTS and ``Predictive`` always agree.

    ``smoothness_sigma`` is a physical scale, independent of grid resolution.
    The per-bin step is ``smoothness_sigma * sqrt(bin_width)``, the usual
    Brownian scaling: covering the same velocity range in twice as many steps
    shrinks each step by ``sqrt(0.5)``, not ``0.5``. Without this, refining the
    grid would quietly change what the prior means.

    Parameters
    ----------
    N_bins : int
        Number of velocity bins.
    smoothness_sigma : float
        Physical smoothness scale. Small values give stiff, smooth curves;
        large values give flexible, jagged ones.
    bin_width : float
        Width of one velocity bin, used to turn ``smoothness_sigma`` into the
        per-bin step. Default 1.0, i.e. no rescaling (the original per-bin
        convention, for callers who do not use physical units).

    Returns
    -------
    curve : jnp.ndarray (N_bins,)
        Latent log-density curve.
    """
    sigma_step = smoothness_sigma * jnp.sqrt(bin_width)

    steps = numpyro.sample("steps", dist.Normal(0.0, sigma_step).expand([N_bins - 1]).to_event(1))
    raw = jnp.concatenate([jnp.zeros(1), jnp.cumsum(steps)])
    curve = raw - jnp.mean(raw)

    return curve


@cache
def _rw_deviation_scale(n_bins, order=3):
    """Sørbye-Rue scaling constant for the constrained RW-k deviation.

    Returns the factor that makes the generalised variance (the geometric mean
    of the per-bin marginal variances) of the projected k-fold integrated
    random walk equal to 1. ``sigma3`` then means "typical log-density
    departure from the null space" at any grid resolution (Sørbye & Rue 2014,
    Spatial Statistics 8, 39; the same as ``scale.model=TRUE`` in R-INLA).

    ``order`` sets the null space, which is the part the prior does not shrink:

    - order 3: null space {1, u, u^2}, i.e. quadratic log-densities. Gaussians
      are unpenalised, so v and sigma are free, while h3 and h4 are shrunk as
      the first shapes outside the null space.
    - order 4 adds u^3, and order 5 adds u^4.

    Raising the order does **not** free the matching moments of the PDF. The
    null space belongs to the log-density, and the softmax separates the two:
    measured h3 retention is about 0.13-0.16 for orders 3 to 5 (2026-08-03
    validation campaign). Orders 4 and 5 remain only because supporting them
    costs nothing.

    Depends only on ``n_bins`` and ``order``. It is cached because it needs an
    O(n^3) QR and matrix product and runs at JAX trace time, where the result
    is folded into the compiled model as a constant.
    """
    # Computed on a uniform index grid. The caller projects on physical bin
    # centres instead, which spans the same polynomial space, and so gives
    # the same projection, as long as the grid is uniformly spaced, which
    # setup_grid guarantees.
    idx = np.arange(n_bins, dtype=float)
    u = (idx - idx.mean()) / (n_bins - 1)
    basis = np.stack([u**k for k in range(order)], axis=1)
    q, _ = np.linalg.qr(basis)
    proj = np.eye(n_bins) - q @ q.T
    lo = np.tril(np.ones((n_bins, n_bins)))
    a = np.linalg.matrix_power(lo, order)  # k-fold cumulative-sum operator
    var = np.clip(np.diag(proj @ (a @ a.T) @ proj.T), 1e-300, None)
    return float(1.0 / np.sqrt(np.exp(np.mean(np.log(var)))))


@cache
def _null_space_basis(n_bins, order=3):
    """Orthonormal basis of the RW-k null space: polynomials of degree < k.

    Plain NumPy, cached. An earlier version built the basis and its QR in JAX
    inside the model. That looks like a cost paid on every leapfrog step but
    is not: ``centers`` reaches the traced graph as a concrete array, so XLA
    folds the whole QR at compile time. At 37 bins, 150 stars and 4 chains the
    two versions time the same within noise (1.32 s vs 1.44 s, best of three).
    The move to NumPy is for clarity, not speed; do not cite it as a
    performance fix.

    The basis uses a Legendre recurrence instead of raw monomials, for better
    conditioning, and bin indices instead of physical bin centres. Neither
    changes the projector, which depends only on the subspace, and on a uniform
    grid index and velocity differ by an affine map (checked equal to 1e-16 for
    20-60 bins and orders 3-5). ``setup_grid`` only makes uniform grids.
    Cached for the same reason as :func:`_rw_deviation_scale`.
    """
    idx = np.arange(n_bins, dtype=float)
    u = (idx - idx.mean()) / (n_bins - 1)
    x = 2.0 * u / np.max(np.abs(u))
    cols = [np.ones_like(x)]
    if order > 1:
        cols.append(x)
    for k in range(1, order - 1):
        cols.append(((2 * k + 1) * x * cols[k] - k * cols[k - 1]) / (k + 1))
    q, _ = np.linalg.qr(np.stack(cols[:order], axis=1))
    return q


def _gg_second_moment_scale_1d(beta: jnp.ndarray) -> jnp.ndarray:
    """Exact 1D radial scale ``kappa_1d(beta)`` so ``E[d^2] = 1`` for all ``beta > 0``.

    For ``p(d) propto exp(-0.5 * (kappa * d^2)^beta)`` on ``(-inf, +inf)``,
    ``E[d^2] = (2^(1/beta) / kappa) * Gamma(3/(2*beta)) / Gamma(1/(2*beta))``.
    Setting ``kappa_1d(beta) = 2^(1/beta) * Gamma(3/(2*beta)) / Gamma(1/(2*beta))``
    gives ``E[d^2] = 1`` identically (with ``kappa_1d(1) = 1``), keeping ``s0``
    orthogonally decoupled from ``beta``.
    """
    inv_b = 1.0 / beta
    return jnp.exp(inv_b * jnp.log(2.0) + jsp.gammaln(1.5 * inv_b) - jsp.gammaln(0.5 * inv_b))


def _core_bin_log_mass_1d(
    centers: jnp.ndarray,
    bin_width: float,
    v0: jnp.ndarray,
    s0: jnp.ndarray,
    beta: jnp.ndarray | None = None,
    eps: float = GG_CORE_EPS,
) -> jnp.ndarray:
    """2-point Gauss-Legendre bin log-mass for 1D Gaussian or generalized-Gaussian cores."""
    s0_c = jnp.clip(s0, 1e-3)
    nodes = jnp.asarray([-1.0 / jnp.sqrt(3.0), 1.0 / jnp.sqrt(3.0)])
    offs = 0.5 * bin_width * nodes
    d = (centers[None, :] + offs[:, None] - v0) / s0_c
    if beta is None:
        return jsp.logsumexp(-0.5 * d**2, axis=0)
    kap = _gg_second_moment_scale_1d(beta)
    return jsp.logsumexp(-0.5 * jnp.power(kap * d**2 + eps, beta), axis=0)


def _sample_rw_deviation_1d(N_bins: int, rw_order: int = 3) -> jnp.ndarray:
    """Sample the Sørbye-Rue scaled, null-space-projected RW deviation curve."""
    sigma3 = jnp.asarray(numpyro.sample("sigma3", dist.Exponential(SIGMA3_RATE))) * _rw_deviation_scale(
        N_bins, rw_order
    )
    d3 = jnp.asarray(numpyro.sample("d3", dist.Normal(0.0, 1.0).expand([N_bins]).to_event(1)))
    w = d3 * sigma3
    for _ in range(rw_order):
        w = jnp.cumsum(w)
    q = jnp.asarray(_null_space_basis(N_bins, rw_order))
    return w - q @ (q.T @ w)


def generate_gaussian_core_curve(N_bins, centers, bin_width=1.0, rw_order=3):
    """Draw a latent log-density curve whose smoothness prior leaves Gaussians
    unpenalised.

    This is a discrete, generative version of the Silverman (1982) roughness
    penalty used by Merritt (1997, AJ, 114, 228)::

        P(N) = integral [ d^3/dV^3 log N(V) ]^2 dV

    A Gaussian's log-density is quadratic in velocity, so its third derivative
    and the penalty are both zero. With infinite smoothing, the prior therefore
    gives a Gaussian with the data's own mean and dispersion, instead of the
    uniform distribution that :func:`generate_smooth_curve` tends to.

    That is the reason this prior exists. With a flat null space, wherever the
    data are uninformative the posterior spreads mass out to the grid edges.
    Kurtosis weights deviations by the fourth power, so a bin at 5 sigma counts
    about 625 times as much as one at 1 sigma; a little misplaced edge mass
    gives a large positive kurtosis bias, and, because the grid is wider than
    the distribution, a positive dispersion bias that grows with the number of
    bins.

    The curve is a free core plus a penalised deviation::

        core  = log(mass of N(v0, s0^2) in each bin)       # unpenalised
        w     = cumsum(cumsum(cumsum(d3 * sigma3)))       # triple-integrated RW
        dev   = w - Q (Q^T w),  Q = orth basis of {1, u, u^2}
        curve = core + dev

    ``v0`` and ``s0`` are the Gaussian's location and width and carry no
    smoothness penalty. ``dev`` is projected away from the quadratics so it
    cannot imitate the core; without the projection the two trade off freely,
    ``v0`` and ``s0`` cannot be identified, and NUTS diverges. The projection
    uses the scaled coordinate ``u = (v - mean(v)) / (max(v) - min(v))``,
    because a QR of the raw ``[1, v, v^2]`` is badly conditioned when
    velocities are in the hundreds.

    As in :func:`generate_smooth_curve`, every random quantity is a
    ``numpyro.sample`` site, never a ``numpyro.factor``. A factor is invisible
    to ``numpyro.infer.Predictive``, so the model would look right under NUTS
    while prior-predictive draws and SBC used the wrong prior. This bug has
    already happened once in this code; do not bring it back.

    ``d3`` is drawn as a standard normal and then multiplied by ``sigma3`` (a
    non-centred parameterisation). Drawing it from ``Normal(0, sigma3)``
    directly would create Neal's funnel and cause divergences.

    The deviation is scaled so that its generalised variance (the geometric
    mean of the per-bin marginal variances) is exactly 1 (see
    :func:`_rw_deviation_scale`). This is the standard Sørbye & Rue (2014)
    treatment of intrinsic GMRFs, and it makes ``sigma3`` the typical
    log-density departure from a Gaussian, whatever the grid resolution.

    An earlier version multiplied by ``(bin_width / span) ** 2.5`` instead.
    That exponent does remove the resolution dependence (the deviation scale
    drifts only about 11% between 20 and 120 bins), but the resulting constant
    is about 0.0036, not 1. A deviation that small is invisible to the
    likelihood, so the posterior collapsed onto a pure Gaussian whatever the
    data. Do not go back to a dimensional or hand-tuned constant; the
    standardisation is exact.

    ``sigma3`` has a penalised-complexity prior (Simpson et al. 2017): an
    exponential with rate ``SIGMA3_RATE`` whose base model, ``sigma3 = 0``, is
    an exact Gaussian. It shrinks toward a Gaussian, the sensible default,
    while still allowing strongly non-Gaussian shapes when the data require
    them.

    Parameters
    ----------
    N_bins : int
        Number of velocity bins.
    centers : array-like, shape (N_bins,)
        Bin centres in velocity. Needed because the core is quadratic in
        velocity, not in bin index.
    bin_width : float
        Width of one velocity bin. The core uses it to integrate the Gaussian
        between the bin edges (``centers +/- bin_width/2``), since the core is
        the Gaussian's mass per bin. The deviation does not use it: the
        Sørbye-Rue scaling is already resolution-independent and the deviation
        is in dimensionless log-mass units. (This parameter was once documented
        as unused, back when the core evaluated a density at bin centres; not
        needing a bin width was a symptom of that bug. See the mass-vs-density
        invariant in CLAUDE.md.)

    Returns
    -------
    curve : jnp.ndarray, shape (N_bins,)
        Latent log-density curve, to be passed through ``softmax``.
    """
    centers = jnp.asarray(centers)
    span = jnp.max(centers) - jnp.min(centers)
    mid = jnp.mean(centers)

    # --- Gaussian null space: free, unpenalised ---
    # LogNormal rather than HalfNormal/HalfCauchy on the core width. Both
    # half-distributions put substantial mass near zero, and an s0 near zero
    # collapses the core onto a single bin; measured prior-predictive
    # median sigma of exactly 0.00, i.e. a delta function, for >99% of
    # draws. LogNormal is bounded away from both 0 and infinity: median
    # span/8 with ~1 dex of spread either side.
    v0 = jnp.asarray(numpyro.sample("v0", dist.Normal(mid, span / 4.0)))
    s0 = jnp.asarray(numpyro.sample("s0", dist.LogNormal(jnp.log(span / 8.0), 1.0)))
    core = _core_bin_log_mass_1d(centers, bin_width, v0, s0, beta=None)
    deviation = _sample_rw_deviation_1d(N_bins, rw_order=rw_order)
    return core + deviation


def generate_gg_core_curve(N_bins, centers, bin_width=1.0, rw_order=3):
    """Draw a latent 1D log-density curve: a 1-parameter generalized-Gaussian
    core plus a penalised RW deviation.

    Replaces the Gaussian core's ``-0.5 * d^2`` with
    ``-0.5 * (kappa_1d(beta) * d^2 + eps)^beta`` where
    ``kappa_1d(beta) = 2^(1/beta) * Gamma(3/(2*beta)) / Gamma(1/(2*beta))``
    keeps ``E[d^2] = 1`` identically for all ``beta > 0`` and
    ``log(beta) ~ Normal(0, 0.5)``. At ``beta = 1`` this nests
    :func:`generate_gaussian_core_curve` identically after ``softmax``.
    ``beta > 1`` captures platykurtic / escape-truncated LOSVDs (e.g.
    globular clusters), while ``beta < 1`` captures heavy-tailed leptokurtic
    LOSVDs without forcing the high-DOF RW deviation to fight Gaussian tails.
    """
    centers = jnp.asarray(centers)
    span = jnp.max(centers) - jnp.min(centers)
    mid = jnp.mean(centers)

    v0 = jnp.asarray(numpyro.sample("v0", dist.Normal(mid, span / 4.0)))
    s0 = jnp.asarray(numpyro.sample("s0", dist.LogNormal(jnp.log(span / 8.0), 1.0)))
    log_beta = jnp.asarray(numpyro.sample("log_beta", dist.Normal(0.0, GG_LOG_BETA_PRIOR_SCALE)))
    beta = jnp.exp(jnp.clip(log_beta, GG_LOG_BETA_CLIP[0], GG_LOG_BETA_CLIP[1]))
    numpyro.deterministic("beta", beta)

    core = _core_bin_log_mass_1d(centers, bin_width, v0, s0, beta=beta, eps=GG_CORE_EPS)
    deviation = _sample_rw_deviation_1d(N_bins, rw_order=rw_order)
    return core + deviation


# ==============================================================================
# Model Inference
# ==============================================================================


def model(matrix, n_bins, bin_width=1.0):
    """NumPyro model with the RW1 smoothness prior.

    Parameters
    ----------
    matrix : jnp.ndarray (N_stars, N_bins)
        Precomputed design matrix M.
    n_bins : int
        Number of velocity bins.
    bin_width : float
        Width of one velocity bin. Makes ``smoothness_sigma`` a physical scale
        independent of grid resolution (see ``generate_smooth_curve``). The
        default of 1.0 keeps the original per-bin convention.

    Returns
    -------
    None
        Defines the probabilistic model; returns nothing.
    """
    # --- Hyperparameters ---

    # We infer the smoothness sigma from the data.
    # HalfNormal(0.1) is a conservative prior, favouring smooth curves.
    smoothness_sigma = numpyro.sample("smoothness_sigma", dist.HalfNormal(0.1))

    # --- Latent Density ---
    # Generate the log-density curve using the Random Walk prior. This is
    # already translation-invariant (see generate_smooth_curve), so no
    # separate centering step is needed here, because softmax is shift-invariant
    # regardless.
    latent_curve = generate_smooth_curve(n_bins, smoothness_sigma, bin_width)

    # Convert latent values to valid Probabilities (Sum = 1)
    intrinsic_pdf = jax.nn.softmax(latent_curve)

    # Save the PDF for plotting and later use
    numpyro.deterministic("intrinsic_pdf", intrinsic_pdf)

    # --- Likelihood ---

    # The probability of observing Star i is the weighted sum of the
    # probabilities of it coming from each bin.
    # P(Star_i) = DotProduct( Row_i, Intrinsic_Weights )
    # This is a normalised-shape likelihood: intrinsic_pdf sums to 1 by
    # construction (softmax), so there is no free "total flux" parameter to
    # infer. The number of stars observed does not carry information about
    # the *shape* of the LOSVD beyond what per_star_prob already captures.
    per_star_prob = jnp.dot(matrix, intrinsic_pdf)
    log_prob = jnp.sum(jnp.log(per_star_prob))

    # Register the likelihood with NumPyro
    numpyro.factor("obs_log_lik", log_prob)


def model_gaussian_core(matrix, n_bins, centers, bin_width=1.0, rw_order=3):
    """NumPyro model with the Gaussian-core smoothness prior."""
    latent_curve = generate_gaussian_core_curve(n_bins, centers, bin_width, rw_order)
    intrinsic_pdf = jax.nn.softmax(latent_curve)
    numpyro.deterministic("intrinsic_pdf", intrinsic_pdf)

    per_star_prob = jnp.dot(matrix, intrinsic_pdf)
    numpyro.factor("obs_log_lik", jnp.sum(jnp.log(per_star_prob)))


def model_gg_core(matrix, n_bins, centers, bin_width=1.0, rw_order=3):
    """NumPyro model with the 1-parameter generalized-Gaussian core + RW prior."""
    latent_curve = generate_gg_core_curve(n_bins, centers, bin_width, rw_order)
    intrinsic_pdf = jax.nn.softmax(latent_curve)
    numpyro.deterministic("intrinsic_pdf", intrinsic_pdf)

    per_star_prob = jnp.dot(matrix, intrinsic_pdf)
    numpyro.factor("obs_log_lik", jnp.sum(jnp.log(per_star_prob)))


def _cell_mass_correction(pdf_samples, shape):
    """Spread each posterior draw by ``[1/12, 5/6, 1/12]`` along every grid axis.

    The likelihood treats the density as flat inside each cell, so where the
    measurement errors blur the data the fitted histogram's spread converges
    on the true variance ``V`` *including* the flat steps' own ``h**2/12``:
    its cell masses, read as points, have ``V - h**2/12``. The truth's exact
    cell masses -- what DYNAMITE's model histograms are -- have
    ``V + h**2/12``. This kernel adds the missing ``h**2/6`` per axis while
    keeping the total mass and the mean. Applied per draw, so the median and
    the 68% interval stay consistent.

    Measured on mocks matched to every production dataset (2026-10-31,
    ``docs/cell-mass-correction.md``): the sigma DYNAMITE reads off the
    per-cell medians goes from -0.5..-11% to -5..+1.6%, and cells below 0.30
    coverage from 23 to 7 across 19 dataset/truth cases. It over-widens
    slightly when errors are far below a cell (+1.6% at err/h ~ 0.17).
    """
    from scipy.ndimage import convolve1d

    kernel = np.array([1.0 / 12.0, 5.0 / 6.0, 1.0 / 12.0])
    a = np.asarray(pdf_samples, dtype=float).reshape((len(pdf_samples), *shape))
    for axis in range(1, a.ndim):
        a = convolve1d(a, kernel, axis=axis, mode="constant")
    a = a.reshape(len(pdf_samples), -1)
    return a / a.sum(axis=1, keepdims=True)


def apply_multinomial_floor(
    hist: np.ndarray,
    sigma: np.ndarray,
    n_stars: float | np.ndarray,
) -> np.ndarray:
    """Apply the zero-knob independent multinomial uncertainty floor in mass space.

    Smoothing priors (1D RW or 2D GMRF) correlate adjacent velocity cells and shrink
    per-cell marginal credible widths below independent multinomial sampling noise.
    When off-diagonal covariances are dropped (e.g. DYNAMITE diagonal chi^2), flooring
    each cell's uncertainty at the independent multinomial standard deviation removes
    that correlation shrinkage with zero free parameters:

    .. math::

        \\sigma_{\\mathrm{eff}} = S \\cdot \\max\\!\\left(
            \\frac{\\sigma}{S},\\;
            \\sqrt{\\frac{\\max(h / S,\\; 1 / N)}{N}}
        \\right),

    where ``S = sum(h)`` is the per-aperture histogram sum. Evaluating in normalised
    probability-mass space and scaling back by ``S`` makes the floor invariant to
    arbitrary per-aperture normalisation (marginal medians summing to 0.85--0.95,
    unit-normalised rows, or count/flux-scaled histograms).

    Parameters
    ----------
    hist : array-like
        Non-negative histogram probability masses (or proportional values). Either a
        single aperture of shape ``(n_bins,)`` / ``(kx, ky)`` (with scalar ``n_stars``),
        or a batch of apertures of shape ``(n_ap, ...)`` (with 1D ``n_stars`` of
        length ``n_ap``).
    sigma : array-like
        Per-cell uncertainties matching the shape and scaling of ``hist``.
    n_stars : float or array-like
        Effective star count ``N > 0`` per aperture.

    Returns
    -------
    sigma_eff : np.ndarray
        Floored uncertainties with the same shape and scaling as ``sigma``.
    """
    h_arr = np.asarray(hist, dtype=np.float64)
    s_arr = np.asarray(sigma, dtype=np.float64)
    if h_arr.shape != s_arr.shape:
        msg = f"hist and sigma shapes must match; got {h_arr.shape} vs {s_arr.shape}."
        raise ValueError(msg)

    n_arr = np.asarray(n_stars, dtype=np.float64)
    if np.any(~np.isfinite(n_arr)) or np.any(n_arr <= 0.0):
        msg = "n_stars must be finite and strictly positive."
        raise ValueError(msg)

    if n_arr.ndim == 0:
        axes = tuple(range(h_arr.ndim))
        n_bc: float | np.ndarray = float(n_arr)
    elif n_arr.ndim == 1:
        if h_arr.ndim < 2 or len(n_arr) != h_arr.shape[0]:
            msg = f"1D n_stars length {len(n_arr)} does not match batched hist shape {h_arr.shape}."
            raise ValueError(msg)
        axes = tuple(range(1, h_arr.ndim))
        n_bc = n_arr.reshape((-1,) + (1,) * (h_arr.ndim - 1))
    else:
        msg = f"n_stars must be scalar or 1D; got ndim={n_arr.ndim}."
        raise ValueError(msg)

    scale = np.sum(h_arr, axis=axes, keepdims=True)
    if np.any(scale <= 0.0):
        msg = "hist must have strictly positive sum in every aperture."
        raise ValueError(msg)

    h_norm = np.maximum(h_arr / scale, 0.0)
    s_norm = s_arr / scale
    s_floor = np.sqrt(np.maximum(h_norm, 1.0 / n_bc) / n_bc)
    return np.maximum(s_norm, s_floor) * scale


# ==============================================================================
# Solver Class
# ==============================================================================


class KinematicSolver:
    """High-level interface for Bayesian LOSVD deconvolution of one spatial bin.

    The workflow is:

    1. ``setup_grid``: define the velocity grid.
    2. ``add_data``: load velocities and errors and build the design matrix.
    3. ``run``: sample the posterior with NUTS.
    4. ``plot_result``: plot the recovered LOSVD.

    Attributes
    ----------
    matrix : jnp.ndarray or None
        Design matrix, shape (N_stars, N_bins).
    grid : dict
        Velocity grid: centres, edges and width.
    n_stars : int or None
        Number of stars kept by ``add_data`` (off-grid stars are dropped, so
        this can be below the number passed in). Written as ``bin_flux`` by
        ``write_dynamite_kinematics``.
    samples : dict or None
        Posterior samples from ``run``.
    clipped_samples : dict or None
        Per-bin median LOSVD and floored uncertainties, set by
        ``clip_uncertainties``.
    """

    def __init__(self):
        """Create an empty solver."""
        self.matrix = None
        self.grid = {}
        self.n_stars = None
        self.samples = None
        self.clipped_samples = None
        # Set only when fit_all_bins fits this bin on a matched grid: the grid
        # inference actually ran on, before results were aggregated onto the
        # shared output grid that `self.grid` then describes.
        self.fitted_grid = None

    def setup_grid(self, center, width, n_bins):
        """
        Define the velocity grid (histogram bins).

        Parameters
        ----------
        center : float
            Center of the velocity grid.
        width : float
            Total width of the velocity grid.
        n_bins : int
            Number of bins in the grid.

        Returns
        -------
        None
            Sets ``self.grid``.
        """
        edges = np.linspace(center - width / 2, center + width / 2, n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.grid = {
            "centers": centers,
            "edges": edges,
            "width": edges[1] - edges[0],
            "n_bins": n_bins,
        }

    def add_data(self, vel, err):
        """
        Load observations and pre-compute the design matrix.

        Parameters
        ----------
        vel : array-like
            Observed velocities of stars.
        err : array-like
            Measurement errors associated with the velocities.

        Returns
        -------
        None
            Sets ``self.matrix``.
        """
        if not self.grid:
            msg = "Run setup_grid() first."
            raise ValueError(msg)

        vel = np.asarray(vel, dtype=float)
        err = np.asarray(err, dtype=float)
        if not (np.all(np.isfinite(vel)) and np.all(np.isfinite(err)) and np.all(err > 0)):
            msg = "add_data: vel and err must be finite, and err must be > 0."
            raise ValueError(msg)
        print(f"Computing Design Matrix for {len(vel)} stars...")

        # This one-time computation replaces the convolution loop
        matrix = precompute_design_matrix(vel, err, self.grid["centers"], bin_width=self.grid["width"])
        self.matrix = _drop_off_grid_stars(np.asarray(matrix))
        self.n_stars = self.matrix.shape[0]
        print(f"Matrix ready. Shape: {self.matrix.shape}")

    def run(
        self,
        num_warmup=500,
        num_samples=3000,
        gpu=None,
        seed=5567,
        prior="gg_core",
        target_accept_prob=TARGET_ACCEPT_PROB,
        dense_mass=DENSE_MASS,
        num_chains=NUM_CHAINS,
        ncpu=NUM_CHAINS,
        progress_bar=True,
    ):
        """Sample the posterior with NUTS.

        Parameters
        ----------
        num_warmup : int
            Number of warmup steps.
        num_samples : int
            Number of posterior samples per chain. The default of 3000 (raised
            from 1000 on 2026-08-06) follows the finding on the 2D solver (see
            :meth:`veldist.veldist2d.KinematicSolver2D.run`) that tripling
            ``num_samples`` roughly triples ESS at almost the same per-bin cost,
            since JIT compilation dominates. The 1D defaults were already validated
            at 1000 samples (``docs/validation.md``), so ``test_sbc_calibration``
            and ``test_per_bin_losvd_coverage`` were re-run at 3000 to confirm
            nothing regressed before the change (see TASKS.md).
        gpu : bool or None
            True requests a GPU via ``numpyro.set_platform("gpu")`` and raises if
            none is available. False forces the CPU. None (default) leaves the
            platform as it was.
        seed : int
            RNG seed. Default 5567, kept for backwards compatibility. When fitting
            many bins, give each its own seed, e.g. ``seed + bin_index`` as
            ``fit_all_bins`` does.
        target_accept_prob : float
            NUTS target acceptance rate, which sets the adapted step size.
            **Default 0.95, not NumPyro's 0.8, and it matters.** ``sigma3`` sits in
            a funnel: as the deviation scale goes to zero the posterior narrows
            into a neck, and a step size tuned on the wide part cannot get through,
            so chains stick. Over 100 SBC simulations at ``SIGMA3_RATE = 0.35``,
            0.8 gave 17% failures (5th-percentile ESS 50) and 0.95 gave 1%
            (5th-percentile ESS 217), at about twice the wall time. More warmup
            does not help (1500 warmup steps at 0.8 still failed). Going back to
            0.8 will bring the failures back.
        dense_mass : bool
            Adapt a full mass matrix instead of a diagonal one. **Default True,
            unlike NumPyro.** The ``d3`` components are correlated through the
            cumulative sums and the null-space projection, which a diagonal matrix
            cannot represent. On a skew_normal_h3 mock (37 bins, 150 stars, 4
            chains), the minimum ESS on ``intrinsic_pdf`` rises from 119 to 1188
            and the maximum r_hat falls from 1.0161 to 1.0015, and it runs faster,
            because better conditioning means fewer leapfrog steps per sample.
            Adaptation costs O(n^2), so reconsider only if ``n_bins`` gets large.
        num_chains : int
            **Default 4, not 1.** r_hat needs several chains, and r_hat is what
            catches a chain stuck in the wrong mode, a real risk when bimodal
            LOSVDs are among the expected shapes. On a single CPU device the
            chains run one after another; call :func:`set_host_devices` right
            after importing veldist to run them in parallel.
        ncpu : int or None
            Number of CPU devices to make visible to JAX, so the chains run in
            parallel. Defaults to ``num_chains``; None leaves the device count
            alone.

            **This only works before JAX starts its backend.** By the time
            ``run()`` is called, ``add_data`` has usually built the design matrix
            already, so the request is too late and a warning tells you to call
            :func:`set_host_devices` after importing veldist instead. The results
            are the same either way; only the wall time differs.
        progress_bar : bool
            Show NumPyro's per-chain progress bars. Default ``True``. Set
            ``False`` when fitting many bins in a loop (as :func:`fit_all_bins`
            does), so one progress bar over bins is not buried under four per
            bin.
        prior : {"gg_core", "gaussian_core", "rw1"}
            Smoothness prior. ``"gg_core"`` (default) uses
            :func:`generate_gg_core_curve`, adding a single orthogonal shape
            exponent ``beta`` that nests ``"gaussian_core"`` identically at
            ``beta = 1`` while eliminating Gaussian-tail bias on platykurtic or
            heavy-tailed LOSVDs. ``"gaussian_core"`` uses
            :func:`generate_gaussian_core_curve` (legacy Gaussian core,
            Merritt 1997, AJ, 114, 228). ``"rw1"`` is the original
            first-difference random walk, kept for comparison.

        Returns
        -------
        samples : dict
            Posterior samples, e.g. ``"intrinsic_pdf"``, ``"smoothness_sigma"``.
        """
        if self.matrix is None:
            msg = "No data added."
            raise ValueError(msg)

        if prior not in ("rw1", "gaussian_core", "gg_core"):
            msg = f"Unknown prior {prior!r}; expected 'rw1', 'gaussian_core', or 'gg_core'."
            raise ValueError(msg)

        if gpu is True:
            numpyro.set_platform("gpu")
        elif gpu is False:
            numpyro.set_platform("cpu")

        print("Starting NUTS MCMC...")
        model_kwargs = {
            "matrix": self.matrix,
            "n_bins": self.grid["n_bins"],
            "bin_width": self.grid["width"],
        }
        if prior == "gaussian_core":
            model_fn = model_gaussian_core
            model_kwargs["centers"] = jnp.asarray(self.grid["centers"])
        elif prior == "gg_core":
            model_fn = model_gg_core
            model_kwargs["centers"] = jnp.asarray(self.grid["centers"])
        else:
            model_fn = model

        if ncpu is not None and num_chains > 1 and set_host_devices(ncpu) < min(ncpu, num_chains):
            warnings.warn(
                f"Requested {ncpu} CPU devices but JAX exposes "
                f"{jax.local_device_count()}, so the {num_chains} chains will run "
                "sequentially (correct, just slower). The device count is fixed "
                "when JAX initialises its backend, which has already happened. "
                "Call veldist.set_host_devices() right after importing veldist "
                "to get parallel chains.",
                RuntimeWarning,
                stacklevel=2,
            )

        nuts_kernel = NUTS(model_fn, target_accept_prob=target_accept_prob, dense_mass=dense_mass)
        mcmc = MCMC(
            nuts_kernel,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            progress_bar=progress_bar,
        )

        rng_key = jax.random.PRNGKey(int(seed))
        mcmc.run(rng_key, **model_kwargs)

        self.samples = mcmc.get_samples()
        # Invalidate any previously computed clipped summary when re-running.
        self.clipped_samples = None
        # Each run compiles afresh and JAX never frees it: ~30-40 MB per fit, which
        # took long batch runs (1400 bins) into swap. Nothing reuses it.
        jax.clear_caches()
        print("Inference Complete.")
        return self.samples

    def plot_result(self, ax=None, true_intrinsic=None):
        """Plot the inferred LOSVD.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. If None, a new figure is created.
        true_intrinsic : array-like, optional
            True intrinsic velocities to overlay, if known.

        Returns
        -------
        ax : matplotlib.axes.Axes
            The axes drawn on.
        """
        # intrinsic_pdf is always probability MASS internally (each row sums
        # to 1). This is what the likelihood, the simplex constraint, and
        # the Dynamite ECSV writer all expect. Density is purely a plotting
        # convention, so the Mass -> Density conversion happens here only.
        # Density = Mass / Bin_Width
        pdf_samples_mass = self.samples["intrinsic_pdf"]
        dx = self.grid["width"]

        # Convert to Density
        pdf_samples_density = pdf_samples_mass / dx

        mean_pdf = jnp.mean(pdf_samples_density, axis=0)
        # 68 percent credible interval
        lower = jnp.percentile(pdf_samples_density, 16, axis=0)
        upper = jnp.percentile(pdf_samples_density, 84, axis=0)

        if ax is None:
            fig, ax = plt.subplots()
        x = self.grid["centers"]

        # Plot Model, as a mid-step plot
        ax.step(x, mean_pdf, where="mid", color="tab:green", label="Inferred Intrinsic")
        ax.fill_between(
            x,
            lower,
            upper,
            color="tab:green",
            alpha=0.3,
            step="mid",
        )

        # Plot Truth
        if true_intrinsic is not None:
            if callable(true_intrinsic):
                # If function, evaluate on a fine grid for smooth curve
                x_fine = np.linspace(
                    self.grid["edges"][0],
                    self.grid["edges"][-1],
                    500,  # High resolution
                )
                y_true = true_intrinsic(x_fine)
                ax.plot(
                    x_fine,
                    y_true,
                    color="k",
                    ls="--",
                    linewidth=1.5,
                    label="True Intrinsic",
                )
            else:
                # If samples, histogram with density=True
                true_hist, _ = np.histogram(true_intrinsic, bins=self.grid["edges"], density=True)
                ax.plot(x, true_hist, color="k", ls="--", label="True Intrinsic")

        ax.set_xlabel("Velocity")
        ax.set_ylabel("Probability Density")
        ax.legend()
        return ax

    def clip_uncertainties(
        self,
        floor_fraction=0.01,
        abs_floor=1e-10,
        cell_correction=True,
        multinomial_floor=False,
    ):
        """Summarise the posterior per bin and apply uncertainty floors.

        A post-processing step: ``self.samples`` is not changed. The posterior is
        reduced to per-bin marginal medians and half-widths of the 68% interval,
        in probability mass, and the uncertainties are raised to a floor so that
        no bin passes a zero to the Dynamite writer.

        The output follows the Dynamite ``BayesLOSVD`` ECSV convention (see
        ``context/dynamite_format_spec.md``):

        - ``losvd_median`` is the **marginal median** of each bin's mass. The
          marginals are taken separately from a posterior that lives on a
          simplex, so the medians usually **sum to 0.85-0.95**, not 1. This is
          expected.
        - ``losvd_uncertainty`` is the **half-width** of the 68% credible
          interval, ``(p84 - p16) / 2``, used as a symmetric error bar.

        Both are **dimensionless probability mass per bin**, not divided by the
        bin width.

        Why the floors: a zero uncertainty in any LOSVD bin reaches Dynamite's
        NNLS matrices as an ``econ`` zero and makes the weight solving fail in
        large orbit-library runs. The relative floor
        (``floor_fraction * max_uncertainty``) is the main protection; the absolute
        floor is a numerical backstop for posteriors that are extremely tight
        everywhere.

        Parameters
        ----------
        floor_fraction : float
            Relative floor, as a fraction of the largest per-bin half-width.
            Default 0.01.
        abs_floor : float
            Absolute floor, applied after the relative one. Default 1e-10.
        cell_correction : bool
            Default ``True``: turn each draw into the truth's *cell masses*
            (what DYNAMITE compares against) before summarising; see
            :func:`_cell_mass_correction`. ``False`` summarises the raw
            fitted histogram, which reads 1-5% narrow on typical grids.
        multinomial_floor : bool
            Default ``False``. When ``True``, floor per-bin uncertainties at
            the independent multinomial sampling noise
            ``sqrt(max(h, 1/N) / N)`` via :func:`apply_multinomial_floor`
            using ``self.n_stars``.

        Returns
        -------
        None
            Sets ``self.clipped_samples`` to a dict with:

            - ``'losvd_median'``: per-bin marginal median, probability mass;
              shape (n_bins,).
            - ``'losvd_uncertainty'``: floored 68% half-width, probability mass;
              shape (n_bins,).
        """
        if self.samples is None:
            msg = "No posterior samples found. Call run() before clip_uncertainties()."
            raise ValueError(msg)

        # Work in probability-mass space throughout.
        # self.samples["intrinsic_pdf"] has shape (n_samples, n_bins);
        # each row is a valid probability mass function (sums to 1).
        pdf_mass = np.asarray(self.samples["intrinsic_pdf"])

        # Sanity check: the MEAN of valid mass samples must also sum to ~1.
        mean_mass = np.mean(pdf_mass, axis=0)
        mean_sum = np.sum(mean_mass)
        if not np.isclose(mean_sum, 1.0, rtol=1e-3):
            msg = (
                f"Posterior mean LOSVD sums to {mean_sum:.6f}, expected ~1.0. "
                "Check that self.samples['intrinsic_pdf'] contains valid probability "
                "mass functions (each row should sum to 1)."
            )
            raise ValueError(msg)

        if cell_correction:
            pdf_mass = _cell_mass_correction(pdf_mass, (pdf_mass.shape[1],))

        # Per-bin marginal statistics.
        median_mass = np.percentile(pdf_mass, 50, axis=0)
        p16 = np.percentile(pdf_mass, 16, axis=0)
        p84 = np.percentile(pdf_mass, 84, axis=0)

        # Half-width of 68% CI (used as symmetric ±uncertainty in Dynamite).
        raw_half_width = (p84 - p16) / 2.0

        # Relative floor: a fraction of the widest half-CI in this LOSVD.
        rel_floor = floor_fraction * np.max(raw_half_width)

        clipped = np.maximum(raw_half_width, rel_floor)
        clipped = np.maximum(clipped, abs_floor)
        if multinomial_floor:
            if self.n_stars is None:
                msg = "multinomial_floor=True requires self.n_stars (call add_data() first)."
                raise ValueError(msg)
            clipped = apply_multinomial_floor(median_mass, clipped, self.n_stars)

        self.clipped_samples = {
            "losvd_median": median_mass,
            "losvd_uncertainty": clipped,
        }

    def truncate_losvd(self, n_sigma=3.0, abs_floor=1e-10):
        """Zero the LOSVD in bins more than ``n_sigma`` dispersions from the mean.

        .. note::
            **Only use this if tail contamination is actually causing problems**,
            for example clear posterior mass well outside the range of the data,
            or ``econ`` zeros in Dynamite that remain after
            ``clip_uncertainties``. It is not part of the standard pipeline and
            :func:`fit_all_bins` does not call it. Changing the posterior summary
            without a clear reason only adds bias; when in doubt, leave it out.

        Far from the data, the prior can leave unphysical mass in the tails. This
        method sets the median in those bins to zero and their uncertainty to
        ``abs_floor``, so Dynamite does not try to fit orbits there. The approach
        follows the velocity-range truncation discussed by Falcón-Barroso & Martig
        (2021, A&A).

        A post-processing step: ``self.samples`` is not changed. It works on
        ``self.clipped_samples``, creating it with default floors if needed.

        Parameters
        ----------
        n_sigma : float
            Truncate beyond this many dispersions from the mean. Default 3.0.
        abs_floor : float
            Uncertainty given to truncated bins; must be > 0 to avoid ``econ``
            zeros in Dynamite. Default 1e-10.

        Returns
        -------
        None
            Updates ``self.clipped_samples`` in place.
        """
        if self.samples is None:
            msg = "No posterior samples found. Call run() before truncate_losvd()."
            raise ValueError(msg)

        if self.clipped_samples is None:
            self.clip_uncertainties()

        centers = np.asarray(self.grid["centers"])

        # Use the posterior-mean LOSVD (probability mass) to compute the bulk
        # mean velocity and velocity dispersion of the distribution.
        mean_pdf_mass = np.mean(np.asarray(self.samples["intrinsic_pdf"]), axis=0)

        v_mean = np.dot(centers, mean_pdf_mass)
        v_var = np.dot((centers - v_mean) ** 2, mean_pdf_mass)
        v_std = np.sqrt(v_var)

        truncation_mask = np.abs(centers - v_mean) > n_sigma * v_std

        losvd_median = self.clipped_samples["losvd_median"].copy()
        losvd_unc = self.clipped_samples["losvd_uncertainty"].copy()

        losvd_median[truncation_mask] = 0.0
        losvd_unc[truncation_mask] = abs_floor

        self.clipped_samples["losvd_median"] = losvd_median
        self.clipped_samples["losvd_uncertainty"] = losvd_unc


# ==============================================================================
# Batch API
# ==============================================================================


def aggregate_to_output_grid(pdf_samples, fitted_edges, output_edges):
    """Sum posterior LOSVD mass from a fitted grid onto the shared output grid.

    Each posterior draw is re-binned separately, and summaries are taken
    afterwards in :meth:`KinematicSolver.clip_uncertainties`, so the
    uncertainties carry over correctly.

    The sum is exact only if every fitted bin lies entirely inside one output
    bin. That one condition covers both usual requirements (the fitted grid is
    at least as fine as the output grid, and the edges line up), and it is what
    this function checks. A coarser or misaligned fitted grid, or one that
    extends past the output grid and would silently lose mass, raises
    ``ValueError``.

    Parameters
    ----------
    pdf_samples : array-like, shape (n_samples, n_fitted_bins)
        Posterior probability mass per fitted bin, one row per draw.
    fitted_edges, output_edges : array-like
        Bin edges of the fitted grid and of the shared output grid.

    Returns
    -------
    ndarray, shape (n_samples, n_output_bins)
        Probability mass on the output grid. Row sums are preserved exactly,
        up to floating-point rounding.
    """
    pdf_samples = np.asarray(pdf_samples)
    fitted_edges = np.asarray(fitted_edges, dtype=float)
    output_edges = np.asarray(output_edges, dtype=float)

    # Tolerance is relative to the output resolution: edges built by two
    # different linspace calls agree only to rounding.
    tol = 1e-9 * (output_edges[-1] - output_edges[0])

    centers = 0.5 * (fitted_edges[:-1] + fitted_edges[1:])
    idx = np.searchsorted(output_edges, centers) - 1
    inside = (
        (idx >= 0)
        & (idx < len(output_edges) - 1)
        & (fitted_edges[:-1] >= output_edges[np.clip(idx, 0, len(output_edges) - 2)] - tol)
        & (fitted_edges[1:] <= output_edges[np.clip(idx + 1, 1, len(output_edges) - 1)] + tol)
    )
    if not np.all(inside):
        bad = int(np.argmin(inside))
        msg = (
            f"Fitted grid cannot be aggregated exactly onto the output grid: "
            f"fitted bin {bad} spans [{fitted_edges[bad]:.6g}, {fitted_edges[bad + 1]:.6g}] "
            f"which is not contained in a single output bin (output grid spans "
            f"[{output_edges[0]:.6g}, {output_edges[-1]:.6g}] in {len(output_edges) - 1} bins). "
            "The fitted grid must be at least as fine as the output grid, share its "
            "edges, and lie within its range."
        )
        raise ValueError(msg)

    out = np.zeros((pdf_samples.shape[0], len(output_edges) - 1))
    np.add.at(out.T, idx, pdf_samples.T)
    return out


def _snap_grid(center, width, output_edges):
    """Widen a matched grid out to the nearest output-grid edges.

    Returns ``setup_grid`` kwargs for the smallest run of whole output bins
    that covers ``[center - width/2, center + width/2]``, clipped to the output
    grid. The fitted grid is then a sub-range of the output grid, so
    aggregation is exact by construction.

    # ponytail: the fitted grid is a *sub-range* of the output grid, never a
    # refinement of it, so the matched grid can only be narrower, not finer.
    # If sub-output-bin resolution is ever wanted, subdivide each output bin
    # by an integer factor here; aggregate_to_output_grid already accepts it.
    """
    n_out = len(output_edges) - 1
    lo = int(np.clip(np.searchsorted(output_edges, center - width / 2.0, side="right") - 1, 0, n_out - 1))
    hi = int(np.clip(np.searchsorted(output_edges, center + width / 2.0, side="left"), lo + 1, n_out))
    edges = output_edges[lo : hi + 1]
    return {
        "center": 0.5 * (edges[0] + edges[-1]),
        "width": edges[-1] - edges[0],
        "n_bins": hi - lo,
    }


def _log_bin_failure(failure_log_path, failure):
    """Append one failure record to the log as a JSON line.

    Safe with several writers (``n_jobs`` > 1): the record goes out as one
    unbuffered ``write()`` to a file opened with ``O_APPEND``, so records do
    not interleave whatever their size (tracebacks can exceed 8 KB, where a
    buffered text write would split into several syscalls).
    """
    if failure_log_path is None:
        return
    with Path(failure_log_path).open("ab", buffering=0) as f:
        f.write((json.dumps(failure) + "\n").encode())


def fit_all_bins(
    bin_data_list,
    grid_kwargs,
    run_kwargs=None,
    min_stars=10,
    min_ivar=None,
    sigma_ref=None,
    match_grid=None,
    show_progress=True,
    thin=10,
    failure_log_path=None,
    multinomial_floor=True,
):
    """Run the full inference pipeline on a list of Voronoi bins.

    For each bin this runs ``setup_grid``, ``add_data``, ``run`` and
    ``clip_uncertainties``, and returns the fitted :class:`KinematicSolver`
    objects ready for the Dynamite writer. Bins with too few stars are skipped
    and returned as ``None`` so the writer can mask them.

    :meth:`~KinematicSolver.truncate_losvd` is *not* called. It is an optional
    repair; apply it by hand to individual solvers only if tail contamination
    is actually causing problems.

    All bins share the grid in ``grid_kwargs``. Bin ``i`` is seeded with
    ``base_seed + i`` so the chains of different bins are independent.

    Parameters
    ----------
    bin_data_list : list of dict
        One dict per Voronoi bin, with keys:

        - ``'vel'``: observed stellar velocities.
        - ``'err'``: per-star measurement errors.

        Other keys (spatial metadata, say) are ignored here; pass them to the
        output writer separately.
    grid_kwargs : dict
        Arguments for :meth:`KinematicSolver.setup_grid` (``center``,
        ``width``, ``n_bins``), shared by all bins.
    run_kwargs : dict, optional
        Arguments for :meth:`KinematicSolver.run` (``num_warmup``,
        ``num_samples``, ``gpu``, ...). A ``seed`` here is the base seed; bin
        ``i`` gets ``seed + i``. Default ``{}``, i.e. ``run``'s defaults.
    min_stars : int
        Minimum number of stars needed to fit a bin. Smaller bins are skipped
        with a warning. Default 10.
    min_ivar : float, optional
        Minimum information content ``sum_i 1/(sigma_ref^2 + err_i^2)`` needed
        to fit a bin, applied on top of ``min_stars``. Unlike a star count, it
        accounts for unequal errors: a bin of many noisy stars can pass
        ``min_stars`` and still constrain nothing. Measure a value with
        ``veldist.calibration.recovery_curve(...).threshold('sigma')`` rather
        than guessing. Requires ``sigma_ref``.
    sigma_ref : float, optional
        Representative LOSVD dispersion in km/s, used only for ``min_ivar``.
        Required when ``min_ivar`` is given.
    match_grid : ObservingProfile, optional
        If given, each bin is fitted on a narrower grid matched to its own
        dispersion (:meth:`~veldist.calibration.ObservingProfile.matched_grid`,
        snapped to whole output bins), and its posterior samples are then
        summed back onto the shared output grid. This avoids a mostly empty
        grid, which ruins h3 coverage at low dispersion. Default ``None``: fit
        every bin on the shared grid.
    show_progress : bool
        Show one ``tqdm`` bar over bins instead of NumPyro's per-chain bars,
        which would print ``num_chains`` bars for every bin. Default ``True``.
        When on, NumPyro's ``progress_bar`` is set to ``False`` unless
        ``run_kwargs`` sets it.
    thin : int
        On each returned solver, keep only ``intrinsic_pdf``, every
        ``thin``-th draw, as float32, and drop the design matrix; this runs
        after ``clip_uncertainties()``, so the DYNAMITE output is unchanged.
        Default 10, as in :func:`~veldist.veldist2d.fit_all_bins_2d`.
        ``thin=1`` keeps every draw; ``thin=0`` leaves ``samples`` untouched.
    failure_log_path : str or path-like or None
        If a bin's fit raises, the bin is returned as ``None`` with a warning
        instead of stopping the run; with a path, the error and traceback are
        also appended there as a JSON line (the format of
        :func:`~veldist.veldist2d.fit_all_bins_2d`). Default ``None``: warn
        only.

    Returns
    -------
    solvers : list
        One entry per input bin: a fitted :class:`KinematicSolver` (with
        ``samples`` and ``clipped_samples`` set), or ``None`` for a skipped
        bin (too few stars, too little information, or a failed fit).

    Examples
    --------
    >>> solvers = fit_all_bins(
    ...     bin_data_list,
    ...     grid_kwargs={"center": 0.0, "width": 600.0, "n_bins": 60},
    ...     run_kwargs={"num_warmup": 500, "num_samples": 1000, "gpu": False},
    ... )
    >>> write_dynamite_kinematics(solvers, output_dir, voronoi_bin_metadata)
    """
    if min_ivar is not None and sigma_ref is None:
        msg = "sigma_ref is required when min_ivar is given"
        raise ValueError(msg)

    if run_kwargs is None:
        run_kwargs = {}

    # Extract the base seed so we can derive per-bin seeds.
    run_kwargs = dict(run_kwargs)
    base_seed = run_kwargs.pop("seed", 5567)
    if show_progress:
        run_kwargs.setdefault("progress_bar", False)

    n_total = len(bin_data_list)
    solvers = []

    # Shared output grid edges: what every bin is reported on, matched or not.
    output_edges = np.linspace(
        grid_kwargs["center"] - grid_kwargs["width"] / 2,
        grid_kwargs["center"] + grid_kwargs["width"] / 2,
        grid_kwargs["n_bins"] + 1,
    )

    bin_iter = enumerate(bin_data_list)
    if show_progress:
        from tqdm.auto import tqdm

        bin_iter = tqdm(bin_iter, total=n_total, desc="Fitting bins", unit="bin")

    for i, bin_data in bin_iter:
        if not show_progress:
            print(f"Fitting bin {i + 1}/{n_total}...")

        vel = np.asarray(bin_data["vel"])
        err = np.asarray(bin_data["err"])

        if len(vel) < min_stars:
            warnings.warn(
                f"Bin {i} has only {len(vel)} star(s) (minimum is {min_stars}). "
                "Skipping. This bin will appear as None in the output list and "
                "should be masked in the Dynamite input files.",
                stacklevel=2,
            )
            solvers.append(None)
            continue

        if min_ivar is not None:
            bin_ivar = float(np.sum(1.0 / (sigma_ref**2 + np.asarray(err, dtype=float) ** 2)))
            if bin_ivar < min_ivar:
                warnings.warn(
                    f"Bin {i} has information content {bin_ivar:.3g} "
                    f"(minimum is {min_ivar:.3g}). Skipping.",
                    stacklevel=2,
                )
                solvers.append(None)
                continue

        solver = KinematicSolver()
        try:
            if match_grid is None:
                solver.setup_grid(**grid_kwargs)
            else:
                # Deconvolved dispersion of this bin, floored at the measurement
                # error so a pathologically tight bin still gets a usable grid.
                sigma = np.sqrt(max(np.var(vel) - np.mean(err**2), np.median(err) ** 2))
                width, _ = match_grid.matched_grid(sigma)
                solver.setup_grid(**_snap_grid(np.median(vel), width, output_edges))

            # add_data/run print progress lines of their own; redirect those to
            # keep the single outer tqdm bar clean instead of interleaving with
            # ~3 printed lines per bin.
            with contextlib.redirect_stdout(io.StringIO()) if show_progress else contextlib.nullcontext():
                solver.add_data(vel=vel, err=err)
                # add_data drops off-grid stars, so re-check the count it kept.
                if solver.n_stars < min_stars:
                    warnings.warn(
                        f"Bin {i} keeps only {solver.n_stars} star(s) on the grid "
                        f"(minimum is {min_stars}). Skipping.",
                        stacklevel=2,
                    )
                    solvers.append(None)
                    continue
                solver.run(seed=base_seed + i, **run_kwargs)

            if match_grid is not None:
                solver.fitted_grid = solver.grid
                solver.samples = dict(solver.samples)
                # Correct on the FITTED grid, where the fit lacks h_fit**2/6, then sum:
                # correcting after summing would add h_out**2/6 and over-widen.
                solver.samples["intrinsic_pdf"] = aggregate_to_output_grid(
                    _cell_mass_correction(solver.samples["intrinsic_pdf"], (solver.grid["n_bins"],)),
                    solver.grid["edges"],
                    output_edges,
                )
                solver.setup_grid(**grid_kwargs)

            solver.clip_uncertainties(
                cell_correction=match_grid is None,
                multinomial_floor=multinomial_floor,
            )
        except Exception as exc:  # noqa: BLE001 -- one bad bin must not lose the whole run
            _log_bin_failure(
                failure_log_path,
                {
                    "bin": i,
                    "seed": base_seed + i,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            warnings.warn(
                f"Bin {i} ({len(vel)} stars) failed: {type(exc).__name__}: {exc}. "
                "Skipping; it will appear as None in the output list.",
                stacklevel=2,
            )
            solvers.append(None)
            continue
        # Without this the returned list holds every draw and M per bin (GBs at ~2000 bins).
        if thin:
            solver.samples = {
                "intrinsic_pdf": np.asarray(solver.samples["intrinsic_pdf"][::thin], dtype=np.float32)
            }
        solver.matrix = None

        solvers.append(solver)

    n_solved = sum(s is not None for s in solvers)
    n_skipped = n_total - n_solved
    print(f"Done. {n_solved}/{n_total} bins solved" + (f", {n_skipped} skipped." if n_skipped else "."))

    return solvers


# ==============================================================================
# Dynamite Output Writer
# ==============================================================================


def _write_aperture_and_bins_files(
    solvers, output_dir, voronoi_bin_metadata, aperture_filename, bins_filename
):
    """Write aperture.dat and bins.dat; shared by the 1D and 2D writers.

    Pixels whose bin ID is 0, out of range, or a skipped (``None``) solver
    are written as 0 (masked).

    ``ap['angle_deg']`` is written as given, with no frame handling or
    checks. Dynamite expects ``angle_deg = -theta_maj``, where ``theta_maj``
    is the receding major axis measured counter-clockwise from +x **in the
    caller's own frame**. This is not a sky position angle: the two agree
    only modulo 180, and using one in place of the other silently flips every
    fitted rotation.

    The frame of the ``pm1``/``pm2`` histograms is also the caller's
    responsibility. Dynamite's projection is right-handed with the line of
    sight along ``x' x y'``, so ``(x, y, v_los)`` must be right-handed.
    ``pm2`` (the minor-axis component) changes sign under an East/West
    mirror; ``pm1`` does not. See
    ``omegaCen/dynamite_dataprep/dynamite_frame.py``.
    """
    ap = voronoi_bin_metadata["aperture"]
    ap_path = output_dir / aperture_filename
    with open(ap_path, "w") as f:
        f.write("#counter_rotation_boxed_aperturefile_version_2 \n")
        f.write(f"\t{ap['x_start']:f}\t{ap['y_start']:f} \n")
        f.write(f"\t{ap['x_size']:f}\t{ap['y_size']:f} \n")
        f.write(f"\t{ap['angle_deg']:f} \n")
        f.write(f"\t{ap['nx']}\t{ap['ny']} \n")
    print(f"Written aperture: {ap_path}")

    solved_indices = [i for i, s in enumerate(solvers) if s is not None]
    n_total = len(solvers)
    orig_to_new = np.zeros(n_total + 1, dtype=int)  # index 0 unused
    for new_id, orig_i in enumerate(solved_indices, start=1):
        orig_to_new[orig_i + 1] = new_id  # orig_i is 0-based; +1 for 1-based

    # DYNAMITE's pixel index is ix + iy*nx (x fastest: orblib Fortran
    # aperture_boxed_find, and kinematics.write_aperture_and_bin_files writes
    # grid[ix, iy].T.flatten()), so a 2D map must be (ny, nx), and a flat one
    # x-fastest. A transposed (nx, ny) map would scramble bins silently.
    pixel_ids = np.asarray(voronoi_bin_metadata["pixel_bin_ids"])
    nx, ny = int(ap["nx"]), int(ap["ny"])
    if (pixel_ids.ndim == 2 and pixel_ids.shape != (ny, nx)) or pixel_ids.size != nx * ny:
        msg = (
            f"pixel_bin_ids has shape {pixel_ids.shape}, but the aperture is "
            f"nx={nx} by ny={ny}: pass shape (ny, nx), or flat x-fastest with nx*ny entries."
        )
        raise ValueError(msg)
    pixel_ids = pixel_ids.flatten().astype(int)
    # Clip before indexing: np.where evaluates both branches, so an
    # out-of-range ID would raise IndexError before the mask applies.
    remapped = np.where(
        (pixel_ids > 0) & (pixel_ids <= n_total),
        orig_to_new[np.clip(pixel_ids, 0, n_total)],
        0,
    )
    total_pixels = len(remapped)

    bins_path = output_dir / bins_filename
    with open(bins_path, "w") as f:
        f.write("#Counterrotation_binning_version_1\n")
        f.write(f"{total_pixels}\n")
        for start in range(0, total_pixels, 10):
            chunk = remapped[start : start + 10]
            f.write("\t" + "\t".join(str(v) for v in chunk) + "\n")
    print(f"Written bins: {bins_path}")


def write_dynamite_kinematics(
    solvers,
    output_dir,
    voronoi_bin_metadata,
    kin_filename="bayes_losvd_kins.ecsv",
    aperture_filename="aperture.dat",
    bins_filename="bins.dat",
    bin_flux_mode="nstars",
    star_data=None,
    sharpen=False,
    normalize_rows=False,
    multinomial_floor=True,
):
    """Write Dynamite BayesLOSVD input files for a set of fitted bins.

    Three files are written for Dynamite's ``BayesLOSVD`` kinematics (the
    format is described in ``context/dynamite_format_spec.md``):

    - ``{kin_filename}``: an Astropy ECSV table with one row per fitted
      Voronoi bin, holding the per-bin marginal median LOSVD and its
      half-interval uncertainties.
    - ``{aperture_filename}``: pixel grid geometry.
    - ``{bins_filename}``: pixel-to-bin map.

    ``None`` entries in ``solvers`` (bins skipped by :func:`fit_all_bins`) are
    masked: their pixels are written as 0 in the bins file and they are left
    out of the table. The remaining bins are renumbered from 1, as Dynamite
    requires.

    Any solver whose ``clipped_samples`` is not yet set has
    :meth:`~KinematicSolver.clip_uncertainties` called on it first.

    Parameters
    ----------
    solvers : list
        Fitted :class:`KinematicSolver` objects, or ``None`` for skipped bins,
        as returned by :func:`fit_all_bins`. Every non-``None`` entry must use
        the same velocity grid.
    output_dir : str or path-like
        Directory for the three output files; created if needed.
    voronoi_bin_metadata : dict
        Spatial and observational metadata, structured as::

            {
                'bins': [
                    {
                        'xbin': float,       # arcsec, bin centre x
                        'ybin': float,       # arcsec, bin centre y
                        # 'bin_flux' only read when bin_flux_mode='custom'
                        'bin_flux': float,
                    },
                    ...  # one entry per entry in solvers
                ],
                'aperture': {
                    'x_start':   float,   # arcsec, lower-left corner x
                    'y_start':   float,   # arcsec, lower-left corner y
                    'x_size':    float,   # arcsec, total x extent
                    'y_size':    float,   # arcsec, total y extent
                    # degrees. Dynamite expects angle_deg = -theta_maj, where
                    # theta_maj is the RECEDING major axis measured CCW from +x
                    # in the frame of this file. Dynamite's docs write this as
                    # "90 - position_angle", but that angle is pafit's, from
                    # running pafit on the same x/y/v -- NOT a sky position
                    # angle. A sky PA agrees only mod 180; using it silently
                    # flips every fitted rotation while surface brightness and
                    # sigma still look fine. Compute it in your own frame; see
                    # omegaCen/dynamite_dataprep/dynamite_frame.py.
                    'angle_deg': float,
                    'nx':        int,     # pixels along x
                    'ny':        int,     # pixels along y
                },
                # 1-indexed bin IDs (bin 1 = solvers[0], bin 2 = solvers[1], ...)
                # 0 = masked. Skipped bins are remapped to 0 automatically.
                'pixel_bin_ids': array-like,   # shape (ny, nx), or (nx*ny,) x-fastest
                'psf': {
                    'sigma':  [float, ...],   # Gaussian sigma(s) in arcsec
                    'weight': [float, ...],   # must sum to 1
                },
            }

    kin_filename : str
        Name of the kinematics ECSV. Default ``'bayes_losvd_kins.ecsv'``.
    aperture_filename : str
        Name of the aperture file. Default ``'aperture.dat'``.
    bins_filename : str
        Name of the bins file. Default ``'bins.dat'``.
    bin_flux_mode : {'nstars', 'uniform', 'custom'}
        What to write in the ``bin_flux`` column.

        ``'nstars'`` *(default)*
            The number of stars in each bin (``solver.n_stars``, set by
            :meth:`~KinematicSolver.add_data`), the discrete-data counterpart
            of IFU surface brightness. Dynamite uses ``bin_flux`` **only** to
            flux-weight the systemic velocity (``center_v_systemic``); it does
            **not** enter the NNLS chi² (see
            ``NNLS.construct_nnls_matrix_and_rhs`` and
            ``BayesLOSVD.get_observed_values_and_uncertainties`` in Dynamite).

        ``'uniform'``
            1.0 for every bin, for equal weighting or as a neutral choice.

        ``'custom'``
            Read from ``voronoi_bin_metadata['bins'][i]['bin_flux']``, for an
            external flux estimate such as summed photometric counts per
            Voronoi cell.

    star_data : list of dict, optional
        Per-bin ``{"vel", "err"}`` (aligned with ``solvers``; entries for
        ``None`` solvers are ignored). When given, a sidecar
        ``<kin_filename stem>_stars.npz`` is written next to the ECSV with the
        per-star rows of the Laplace fit statistic (``veldist.fitstat``):
        ``LOS_star_indptr`` (int64), ``LOS_star_cell`` (int32),
        ``LOS_star_mass`` (float32; cell MASS of the star's error kernel),
        ``LOS_star_aperture`` (int32, 0-based output aperture),
        ``LOS_lap_h0`` (float64, ``(n_apertures, nvbins)``, rows sum to 1) and
        ``LOS_star_sharpened`` (bool). Cells are in ECSV ``losvd_j`` order.
        Stars with < 1e-3 of their kernel on the grid are dropped, as in the
        fit. Without ``star_data`` the output is unchanged. All cells are
        exported, including the first and last (DYNAMITE zeroes those itself).
    sharpen : bool
        With ``star_data``, write rows ``M @ sharpen_matrix(K, ndim=1)``
        (removes the flat-in-cell ``h^2/6`` variance; has negative lobes).
    normalize_rows : bool
        When ``True``, divide each row of ``losvd_j`` and ``dlosvd_j`` by its
        row sum so every BayesLOSVD row sums to 1 (matching DYNAMITE's
        ``ProperMotions`` renormalisation while preserving per-cell SNR).
        Default ``False`` preserves legacy un-normalised marginal medians.

    Raises
    ------
    ValueError
        If there are no fitted bins, or if the solvers' grids differ.
    AssertionError
        If any LOSVD uncertainty is <= 0 after clipping, which would give
        ``econ`` zeros in Dynamite.

    Returns
    -------
    None
    """
    from astropy.table import Table

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Identify solved bins and validate grid consistency
    # ------------------------------------------------------------------
    solved_indices = [i for i, s in enumerate(solvers) if s is not None]
    n_solved = len(solved_indices)

    if n_solved == 0:
        msg = "No solved bins found (all solvers are None)."
        raise ValueError(msg)

    ref_solver = solvers[solved_indices[0]]
    vcent = np.asarray(ref_solver.grid["centers"])
    dv = float(ref_solver.grid["width"])
    nvbins = int(ref_solver.grid["n_bins"])

    for idx in solved_indices[1:]:
        s = solvers[idx]
        if s.grid["n_bins"] != nvbins or not np.allclose(s.grid["centers"], vcent):
            msg = (
                f"Solver at index {idx} has a different velocity grid than "
                f"solver at index {solved_indices[0]}. All bins must share "
                "the same grid (set via setup_grid / fit_all_bins)."
            )
            raise ValueError(msg)

    # ------------------------------------------------------------------
    # Gather LOSVD summaries (auto-clip if needed)
    # ------------------------------------------------------------------
    bin_metas = voronoi_bin_metadata["bins"]
    psf = voronoi_bin_metadata.get("psf", {"sigma": [1.0], "weight": [1.0]})

    losvd_all = np.zeros((n_solved, nvbins))
    dlosvd_all = np.zeros((n_solved, nvbins))

    for out_i, orig_i in enumerate(solved_indices):
        solver = solvers[orig_i]
        if solver.clipped_samples is None:
            solver.clip_uncertainties(multinomial_floor=multinomial_floor)
        losvd_all[out_i] = solver.clipped_samples["losvd_median"]
        dlosvd_all[out_i] = solver.clipped_samples["losvd_uncertainty"]

    # Guard: no zero/negative uncertainties (check BEFORE multinomial_floor so
    # silently corrupted or unclipped <= 0 inputs are never masked).
    if not np.all(dlosvd_all > 0):
        msg = (
            "Zero or negative uncertainty found after clipping. "
            "This would cause econ zeros in Dynamite. "
            "Check clip_uncertainties() floor settings."
        )
        raise ValueError(msg)

    if multinomial_floor:
        missing_n = [orig_i for orig_i in solved_indices if solvers[orig_i].n_stars is None]
        if missing_n:
            msg = (
                f"multinomial_floor=True requires n_stars on every solver, "
                f"but solvers at indices {missing_n} have n_stars=None."
            )
            raise ValueError(msg)
        n_stars_arr = np.array([float(solvers[orig_i].n_stars) for orig_i in solved_indices])
        dlosvd_all = apply_multinomial_floor(losvd_all, dlosvd_all, n_stars_arr)

    # ------------------------------------------------------------------
    # Compute v and sigma from normalised median LOSVD (per format spec)
    # ------------------------------------------------------------------
    losvd_sums = losvd_all.sum(axis=1, keepdims=True)  # (n_solved, 1)
    losvd_norm = losvd_all / losvd_sums  # l_hat, sums to 1
    v_vals = (vcent[np.newaxis, :] * losvd_norm).sum(axis=1)
    sigma_vals = np.sqrt((((vcent[np.newaxis, :] - v_vals[:, np.newaxis]) ** 2) * losvd_norm).sum(axis=1))

    # ------------------------------------------------------------------
    # Write kinematics ECSV
    # ------------------------------------------------------------------
    data = {}
    data["binID_BayesLOSVD"] = np.arange(n_solved)

    # Compute bin_flux according to requested mode.
    if bin_flux_mode == "nstars":
        missing = [solved_indices[k] for k, idx in enumerate(solved_indices) if solvers[idx].n_stars is None]
        if missing:
            msg = (
                f"bin_flux_mode='nstars' requires that add_data() was called "
                f"on every solver, but solvers at indices {missing} have "
                "n_stars=None.  Call add_data() before fit_all_bins(), or "
                "use bin_flux_mode='uniform' / 'custom' instead."
            )
            raise ValueError(msg)
        bin_flux_vals = np.array([float(solvers[i].n_stars) for i in solved_indices])
    elif bin_flux_mode == "uniform":
        bin_flux_vals = np.ones(n_solved, dtype=float)
    elif bin_flux_mode == "custom":
        bin_flux_vals = np.array([float(bin_metas[i].get("bin_flux", 1.0)) for i in solved_indices])
    else:
        msg = f"bin_flux_mode must be 'nstars', 'uniform', or 'custom'; " f"got {bin_flux_mode!r}."
        raise ValueError(msg)
    data["bin_flux"] = bin_flux_vals

    data["binID_dynamite"] = np.arange(1, n_solved + 1)
    data["v"] = v_vals
    data["sigma"] = sigma_vals
    data["xbin"] = np.array([bin_metas[i]["xbin"] for i in solved_indices])
    data["ybin"] = np.array([bin_metas[i]["ybin"] for i in solved_indices])

    # Interleave losvd_j and dlosvd_j columns (required column order).
    losvd_out = losvd_norm if normalize_rows else losvd_all
    dlosvd_out = dlosvd_all / losvd_sums if normalize_rows else dlosvd_all
    for j in range(nvbins):
        data[f"losvd_{j}"] = losvd_out[:, j]
        data[f"dlosvd_{j}"] = dlosvd_out[:, j]

    table = Table(data)
    # Metadata written in !!omap order to match BayesLOSVD convention.
    table.meta["dv"] = dv
    table.meta["vcent"] = vcent.tolist()
    table.meta["nbins"] = n_solved
    table.meta["nvbins"] = nvbins
    table.meta["PSF"] = psf
    if normalize_rows:
        table.meta["losvd_rows_normalised"] = True

    kin_path = output_dir / kin_filename
    table.write(str(kin_path), format="ascii.ecsv", overwrite=True)
    print(f"Written kinematics ({n_solved} bins): {kin_path}")

    if star_data is not None:
        stars_path = kin_path.with_name(kin_path.stem + "_stars.npz")
        np.savez(stars_path, **_laplace_export_1d(solvers, solved_indices, star_data, sharpen))
        print(f"Written per-star Laplace rows: {stars_path}")

    _write_aperture_and_bins_files(
        solvers, output_dir, voronoi_bin_metadata, aperture_filename, bins_filename
    )


def _laplace_export_1d(solvers, solved_indices, star_data, sharpen=False):
    """Per-star CSR rows and Laplace expansion point (see ``star_data`` above)."""
    from .fitstat import sharpen_matrix

    k = int(solvers[solved_indices[0]].grid["n_bins"])
    S = sharpen_matrix(k, ndim=1) if sharpen else None
    indptr, cells, masses, apert, h0 = [0], [], [], [], []
    for out_i, orig_i in enumerate(solved_indices):
        solver, st = solvers[orig_i], star_data[orig_i]
        M = np.asarray(
            precompute_design_matrix(st["vel"], st["err"], solver.grid["centers"], bin_width=solver.grid["width"]),
            dtype=np.float64,
        )
        M = M[M.sum(axis=1) >= 1e-3]
        if S is not None:
            M = M @ S
        for row in M:
            a = np.abs(row)
            nz = np.nonzero(a >= 1e-6 * a.max())[0]
            cells.append(nz.astype(np.int32))
            masses.append(row[nz].astype(np.float32))
            indptr.append(indptr[-1] + len(nz))
        apert.append(np.full(len(M), out_i, dtype=np.int32))
        draws = _cell_mass_correction(np.asarray(solver.samples["intrinsic_pdf"], dtype=np.float64), (k,))
        mean = draws.mean(axis=0)
        mix = 0.99 * mean / mean.sum() + 0.01 / k
        h0.append(mix / mix.sum())
    return {
        "LOS_star_indptr": np.asarray(indptr, dtype=np.int64),
        "LOS_star_cell": np.concatenate(cells),
        "LOS_star_mass": np.concatenate(masses),
        "LOS_star_aperture": np.concatenate(apert),
        "LOS_lap_h0": np.asarray(h0, dtype=np.float64),
        "LOS_star_sharpened": np.asarray(bool(sharpen)),
    }
