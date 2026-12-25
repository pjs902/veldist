"""Reference statistics for scoring model velocity histograms against discrete stars.

Provides reference implementations of histogram and per-star fit statistics:

- ``stat_diag``: diagonal chi^2 against histogram medians and uncertainties.
- ``stat_exact``: exact per-star likelihood, extended-Poisson form in mass
  units (expected count ``n_stars * sum(h) / mass``).
- ``laplace_terms`` / ``laplace_rows`` / ``stat_laplace``: quadratic Laplace
  expansion of the exact per-star likelihood about ``h0``, written as
  least-squares rows for Gram / ADMM solvers.
- ``expected_terms``: the same expansion with the expected instead of the
  observed curvature, so that it does not follow the noise of single stars;
  1D and 2D sets. ``pooled_h0``, ``error_blur``, ``stretch_matrix``: its inputs;
  ``pack_terms``: all apertures of a written set.
- ``shift_matrix`` / ``shift_hist`` / ``profile_shift``: relative-mode
  per-aperture velocity shift helpers.

Every function returns values on the ``-2 log L`` scale (chi^2-like), and
every ``h`` is a flat row-major histogram of cell **masses** (not densities).
"""

import numpy as np
from scipy import optimize
from scipy.interpolate import CubicSpline
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.special import ndtr

__all__ = [
    "laplace_terms",
    "laplace_rows",
    "expected_terms",
    "pack_terms",
    "sharpened_rows",
    "pooled_h0",
    "error_blur",
    "stretch_matrix",
    "stat_laplace",
    "sharpen_matrix",
    "stat_exact",
    "stat_diag",
    "shift_matrix",
    "shift_hist",
    "profile_shift",
]


def laplace_terms(M, h0, n_stars, mass):
    """Fisher matrix F and gradient g of ``-log L`` at ``h0``.

    ``-log L(h) = -sum_s log(m_s . h) + (n_stars / mass) * sum(h)``, so with
    ``p0 = M h0``: ``F = M^T diag(1/p0^2) M`` and ``g = (n_stars/mass) 1 - M^T (1/p0)``.
    """
    M = np.asarray(M, dtype=np.float64)
    p0 = M @ h0
    F = M.T @ ((1.0 / p0**2)[:, None] * M)
    g = n_stars / mass - M.T @ (1.0 / p0)
    return F, g


def error_blur(edges, sigma):
    """``B[k, j]`` = P(observed in cell k | true velocity uniform in cell j), Gaussian error ``sigma``.

    ``B @ masses`` are the masses of the observed distribution; what leaves the grid is lost.
    """
    d = edges[:, None] - edges[None, :]
    z = d / sigma
    area = d * ndtr(z) + sigma * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return np.diff((area[:, :-1] - area[:, 1:]) / (edges[1] - edges[0]), axis=0)


def stretch_matrix(edges, factor):
    """``S[j, i]`` = share of cell i that lands in cell j when velocities are multiplied by ``factor`` (flat cells)."""
    lo = np.maximum(edges[:-1, None], factor * edges[None, :-1])
    hi = np.minimum(edges[1:, None], factor * edges[None, 1:])
    return np.maximum(hi - lo, 0) / (factor * (edges[1] - edges[0]))


def pooled_h0(h, n_stars, xy, k=30):
    """Star-weighted mean histogram of the ``k`` nearest other apertures, each summing to 1.

    The aperture itself is left out, so its own noise does not enter the expansion point. ``h`` is (apertures, cells).
    """
    h, n_stars = np.asarray(h, dtype=float), np.asarray(n_stars, dtype=float)
    n = len(h)
    if k < 1:
        msg = f"pooled_h0: k must be >= 1, got {k}"
        raise ValueError(msg)
    if n <= k:
        msg = f"pooled_h0: {n} apertures, need more than k={k}"
        raise ValueError(msg)
    h = h / h.sum(axis=1, keepdims=True)
    near = np.asarray(cKDTree(xy).query(xy, k + 1)[1]).reshape(n, k + 1)
    out = []
    for a, cand in enumerate(near):
        j = cand[cand != a][:k]
        out.append(n_stars[j] @ h[j] / n_stars[j].sum())
    return np.stack(out)


def sharpened_rows(M, y, sharpen):
    """``M @ sharpen``, but the plain row where the correction more than halves the probability at ``y``.

    The correction is a second-order expansion; it fails (down to negative probabilities) in far tails and next to empty cells.
    """
    if sharpen is None:
        return M
    S = M @ sharpen
    return np.where((S @ y < 0.5 * (M @ y))[:, None], M, S)


def expected_terms(M, h0, sigma, edges, background=0.0, sharpen=None, n_groups=5):
    """Expected Fisher matrix F and gradient g of ``-log L`` at ``h0``, for an aperture of unit mass.

    As ``laplace_terms``, but F is averaged over the stars that ``h0`` predicts for the errors at hand:
    ``F = sum_groups n (B' / B h0) B`` with ``B`` the ``error_blur`` of the group's mean error. Works for
    1D (``sigma`` of shape (stars,)) and 2D sets ((stars, 2), square grid ``edges`` per axis, row-major cells;
    the correlation of the errors enters g through M, not F). ``background`` is the flat share of stray stars,
    ``sharpen`` the matrix of ``sharpen_matrix`` for observed stars (see ``sharpened_rows``). Pass ``(F, g, h0)`` on to ``laplace_rows``.
    """
    M, sigma = np.asarray(M, dtype=float), np.asarray(sigma, dtype=float)
    sigma = sigma.reshape(len(M), -1)
    y = (1 - background) * h0 + background / len(h0)
    M = sharpened_rows(M, y, sharpen)
    p0 = M @ y
    if p0.min() <= 0:
        msg = f"expected_terms: star with probability {p0.min():.3g} at h0"
        raise ValueError(msg)
    g = (1 - background) * (len(M) - M.T @ (1 / p0))
    F = np.zeros((len(h0), len(h0)))
    for i in np.array_split(np.argsort(sigma.sum(axis=1)), min(n_groups, len(M))):
        B = np.ones((1, 1))
        for s in sigma[i].mean(axis=0):
            B = np.kron(B, error_blur(edges, s))
        B = sharpened_rows(B, y, sharpen)
        p = B @ y
        if p.min() <= 0:
            msg = f"expected_terms: cell with probability {p.min():.3g} at h0"
            raise ValueError(msg)
        F += len(i) * (1 - background) ** 2 * (B.T / p) @ B
    return F, g


def pack_terms(pack, prefix, edges, k=30, background=0.0, h0: np.ndarray | None = None):
    """Yield ``(F, g, h0)`` of ``expected_terms`` for every aperture of a set written with ``star_data``, 1D or 2D.

    ``pack`` holds the star arrays of the writers (``prefix`` "LOS" or "PM") plus ``nstarbin``, ``xbin`` and ``ybin``; in 1D the last
    three are in the ECSV, not in the star file. By default ``h0`` is pooled over the ``k`` nearest apertures (``pooled_h0``); pass
    ``h0`` of shape ``(apertures, cells)`` (or matching ``pack[f"{prefix}_lap_h0"]``) to expand around custom histograms instead.
    """
    if f"{prefix}_star_err" not in pack:
        msg = f"pack_terms: no {prefix}_star_err in the pack; write it again with star_data"
        raise ValueError(msg)
    if pack[f"{prefix}_star_sharpened"]:
        msg = "pack_terms: the rows are sharpened already; write the pack with sharpen=False"
        raise ValueError(msg)
    h = np.asarray(pack[f"{prefix}_lap_h0"])
    n_ap, n_cells = len(h), h[0].size
    sharp = sharpen_matrix(h.shape[1], ndim=h.ndim - 1)
    ap, ptr, cell, val, err = (
        np.asarray(pack[f"{prefix}_star_{x}"]) for x in ("aperture", "indptr", "cell", "mass", "err")
    )
    if h0 is None:
        h0_arr = pooled_h0(h.reshape(n_ap, n_cells), pack["nstarbin"], np.stack([pack["xbin"], pack["ybin"]], 1), k)
    else:
        h0_arr = np.asarray(h0, dtype=float)
        if h0_arr.shape == h.shape:
            h0_arr = h0_arr.reshape(n_ap, n_cells)
        elif h0_arr.shape != (n_ap, n_cells):
            msg = f"pack_terms: h0 has shape {h0_arr.shape}, expected {(n_ap, n_cells)}"
            raise ValueError(msg)
    M_all = csr_matrix((val, cell, ptr), shape=(len(ap), n_cells), dtype=float)
    order = np.argsort(ap, kind="stable")
    bounds = np.searchsorted(ap[order], np.arange(n_ap + 1))
    for a, y in enumerate(h0_arr):
        stars = order[bounds[a] : bounds[a + 1]]
        M = M_all[stars].toarray()
        yield *expected_terms(M, y, err[stars], edges, background, sharp), y


def laplace_rows(F, g, h0, delta=None, n_stars=None, mass=1.0):
    """Least-squares form of the quadratic ``(h-h0)' F (h-h0) + 2 g'(h-h0)``.

    Returns ``(Lt, target)`` with ``||Lt h - target||^2`` equal to that form
    plus ``delta ||h - h0||^2`` plus a constant. ``Lt = L^T`` for
    ``F + delta I = L L^T``. The ridge makes the empty cells (``F ~ 0``)
    invertible and carries their linear penalty. ``delta=None`` uses
    ``1e-3 * n_stars / mass**2`` (F scales as n_stars / mass**2, so the
    ridge is a fixed small fraction of the information per unit mass^2).
    """
    d = np.diag(F)
    if delta is None:
        if n_stars is None:
            msg = "laplace_rows: give delta or n_stars"
            raise ValueError(msg)
        delta = 1e-3 * n_stars / mass**2
    Fd = F + delta * np.eye(len(d))
    L = np.linalg.cholesky(Fd)
    Lt = L.T
    target = Lt @ (h0 - np.linalg.solve(Fd, g))
    return Lt, target


def stat_laplace(h, Lt, target, h0=None):
    """``||Lt h - target||^2``: the Laplace statistic up to a constant.

    With ``h0`` (the expansion point), returns it minus its value at ``h0``,
    computed without forming the constant: ``q.q - 2 r.q`` with
    ``q = Lt (h - h0)`` and ``r = target - Lt h0``. The constant ``||r||^2``
    (the squared Newton step to the cell-space MLE) is ~1e8 per aperture;
    left in, it costs float64 digits and stalls optimisers whose stopping
    rule is relative (L-BFGS-B). Report and minimise this form.
    """
    if h0 is not None:
        q = Lt @ (np.asarray(h) - h0)
        r = target - Lt @ h0
        return float(q @ q - 2.0 * (r @ q))
    r = Lt @ h - target
    return float(r @ r)


def sharpen_matrix(K, ndim=2):
    """``S``: ``[-1/12, 7/6, -1/12]`` along each axis of a K (``ndim=1``, K x K) or
    K x K (``ndim=2``, K^2 x K^2) grid.

    The design matrix ``M`` reads a cell mass as flat density inside the cell,
    which adds ``h^2/12`` per axis to a model whose cell masses already carry
    ``+h^2/12`` (Sheppard), so a fitted model comes out ``h^2/6`` too narrow
    in variance (about -0.24 km/s in sigma for 7.2 km/s cells at sigma 18).
    Using ``M @ S`` in place of ``M`` removes it to second order; ``S`` keeps
    the mass of interior cells and has negative side lobes. Symmetric in the
    two axes, so row- or column-major flattening gives the same matrix.
    """
    T = (
        np.diag(np.full(K, 7.0 / 6.0))
        + np.diag(np.full(K - 1, -1.0 / 12.0), 1)
        + np.diag(np.full(K - 1, -1.0 / 12.0), -1)
    )
    return T if ndim == 1 else np.kron(T, T)


def stat_exact(h, M, n_stars, mass):
    """``2 * (-log L)``, extended Poisson in mass units (see ``laplace_terms``)."""
    p = np.asarray(M, dtype=np.float64) @ h
    return float(2.0 * (-np.sum(np.log(np.maximum(p, 1e-300))) + n_stars / mass * np.sum(h)))


def stat_diag(h, d, sd):
    """DYNAMITE's diagonal chi2 against data ``d`` with errors ``sd``."""
    return float(np.sum(((h - d) / sd) ** 2))


def _cdf_regrid_matrix(src, dst):
    # Cubic-spline CDF regridding matrix matching Dynamite's cdf_regrid_matrix.
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    n = len(src) - 1
    cum = np.tril(np.ones((n + 1, n)), -1)
    at_dst = np.clip(dst, src[0], src[-1])
    interp = CubicSpline(src, np.eye(n + 1), bc_type="not-a-knot")(at_dst)
    return np.diff(interp @ cum, axis=0)


def shift_matrix(edges, m):
    """``S`` with ``S @ masses`` = the masses of the distribution shifted by ``-m``.

    Spline-CDF regrid with columns renormalised so mass shifted beyond the
    grid edges remains in the border bins (matching Dynamite's
    ``pm_shift_matrix``). Entries can be slightly negative from spline
    overshoot.
    """
    r = _cdf_regrid_matrix(np.asarray(edges) - m, edges)
    col = r.sum(axis=0)
    return np.divide(r, col, out=r, where=col > 0)


def shift_hist(h, edges_x, edges_y, m):
    """Histogram ``h`` (flat, row-major) shifted by ``-m`` (DYNAMITE convention)."""
    kx, ky = len(edges_x) - 1, len(edges_y) - 1
    H = np.asarray(h, dtype=float).reshape(kx, ky)
    return (shift_matrix(edges_x, m[0]) @ H @ shift_matrix(edges_y, m[1]).T).ravel()


def profile_shift(stat_of_h, h, edges_x, edges_y, cap):
    """Best shift ``s`` of the model ``h``: minimises ``stat_of_h(shift_hist(h, ..., -s))``.

    ``s`` is the offset of the data from the model (the model moved by ``+s``).
    Local Nelder-Mead from 0, capped at ``cap`` in norm as DYNAMITE's
    ``_pm_fit_shift`` is. Returns ``(s, value)``.
    """

    def f(s):
        return stat_of_h(shift_hist(h, edges_x, edges_y, -np.asarray(s)))

    d = 0.1 * cap
    r = optimize.minimize(
        f,
        np.zeros(2),
        method="Nelder-Mead",
        options={"xatol": 1e-5, "fatol": 1e-9, "initial_simplex": np.array([[0.0, 0.0], [d, 0.0], [0.0, d]])},
    )
    s = r.x if r.fun < f(np.zeros(2)) else np.zeros(2)
    n = np.hypot(*s)
    if n > cap:
        s = s * (cap / n)
    return s, f(s)
