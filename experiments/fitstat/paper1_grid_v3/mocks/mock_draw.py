"""Pure-numpy parametric-bootstrap draws for the Grid v4 exact per-star likelihood.

Everything here works in the FINAL (solver) frame: PM cells are x-East, cell = ix * K + iy;
LOS cells are the vcent grid. The builder flips PM vx/cov12 internally, so `mock_pm_bins`
draws in the final frame and hands un-flipped velocities back to the builder.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf


def _pick_cells(h_ap: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n cell indices from the normalised model cell masses of one aperture."""
    h = np.maximum(np.asarray(h_ap, dtype=np.float64), 0.0)
    tot = h.sum()
    if not tot > 0.0:
        msg = "aperture has no model mass"
        raise ValueError(msg)
    return rng.choice(h.size, size=n, p=h / tot)


def mock_pm_bins(
    bins: list[dict[str, np.ndarray] | None],
    h: np.ndarray,
    width: float,
    k: int,
    *,
    flip_vx: bool,
    rng: np.random.Generator,
) -> list[dict[str, np.ndarray] | None]:
    """Replace pm1/pm2 of each aperture by truth draws + each star's own error (builder's clipping rules)."""
    if h.shape != (len(bins), k * k):
        msg = f"h {h.shape} does not match {len(bins)} apertures x {k}^2 cells"
        raise ValueError(msg)
    dv = width / k
    sgn = -1.0 if flip_vx else 1.0
    out: list[dict[str, np.ndarray] | None] = []
    for a, bd in enumerate(bins):
        if bd is None or len(bd["pm1"]) == 0:
            out.append(bd)
            continue
        n = len(bd["pm1"])
        cov = np.asarray(bd["cov"], dtype=np.float64)
        s1 = np.sqrt(np.maximum(cov[:, 0, 0], 1e-6))
        s2 = np.sqrt(np.maximum(cov[:, 1, 1], 1e-6))
        rho = np.clip(sgn * cov[:, 0, 1] / (s1 * s2), -0.95, 0.95)  # final-frame correlation
        c = _pick_cells(h[a], n, rng)
        u = rng.random((n, 2))
        v1 = -0.5 * width + ((c // k) + u[:, 0]) * dv
        v2 = -0.5 * width + ((c % k) + u[:, 1]) * dv
        z = rng.standard_normal((n, 2))
        v1 = v1 + s1 * z[:, 0]
        v2 = v2 + s2 * (rho * z[:, 0] + np.sqrt(1.0 - rho**2) * z[:, 1])
        out.append({"pm1": v1, "pm2": sgn * v2, "cov": cov.copy()})
    return out


def mock_los_velocities(
    ap: np.ndarray, err: np.ndarray, h: np.ndarray, vcent: np.ndarray, dv: float, rng: np.random.Generator
) -> np.ndarray:
    """Truth draw from each star's aperture cell masses (uniform in cell) + that star's Gaussian error."""
    if h.shape[1] != len(vcent):
        msg = f"h has {h.shape[1]} cells, vcent has {len(vcent)}"
        raise ValueError(msg)
    v = np.empty(len(ap))
    e = np.maximum(np.asarray(err, dtype=np.float64), 1e-4)  # builder's floor
    for a in np.unique(ap):
        m = ap == a
        c = _pick_cells(h[a], int(m.sum()), rng)
        v[m] = vcent[c] + (rng.random(c.size) - 0.5) * dv + e[m] * rng.standard_normal(c.size)
    return v


def recover_gaussian_1d(cells: np.ndarray, mass: np.ndarray, vcent: np.ndarray, dv: float) -> tuple[float, float, bool]:
    """Invert one builder LOS kernel row (Gaussian integrated over cells) to (v_obs, err, fitted).

    Needed only for RVS, whose raw (v, err) are not in the repo. Rows with fewer than 3 cells
    (error well below the cell size, so sigma is unidentifiable) and rows whose fit residual stays
    above 1e-9 return the moment estimate with fitted=False; for <3 cells err = 0.15 dv.
    """
    vc = vcent[cells]
    m = mass.astype(np.float64)
    v0 = float(np.sum(m * vc))
    if len(cells) < 3:
        return v0, 0.15 * dv, False
    s0 = np.sqrt(max(float(np.sum(m * (vc - v0) ** 2)) - dv**2 / 12.0, (0.1 * dv) ** 2))
    lo, hi = vc - 0.5 * dv, vc + 0.5 * dv

    def resid(p: np.ndarray) -> np.ndarray:
        s = np.sqrt(2.0) * np.exp(p[1])
        pred = 0.5 * (erf((hi - p[0]) / s) - erf((lo - p[0]) / s))
        return pred / max(pred.sum(), 1e-300) - m

    # multi-start: edge-clipped wide kernels have a flat likelihood in sigma
    sols = [least_squares(resid, [v0, np.log(s0 * f)], xtol=1e-12, ftol=1e-12, gtol=1e-12) for f in (1.0, 2.0, 4.0)]
    sol = min(sols, key=lambda s: s.cost)
    if sol.cost > 1e-9:
        return v0, float(s0), False
    return float(sol.x[0]), float(np.exp(sol.x[1])), True
