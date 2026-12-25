"""The one reader of parameters_pot.in, the potential file that the orbit integrator reads. All masses in Msun, radii in arcsec."""
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.special import erf

R = np.array([1.0, 2, 3, 5, 7.5, 10, 15, 20, 30, 50, 100])

# 48-point Gauss-Legendre nodes and weights mapped from [-1, 1] to mu in [0, 1]
_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)
_GL_MU = 0.5 * (_GL_X + 1.0)
_GL_WMU = 0.5 * _GL_W


class Pot(NamedTuple):
    """Gaussians are rows (surface density / M/L, sigma, q, twist); stars come first in the file, then the dark remnants."""

    stars: np.ndarray
    remnants: np.ndarray
    ml: float
    bh: float
    pc: float  # pc per arcsec
    theta: float = 90.0  # inclination in degrees (line n+2 of parameters_pot.in; 90 = edge-on)


def read_pot(infil: Path | str, n_stars: int | None = None) -> Pot:
    """Read parameters_pot.in from ``infil`` into a :class:`Pot`."""
    x = [ln.split() for ln in (Path(infil) / "parameters_pot.in").read_text().splitlines()]
    n = int(x[0][0])
    g = np.array(x[1 : n + 1], dtype=float)
    if n_stars is None:
        k = int(g[:, 1].argmax()) + 1  # stars are in order of size and their last Gaussian (~1773") is the largest of all
    else:
        k = int(n_stars)
        if not (0 <= k <= n):
            msg = f"n_stars={k} out of range for {n} Gaussians in {infil}"
            raise ValueError(msg)
    return Pot(
        stars=g[:k],
        remnants=g[k:],
        ml=float(x[n + 3][0]),
        bh=float(x[n + 4][0]),
        pc=float(x[n + 1][0]) * 1e6 * np.pi / 648000,
        theta=float(x[n + 2][0]),
    )


def masses(g: np.ndarray, pot: Pot) -> np.ndarray:
    """Total mass of each Gaussian."""
    if len(g) == 0:
        return np.zeros(0, dtype=float)
    return 2 * np.pi * g[:, 0] * (g[:, 1] * pot.pc) ** 2 * g[:, 2] * pot.ml


def _sph_frac(u: np.ndarray) -> np.ndarray:
    """Fraction of a spherical Gaussian's mass inside radius u * sigma."""
    return erf(u / np.sqrt(2.0)) - np.sqrt(2.0 / np.pi) * u * np.exp(-0.5 * u**2)


def _deproject_oblate(sigma_obs: np.ndarray, q_obs: np.ndarray, theta_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Deproject observed oblate Gaussians (q_obs < 0.999) at inclination ``theta_deg`` to (q_intr, sigma_intr)."""
    th = np.radians(theta_deg)
    sin2, cos2 = float(np.sin(th) ** 2), float(np.cos(th) ** 2)
    q_intr2 = (q_obs**2 - cos2) / sin2 if sin2 > 0 else np.full_like(q_obs, -1.0)
    if sin2 <= 0 or np.any(q_intr2 <= 0):
        msg = f"Cannot deproject q_obs={q_obs.tolist()} at inclination theta={theta_deg} deg"
        raise ValueError(msg)
    return np.sqrt(q_intr2), sigma_obs


def inside(g: np.ndarray, pot: Pot, r: np.ndarray | float) -> np.ndarray:
    """Exact spherical enclosed mass of Gaussians ``g`` inside each radius ``r`` (arcsec).

    Spherical Gaussians (``q_obs >= 0.999``, e.g. remnants) use the fast closed-form ``erf`` expression.
    Flattened Gaussians (``q_obs < 0.999``) are deprojected at ``pot.theta`` to intrinsic oblate
    ``(q_intr, sigma_intr)`` and integrated over ``mu in [0, 1]`` with 48-point Gauss-Legendre quadrature.
    """
    r_arr = np.atleast_1d(np.asarray(r, dtype=float))
    if len(g) == 0:
        return np.zeros(len(r_arr), dtype=float)
    m = masses(g, pot)
    q_obs = g[:, 2]
    sph = q_obs >= 0.999
    out = np.zeros(len(r_arr), dtype=float)
    if np.any(sph):
        u = r_arr[:, None] / g[sph, 1]
        out += (m[sph] * _sph_frac(u)).sum(axis=1)
    if np.any(~sph):
        flat = ~sph
        q_intr, sig_intr = _deproject_oblate(g[flat, 1], q_obs[flat], pot.theta)
        # alpha(mu) = sqrt(1 + (1/q^2 - 1) mu^2); shape (n_flat, n_mu)
        alpha = np.sqrt(1.0 + (1.0 / q_intr[:, None] ** 2 - 1.0) * _GL_MU[None, :] ** 2)
        # u has shape (n_r, n_flat, n_mu)
        u = (r_arr[:, None, None] / sig_intr[None, :, None]) * alpha[None, :, :]
        frac = ((_sph_frac(u) / (alpha[None, :, :] ** 3)) @ _GL_WMU) / q_intr[None, :]
        out += (m[flat][None, :] * frac).sum(axis=1)
    return out


def profile(infil: Path | str, n_stars: int | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """M_BH, remnants(<R), stars(<R) in Msun from parameters_pot.in."""
    p = read_pot(infil, n_stars=n_stars)
    return p.bh, inside(p.remnants, p, R), inside(p.stars, p, R)
