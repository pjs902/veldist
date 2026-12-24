"""The one reader of parameters_pot.in, the potential file that the orbit integrator reads. All masses in Msun, radii in arcsec."""
from typing import NamedTuple

import numpy as np
from scipy.special import erf


class Pot(NamedTuple):
    """Gaussians are rows (surface density / M/L, sigma, q, twist); stars come first in the file, then the dark remnants."""

    stars: np.ndarray
    remnants: np.ndarray
    ml: float
    bh: float
    pc: float  # pc per arcsec


def read_pot(infil):
    x = [ln.split() for ln in (infil / "parameters_pot.in").read_text().splitlines()]
    n = int(x[0][0])
    g = np.array(x[1 : n + 1], float)
    k = int(g[:, 1].argmax()) + 1  # stars are in order of size and their last Gaussian (1773") is the largest of all
    assert k in (10, 14), k
    return Pot(g[:k], g[k:], float(x[n + 3][0]), float(x[n + 4][0]), float(x[n + 1][0]) * 1e6 * np.pi / 648000)


def masses(g, pot):
    """Total mass of each Gaussian."""
    return 2 * np.pi * g[:, 0] * (g[:, 1] * pot.pc) ** 2 * g[:, 2] * pot.ml


def inside(g, pot, r):
    """Mass of the Gaussians g inside each radius r. shortcut: Gaussians taken as spherical; needs the flattened integral if stars matter beyond ~50"."""
    u = np.atleast_1d(r)[:, None] / g[:, 1]
    return (masses(g, pot) * (erf(u / np.sqrt(2)) - np.sqrt(2 / np.pi) * u * np.exp(-(u**2) / 2))).sum(1)
