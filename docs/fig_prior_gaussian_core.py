"""Gaussian-core plus RW-3 residual prior realisations for docs/theory.md.

Shows how sigma3 controls departures from the parametric core: at sigma3 = 0
every draw is an exact Gaussian (v0, s0); larger sigma3 lets the projected
RW-3 residual add non-Gaussian structure on top of that same core. Pure
NumPy/SciPy; run from the docs/ directory.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp, softmax

BLUE = "#0072B2"

rng = np.random.default_rng(12345)

K = 60
edges = np.linspace(-300.0, 300.0, K + 1)
v = 0.5 * (edges[:-1] + edges[1:])
dv = float(edges[1] - edges[0])
n_draws = 20
sigma3_vals = [0.0, 1.0, 4.0]
labels = [
    r"(a) $\sigma_3 = 0$ (exact Gaussian core)",
    r"(b) $\sigma_3 = 1$ (moderate deviation)",
    r"(c) $\sigma_3 = 4$ (strongly non-Gaussian)",
]


def null_space_basis(n_bins: int, rw_order: int) -> np.ndarray:
    idx = np.arange(n_bins, dtype=float)
    u = 2.0 * (idx - idx.mean()) / (n_bins - 1)
    vander = np.vander(u, N=rw_order, increasing=True)
    q, _ = np.linalg.qr(vander)
    return q


def rw_deviation_scale(n_bins: int, rw_order: int) -> float:
    q = null_space_basis(n_bins, rw_order)
    proj = np.eye(n_bins) - q @ q.T
    lo = np.tril(np.ones((n_bins, n_bins)))
    a = np.linalg.matrix_power(lo, rw_order)
    var = np.clip(np.diag(proj @ (a @ a.T) @ proj.T), 1e-300, None)
    return float(1.0 / np.sqrt(np.exp(np.mean(np.log(var)))))


rw_order = 3
scale = rw_deviation_scale(K, rw_order)
q = null_space_basis(K, rw_order)
gl_offs = 0.5 * dv * np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])

# Reuse (v0, s0, d3) across all three panels so only sigma3 changes.
v0s = rng.normal(0.0, 50.0, n_draws)
s0s = rng.lognormal(np.log((v.max() - v.min()) / 10.0), 0.4, n_draws)
d3s = rng.normal(size=(n_draws, K))

fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), sharey=True)

for ax, sigma3, label in zip(axes, sigma3_vals, labels):
    for v0, s0, d3 in zip(v0s, s0s, d3s):
        d_nodes = (v[None, :] + gl_offs[:, None] - v0) / max(s0, 1e-3)
        core = logsumexp(-0.5 * d_nodes**2, axis=0)

        w = (d3 * sigma3 * scale).copy()
        for _ in range(rw_order):
            w = np.cumsum(w)
        deviation = w - q @ (q.T @ w)

        curve = softmax(core + deviation)
        ax.plot(v, curve, color=BLUE, alpha=0.42, linewidth=1.6)

    ax.set_title(label, pad=12)
    ax.set_xlabel(r"Velocity ($\mathrm{km\,s^{-1}}$)")
    ax.set_xlim(-300.0, 300.0)
    ax.set_xticks([-200, -100, 0, 100, 200])
    ax.set_ylim(0.0, 0.19)

axes[0].set_ylabel(r"Probability mass")

fig.savefig("images/fig_prior_gaussian_core.png", dpi=240)
print("Saved: images/fig_prior_gaussian_core.png")
