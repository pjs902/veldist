"""Legacy RW1 random-walk prior realisations for docs/theory.md.

Shows how the smoothing scale sigma_smooth controls draws from the intrinsic
first-order random walk prior, which shrinks toward a uniform distribution
across the grid. Pure NumPy/SciPy; run from the docs/ directory.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax

BLUE = "#0072B2"
INK = "#111111"

rng = np.random.default_rng(12345)

K = 60
v = np.linspace(-300.0, 300.0, K)
n_draws = 20
sigma_smooth_vals = [0.02, 0.10, 0.50]
labels = [
    r"(a) $\sigma_{\mathrm{smooth}} = 0.02$ (smooth)",
    r"(b) $\sigma_{\mathrm{smooth}} = 0.10$ (intermediate)",
    r"(c) $\sigma_{\mathrm{smooth}} = 0.50$ (flexible)",
]

fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), sharey=False)

for i, (ax, sigma, label) in enumerate(zip(axes, sigma_smooth_vals, labels)):
    ymax = 0.0
    for _ in range(n_draws):
        steps = rng.normal(0.0, sigma, size=K - 1)
        raw = np.concatenate([[0.0], np.cumsum(steps)])
        u = raw - raw.mean()
        w = softmax(u)
        ymax = max(ymax, float(w.max()))
        ax.plot(v, w, color=BLUE, alpha=0.38, linewidth=1.6)

    ax.axhline(
        1.0 / K,
        color=INK,
        linewidth=2.2,
        linestyle="--",
        label=r"Uniform limit ($1/K$)",
        zorder=5,
    )
    ax.set_title(label, pad=12)
    ax.set_xlabel(r"Velocity ($\mathrm{km\,s^{-1}}$)")
    ax.set_xlim(-300.0, 300.0)
    ax.set_xticks([-200, -100, 0, 100, 200])
    ax.set_ylim(0.0, ymax * (1.28 if i == 0 else 1.15))

axes[0].set_ylabel(r"Probability mass")
axes[0].legend(loc="upper right", fontsize=17)

fig.savefig("images/fig_prior.png", dpi=240)
print("Saved: images/fig_prior.png")
