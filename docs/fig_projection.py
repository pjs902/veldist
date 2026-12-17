"""Null-space projection illustration for docs/theory.md.

Shows one draw of a triple-integrated random walk w, its least-squares
quadratic fit Q Q^T w, and the projected orthogonal residual w - Q Q^T w
added to the parametric core. Pure NumPy; run from the docs/ directory.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
GRAY = "#7F7F7F"

rng = np.random.default_rng(7)

n_bins = 60
idx = np.arange(n_bins, dtype=float)
centers = idx - idx.mean()

# Triple-integrated random walk (same construction as generate_gaussian_core_curve)
d3 = rng.normal(size=n_bins)
w = d3.copy()
for _ in range(3):
    w = np.cumsum(w)
w /= np.std(w)

# Least-squares quadratic fit Q Q^T w and orthogonal residual
quad_coeffs = np.polyfit(idx, w, deg=2)
quad_fit = np.polyval(quad_coeffs, idx)
residual = w - quad_fit

fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8))

# Panel (a)
ax = axes[0]
ax.axhline(0.0, color=GRAY, linewidth=1.0, linestyle="--", alpha=0.6)
ax.plot(centers, w, color=BLUE, linewidth=2.6)
ax.set_title(r"(a) Triple-integrated RW $w$", pad=12)
ax.set_ylabel(r"Log-density units")

# Panel (b)
ax = axes[1]
ax.axhline(0.0, color=GRAY, linewidth=1.0, linestyle="--", alpha=0.6)
ax.plot(centers, w, color=BLUE, linewidth=2.0, alpha=0.45, label=r"$w$")
ax.plot(centers, quad_fit, color=VERMILION, linewidth=2.8, label=r"$QQ^\top w$ (quadratic fit)")
ax.set_title(r"(b) Quadratic trend in $w$", pad=12)
ax.legend(loc="lower left", fontsize=17)

# Panel (c)
ax = axes[2]
ax.axhline(0.0, color=GRAY, linewidth=1.0, linestyle="--", alpha=0.6)
ax.plot(centers, residual, color=TEAL, linewidth=2.6)
ax.set_title(r"(c) Projected residual $w - QQ^\top w$", pad=12)

for ax in axes:
    ax.set_xlabel(r"Bin index (centred)")
    ax.set_xlim(centers[0] - 2.0, centers[-1] + 2.0)

fig.savefig("images/fig_projection.png", dpi=240)
print("Saved: images/fig_projection.png")
