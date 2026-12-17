"""Design matrix illustration for docs/theory.md.

Shows the N x K design matrix M for a synthetic sample sorted by measurement
uncertainty and highlights three individual rows (small, medium, and large
measurement errors). Pure NumPy/SciPy; run from the docs/ directory.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import norm

BLUE = "#0072B2"
AMBER = "#E69F00"
VERMILION = "#D55E00"
GRAY = "#7F7F7F"

rng = np.random.default_rng(99)

# Synthetic dataset: N stars on a K-bin velocity grid
K = 50
v_edges = np.linspace(-150.0, 150.0, K + 1)
v_centers = 0.5 * (v_edges[:-1] + v_edges[1:])

N = 60
v_true = rng.normal(0.0, 30.0, N)
errors = rng.uniform(5.0, 40.0, N)
v_obs = v_true + rng.normal(0.0, errors)

order = np.argsort(errors)
v_obs = v_obs[order]
errors = errors[order]

# Exact CDF-difference design matrix
M = (
    norm.cdf(v_edges[1:][None, :], loc=v_obs[:, None], scale=errors[:, None])
    - norm.cdf(v_edges[:-1][None, :], loc=v_obs[:, None], scale=errors[:, None])
)

idx_small = int(np.argmin(errors))
idx_medium = int(np.argmin(np.abs(errors - np.median(errors))))
idx_large = int(np.argmax(errors))
highlight = [idx_small, idx_medium, idx_large]
colors = [BLUE, AMBER, VERMILION]
row_labels = [
    rf"Star {idx_small + 1:02d}: $\varepsilon = {errors[idx_small]:.1f}\,\mathrm{{km\,s^{{-1}}}}$",
    rf"Star {idx_medium + 1:02d}: $\varepsilon = {errors[idx_medium]:.1f}\,\mathrm{{km\,s^{{-1}}}}$",
    rf"Star {idx_large + 1:02d}: $\varepsilon = {errors[idx_large]:.1f}\,\mathrm{{km\,s^{{-1}}}}$",
]

fig, (ax_mat, ax_rows) = plt.subplots(
    1,
    2,
    figsize=(16.0, 6.2),
    gridspec_kw={"width_ratios": [1.35, 1.0]},
)

# Panel (a): Full design matrix M
im = ax_mat.imshow(
    M,
    aspect="auto",
    origin="upper",
    cmap="Blues",
    extent=[v_centers[0], v_centers[-1], N + 0.5, 0.5],
    interpolation="nearest",
)
for idx, col in zip(highlight, colors):
    ax_mat.axhline(idx + 1, color=col, linewidth=2.2, alpha=0.9)

divider = make_axes_locatable(ax_mat)
cax = divider.append_axes("right", size="4.5%", pad=0.14)
cbar = fig.colorbar(im, cax=cax)
cbar.set_label(r"$M_{ij}$")

ax_mat.set_xlabel(r"Velocity bin centre ($\mathrm{km\,s^{-1}}$)")
ax_mat.set_ylabel(r"Star index (sorted by $\varepsilon$)")
ax_mat.set_title(r"(a) Design matrix $\mathbf{M}$", pad=12)
ax_mat.text(
    0.03,
    0.94,
    r"small $\varepsilon$",
    transform=ax_mat.transAxes,
    va="top",
    ha="left",
    fontsize=17,
    color="#333333",
    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 2.0},
)
ax_mat.text(
    0.03,
    0.06,
    r"large $\varepsilon$",
    transform=ax_mat.transAxes,
    va="bottom",
    ha="left",
    fontsize=17,
    color="#333333",
    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 2.0},
)

# Panel (b): Three individual rows of M
for i in range(N):
    ax_rows.axvline(v_obs[i], color=GRAY, linewidth=0.4, alpha=0.16, zorder=0)

for idx, col, lbl in zip(highlight, colors, row_labels):
    ax_rows.plot(v_centers, M[idx], color=col, linewidth=2.6, label=lbl, zorder=4)
    ax_rows.axvline(v_obs[idx], color=col, linewidth=1.2, linestyle=":", alpha=0.8, zorder=3)

ax_rows.set_xlabel(r"Velocity bin centre ($\mathrm{km\,s^{-1}}$)")
ax_rows.set_ylabel(r"$M_{ij}$")
ax_rows.set_title(r"(b) Individual rows of $\mathbf{M}$", pad=12)
ax_rows.set_xlim(v_centers[0], v_centers[-1])
ax_rows.set_ylim(0.0, float(M[idx_small].max()) * 1.38)
ax_rows.legend(loc="upper left", fontsize=15.5, borderaxespad=0.6)

fig.savefig("images/fig_design_matrix.png", dpi=240)
print("Saved: images/fig_design_matrix.png")
