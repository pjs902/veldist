"""Core physics of Bayesian LOSVD deconvolution for docs/examples.md.

Three-panel figure illustrating:
  (a) Intrinsic LOSVD and individual star error kernels.
  (b) Observed velocity distribution (intrinsic convolved with errors) vs. a
      single-Gaussian fit.
  (c) Posterior LOSVD recovered by KinematicSolver (default prior="gg_core").

Run from the docs/ directory.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import veldist

veldist.set_host_devices(4)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from veldist import KinematicSolver

BLUE = "#0072B2"
VERMILION = "#D55E00"
INK = "#111111"
GRAY = "#9E9E9E"

rng = np.random.default_rng(2024)

# True intrinsic two-component LOSVD
v_grid = np.linspace(-120.0, 120.0, 400)
core = np.exp(-0.5 * ((v_grid - 10.0) / 14.0) ** 2)
shoulder = 0.45 * np.exp(-0.5 * ((v_grid + 45.0) / 12.0) ** 2)
true_pdf = core + shoulder
true_pdf /= np.trapezoid(true_pdf, v_grid)
true_mean = float(np.trapezoid(v_grid * true_pdf, v_grid))
true_sig = float(np.sqrt(np.trapezoid((v_grid - true_mean) ** 2 * true_pdf, v_grid)))

# Sample N = 1500 stars with heteroscedastic measurement errors
N = 1500
max_pdf = float(true_pdf.max())
v_int_list = []
while len(v_int_list) < N:
    v_try = rng.uniform(v_grid[0], v_grid[-1], N * 3)
    p_try = np.interp(v_try, v_grid, true_pdf) / max_pdf
    accept = rng.uniform(0.0, 1.0, len(v_try)) < p_try
    v_int_list.extend(v_try[accept].tolist())
v_int = np.array(v_int_list[:N])

errors = 4.0 + 2.0 * np.abs(v_int) / 50.0 + rng.uniform(0.0, 2.0, N)
v_obs = v_int + rng.normal(0.0, errors)

# Run live 1D deconvolution with current default prior="gg_core"
solver = KinematicSolver()
solver.setup_grid(center=0.0, width=240.0, n_bins=55)
solver.add_data(vel=v_obs, err=errors)
solver.run(num_warmup=600, num_samples=1500, gpu=False, seed=2024, progress_bar=False)

vc = solver.grid["centers"]
pdf_density = np.asarray(solver.samples["intrinsic_pdf"]) / solver.grid["width"]
p16, med, p84 = np.percentile(pdf_density, [16, 50, 84], axis=0)

ymax = max(float(true_pdf.max()), float(p84.max())) * 1.40

fig, axes = plt.subplots(1, 3, figsize=(19.0, 6.2), sharey=True)

# ---- Panel (a): True LOSVD and individual error kernels ----
ax = axes[0]
ax.plot(v_grid, true_pdf, color=INK, linewidth=2.6, label=r"True LOSVD", zorder=5)

idx_show = rng.choice(N, 30, replace=False)
kernel_scale = max_pdf * 0.18
for i in idx_show:
    k = norm.pdf(v_grid, loc=v_obs[i], scale=errors[i])
    ax.plot(v_grid, k / k.max() * kernel_scale, color=BLUE, linewidth=0.8, alpha=0.22, zorder=2)

i_ex = idx_show[0]
k_ex = norm.pdf(v_grid, loc=v_obs[i_ex], scale=errors[i_ex])
ax.plot(
    v_grid,
    k_ex / k_ex.max() * kernel_scale,
    color=BLUE,
    linewidth=2.2,
    zorder=4,
    label=rf"Star kernel ($\varepsilon = {errors[i_ex]:.1f}\,\mathrm{{km\,s^{{-1}}}}$)",
)
ax.axvline(v_obs[i_ex], color=BLUE, linewidth=1.2, linestyle=":", alpha=0.8, zorder=3)
ax.set_ylabel(r"Probability density ($\mathrm{km^{-1}\,s}$)")
ax.set_title(r"(a) Intrinsic LOSVD \& error kernels", pad=12)
ax.legend(loc="upper left", fontsize=15.5, borderaxespad=0.6)

# ---- Panel (b): Observed distribution ----
ax = axes[1]
ax.hist(
    v_obs,
    bins=26,
    density=True,
    color=GRAY,
    alpha=0.50,
    edgecolor="none",
    label=rf"Observed ($N = {N}$)",
    zorder=2,
)
mu_obs, sig_obs = float(np.mean(v_obs)), float(np.std(v_obs))
ax.plot(
    v_grid,
    norm.pdf(v_grid, mu_obs, sig_obs),
    color=VERMILION,
    linewidth=2.5,
    linestyle="--",
    label=rf"Gaussian fit ($\sigma = {sig_obs:.0f}\,\mathrm{{km\,s^{{-1}}}}$)",
    zorder=4,
)
ax.plot(
    v_grid,
    true_pdf,
    color=INK,
    linewidth=2.3,
    linestyle="-",
    label=rf"True LOSVD ($\sigma = {true_sig:.0f}\,\mathrm{{km\,s^{{-1}}}}$)",
    zorder=5,
)
ax.set_title(r"(b) Observed (intrinsic $\otimes$ errors)", pad=12)
ax.legend(loc="upper left", fontsize=15.5, borderaxespad=0.6)

# ---- Panel (c): Recovered LOSVD ----
ax = axes[2]
ax.fill_between(vc, p16, p84, color=BLUE, alpha=0.28, label=r"$68\%$ credible interval", zorder=2)
ax.plot(vc, med, color=BLUE, linewidth=2.6, label=r"Posterior median (\texttt{gg\_core})", zorder=3)
ax.plot(v_grid, true_pdf, color=INK, linewidth=2.3, linestyle="--", label=r"True LOSVD", zorder=5)
ax.set_title(r"(c) Recovered LOSVD", pad=12)
ax.legend(loc="upper left", fontsize=15.5, borderaxespad=0.6)

for ax in axes:
    ax.set_xlim(-120.0, 120.0)
    ax.set_ylim(0.0, ymax)
    ax.set_xticks([-100, -50, 0, 50, 100])
    ax.set_xlabel(r"$v_{\mathrm{los}}$ ($\mathrm{km\,s^{-1}}$)")

fig.savefig("images/fig_deconvolution.png", dpi=240)
print(f"Saved: images/fig_deconvolution.png (true_sig={true_sig:.1f}, sig_obs={sig_obs:.1f})")
