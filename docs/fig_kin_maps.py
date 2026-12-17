"""Kinematic maps for docs/examples.md.

Runs fit_all_bins (default prior="gg_core", multinomial_floor=True) on a
synthetic 5 x 5-bin rotating cluster with a radial dispersion gradient and
compares the recovered mean velocity map and naive vs. deconvolved dispersion
bias against the known truth. Run from docs/.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import veldist

veldist.set_host_devices(4)

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

from veldist import fit_all_bins
from veldist.analysis import compute_summary_maps

rng = np.random.default_rng(2025)

# Synthetic 5 x 5-bin cluster: solid-body rotating core + radially declining sigma
nx, ny = 5, 5
step = 9.0
x_arcsec = np.linspace(-18.0, 18.0, nx)
y_arcsec = np.linspace(-18.0, 18.0, ny)
xx, yy = np.meshgrid(x_arcsec, y_arcsec)
xbin, ybin = xx.ravel(), yy.ravel()
n_bins = len(xbin)

r = np.hypot(xbin, ybin)
r_core = 12.0
a_rot = 2.5
r_safe = np.where(r > 0.0, r, 1.0)
v_rot = np.where(r < r_core, a_rot * xbin, a_rot * r_core * xbin / r_safe)
v_rot = np.where(r == 0.0, 0.0, v_rot)
sigma_true = 20.0 + 5.0 * np.exp(-((r / 8.0) ** 2))

n_per_bin = 50
bin_data_list = []
naive_sigma = np.empty(n_bins)
for i in range(n_bins):
    ei = rng.uniform(6.0, 12.0, n_per_bin)
    vi = rng.normal(v_rot[i], sigma_true[i], n_per_bin)
    vi_obs = vi + rng.normal(0.0, ei)
    bin_data_list.append({"vel": vi_obs, "err": ei})
    naive_sigma[i] = float(np.std(vi_obs))

solvers = fit_all_bins(
    bin_data_list,
    grid_kwargs={"center": 0.0, "width": 160.0, "n_bins": 40},
    run_kwargs={"num_warmup": 350, "num_samples": 600, "gpu": False, "seed": 42},
    min_stars=15,
    show_progress=False,
)
maps = compute_summary_maps(solvers)

v_rec = maps["v_mean"]["median"].reshape(ny, nx)
deconv_sigma = maps["sigma"]["median"]
naive_bias = (naive_sigma - sigma_true).reshape(ny, nx)
deconv_bias = (deconv_sigma - sigma_true).reshape(ny, nx)

mean_abs_naive = float(np.mean(np.abs(naive_bias)))
mean_abs_deconv = float(np.mean(np.abs(deconv_bias)))
print(f"mean |sigma bias|: naive={mean_abs_naive:.2f} km/s, veldist={mean_abs_deconv:.2f} km/s")

# Cell edges for crisp pcolormesh maps
x_edges = np.linspace(x_arcsec[0] - step / 2.0, x_arcsec[-1] + step / 2.0, nx + 1)
y_edges = np.linspace(y_arcsec[0] - step / 2.0, y_arcsec[-1] + step / 2.0, ny + 1)

fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.8))

# Panel (a): Recovered rotation
vmax_v = float(np.nanpercentile(np.abs(v_rec), 98))
norm_v = mcolors.TwoSlopeNorm(vcenter=0.0, vmin=-vmax_v, vmax=vmax_v)
im0 = axes[0].pcolormesh(x_edges, y_edges, v_rec, cmap="RdBu_r", norm=norm_v, shading="flat")
cax0 = make_axes_locatable(axes[0]).append_axes("right", size="5%", pad=0.14)
fig.colorbar(im0, cax=cax0, label=r"Recovered $V$ ($\mathrm{km\,s^{-1}}$)")
axes[0].set_title(r"(a) Recovered rotation $V$", pad=12)

# Panels (b, c): Shared diverging scale for dispersion bias
bias_vmax = float(np.nanpercentile(np.abs(np.concatenate([naive_bias.ravel(), deconv_bias.ravel()])), 98))
norm_b = mcolors.TwoSlopeNorm(vcenter=0.0, vmin=-bias_vmax, vmax=bias_vmax)

im1 = axes[1].pcolormesh(x_edges, y_edges, naive_bias, cmap="RdBu_r", norm=norm_b, shading="flat")
cax1 = make_axes_locatable(axes[1]).append_axes("right", size="5%", pad=0.14)
fig.colorbar(im1, cax=cax1, label=r"$\sigma_{\mathrm{naive}} - \sigma_{\mathrm{true}}$ ($\mathrm{km\,s^{-1}}$)")
axes[1].set_title(
    rf"(b) Naive $\sigma$ bias ($\langle|\Delta\sigma|\rangle = {mean_abs_naive:.1f}\,\mathrm{{km\,s^{{-1}}}}$)",
    pad=12,
)

im2 = axes[2].pcolormesh(x_edges, y_edges, deconv_bias, cmap="RdBu_r", norm=norm_b, shading="flat")
cax2 = make_axes_locatable(axes[2]).append_axes("right", size="5%", pad=0.14)
fig.colorbar(im2, cax=cax2, label=r"$\sigma_{\mathrm{veldist}} - \sigma_{\mathrm{true}}$ ($\mathrm{km\,s^{-1}}$)")
axes[2].set_title(
    rf"(c) \texttt{{veldist}} $\sigma$ bias ($\langle|\Delta\sigma|\rangle = {mean_abs_deconv:.1f}\,\mathrm{{km\,s^{{-1}}}}$)",
    pad=12,
)

for ax in axes:
    ax.set_aspect("equal")
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_ylim(y_edges[0], y_edges[-1])
    ax.set_xticks([-20, -10, 0, 10, 20])
    ax.set_yticks([-20, -10, 0, 10, 20])
    ax.set_xlabel(r"$x$ (arcsec)")
    ax.set_ylabel(r"$y$ (arcsec)")

fig.savefig("images/fig_kin_maps.png", dpi=240)
print("Saved: images/fig_kin_maps.png")
