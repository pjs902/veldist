"""2D proper-motion Bayesian deconvolution demo for docs/examples.md.

Runs live KinematicSolver2D inference (default prior="gg_core") on a synthetic
tilted, anisotropic proper-motion bin drawn from HST_FAINT's calibrated error
distribution, and compares recovered 2D density contours and within-cell
corrected moments against both the truth and raw sample statistics. Run from
docs/.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import multivariate_normal

from veldist.calibration2d import HST_FAINT, _moments_from_pdf_samples_2d
from veldist.veldist2d import KinematicSolver2D

BLUE = "#0072B2"
VERMILION = "#D55E00"
INK = "#111111"
GRAY = "#7F7F7F"

rng = np.random.default_rng(11)

sr = HST_FAINT.sigma_ref
true_mean = np.array([0.3 * sr, -0.2 * sr])
true_sx, true_sy, true_rho = 1.1 * sr, 0.7 * sr, 0.35
true_cov = np.array(
    [
        [true_sx**2, true_rho * true_sx * true_sy],
        [true_rho * true_sx * true_sy, true_sy**2],
    ]
)

N = HST_FAINT.n_stars
v_int = rng.multivariate_normal(true_mean, true_cov, size=N)
sigma_err = HST_FAINT.draw_errors(N, rng)
cov_err = np.zeros((N, 2, 2))
cov_err[:, 0, 0] = sigma_err**2
cov_err[:, 1, 1] = sigma_err**2

pm1 = v_int[:, 0] + rng.normal(0.0, sigma_err)
pm2 = v_int[:, 1] + rng.normal(0.0, sigma_err)

# Naive (non-deconvolved) sample moments
naive_mx, naive_my = float(pm1.mean()), float(pm2.mean())
naive_c = np.cov(np.vstack([pm1, pm2]))
naive_sx, naive_sy = float(np.sqrt(naive_c[0, 0])), float(np.sqrt(naive_c[1, 1]))
naive_rho = float(naive_c[0, 1] / (naive_sx * naive_sy))

# Live 2D inference with default prior="gg_core"
solver = KinematicSolver2D()
solver.setup_grid(center=(0.0, 0.0), width=(HST_FAINT.grid_width,) * 2, n_bins=27)
solver.add_data(pm1=pm1, pm2=pm2, cov=cov_err)
solver.run(num_warmup=400, num_samples=1000, gpu=False, seed=11)

pdf_mass = np.asarray(solver.samples["intrinsic_pdf"])
mx_s, my_s, sx_s, sy_s, rho_s = _moments_from_pdf_samples_2d(
    pdf_mass, solver.grid["centers_2d"], solver.grid
)


def med_h68(arr: np.ndarray) -> tuple[float, float]:
    p16, p50, p84 = np.percentile(arr, [16, 50, 84])
    return float(p50), float(0.5 * (p84 - p16))


rmx, dmx = med_h68(mx_s)
rmy, dmy = med_h68(my_s)
rsx, dsx = med_h68(sx_s)
rsy, dsy = med_h68(sy_s)
rrho, drho = med_h68(rho_s)

print(
    f"Truth:   mu=({true_mean[0]:+.1f}, {true_mean[1]:+.1f}), "
    f"sigma=({true_sx:.1f}, {true_sy:.1f}), rho={true_rho:+.2f}"
)
print(
    f"veldist: mu=({rmx:+.1f}+/-{dmx:.1f}, {rmy:+.1f}+/-{dmy:.1f}), "
    f"sigma=({rsx:.1f}+/-{dsx:.1f}, {rsy:.1f}+/-{dsy:.1f}), rho={rrho:+.2f}+/-{drho:.2f}"
)
print(
    f"Naive:   mu=({naive_mx:+.1f}, {naive_my:+.1f}), "
    f"sigma=({naive_sx:.1f}, {naive_sy:.1f}), rho={naive_rho:+.2f}"
)

# Convert posterior median mass to density for matching contour levels
med_density = np.median(pdf_mass, axis=0) / solver.grid["area"]
med_grid = med_density.reshape(solver.grid["shape"]).T
cx, cy = solver.grid["centers_x"], solver.grid["centers_y"]

# Fine grid for crisp analytic truth contours
fine = np.linspace(cx[0], cx[-1], 180)
xx, yy = np.meshgrid(fine, fine)
true_density = multivariate_normal(true_mean, true_cov).pdf(np.dstack([xx, yy]))
# Matched density contour levels (10%, 30%, 55%, 80% of true peak)
peak = float(true_density.max())
levels = peak * np.array([0.08, 0.25, 0.50, 0.78])

fig, (ax0, ax1, ax2) = plt.subplots(
    1,
    3,
    figsize=(19.2, 6.2),
    gridspec_kw={"width_ratios": [1.0, 1.0, 0.88]},
)

# ---- Panel (a): Observed scatter + smooth true contours ----
ax0.scatter(pm1, pm2, s=22, alpha=0.38, color=GRAY, edgecolors="none", label=rf"Observed ($N = {N}$)")
ax0.contour(fine, fine, true_density, levels=levels, colors=INK, linewidths=2.0)
ax0.set_title(r"(a) Observed proper motions", pad=12)
ax0.set_xlabel(r"$v_{\mathrm{pm},1}$ ($\mathrm{km\,s^{-1}}$)")
ax0.set_ylabel(r"$v_{\mathrm{pm},2}$ ($\mathrm{km\,s^{-1}}$)")
ax0.legend(loc="upper left", fontsize=15.5, borderaxespad=0.6)

# ---- Panel (b): Recovered posterior density vs. true contours ----
ax1.contourf(cx, cy, med_grid, levels=10, cmap="Blues", zorder=1)
ax1.contour(cx, cy, med_grid, levels=levels, colors=BLUE, linewidths=1.8, alpha=0.85, zorder=2)
ax1.contour(fine, fine, true_density, levels=levels, colors=INK, linewidths=2.2, linestyles="--", zorder=3)
ax1.set_title(r"(b) Recovered (\texttt{gg\_core}) vs.\ truth", pad=12)
ax1.set_xlabel(r"$v_{\mathrm{pm},1}$ ($\mathrm{km\,s^{-1}}$)")
ax1.set_ylabel(r"$v_{\mathrm{pm},2}$ ($\mathrm{km\,s^{-1}}$)")

for ax in (ax0, ax1):
    ax.set_aspect("equal")
    ax.set_xlim(-58.0, 58.0)
    ax.set_ylim(-58.0, 58.0)
    ax.set_xticks([-40, -20, 0, 20, 40])
    ax.set_yticks([-40, -20, 0, 20, 40])

# ---- Panel (c): Moment recovery comparison (standardised offset from truth) ----
labels_m = [
    r"$\mu_x$",
    r"$\mu_y$",
    r"$\sigma_x$",
    r"$\sigma_y$",
    r"$\rho$",
]
y_pos = np.arange(len(labels_m))[::-1]
true_vals = np.array([true_mean[0], true_mean[1], true_sx, true_sy, true_rho])
vel_vals = np.array([rmx, rmy, rsx, rsy, rrho])
vel_errs = np.array([dmx, dmy, dsx, dsy, drho])
naive_vals = np.array([naive_mx, naive_my, naive_sx, naive_sy, naive_rho])

# Normalise each residual by veldist's 1-sigma posterior uncertainty for a shared z-score axis
z_vel = (vel_vals - true_vals) / vel_errs
z_naive = (naive_vals - true_vals) / vel_errs

ax2.axvspan(-1.0, 1.0, color=BLUE, alpha=0.10, zorder=1)
ax2.axvline(0.0, color=INK, linewidth=1.8, linestyle="--", zorder=2)
ax2.errorbar(
    z_vel,
    y_pos + 0.13,
    xerr=1.0,
    fmt="o",
    color=BLUE,
    markersize=9.5,
    markeredgecolor=INK,
    linewidth=2.2,
    capsize=4,
    label=r"\texttt{veldist} ($\pm 1\sigma$)",
    zorder=4,
)
ax2.plot(
    z_naive,
    y_pos - 0.13,
    "s",
    color=VERMILION,
    markersize=9.5,
    markeredgecolor=INK,
    label=r"Naive sample",
    zorder=4,
)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(labels_m)
ax2.set_ylim(-0.65, len(labels_m) + 0.55)
zlim = max(2.8, float(np.max(np.abs(np.concatenate([z_vel + 1.0, z_vel - 1.0, z_naive])))) + 0.45)
ax2.set_xlim(-zlim, zlim)
ax2.set_xlabel(r"$(\hat{\theta} - \theta_{\mathrm{true}}) / \sigma_{\mathrm{post}}$")
ax2.set_title(r"(c) Moment residuals", pad=12)
ax2.legend(loc="upper center", ncol=2, fontsize=14.5, borderaxespad=0.45, columnspacing=0.9, handletextpad=0.4)

fig.savefig("images/fig_2d_recovery.png", dpi=240)
print("Saved: images/fig_2d_recovery.png")
