"""Generalized-Gaussian core and multinomial floor validation for docs/validation.md.

Three-panel purely synthetic figure illustrating the default veldist settings
(prior="gg_core" and multinomial_floor=True):
  (a) Live 1D platykurtic King-profile recovery (N = 200) comparing gg_core,
      gaussian_core, and rw1 against the exact escape-truncated truth.
  (b) Measured 2 N KL divergence across the 1D and 2D synthetic validation
      benchmarks from docs/validation.md (gg_core vs. gaussian_core vs. gmrf).
  (c) Live 2D synthetic fit (N = 430, 23 x 23 grid) showing smoothing-induced
      shrinkage of raw marginal uncertainties vs. the parameter-free
      multinomial variance floor.

Purely synthetic data (zero catalogue data). Run from docs/.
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

from veldist import KinematicSolver, apply_multinomial_floor
from veldist.veldist2d import KinematicSolver2D

BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
INK = "#111111"
GRAY = "#7F7F7F"

rng = np.random.default_rng(2026)

# --------------------------------------------------------------------------
# Panel (a): Live 1D synthetic platykurtic King-like truth (K_1D = 2.35)
# --------------------------------------------------------------------------
v_esc = 48.0


def king_pdf_1d(v: np.ndarray) -> np.ndarray:
    u = np.clip(1.0 - (v / v_esc) ** 2, 0.0, None)
    p = u**1.5
    return p / np.trapezoid(p, v)


v_fine = np.linspace(-65.0, 65.0, 600)
p_king = king_pdf_1d(v_fine)
sig_king = float(np.sqrt(np.trapezoid(v_fine**2 * p_king, v_fine)))
k_king = float(np.trapezoid((v_fine / sig_king) ** 4 * p_king, v_fine))

N_1d = 200
v_int_1d = []
pmax_1d = float(p_king.max())
while len(v_int_1d) < N_1d:
    cand = rng.uniform(-v_esc, v_esc, N_1d * 3)
    p_cand = np.interp(cand, v_fine, p_king)
    v_int_1d.extend(cand[rng.uniform(0.0, pmax_1d, len(cand)) < p_cand].tolist())
v_int_1d = np.array(v_int_1d[:N_1d])
err_1d = rng.uniform(1.5, 4.0, N_1d)
v_obs_1d = v_int_1d + rng.normal(0.0, err_1d)

results_1d = {}
for prior_name in ("gg_core", "gaussian_core", "rw1"):
    s1 = KinematicSolver()
    s1.setup_grid(center=0.0, width=130.0, n_bins=25)
    s1.add_data(vel=v_obs_1d, err=err_1d)
    s1.run(num_warmup=400, num_samples=1000, prior=prior_name, gpu=False, seed=2026, progress_bar=False)
    dens = np.asarray(s1.samples["intrinsic_pdf"]) / s1.grid["width"]
    results_1d[prior_name] = (
        s1.grid["centers"],
        np.percentile(dens, [16, 50, 84], axis=0),
    )

# --------------------------------------------------------------------------
# Panel (c): Live 2D synthetic platykurtic King fit (N = 430, 23 x 23 grid)
# --------------------------------------------------------------------------
N_2d = 430
r_esc = 52.0
vx_2d, vy_2d = [], []
while len(vx_2d) < N_2d:
    cx_try = rng.uniform(-r_esc, r_esc, N_2d * 4)
    cy_try = rng.uniform(-r_esc, r_esc, N_2d * 4)
    r2 = (cx_try**2 + cy_try**2) / r_esc**2
    w = np.clip(1.0 - r2, 0.0, None) ** 1.5
    acc = rng.uniform(0.0, 1.0, len(cx_try)) < w
    vx_2d.extend(cx_try[acc].tolist())
    vy_2d.extend(cy_try[acc].tolist())
vx_2d = np.array(vx_2d[:N_2d])
vy_2d = np.array(vy_2d[:N_2d])

e_2d = rng.uniform(0.5, 2.0, N_2d)
cov_2d = np.zeros((N_2d, 2, 2))
cov_2d[:, 0, 0] = e_2d**2
cov_2d[:, 1, 1] = e_2d**2
pm1_2d = vx_2d + rng.normal(0.0, e_2d)
pm2_2d = vy_2d + rng.normal(0.0, e_2d)

s2 = KinematicSolver2D()
s2.setup_grid(center=(0.0, 0.0), width=(136.0, 136.0), n_bins=23)
s2.add_data(pm1=pm1_2d, pm2=pm2_2d, cov=cov_2d)
s2.run(num_warmup=350, num_samples=800, prior="gg_core", gpu=False, seed=2026)
s2.clip_uncertainties(multinomial_floor=False)
h_med = s2.clipped_samples["pdf_median"]
sig_raw = s2.clipped_samples["pdf_uncertainty"]
sig_fl = apply_multinomial_floor(h_med, sig_raw, s2.n_stars)

# Normalised probability-mass space for direct comparison with sqrt(max(h, 1/N)/N)
S_sum = float(h_med.sum())
h_norm = h_med / S_sum
sr_norm = sig_raw / S_sum
sf_norm = sig_fl / S_sum

# --------------------------------------------------------------------------
# Build 3-panel publication figure
# --------------------------------------------------------------------------
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(19.5, 6.2))

# ---- Panel (a): 1D King recovery (log density highlights escape cutoff) ----
vc, (p16_gg, med_gg, p84_gg) = results_1d["gg_core"]
_, (_, med_gc, _) = results_1d["gaussian_core"]
_, (_, med_rw, _) = results_1d["rw1"]

ax0.fill_between(
    vc,
    np.log10(np.maximum(p16_gg, 1e-6)),
    np.log10(np.maximum(p84_gg, 1e-6)),
    color=BLUE,
    alpha=0.25,
    zorder=2,
)
ax0.plot(vc, np.log10(np.maximum(med_gg, 1e-6)), color=BLUE, linewidth=2.6, label=r"\texttt{gg\_core} (default)", zorder=4)
ax0.plot(
    vc,
    np.log10(np.maximum(med_gc, 1e-6)),
    color=VERMILION,
    linewidth=2.3,
    linestyle="-.",
    label=r"\texttt{gaussian\_core}",
    zorder=3,
)
ax0.plot(
    vc,
    np.log10(np.maximum(med_rw, 1e-6)),
    color=TEAL,
    linewidth=2.0,
    linestyle=":",
    label=r"\texttt{rw1}",
    zorder=3,
)
ax0.plot(
    v_fine,
    np.log10(np.maximum(p_king, 1e-7)),
    color=INK,
    linewidth=2.4,
    linestyle="--",
    label=rf"King truth ($K_{{\mathrm{{1D}}}} = {k_king:.2f}$)",
    zorder=5,
)
ax0.set_xlim(-64.0, 64.0)
ax0.set_ylim(-4.6, -1.2)
ax0.set_xlabel(r"$v_{\mathrm{los}}$ ($\mathrm{km\,s^{-1}}$)")
ax0.set_ylabel(r"$\log_{10}\,p(v)$ ($\mathrm{km^{-1}\,s}$)")
ax0.set_title(r"(a) 1D platykurtic King recovery ($N = 200$)", pad=12)
ax0.legend(loc="lower center", fontsize=14.5, borderaxespad=0.5)

# ---- Panel (b): Synthetic benchmark 2 N KL (from docs/validation.md) ----
cases = ["1D\nKing", "1D\nStud.-$t$", "1D\nGauss", "2D\nKing", "2D\nGauss"]
kl_gc = [5.83, 6.36, 1.39, 17.7, 9.4]
kl_gg = [4.56, 4.75, 1.87, 8.8, 10.1]
x = np.arange(len(cases))
w_bar = 0.36

ax1.bar(
    x - w_bar / 2.0,
    kl_gc,
    width=w_bar,
    color=VERMILION,
    alpha=0.85,
    edgecolor=INK,
    linewidth=1.1,
    label=r"\texttt{gaussian\_core}",
    zorder=3,
)
ax1.bar(
    x + w_bar / 2.0,
    kl_gg,
    width=w_bar,
    color=BLUE,
    alpha=0.90,
    edgecolor=INK,
    linewidth=1.1,
    label=r"\texttt{gg\_core} (default)",
    zorder=3,
)
ax1.axvline(2.5, color=GRAY, linewidth=1.2, linestyle=":", alpha=0.8)
ax1.text(
    3.55,
    18.3,
    r"2D \texttt{gmrf} King: $73.3$",
    ha="center",
    va="bottom",
    fontsize=14.0,
    color=TEAL,
    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
)
ax1.set_xticks(x)
ax1.set_xticklabels(cases, fontsize=16)
ax1.set_ylim(0.0, 21.5)
ax1.set_ylabel(r"$2 N\,\mathrm{KL}$ (lower is better)")
ax1.set_title(r"(b) Synthetic benchmark accuracy", pad=12)
ax1.legend(loc="upper left", fontsize=15, borderaxespad=0.5)

# ---- Panel (c): Multinomial variance floor on 2D cells ----
h_line = np.logspace(-5.0, -1.2, 300)
floor_curve = np.sqrt(np.maximum(h_line, 1.0 / s2.n_stars) / s2.n_stars)

mask_pos = h_norm > 1e-5
ax2.scatter(
    h_norm[mask_pos],
    sr_norm[mask_pos],
    s=22,
    alpha=0.50,
    color=VERMILION,
    edgecolors="none",
    label=r"Raw $\sigma_{\mathrm{veldist}}$",
    zorder=3,
)
ax2.scatter(
    h_norm[mask_pos],
    sf_norm[mask_pos],
    s=22,
    alpha=0.60,
    color=BLUE,
    edgecolors="none",
    label=r"Floored $\sigma_{\mathrm{eff}}$",
    zorder=4,
)
ax2.plot(
    h_line,
    floor_curve,
    color=INK,
    linewidth=2.3,
    linestyle="--",
    label=r"$\sqrt{\max(\hat{h}, 1/N)/N}$",
    zorder=5,
)
ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlim(2e-5, 4e-2)
ax2.set_ylim(1.2e-4, 3.2e-2)
ax2.set_xlabel(r"Normalised cell mass $\hat{h}_m$")
ax2.set_ylabel(r"Per-cell uncertainty $\sigma_m$")
ax2.set_title(r"(c) 2D multinomial floor ($N = 430$)", pad=12)
ax2.legend(loc="upper left", fontsize=14.5, borderaxespad=0.5)

fig.savefig("images/fig_gg_core_validation.png", dpi=240)
print("Saved: images/fig_gg_core_validation.png")
