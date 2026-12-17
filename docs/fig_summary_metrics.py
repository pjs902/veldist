"""Summary metrics illustrated on two example LOSVDs for docs/examples.md.

Shows a symmetric leptokurtic LOSVD (heavy tails, radial anisotropy analogue)
and an asymmetric LOSVD (skewed trailing tail, rotation analogue) with scalar
summaries computed via veldist.analysis.compute_summary. Run from docs/.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from veldist.analysis import cdf_percentile, compute_summary

BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
INK = "#111111"

rng = np.random.default_rng(77)

K = 80
edges = np.linspace(-250.0, 250.0, K + 1)
v = 0.5 * (edges[:-1] + edges[1:])
dv = float(edges[1] - edges[0])


def sim_posterior(pmf: np.ndarray, n_samples: int = 800, concentration: float = 450.0) -> np.ndarray:
    return rng.dirichlet(pmf * concentration, size=n_samples)


# Panel (a): symmetric, leptokurtic (heavy tails)
core1 = np.exp(-0.5 * (v / 40.0) ** 2)
tails1 = 1.0 / (1.0 + (v / 70.0) ** 2)
pmf1 = 0.7 * core1 + 0.3 * tails1
pmf1 /= pmf1.sum()
samples1 = sim_posterior(pmf1)
summ1 = compute_summary(samples1, v, bin_width=dv)

# Panel (b): asymmetric (trailing low-velocity tail)
core2 = np.exp(-0.5 * ((v - 20.0) / 35.0) ** 2)
tail2 = np.exp(-0.5 * ((v + 80.0) / 60.0) ** 2) * (v < 0.0)
pmf2 = core2 + 0.35 * tail2
pmf2 /= pmf2.sum()
samples2 = sim_posterior(pmf2)
summ2 = compute_summary(samples2, v, bin_width=dv)
q25_2, q75_2 = np.median(cdf_percentile(samples2, v, [0.25, 0.75], bin_width=dv), axis=0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.2))

# ---- Panel (a): leptokurtic ----
p16_1, med1, p84_1 = np.percentile(samples1, [16, 50, 84], axis=0)
vm1 = summ1["v_mean"][0]
sm1 = summ1["sigma"][0]
ku1 = summ1["kurtosis"][0]
tw1 = summ1["tail_weight"][0]

ax1.axvspan(vm1 - sm1, vm1 + sm1, color=VERMILION, alpha=0.10, zorder=1)
ax1.fill_between(v, p16_1, p84_1, color=BLUE, alpha=0.25, zorder=2, label=r"$68\%$ credible interval")
ax1.plot(v, med1, color=BLUE, linewidth=2.6, zorder=3, label=r"Posterior median")
ax1.axvline(vm1, color=VERMILION, linewidth=2.0, linestyle="--", zorder=4)

# Place sigma bracket cleanly above the curve peak
ymax1 = float(p84_1.max())
y_br1 = ymax1 * 1.07
ax1.annotate(
    "",
    xy=(vm1 + sm1, y_br1),
    xytext=(vm1 - sm1, y_br1),
    arrowprops={"arrowstyle": "<->", "color": VERMILION, "lw": 2.0},
)
ax1.text(
    vm1,
    y_br1 + ymax1 * 0.04,
    rf"$\pm 1\sigma$ ($\sigma = {sm1:.0f}\,\mathrm{{km\,s^{{-1}}}}$)",
    ha="center",
    va="bottom",
    fontsize=16,
    color=VERMILION,
    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
    zorder=6,
)
ax1.text(
    0.97,
    0.96,
    rf"$\kappa = {ku1:+.2f}$" + "\n" + rf"$T = {tw1:.3f}$" + "\n" + r"(Gauss: $0.317$)",
    transform=ax1.transAxes,
    ha="right",
    va="top",
    fontsize=15.5,
    bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#CCCCCC", "lw": 1.0},
)
ax1.set_xlim(-250.0, 250.0)
ax1.set_ylim(0.0, ymax1 * 1.32)
ax1.set_xlabel(r"$v_{\mathrm{los}}$ ($\mathrm{km\,s^{-1}}$)")
ax1.set_ylabel(r"Probability mass")
ax1.set_title(r"(a) Leptokurtic LOSVD (heavy tails)", pad=12)

# ---- Panel (b): asymmetric ----
p16_2, med2, p84_2 = np.percentile(samples2, [16, 50, 84], axis=0)
vm2 = summ2["v_mean"][0]
vmed2 = summ2["v_median"][0]
sk2 = summ2["skewness"][0]
iqr2 = summ2["iqr"][0]

ax2.fill_between(v, p16_2, p84_2, color=BLUE, alpha=0.25, zorder=2)
ax2.plot(v, med2, color=BLUE, linewidth=2.6, zorder=3)
ax2.axvline(vm2, color=VERMILION, linewidth=2.0, linestyle="--", zorder=4, label=rf"Mean $V = {vm2:.0f}\,\mathrm{{km\,s^{{-1}}}}$")
ax2.axvline(vmed2, color=TEAL, linewidth=2.2, linestyle=":", zorder=4, label=rf"Median $v_* = {vmed2:.0f}\,\mathrm{{km\,s^{{-1}}}}$")

# Place IQR bracket cleanly above the curve peak, below top annotations
ymax2 = float(p84_2.max())
y_br2 = ymax2 * 1.06
ax2.annotate(
    "",
    xy=(q75_2, y_br2),
    xytext=(q25_2, y_br2),
    arrowprops={"arrowstyle": "<->", "color": INK, "lw": 2.0},
    zorder=6,
)
ax2.text(
    0.5 * (q25_2 + q75_2),
    y_br2 + ymax2 * 0.035,
    rf"$\mathrm{{IQR}} = {iqr2:.0f}\,\mathrm{{km\,s^{{-1}}}}$",
    ha="center",
    va="bottom",
    fontsize=15.5,
    color=INK,
    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.5},
    zorder=7,
)
ax2.text(
    0.03,
    0.96,
    rf"$\gamma_1 = {sk2:+.2f}$" + "\n" + rf"$V - v_* = {vm2 - vmed2:+.1f}\,\mathrm{{km\,s^{{-1}}}}$",
    transform=ax2.transAxes,
    ha="left",
    va="top",
    fontsize=15.5,
    bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#CCCCCC", "lw": 1.0},
)
ax2.legend(loc="upper right", fontsize=15, borderaxespad=0.6)
ax2.set_xlim(-250.0, 250.0)
ax2.set_ylim(0.0, ymax2 * 1.48)
ax2.set_xlabel(r"$v_{\mathrm{los}}$ ($\mathrm{km\,s^{-1}}$)")
ax2.set_title(r"(b) Asymmetric LOSVD (trailing tail)", pad=12)

fig.savefig("images/fig_summary_metrics.png", dpi=240)
print("Saved: images/fig_summary_metrics.png")
