"""Generalized-Gaussian core family illustration for docs/theory.md.

Shows the 1D orthogonal generalized-Gaussian core (prior="gg_core") across
shape exponents beta in {0.65, 1.0, 1.5, 2.2}, where kappa_1d(beta) enforces
unit variance (E[d^2] = 1) identically for every beta > 0. Left panel shows
the linear density; right panel shows log10 density to highlight the tail
behaviour (escape-velocity cutoff vs heavy wings). Pure NumPy/SciPy; run from
the docs/ directory.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln

BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
INK = "#111111"


def kappa_1d(beta: float) -> float:
    inv_b = 1.0 / beta
    return float(np.exp(inv_b * np.log(2.0) + gammaln(1.5 * inv_b) - gammaln(0.5 * inv_b)))


def kurtosis_1d(beta: float) -> float:
    inv_b = 1.0 / beta
    return float(
        np.exp(gammaln(2.5 * inv_b) + gammaln(0.5 * inv_b) - 2.0 * gammaln(1.5 * inv_b))
    )


def gg_pdf_1d(d: np.ndarray, beta: float) -> np.ndarray:
    kap = kappa_1d(beta)
    log_p = -0.5 * (kap * d**2) ** beta
    p = np.exp(log_p - np.max(log_p))
    return p / np.trapezoid(p, d)


d = np.linspace(-4.5, 4.5, 2001)
configs = [
    (0.65, VERMILION, "-"),
    (1.00, INK, "--"),
    (1.50, BLUE, "-"),
    (2.20, TEAL, "-."),
]

fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(16.0, 6.2))

for beta, col, ls in configs:
    p = gg_pdf_1d(d, beta)
    k1d = kurtosis_1d(beta)
    lbl = (
        rf"$\beta = {beta:.2f}$ ($K_{{\mathrm{{1D}}}} = {k1d:.2f}$)"
        if beta != 1.0
        else r"$\beta = 1.00$ (Gaussian, $K_{\mathrm{1D}} = 3$)"
    )
    lw = 2.8 if beta == 1.0 else 2.5
    z = 5 if beta == 1.0 else 4
    ax_lin.plot(d, p, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=z)
    ax_log.plot(d, np.log10(np.maximum(p, 1e-12)), color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=z)

ax_lin.set_xlim(-4.2, 4.2)
ax_lin.set_ylim(0.0, 0.72)
ax_lin.set_xlabel(r"Standardised velocity $d = (v - v_0) / s_0$")
ax_lin.set_ylabel(r"Probability density $p_{\mathrm{core}}(d)$")
ax_lin.set_title(r"(a) Constant-variance core ($\langle d^2 \rangle \equiv 1$)", pad=12)
ax_lin.legend(loc="upper right", fontsize=14.5, borderaxespad=0.6)

ax_log.set_xlim(-4.2, 4.2)
ax_log.set_ylim(-5.6, 0.25)
ax_log.set_xlabel(r"Standardised velocity $d = (v - v_0) / s_0$")
ax_log.set_ylabel(r"$\log_{10}\,p_{\mathrm{core}}(d)$")
ax_log.set_title(r"(b) Wing decay: cutoff ($\beta > 1$) vs.\ heavy tails ($\beta < 1$)", pad=12)
ax_log.text(
    0.50,
    0.07,
    r"$\log\beta \sim \mathcal{N}(0,\,0.5^2)$" + "\n" + r"nests Gaussian at $\beta = 1$",
    transform=ax_log.transAxes,
    ha="center",
    va="bottom",
    fontsize=15.5,
    color="#333333",
    bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92, "pad": 4.0},
)

fig.savefig("images/fig_gg_core.png", dpi=240)
print("Saved: images/fig_gg_core.png")
