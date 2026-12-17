"""Two-component (bimodal) LOSVD recovery for docs/examples.md.

Runs live Bayesian deconvolution with KinematicSolver (default prior="gg_core")
on the two-component synthetic dataset from Example 1 (prograde + secondary
population) and compares the recovered posterior median and 68% credible
interval against the exact intrinsic distribution. Run from docs/.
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
INK = "#111111"
GRAY = "#7F7F7F"

rng = np.random.default_rng(404)

# Two-component LOSVD matching Example 1 in docs/examples.md
n1, n2 = 150, 100
mu1, sig1 = -30.0, 12.0
mu2, sig2 = 50.0, 15.0
w1, w2 = n1 / (n1 + n2), n2 / (n1 + n2)

v_int = np.concatenate([rng.normal(mu1, sig1, n1), rng.normal(mu2, sig2, n2)])
errors = rng.uniform(8.0, 18.0, n1 + n2)
v_obs = v_int + rng.normal(0.0, errors)

solver = KinematicSolver()
solver.setup_grid(center=10.0, width=270.0, n_bins=54)
solver.add_data(vel=v_obs, err=errors)
solver.run(num_warmup=500, num_samples=1500, gpu=False, seed=404, progress_bar=False)

vc = solver.grid["centers"]
dv = solver.grid["width"]
pdf_density = np.asarray(solver.samples["intrinsic_pdf"]) / dv
p16, med, p84 = np.percentile(pdf_density, [16, 50, 84], axis=0)

v_fine = np.linspace(-125.0, 145.0, 500)
c1 = w1 * norm.pdf(v_fine, mu1, sig1)
c2 = w2 * norm.pdf(v_fine, mu2, sig2)
true_pdf = c1 + c2

fig, ax = plt.subplots(figsize=(10.0, 6.2))

ax.fill_between(vc, p16, p84, color=BLUE, alpha=0.28, label=r"$68\%$ credible interval", zorder=2)
ax.plot(vc, med, color=BLUE, linewidth=2.6, label=r"Posterior median (\texttt{gg\_core})", zorder=3)
ax.plot(v_fine, true_pdf, color=INK, linewidth=2.4, linestyle="--", label=r"True LOSVD", zorder=4)
ax.plot(
    v_fine,
    c1,
    color=GRAY,
    linewidth=1.6,
    linestyle=":",
    label=rf"Component A ($\mu = {mu1:.0f}$, $\sigma = {sig1:.0f}\,\mathrm{{km\,s^{{-1}}}}$)",
    zorder=1,
)
ax.plot(
    v_fine,
    c2,
    color=GRAY,
    linewidth=1.6,
    linestyle="-.",
    label=rf"Component B ($\mu = {mu2:.0f}$, $\sigma = {sig2:.0f}\,\mathrm{{km\,s^{{-1}}}}$)",
    zorder=1,
)

ax.set_xlim(-120.0, 145.0)
ax.set_ylim(0.0, max(float(p84.max()), float(true_pdf.max())) * 1.24)
ax.set_xlabel(r"$v_{\mathrm{los}}$ ($\mathrm{km\,s^{-1}}$)")
ax.set_ylabel(r"Probability density ($\mathrm{km^{-1}\,s}$)")
ax.set_title(r"Two-component LOSVD recovery ($N = 250$ stars)", pad=12)
ax.legend(loc="upper right", fontsize=15.5, borderaxespad=0.6)

fig.savefig("images/fig_bimodal.png", dpi=240)
print("Saved: images/fig_bimodal.png")
