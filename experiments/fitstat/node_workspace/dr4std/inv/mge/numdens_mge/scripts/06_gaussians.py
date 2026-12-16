"""06: where the flattening lives in the Refit (products/mge_direct_refit.ecsv): each Gaussian's share of the
isophote shape at major-axis radius R (weight w_j(R) = I_j exp(-R^2/2 s_j^2) (R/s_j)^2 / sum_k(...), the share of the
local gradient -dI/dlnR).

Groups by sigma: inner block (sigma <= 30'', eight JWST Gaussians, exactly round q = 1), core (30-200''), flat block (200-600''), outer (>= 600'');
labels give each group's sigma and q range.
Thin lines: single Gaussians; thick: group sums.  Run:  conda run -n main python 06_gaussians.py
"""
import numpy as np
import fl_common as F
import matplotlib.pyplot as plt

t = F.v5_table("mge_direct_refit.ecsv"); I, s, q = (np.array(t[k], float) for k in ("I", "sigma", "q"))
R = np.geomspace(1, 3000, 400)
G = I[:, None] * np.exp(-0.5 * (R[None] / s[:, None]) ** 2) * (R[None] / s[:, None]) ** 2; f = G / G.sum(0)
grp = np.where(s <= 30, 0, np.where(s <= 200, 1, np.where(s < 600, 2, 3)))
def lab(name, k):
    qs = ", ".join("%.3f" % x for x in q[grp == k])
    return r"%s ($\sigma=%s''$, $q=%s$)" % (name, ", ".join("%.0f" % x for x in s[grp == k]), qs)


spec = [(0, "dodgerblue", r"inner block ($\sigma\leq30''$, $q=1$)"), (1, "k", lab("core", 1)), (2, "firebrick", lab("flat block", 2)),
        (3, "0.5", lab("outer", 3))]
fig, ax = plt.subplots(figsize=(10, 5.6), layout="constrained"); out = {}
for k, col, lab in spec:
    for j in np.where(grp == k)[0]: ax.plot(R, f[j], color=col, lw=1, alpha=0.7)
    ax.plot(R, f[grp == k].sum(0), color=col, lw=3, label=lab); out["fraction_group%d" % k] = f[grp == k].sum(0)
ax.set_xscale("log"); ax.set_xlim(1, 3000); ax.set_ylim(0, 1.02)
ax.set_xlabel(r"major-axis radius $R$ [arcsec]"); ax.set_ylabel(r"share of the isophote shape $w_j(R)$")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=11, columnspacing=0.8, handlelength=1.4)
for r in (60, 100, 150, 200, 300):
    i = np.argmin(abs(R - r)); j = np.argmax(f[:, i])
    print("R=%3d'': largest share sigma %.0f'' q %.3f (%.2f); core %.2f, flat block %.2f" % (r, s[j], q[j], f[j, i], out["fraction_group1"][i], out["fraction_group2"][i]))
F.save(fig, "06_gaussians", R=R, sigma=s, q=q, group=grp, fraction_each=f, **out)
