"""Doc 24, B12: figure of the two cases (black hole, dark clusters). Input results/b12.json from enclosed.py cases and the published fast stars."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "paper1_grid_v3"))
import fast_star_bounds as B

d = json.loads((HERE / "results/b12.json").read_text())
f = np.load(HERE.parents[1] / "paper1_grid_v3/data/paper1_plot_bundle_372_exact_ll.npz")
k = np.isin(f["fs_label"].astype(str), list("ABCDEFG"))
scale = B.D_REF_PC / 1000 / B.FAST_DIST_KPC
rs, vs = np.hypot(f["fs_dx_arcsec"], f["fs_dy_arcsec"])[k], np.hypot(f["fs_v2d"][k] * scale, np.nan_to_num(f["fs_vlos"][k].astype(float)))
print(dict(zip(f["fs_label"][k], zip(rs.round(2), vs.round(1), f["fs_vlos"][k], strict=True), strict=True)))
r = np.array(d["r_arcsec"])
S = {"none": ("ordinary remnants only", "0.55", ":"), "point": (r"black hole, $2.7\times10^4\,M_\odot$", "k", "-"), "1": (r"cluster 0.03 pc, $4.1\times10^4$", "#1b76d2", "--"),
     "2": (r"cluster 0.05 pc, $6.8\times10^4$", "#dc8969", "-."), "7.5": (r"cluster 0.20 pc, $2.4\times10^5$", "#483e8c", (0, (5, 1, 1, 1, 1, 1)))}
fig, ax = plt.subplots(1, 3, figsize=(24, 7.5))
for n, (lab, c, ls) in S.items():
    q = d["cases"][n]
    ax[0].plot(r, q["m"], color=c, ls=ls, label=lab)
    ax[1].plot(r, q["vesc"], color=c, ls=ls)
    ax[2].plot(q["R"], q["sigma"], color=c, ls=ls)
ax[1].plot(rs, vs, "o", mfc="w", color="k", ls="none", label="fast stars (3D speed if known)")
ax[0].set(yscale="log", ylim=(1e2, 1e6), ylabel=r"enclosed mass $[M_\odot]$", xlabel="radius [arcsec]")
ax[1].set(ylim=(40, 220), yticks=[50, 100, 150, 200], ylabel=r"escape speed $[\mathrm{km\,s^{-1}}]$", xlabel="radius [arcsec]")
ax[2].set(ylim=(15, 40), yticks=[20, 30, 40], ylabel=r"projected dispersion $[\mathrm{km\,s^{-1}}]$", xlabel="projected radius [arcsec]")
for a, t in zip(ax, "abc", strict=True):
    a.set(xscale="log", xlim=(0.15, 50), xticks=[0.3, 1, 3, 10, 30], xticklabels=["0.3", "1", "3", "10", "30"])
    a.minorticks_off() if t != "a" else None
    a.set_box_aspect(0.8)
    a.grid(ls="--", alpha=0.3)
    a.text(0.03, 0.93, f"({t})", transform=a.transAxes)
ax[0].legend(fontsize=15, loc="lower right")
ax[1].legend(fontsize=15, loc="upper right")
out = HERE.parents[1] / "figs/b12_two_cases"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"), dpi=80)
