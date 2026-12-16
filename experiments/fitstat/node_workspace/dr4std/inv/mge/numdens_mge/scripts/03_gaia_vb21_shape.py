"""03: where the Gaia VB21 b/a points come from: Vasiliev & Baumgardt 2021 members as a 10'' count map, G < 18 inside 800'', all members beyond.

Left: the Gaia v3 member count image (data/shape_view_cache.npz[gaia_counts] = the Gaia v3 count image, COUNTS: completeness-corrected member counts per 10'' cell, 'bright'
G < 18 sample inside the split radius R_SPLIT, all members from there to 1200''), measured 200-1200''; Gaussian-smoothed with sigma 60'', log stretch.
Overlaid: the m = 2 isophote of every annulus entering plot 05 and a circle of the outermost major-axis radius.
Right: sector counts vs position angle in the 'bright' annulus at 403'' and the 'all' annulus at 1095'' with the fitted m = 2 curve.
The 5 bright (R = 330-730'') and 2 all (895, 1095'') annuli that pass the cuts enter plot 05 (printed below); the 222'' and 271'' bright annuli fail them.
The b/a in the legend and the drawn ellipses are the bias-corrected values of R1 (own log-slope, exact a2 -> q; error = err (+) err_nsys; shape_points.corrected_T); the curves are the raw sector m = 2 fits.
Run:  conda run -n main python 03_gaia_vb21_shape.py
"""
import numpy as np
import shape_view as SV
import shape_points as SP

C, T = SV.context()
Sb, Sa = C["S"]["Gaia bright"], C["S"]["Gaia all"]
Tb, Ta = SP.corrected_T(T["Gaia bright"], "Gaia bright"), SP.corrected_T(T["Gaia all"], "Gaia all"); B = SP.reconciled_shape()["binned"]
g = C["gaia_counts"]
fin = np.isfinite(Sa["R"])
S = dict(R=np.r_[Sb["R"], Sa["R"][fin]], a2=np.r_[Sb["a2"], Sa["a2"][fin]],
         ab=list(zip(Sb["edges"][:-1], Sb["edges"][1:])) + [(a, b) for a, b, f in zip(Sa["edges"][:-1], Sa["edges"][1:], fin) if f])
M = {k: np.r_[Tb[k], Ta[k][fin]] for k in ("R", "q", "dq", "pa", "ok", "sig_ok")}
edges = np.array([Sb["edges"][0], Sa["edges"][-1]])
SV.make("03_gaia_vb21_shape", ("gaia", g), g, Sb["valid"], Sb["c"], Sb["pix"], edges, S, M, show=(403.1, 1095.4), sigma_arcsec=60.0)
print("Gaia VB21 (bright + all)"); SV.summary_check(M, "Gaia star counts", B)
