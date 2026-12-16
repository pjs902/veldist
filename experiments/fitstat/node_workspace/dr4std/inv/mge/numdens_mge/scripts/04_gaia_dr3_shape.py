"""04: where the Gaia DR3 b/a points come from: our own DR3 membership (net member weights, G < 20), 20-80', 10'' cells.

Left: the net-member-weight map (membership minus the mean of the four PM-shifted control memberships; data/s8_membership.npz) at 20-80',
Gaussian-smoothed with sigma 100'', log stretch; shown to +-45'.  Overlaid: the m = 2 isophote of every annulus entering plot 05 (circle at the outermost)
(2009'' = 33.5') and the circle of the same major-axis radius.  (S8 annuli beyond 45' are a check, not in plot 05.)
Right: sector weights vs position angle in the annuli at 1339'' and 2009'' with the fitted m = 2 curve.
Run:  conda run -n main python 04_gaia_dr3_shape.py
"""
import numpy as np
import shape_view as SV
import legacy as LG

C, T = SV.context()
S = C["S"]["S8"]; s8 = LG.s8_load()
S = dict(S, ab=list(zip(S["edges"][:-1], S["edges"][1:])))
valid = (s8["R"] >= 1200.0) & (s8["R"] < 4800.0)
SV.make("04_gaia_dr3_shape", ("dr3", s8["img"]), s8["img"], valid, S["c"], S["pix"], np.array([1200.0, 4800.0]), S, T["S8"], show=(1338.9, 2008.9), sigma_arcsec=100.0)
print("Gaia DR3 members (S8)"); SV.summary_check(T["S8"], "Gaia star counts")
