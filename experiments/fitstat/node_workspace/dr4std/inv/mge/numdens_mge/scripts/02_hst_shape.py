"""02: where the oMEGACat b/a points come from: the deep, depth-safe HST star sample (F814W 12.5-20, PM-foreground removed), 18-234''.

The fitted points of plots 02/05 are maximum-likelihood fits to the star positions of this sample (S12 annuli, safe tier 111-265'' drawn here as isophotes;
shape_points.reconciled_shape), not sector-mean fits; F814W < 20 is the depth-safe limit of S10 at 137-210'' (the pooled fit goes to 22.5 inside 65'').
Left: star-count map of that sample (1.25'' sub-cells, footprint of S9), Gaussian-smoothed with sigma 12.5'', log stretch.  Overlaid: the isophote of every fitted S12 point (72-265'') and
a circle of the outermost radius (b/a at PA 104.3, the estimator's fixed PA).  Right: sector counts vs position angle in the 137'' and 210'' annuli (sectors failing the depth test dropped in the 137'' annulus)
with the sector-mean m = 2 curve; the legend gives the S12 b/a with its stat (+) sys error (the points of plots 02/05), not the curve's amplitude.  The map and sector means are the F814W < 20
display sample; the S12 values are the ML fits.  Run:  conda run -n main python 02_hst_shape.py
"""
import numpy as np
import shape_view as SV
import shape_points as SP
from paths import DATA

z = np.load(DATA / "omc_map_cache.npz")      # star-count map, footprint, S10 depth-failing-sector masks of the 137'' and 210'' annuli (saved by _archive/scripts/make_plot_caches.py)
img, valid, E, SUB = z["img"], z["valid"], z["edges"], float(z["sub"])
cen = (float(z["half"]) / SUB - 0.5,) * 2
masks = {9: z["annvalid_9"], 11: z["annvalid_11"]}
def bad_for(a, b): return masks[int(np.argmin(abs(E[:-1] - a)))]
# annuli shown: S10 137'' (index 9) and 210'' (index 11); S is built with the same estimator, so make()'s a2 assertion is a consistency check
S = dict(R=[], a2=[], ab=[])
for k in (9, 11):
    an = SV.annulus(img, bad_for(E[k], E[k + 1]), cen, SUB, E[k], E[k + 1]); S["R"].append(an["R"]); S["a2"].append(an["a2"]); S["ab"].append((E[k], E[k + 1]))
S = {k: np.array(v) if k != "ab" else v for k, v in S.items()}
d = SP.reconciled_shape()["rows"]; h = d[(d.family == "HST star counts") & (d.kind == "main")]
hf = d[(d.family == "HST star counts") & d.kind.isin(["main", "caution"])]     # every fitted S12 point (safe 111-265'' + caution 72, 89''), one isophote each on the map
R, q, dq = hf.R.values, hf.q.values, hf.err.values; o = np.argsort(R)      # the S12 137 and 210'' annuli are the S9/S10 annuli drawn on the right
T = dict(R=R[o], q=q[o], dq=dq[o], pa=np.full(len(R), 104.3), ok=np.ones(len(R), bool), sig_ok=np.ones(len(R), bool), used=np.ones(len(R), bool))
SV.make("02_hst_shape", ("omc", img), img, valid, cen, SUB, np.array([E[0], E[-1]]), S, T, show=(137.1, 210.3), sigma_arcsec=12.5, annvalid=bad_for)
print("oMEGACat reconciled points (main set):")
for r_, q_, e_ in zip(h.R, h.q, h.err): print("  R = %6.1f''  b/a = %.3f +- %.3f" % (r_, q_, e_))
c = d[(d.family == "HST star counts") & (d.kind == "caution")]
print("oMEGACat S12 caution points (fitted, larger errors):")
for r_, q_, e_ in zip(c.R, c.q, c.err): print("  R = %6.1f''  b/a = %.3f +- %.3f" % (r_, q_, e_))
