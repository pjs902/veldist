"""Variant of products/dr4_inputs with the Gaia shape-bin errors inflated by the D53 rule: S = sqrt(chi2/N) of 'Gaia members' in the
unregularised fit (dr4_free_imin70: 31.7/5 -> S = 2.518), applied on top of the DR3 scales already in the errors.  50 star-bootstrap
builds (node numdens_dr4/boot) give sd(q) <= the present errors in every bin, so the excess is systematic, not sampling noise."""
import sys, numpy as np
S = float(sys.argv[3]) if len(sys.argv) > 3 else 2.518
z = dict(np.load(sys.argv[1], allow_pickle=True))
for k in ("shape_binned", "shape_binned_corrected"):
    a = z[k].astype(float).copy(); a[2] *= S; z[k] = a
np.savez(sys.argv[2], **z); print("S", S, "err", np.round(z["shape_binned_corrected"][2], 4).tolist())
