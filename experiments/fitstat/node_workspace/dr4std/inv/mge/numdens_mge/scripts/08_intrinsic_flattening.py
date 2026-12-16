"""08: intrinsic axis ratio q_3D(m) of the isodensity surfaces (oblate, i = 44 deg; z/m of the surface through major-axis radius m, see deproj3d.Mge3D.q3d) for the Fiducial (v5)
and the Refit (thick), with the projected isophote b/a at the same radius R = m (thin; fl_common.isophote_q).
Run:  conda run -n main python 08_intrinsic_flattening.py
"""
import numpy as np
import matplotlib.pyplot as plt
import deproj3d as D
import fl_common as F

m = np.geomspace(0.03, 80, 90)
fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
data = {"m_pc": m}
for k, (ls, c) in {"Fiducial": ("-", "firebrick"), "Refit": ("--", "k")}.items():
    M = D.Mge3D(D.MODELS[k])
    q3, qp = M.q3d(m), F.isophote_q(M.tab, m / D.PC)
    ax.plot(m, q3, ls, color=c, lw=2.5, label=F.SHOW[k] + r" $q_{\rm 3D}$"); ax.plot(m, qp, ls, color=c, lw=1.0, alpha=0.7, label=F.SHOW[k] + r" projected $b/a$")
    data[k + "_q3D"], data[k + "_projected_ba"] = q3, qp
ax.set_xscale("log"); ax.set_xlim(0.03, 80); ax.set_ylim(0.6, 1.02)
ax.set_xlabel(r"semi-major axis $m$ [pc]"); ax.set_ylabel(r"axis ratio"); F.legend(ax, loc="lower left", fontsize=12)
s = ax.secondary_xaxis("top", functions=(lambda x: x / D.PC, lambda x: x * D.PC)); s.set_xlabel(r"$m$ [arcsec]")
F.save(fig, "08_intrinsic_flattening", **data)
