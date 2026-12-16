"""07: 3D luminosity density rho(r) of the Fiducial (v5) and the Refit, deprojected as oblate axisymmetric at i = 44 deg (deproj3d.py:
Gaussian by Gaussian, q_int = sqrt(q'^2 - cos^2 i)/sin i, luminosity conserved; D = 5.494 kpc).  Top: rho along the major axis (equatorial
plane, thick) and the minor axis (symmetry axis, thin), 0.03-80 pc; bottom: Refit/Fiducial for each axis.  Top axis in arcsec.
Run:  conda run -n main python 07_density_3d.py     (numbers: report_3d.py)
"""
import matplotlib.pyplot as plt
import deproj3d as D
import fl_common as F

r = D.R_GRID
M = {k: D.Mge3D(v) for k, v in D.MODELS.items()}
rho = {k: (m.rho(r, 0), m.rho(0, r)) for k, m in M.items()}
sty = {"Fiducial": ("-", "firebrick"), "Refit": ("--", "k")}
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3]))
for k, (ls, c) in sty.items():
    a.plot(r, rho[k][0], ls, color=c, lw=2.5, label=F.SHOW[k])
    a.plot(r, rho[k][1], ls, color=c, lw=1.1)
a.plot([], [], "-", color="0.5", lw=2.5, label="major axis"); a.plot([], [], "-", color="0.5", lw=1.1, label="minor axis")
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.03, 80); a.set_ylim(3e-4, 4e3)
a.set_ylabel(r"$\rho$ [L$_\odot$ pc$^{-3}$]"); F.legend(a, loc="lower left", fontsize=12)
s = a.secondary_xaxis("top", functions=(lambda x: x / D.PC, lambda x: x * D.PC)); s.set_xlabel(r"$r$ [arcsec]")
b.plot(r, rho["Refit"][0] / rho["Fiducial"][0], "-", color="k", lw=2.5, label="major axis")
b.plot(r, rho["Refit"][1] / rho["Fiducial"][1], "-", color="k", lw=1.1, label="minor axis")
b.axhline(1, color="0.6", lw=0.8); b.set_ylim(0.7, 1.4)
b.set_xlabel(r"$r$ [pc]"); b.set_ylabel(r"Refit / Old"); F.legend(b, loc="upper left", fontsize=12)
F.save(fig, "07_density_3d", r_pc=r, **{f"{k}_{n}": rho[k][i] for k in rho for i, n in enumerate(("major", "minor"))})
