"""01: radial profile data with the Fiducial (v5) and the Refit (products/fit_direct_refit.npz = mge_direct_refit.ecsv), circularly averaged.
FITTED (coloured): JWST <= 150'' (scaled by each model's own best-fit factor), Gaia VB21 sector points, Gaia DR3 members 20-80'.  CHECK-ONLY (light-grey open diamonds): DECam rings.
Points: log-R bins (8 per decade) of the data against the Refit (open = check-only, filled = fitted); residual panel: data / Refit (markers) and the Fiducial curve over the Refit curve (red), i.e. what
the data would be against the Fiducial if they followed the Refit.  Legend chi2/N Fiducial / Refit from run_direct.chi2_table on the same points (the fit's data), per dataset.
Run:  conda run -n main python 01_radial_profile.py
"""
import numpy as np
import fl_common as F
import radial_common as RC
import matplotlib.pyplot as plt

res = {}
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, layout="constrained", gridspec_kw=dict(height_ratios=[2, 1]))
a.plot(RC.Rg, RC.MG["Fiducial"], "-", color="firebrick", lw=2.5, label="Old", zorder=1)
a.plot(RC.Rg, RC.MG["Refit"], "--", color="k", lw=2.5, label="Refit", zorder=2)
for lab, mk, col, key, fit in RC.SETS:
    R, y, mod, e = RC.points("Refit", key); res[key.replace(" ", "_").replace("'", "") + "_R_y_model_err"] = np.array([R, y, mod, e])
    kw = dict(fmt=mk, color=col, ms=5, capsize=2, lw=1, mfc=col if fit else "none", mec=None if fit else "0.55")
    a.errorbar(R, y, e, label=lab + r", $%.2f$ / $%.2f$" % (RC.chi("Fiducial", key), RC.chi("Refit", key)), zorder=3, **kw)
    b.errorbar(R, y / mod, e / mod, **kw)
b.axhline(1, color="k", lw=2, ls="--"); b.plot(RC.Rg, RC.MG["Refit"] / RC.MG["Fiducial"], "-", color="firebrick", lw=2.5)
a.set_xscale("log"); a.set_yscale("log"); a.set_ylabel(r"surface brightness [DECam ADU\,arcsec$^{-2}$]")
b.set_xlabel(r"$R$ [arcsec]"); b.set_ylim(0.6, 1.5); a.set_xlim(0.8, 6000)
a.legend(loc="lower left", fontsize=11, title=r"$\chi^2/N$: Old / Refit", title_fontsize=11)
b.set_ylabel("data / model"); fig.align_ylabels([a, b])
print("chi2/N per dataset (Fiducial / Refit):")
for lab, mk, col, key, fit in RC.SETS:
    print("  %-26s %.3f / %.3f  (N %d)%s" % (key, RC.chi("Fiducial", key), RC.chi("Refit", key), RC.TAB["Refit"][key]["N"], "" if fit else "  [check, not fitted]"))
F.save(fig, "01_radial_profile", R_model=RC.Rg, fiducial=RC.MG["Fiducial"], refit=RC.MG["Refit"], **res)
