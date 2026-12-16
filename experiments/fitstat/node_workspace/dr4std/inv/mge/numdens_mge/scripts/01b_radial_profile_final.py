"""01b: clean radial profile with the final MGE only (Refit, products/mge_direct_refit.ecsv), circularly averaged, and only the fitted radial data:
JWST <= 150'' (scaled by the Refit's best-fit factor), Gaia VB21 sector points, Gaia DR3 members 20-80'.  Same points as plot 01 (log-R bins, 8 per decade);
legend chi2/N per dataset from run_direct.chi2_table (the fit's data); residual panel data / Refit.
Run:  conda run -n main python 01b_radial_profile_final.py
"""
import numpy as np
import fl_common as F
import radial_common as RC
import matplotlib.pyplot as plt

res = {}
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, layout="constrained", gridspec_kw=dict(height_ratios=[2, 1]))
a.plot(RC.Rg, RC.MG["Refit"], "-", color="k", lw=2, label="final MGE", zorder=2)
for lab, mk, col, key, fit in RC.SETS:
    if not fit:
        continue
    R, y, mod, e = RC.points("Refit", key); res[key.replace(" ", "_").replace("'", "") + "_R_y_model_err"] = np.array([R, y, mod, e])
    kw = dict(fmt=mk, color=col, ms=5, capsize=2, lw=1)
    a.errorbar(R, y, e, label=lab + r", $\chi^2/N = %.2f$" % RC.chi("Refit", key), zorder=3, **kw)
    b.errorbar(R, y / mod, e / mod, **kw)
    print("  %-26s chi2/N %.3f  (N %d)" % (key, RC.chi("Refit", key), RC.TAB["Refit"][key]["N"]))
b.axhline(1, color="k", lw=2)
a.set_xscale("log"); a.set_yscale("log"); a.set_ylabel(r"surface brightness [DECam ADU\,arcsec$^{-2}$]")
b.set_xlabel(r"$R$ [arcsec]"); b.set_ylim(0.8, 1.2); a.set_xlim(0.8, 6000)
a.legend(loc="lower left", fontsize=12)
b.set_ylabel("data / model"); fig.align_ylabels([a, b])
F.save(fig, "01b_radial_profile_final", R_model=RC.Rg, refit=RC.MG["Refit"], **res)
