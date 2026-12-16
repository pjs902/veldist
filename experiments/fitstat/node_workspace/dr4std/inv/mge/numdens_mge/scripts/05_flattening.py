"""05: isophotal b/a of the Fiducial and the Refit (products/mge_direct_refit.ecsv) from 1 to 3000'', over the FITTED shape data only (shape_points.reconciled_shape: oMEGACat HST and Gaia members;
of the check-only data only Geyer+83 is drawn (grey, labelled check); the others' residuals are still printed) and Renuka's digitised curve (data/literature/renuka_digitised.csv, column ba_renuka, +-0.005, dotted orange), on the axes of Renuka's own plot
(log R, b/a 0.78-1.0).  Prints the curves at the data radii.   Run:  conda run -n main python 05_flattening.py
"""
import numpy as np
import pandas as pd
import fl_common as F
import shape_points as SP
import matplotlib.pyplot as plt

R = np.geomspace(1, 3000, 120)
qF, qR = F.isophote_q(F.v5_table(), R), F.isophote_q(F.v5_table("mge_direct_refit.ecsv"), R)
ren = pd.read_csv(F.LIT / "renuka_digitised.csv", comment="#").dropna(subset=["ba_renuka"])
P = SP.reconciled_shape(); B = P["binned"]
fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
out = F.plot_shape_data(ax, P, checks=False)
out["geyer83_check_R_q_err"] = F.plot_geyer(ax)      # Geyer+83 (check, not fitted) is the one check dataset shown
for f in ("HST star counts", "Gaia star counts", "ground light"):
    Rb, qb, eb, nb = B[f]
    for r_, q_, e_ in zip(Rb, qb, eb):
        rr = np.interp(np.log(r_), np.log(ren["R_arcsec"]), ren["ba_renuka"])
        print("%-17s R=%5.0f'' q=%.3f+-%.3f  Renuka %.3f (%+.1f sig)  Refit %.3f" % (f, r_, q_, e_, rr, (rr - q_) / e_, np.interp(np.log(r_), np.log(R), qR)))
ax.plot(R, qF, "-", color="firebrick", lw=2.5, label="Old")
ax.plot(R, qR, "--", color="k", lw=2.5, label="Refit")
ax.plot(ren["R_arcsec"], ren["ba_renuka"], ":", color="orange", lw=2.5, label="Renuka (approx)")
ax.set_xscale("log"); ax.set_xlim(1, 3000); ax.set_ylim(0.78, 1.02)
ax.set_xlabel(r"major-axis radius $R$ [arcsec]"); ax.set_ylabel(r"axis ratio $b/a$")
F.shape_legend(ax, loc="lower left", fontsize=11, ncol=2)
F.save(fig, "05_flattening", R=R, fiducial_isophote_ba=qF, refit_isophote_ba=qR, renuka_R_ba=ren[["R_arcsec", "ba_renuka"]].to_numpy().T, **out)
