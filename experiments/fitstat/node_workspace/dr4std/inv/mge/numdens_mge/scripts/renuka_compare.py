"""Compare three isophotal b/a(R) curves (Fiducial = mge_v5_fiducial.ecsv; Refit = mge_direct_refit.ecsv, both via fl_common.isophote_q as in plot 08;
Renuka = digitised curve data/literature/renuka_digitised.csv, +-0.005, interpolated in log R, only inside its digitised range, never extrapolated) with the shape data:
fitted families from shape_points.reconciled_shape()['binned'] (HST star counts, DECam + WFI light, Gaia), Geyer+1983 bins (fitted-type surface-brightness data),
and the unfitted checks Calamida+2020 (no errors: mean residual and rms) and Pancino+2003 (chi2 with formal errors, and as ONE correlated measurement, +-0.04 per reconcile/R3).
Writes data/literature/renuka_compare.txt.  Statistics use R <= 1600'' so that Renuka is comparable.
Renuka is compared on SHAPE only: we have no Gaussian table for it, so no radial comparison is possible.
Run:  cd numdens/mge/scripts; conda run -n main python renuka_compare.py
"""
import numpy as np, pandas as pd
import fl_common as F
import shape_points as SP

RMAX = 1600.0
Rg = np.geomspace(1, 3000, 400)
qF, qR = F.isophote_q(F.v5_table(), Rg), F.isophote_q(F.v5_table("mge_direct_refit.ecsv"), Rg)
ren = pd.read_csv(F.LIT / "renuka_digitised.csv", comment="#").dropna(subset=["ba_renuka"])
r0, r1 = ren.R_arcsec.min(), ren.R_arcsec.max()
def mod(name, R):
    R = np.asarray(R, float)
    if name == "Fiducial": return np.interp(np.log(R), np.log(Rg), qF)
    if name == "Refit": return np.interp(np.log(R), np.log(Rg), qR)
    return np.where((R >= r0) & (R <= r1), np.interp(np.log(R), np.log(ren.R_arcsec), ren.ba_renuka), np.nan)
M = ["Fiducial", "Refit", "Renuka"]

B = SP.reconciled_shape()["binned"]
D = {f: tuple(np.asarray(x, float) for x in B[f][:3]) for f in B}   # R, q, err
Gr, Gq, Ge = F.geyer_bins(); D["Geyer+83 bins"] = (Gr, Gq, Ge)
L = F.literature_counts(); C = L[L.source == "calamida20"]; P = L[L.source == "pancino03"]

out = []
def pr(s=""): print(s); out.append(s)
pr("Renuka's curve is digitised (+-0.005 in b/a) and valid only over R = %.0f-%.0f''; no extrapolation (n/a below). Renuka can only be compared on SHAPE:" % (r0, r1))
pr("we have no Gaussian table for it, so no radial (surface-density) comparison is possible.  Residual = model - data.  Statistics use R <= %.0f''.\n" % RMAX)

pr("(1) b/a of the curves, and data within a factor 1.25 in R (bin R: q +- err)")
pr("%6s %8s %8s %8s   data" % ("R''", *M))
for R in (30, 70, 90, 120, 170, 250, 400, 600, 1000, 1500):
    near = []
    for f, (r, q, e) in D.items():
        for ri, qi, ei in zip(r, q, e):
            if 1 / 1.25 <= ri / R <= 1.25: near.append("%s %.0f'': %.3f+-%.3f" % (f, ri, qi, ei))
    for nm, d in (("Calamida+20", C), ("Pancino+03", P)):
        for ri, qi, ei in zip(d.R_arcsec, d.q, d.q_err):
            if 1 / 1.25 <= ri / R <= 1.25: near.append("%s %.0f'': %.3f%s" % (nm, ri, qi, "" if np.isnan(ei) else "+-%.3f" % ei))
    m = [mod(n, R) for n in M]
    pr("%6d %8.3f %8.3f %8s   %s" % (R, m[0], m[1], "%.3f" % m[2] if np.isfinite(m[2]) else "n/a", "; ".join(near) or "-"))

def stats(lo, hi):
    pr("%-24s %-9s %3s %8s %9s %10s" % ("family", "model", "N", "chi2", "mean res", "mean res/sig"))
    for f, (r, q, e) in D.items():
        s = (r >= lo) & (r < hi) & (r <= RMAX)
        for n in M:
            m = mod(n, r[s]); ok = np.isfinite(m)
            if ok.sum() == 0: pr("%-24s %-9s %3d %8s %9s %10s" % (f, n, 0, "-", "-", "-")); continue
            res = (m - q[s])[ok]; sg = e[s][ok]
            pr("%-24s %-9s %3d %8.2f %+9.4f %+10.2f" % (f, n, ok.sum(), ((res / sg) ** 2).sum(), res.mean(), (res / sg).mean()))
    pr("unfitted checks:")
    for nm, d in (("Calamida+20", C), ("Pancino+03", P)):
        s = ((d.R_arcsec >= lo) & (d.R_arcsec < hi) & (d.R_arcsec <= RMAX)).values; r, q, e = d.R_arcsec.values[s], d.q.values[s], d.q_err.values[s]
        for n in M:
            m = mod(n, r); ok = np.isfinite(m)
            if ok.sum() == 0: pr("%-24s %-9s %3d  (no points)" % (nm, n, 0)); continue
            res = (m - q)[ok]
            if nm.startswith("Cal"):
                pr("%-24s %-9s %3d  mean res %+.4f  rms %.4f  (no errors)" % (nm, n, ok.sum(), res.mean(), np.sqrt((res ** 2).mean())))
            else:
                pr("%-24s %-9s %3d  chi2 formal %.2f (mean res %+.4f, %+.2f sig);  one correlated measurement (+-0.04): chi2 %.2f, N=1, mean res %+.4f"
                   % (nm, n, ok.sum(), ((res / e[ok]) ** 2).sum(), res.mean(), (res / e[ok]).mean(), (res.mean() / 0.04) ** 2, res.mean()))

pr("\n(2) all R <= %.0f''" % RMAX); stats(0, np.inf)
pr("\n(3a) R < 300''"); stats(0, 300)
pr("\n(3b) 300'' <= R <= %.0f''" % RMAX); stats(300, np.inf)
open(F.FIG / "renuka_compare.txt", "w").write("\n".join(out) + "\n")
