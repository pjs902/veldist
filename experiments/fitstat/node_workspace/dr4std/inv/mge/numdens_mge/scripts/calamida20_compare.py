"""Compare the digitised Calamida+2020 / Pancino+2003 ellipticities (data/literature/calamida20/calamida20_ellipticity.csv) with Geyer+1983 (our own digitisation),
the deep oMEGACat S10 points (trusted), DECam + WFI and the Fiducial / Refit isophotal b/a; and test Calamida's catalogue boundaries (ACS/WFI 4', WFI/DECam 16').
Prints and writes plots/calamida20_comparison.txt.   Run:  conda run -n main python scripts/calamida20_compare.py
"""
import numpy as np
import fl_common as F

Rg = np.geomspace(1, 3000, 400)
qF, qR = F.isophote_q(F.v5_table(), Rg), F.isophote_q(F.v5_table("mge_direct_refit.ecsv"), Rg)
mF = lambda r: np.interp(np.log(r), np.log(Rg), qF); mR = lambda r: np.interp(np.log(r), np.log(Rg), qR)
L = F.literature_counts(); C = L[L.source == "calamida20"]; P = L[L.source == "pancino03"]
Gr, Gq, Ge = F.geyer_bins(); Dr, Dq, De = F.omegacat_deep(True); B = F.binned()["ground light"]
out = []
def pr(s=""): print(s); out.append(s)
pr("Calamida (R'', q, eps, Fiducial b/a, Refit b/a, interp. Geyer q at that R):")
for r, q in zip(C.R_arcsec, C.q): pr("  %6.0f  %.3f  eps %.3f  Fid %.3f Ref %.3f  Geyer(interp) %.3f" % (r, q, 1 - q, mF(r), mR(r), np.interp(r, Gr, Gq) if Gr[0] <= r <= Gr[-1] else np.nan))
pr("Pancino:")
for r, q, e in zip(P.R_arcsec, P.q, P.q_err): pr("  %6.0f  %.3f +- %.3f  Fid %.3f Ref %.3f  Geyer(interp) %.3f" % (r, q, e, mF(r), mR(r), np.interp(r, Gr, Gq) if Gr[0] <= r <= Gr[-1] else np.nan))
pr("\noMEGACat deep trusted (R, q, err) vs Pancino/Calamida interpolated at that R, Fiducial, Refit:")
for r, q, e in zip(Dr, Dq, De):
    cq = np.interp(r, C.R_arcsec, C.q) if C.R_arcsec.min() <= r else np.nan; pq = np.interp(r, P.R_arcsec, P.q)
    pr("  %4.0f  %.3f +- %.3f  Pancino %.3f  Calamida %.3f%s  Fid %.3f Ref %.3f" % (r, q, e, pq, cq, "" if r >= C.R_arcsec.min() else " (below range)", mF(r), mR(r)))
pr("\nDECam + WFI binned (R, q, err) vs Calamida/Pancino interpolated, Fiducial, Refit:")
for r, q, e in zip(B[0], B[1], B[2]):
    pr("  %4.0f  %.3f +- %.3f  Pancino %.3f  Calamida %.3f  Geyer %.3f  Fid %.3f Ref %.3f" % (r, q, e, np.interp(r, P.R_arcsec, P.q), np.interp(r, C.R_arcsec, C.q), np.interp(r, Gr, Gq), mF(r), mR(r)))
pr("\nBoundaries (Calamida eps = 1 - q):")
for lo, hi, nm in ((180, 300, "ACS->WFI at 240'' (4')"), (780, 1140, "WFI->DECam at 960'' (16')")):
    pr(nm)
    for r, q in zip(C.R_arcsec, C.q):
        if lo - 200 <= r <= hi + 200: pr("   %6.0f'' (%.2f')  eps %.3f" % (r, r / 60, 1 - q))
pr("Geyer (own digitisation) eps at the same radii and Fid/Ref eps:")
for r in (700, 830, 950, 1035, 1155): pr("   %5d''  Geyer(interp) eps %.3f   Fid %.3f  Ref %.3f" % (r, 1 - np.interp(r, Gr, Gq), 1 - mF(r), 1 - mR(r)))
d = np.diff(C.q.values); pr("Calamida successive eps steps: " + ", ".join("%.0f->%.0f'': %+.3f" % (a, b, -x) for a, b, x in zip(C.R_arcsec[:-1], C.R_arcsec[1:], d)))
open(F.FIG / "calamida20_comparison.txt", "w").write("\n".join(out) + "\n")
