"""Variant "Refit + Geyer": compare the frozen Refit with the K = 0 / K = 1 fits that also FIT all 12 Geyer+83 bins
(products/variants/geyer_all/fit_geyer_K{0,1}.npz, made by
  python run_final.py --fit K --nstart 24 --sigma-min-inner 2.0 --fit-geyer-all --outdir variants/geyer_all --tag geyer_K<K>).
Writes products/variants/geyer_all/{variant_report.json, flattening_variant.png (+ .npz)}; prints the tables.  Nothing frozen is touched.
Run (numdens/mge/scripts; env main):  python variant_geyer_core.py
"""
import sys, json
sys.argv = [sys.argv[0], "--fit-geyer-all"]            # run_final reads ARGS at import: makes chi_all include the new family
import numpy as np
import run_final as RF
import run_direct as RD
import fl_common as F
import shape_points as SP
import plot_helpers as PH
from paths import PRODUCTS
import matplotlib.pyplot as plt

V = PRODUCTS / "variants" / "geyer_all"; NEW = "Geyer et al. 1983"
RB = (50, 70, 90, 100, 111, 137, 170, 210, 430)
comps = {"Refit": np.load(PRODUCTS / "mge_direct_refit_sol.npy")}; ecsv = {"Refit": "mge_direct_refit.ecsv"}
for K in (0, 1):
    z = np.load(V / ("fit_geyer_K%d.npz" % K)); RD.export(z["comp"], "geyer_K%d" % K, "mge_geyer_K%d" % K, V / ("fit_geyer_K%d.npz" % K), V)
    comps["K%d" % K] = z["comp"]; ecsv["K%d" % K] = "variants/geyer_all/mge_geyer_K%d.ecsv" % K
out = {}
for k, c in comps.items():
    chi = RF.chi_all(c); tot = RF.fitted_total(chi) - chi[NEW]["chi2"]
    res = RF._res0(c, RF.D0, True); Rh, qh, eh = RF.D0["shape"]["oMEGACat HST"]
    pts = {"HST %d" % round(r): round(float(v), 2) for r, v in zip(Rh, res["oMEGACat HST"]) if round(r) in (72, 89, 111, 137)}
    pts["Geyer 83"] = round(float(res["Geyer et al. 1983"][0]), 2); pts["Geyer chi2/12"] = round(chi[NEW]["chi2"], 2)
    s = RF.sanity(ecsv[k], c)
    out[k] = dict(ba=dict(zip(RB, np.round(RD.isoq(c, np.array(RB, float)), 4).tolist())), chi2={a: (b["chi2"], b["N"], "fit" if b["fitted"] else "check") for a, b in chi.items()},
                  fitted_total_excl_new_bin=round(tot, 2), resid_sigma=pts, q3d_i44=s["q3d_i44_at"], q3d_turning=s["q3d_turning_points_0p5_20pc"],
                  i_min=round(float(np.degrees(np.arccos(c[2].min()))), 2), qstar_i40=round(RF.LG.qstar_range(c[2].min(), 40., 40.)[0], 3),
                  gaussians=np.round(np.c_[c[1], c[2], c[0] / c[0].sum()][np.argsort(c[1])], 4).tolist())
    print("=====", k); print(json.dumps(out[k], indent=None))
json.dump(out, open(V / "variant_report.json", "w"), indent=1, default=float)

best = min(("K0", "K1"), key=lambda k: RF.fitted_total(RF.chi_all(comps[k]))); print("best K by fitted total:", best)
R = np.geomspace(1, 3000, 120)
qF, qR, qV = (F.isophote_q(F.v5_table(n), R) for n in ("mge_v5_fiducial.ecsv", "mge_direct_refit.ecsv", ecsv[best]))
P = SP.reconciled_shape()
fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
o = F.plot_shape_data(ax, P, checks=False); G = np.array(F.geyer_bins()); ax.errorbar(*G, fmt="D", color="orange", ms=7, capsize=2, lw=1.2, label="Geyer et al. 1983", zorder=2)
pass
ax.plot(R, qF, "-", color="firebrick", lw=2.5, label="Old"); ax.plot(R, qR, "--", color="k", lw=2.5, label="Refit")
ax.plot(R, qV, "-", color="seagreen", lw=2.5, label="Refit + Geyer")
ax.set_xscale("log"); ax.set_xlim(1, 3000); ax.set_ylim(0.78, 1.02)
ax.set_xlabel(r"major-axis radius $R$ [arcsec]"); ax.set_ylabel(r"axis ratio $b/a$")
F.shape_legend(ax, loc="lower left", fontsize=11, ncol=2)
PH.PLOTS = V; import plot_helpers; plot_helpers.PLOTS = V
PH.save(fig, "flattening_variant.png", dict(R=R, old=qF, refit=qR, variant=qV, geyer=G, **o))
