"""Paper figure r10: the fitting statistic changes the inferred anisotropy. sigma_T/sigma_R against R for the data and
for orbit libraries solved under different statistics: diagonal chi2 on every set (v4), the per-star HST likelihood
(E1), and the production statistic (per-star on MUSE, HST, Gaia). Main model thick, --also models thin.

usage: python r10_aniso.py PACK_DIR MODEL_ANISO.npz TAG OUT.pdf [--slides] [--also MODEL_ANISO.npz ...]
--also: other models (thin lines), each at v4 and at its one other weight tag, to show the change is not one model's.
MODEL_ANISO.npz from experiments/fitstat/model_aniso.py (keys '{set}|{tag}|{sR,sT}'). Data: moments of the
deconvolved 2D histograms (d2_maps.pm_moments). Model: moments of the model histograms on the same cells; both
with the cell-width (h^2/12) correction. Annuli of equal aperture count per set; data mean +- error of the mean.
"""
import os, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from d2_maps import pm_moments
from d3_profiles import annuli, mean_err

P, Z, TAG, OUT = Path(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3], sys.argv[4]
SLIDES = "--slides" in sys.argv
ALSO = sys.argv[sys.argv.index("--also") + 1:] if "--also" in sys.argv else []
ALSO = [(np.load(f), next(k.split("|")[1] for k in np.load(f).files if k.split("|")[1] != "v4")) for f in ALSO]
LABEL = os.environ.get("R10_LABEL") or ("per-star, MUSE+HST+Gaia (production)" if TAG.startswith("prod") else r"model, diagonal $\chi^2$" if TAG == "v4" else "model, per-star HST")
COL = {"hst_pm": "#0072B2", "gaia_pm": "#D55E00"}
LAB = {"hst_pm": "HST", "gaia_pm": "Gaia"}

w, h = plt.rcParams["figure.figsize"]
fig, ax = plt.subplots(figsize=(1.6 * h * 16 / 9, 1.6 * h) if SLIDES else (1.5 * w, 1.5 * h), constrained_layout=True)
for s, f in (("hst_pm", "hst"), ("gaia_pm", "gaia")):
    z = np.load(P / f"{f}_veldist_pm_2dhist.npz")
    d = pm_moments(P / f"{f}_veldist_pm_2dhist.npz")
    for t in ("v4", TAG):
        assert np.allclose(d["x"], Z[f"{s}|{t}|x"]) and np.allclose(d["y"], Z[f"{s}|{t}|y"])
    c2 = (2 * float(z["vxrange"]) / z["PM_2dhist"].shape[1]) ** 2 / 12
    ratio = lambda t, Z=Z: np.sqrt((Z[f"{s}|{t}|sT"] ** 2 - c2) / (Z[f"{s}|{t}|sR"] ** 2 - c2))
    g = annuli(d["R"], nper=len(d["R"]) // 8)
    r, m, e = mean_err(d["R"], d["st"] / d["sr"], g)
    ax.errorbar(r, m, e, ls="none", marker="o", color=COL[s], mec=COL[s], mfc="w", label=f"{LAB[s]} data", zorder=3)
    if TAG != "v4":  # TAG v4 is the diagonal-chi2 curve itself
        ax.plot(r, mean_err(d["R"], ratio("v4"), g)[1], color="0.4", ls="--",
                label=r"diagonal $\chi^2$" + (f" ({len(ALSO)} models)" if ALSO else "") if s == "hst_pm" else None)
    ax.plot(r, mean_err(d["R"], ratio(TAG), g)[1], color="k",
            label=LABEL if s == "hst_pm" else None)
    for Zo, to in ALSO:
        ax.plot(r, mean_err(d["R"], ratio("v4", Zo), g)[1], color="0.4", ls="--", lw=0.6, alpha=0.7)
        ax.plot(r, mean_err(d["R"], ratio(to, Zo), g)[1], color="k", lw=0.6, alpha=0.7,
                label=f"per-star HST only ({len(ALSO)} models)" if s == "hst_pm" and to == ALSO[0][1] else None)
ax.axhline(1, color="0.7", lw=0.5)
if ALSO:
    ax.set_ylim(0.45, None)  # room for the legend below the curves
ax.set_xscale("log")
ax.set_xlabel(r"$R$ [arcsec]")
ax.set_ylabel(r"$\sigma_T/\sigma_R$")
ax.legend(frameon=False, fontsize="small", loc=os.environ.get("R10_LEGLOC", "lower left"), ncol=2 if SLIDES else 1)
fig.savefig(OUT)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=200)
