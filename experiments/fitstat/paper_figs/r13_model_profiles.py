"""Model against data radial profiles per dataset, at one orbit-weight tag.

usage: python r13_model_profiles.py PACK_DIR MODEL_HISTS.npz TAG OUT.pdf
Same estimators for data and model (unit-sum histograms, Sheppard-corrected dispersions; r1_from_hists layout), the
same equal-count annuli as d3_profiles. Top row: data (points, mean +- error of the mean over the annulus' bins) and
model (line, mean over the same bins) for sigma (MUSE sigma_LOS; HST, Gaia sigma_T and sigma_R), rotation (MUSE and
cos-fit amplitude A_LOS of v_LOS; HST and Gaia mu_T) and sigma_T/sigma_R. Bottom row: data - model per annulus.
LVM is not in MODEL_HISTS.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

from d2_maps import pm_moments
from d3_profiles import amplitude, annuli, mean_err

C = {"MUSE": "#0072B2", "HST": "#D55E00", "Gaia": "#E69F00"}


def main():
    P, Z, TAG, OUT = Path(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3], sys.argv[4]
    T = Table.read(P / "veldist_kinematics.ecsv")
    vc = np.asarray(T.meta["vcent"], float)
    h = np.median(np.diff(vc))
    mx, my = np.asarray(T["xbin"], float), np.asarray(T["ybin"], float)
    mR = np.hypot(mx, my)

    def muse(H):
        w = H / H.sum(1, keepdims=True)
        v = w @ vc
        return v, np.sqrt(np.maximum((w * (vc - v[:, None]) ** 2).sum(1) - h ** 2 / 12, 0))

    D = {"MUSE": dict(zip("vs", muse(Z["veldist|data"]))), }
    M = {"MUSE": dict(zip("vs", muse(Z[f"veldist|model|{TAG}"])))}
    stem = {"HST": ("hst_pm", "hst_veldist"), "Gaia": ("gaia_pm", "gaia_veldist")}
    for lab, (s, st) in stem.items():
        D[lab] = pm_moments(P / f"{st}_pm_2dhist.npz", Z[f"{s}|data"])
        M[lab] = pm_moments(P / f"{st}_pm_2dhist.npz", Z[f"{s}|model|{TAG}"])
        D[lab]["ratio"], M[lab]["ratio"] = D[lab]["st"] / D[lab]["sr"], M[lab]["st"] / M[lab]["sr"]
    w, hh = plt.rcParams["figure.figsize"]
    fig, ax = plt.subplots(2, 3, figsize=(3 * w, 1.6 * hh), constrained_layout=True, sharex="col",
                           gridspec_kw={"height_ratios": [2, 1]})
    nper = {"MUSE": 14, "HST": 70, "Gaia": 15}
    for lab in ("MUSE", "HST", "Gaia"):
        R = mR if lab == "MUSE" else D[lab]["R"]
        ok = R > 0
        g = [i for i in annuli(R[ok], nper[lab])]
        idx = np.flatnonzero(ok)
        g = [idx[k] for k in g]
        panels = []
        if lab == "MUSE":
            panels.append((0, "s", r"$\sigma_{\rm LOS}$", "o", "-"))
        else:
            panels += [(0, "st", rf"$\sigma_T$, {lab}", "s", "-"), (0, "sr", rf"$\sigma_R$, {lab}", "^", "--"),
                       (2, "ratio", rf"$\sigma_T/\sigma_R$, {lab}", "s", "-"), (1, "mt", rf"$\langle\mu_T\rangle$, {lab}", "s", "-")]
        for col, key, name, mk, ls in panels:
            r, md, e = mean_err(R, D[lab][key], g)
            mm = mean_err(R, M[lab][key], g)[1]
            ax[0, col].errorbar(r, md, e, color=C[lab], marker=mk, ls="none", ms=4, mfc="w" if ls == "--" else C[lab],
                                label=name if lab != "MUSE" else r"$\sigma_{\rm LOS}$, MUSE")
            ax[0, col].plot(r, mm, color="k", ls=ls, lw=1)
            ax[1, col].errorbar(r, md - mm, e, color=C[lab], marker=mk, ls="none", ms=4, mfc="w" if ls == "--" else C[lab])
        if lab == "MUSE":
            r, Ad, e = amplitude(mx, my, D["MUSE"]["v"], g)
            Am = amplitude(mx, my, M["MUSE"]["v"], g)[1]
            ax[0, 1].errorbar(r, Ad, e, color=C[lab], marker="o", ls="none", ms=4, label=r"$A_{\rm LOS}$, MUSE")
            ax[0, 1].plot(r, Am, color="k", lw=1)
            ax[1, 1].errorbar(r, Ad - Am, e, color=C[lab], marker="o", ls="none", ms=4)
    for a in ax[1]:
        a.axhline(0, color="0.7", lw=0.5)
        a.set_xscale("log")
        a.set_xlabel("projected radius [arcsec]")
    ax[0, 2].axhline(1, color="0.7", lw=0.5)
    for a, t in zip(ax[0], (r"dispersion [km s$^{-1}$]", r"rotation [km s$^{-1}$]", r"$\sigma_T/\sigma_R$")):
        a.set_ylabel(t)
        a.legend(frameon=False, fontsize="small")
    for a, t in zip(ax[1], (r"data $-$ model [km s$^{-1}$]", r"data $-$ model [km s$^{-1}$]", r"data $-$ model")):
        a.set_ylabel(t)
    ax[0, 0].plot([], [], color="k", lw=1, label="model")
    ax[0, 0].legend(frameon=False, fontsize="small")
    fig.savefig(OUT)


if __name__ == "__main__":
    main()
