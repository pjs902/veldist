#!/usr/bin/env python3
"""Figures for doc 21 from bright_results.json / bright_density.npz (node; MATPLOTLIBRC = copy of the user's rc).
Usage: plot_bright_tracer.py OUTDIR"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
res = json.loads((HERE / "bright_results.json").read_text())
z = np.load(HERE / "bright_density.npz")
E = np.array(res["redges"], float)
RM = np.where(E[:-1] > 0, np.sqrt(np.maximum(E[:-1], 1e-9) * E[1:]), E[1:] / 2)
COV = np.array(res["coverage"])
P = res["profiles"]
C = ("k", "#1b76d2", "#dc8969", "#483e8c", "#2a9d8f", "#b5179e")
XT = [3, 10, 30, 100, 300]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def logx(ax, lo=1.5, hi=600):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xticks(XT)
    ax.set_xticklabels([str(x) for x in XT])
    ax.grid(ls="--", alpha=0.3)


def prof(ax, key, col, lab, mk="o", dx=1.0, ok=None):
    y, e, n = np.array(P[key]["ratio"]), np.array(P[key]["err"]), np.array(P[key]["n"])
    s = (n >= 10) & (COV > 0.05) if ok is None else ok
    ax.errorbar(RM[s] * dx, y[s], e[s], color=col, marker=mk, ms=5, lw=1.5, label=lab)


def letter(ax, i):
    ax.text(0.04, 0.93, f"({'abcd'[i]})", transform=ax.transAxes)


# 1. bright / MGE ratio and its magnitude-limit stability; JWST checks
fig, axs = plt.subplots(1, 2, figsize=(15, 5.6))
for (k, lab), col, mk, dx in zip((("lt18.5", r"$F814W<18.5$"), ("lt18", r"$<18.0$"), ("lt19", r"$<19.0$"),
                                  ("lt17.5", r"$<17.5$"), ("lt18.5_hq", r"$<18.5$, HQ kinematic")), C, "osD^v", (1, .97, 1.03, .94, 1.06)):
    prof(axs[0], k, col, lab, mk, dx)
bm = res["bright_mge"]["18.5"]
axs[0].plot(bm["R_ratio"], np.array(bm["bright_over_current_circ"]) / bm["ratio_norm_200_350"], color="0.4", lw=2,
            ls="--", label="bright MGE fit")
axs[0].axhline(1, color="0.5", ls=":", lw=1)
axs[0].set_ylabel(r"$n_\star / \Sigma_{\rm MGE}$ (norm.\ 200--350$''$)")
axs[0].legend(fontsize=12, loc="upper right")
j = res["jwst"]
axs[1].plot(j["r"], j["jwst_over_mge_norm50_120"], ".", color="0.5", ms=4, label=r"JWST mag $<22$ / MGE")
hj = j["hst_over_jwst_norm100_150"]
for (k, lab), col in zip((("lt19", r"HST $<19$ / JWST"), ("lt21", r"HST $<21$ / JWST"), ("lt23", r"HST $<23$ / JWST")), C[1:]):
    y = np.array(hj[k], float)
    s = np.isfinite(y) & (COV > 0.05)
    axs[1].plot(RM[s], y[s], "o-", color=col, ms=5, label=lab)
axs[1].axhline(1, color="0.5", ls=":", lw=1)
axs[1].set_ylabel("ratio (normalised)")
for i, ax in enumerate(axs):
    logx(ax)
    ax.set_xlabel(r"$R$ (arcsec)")
    letter(ax, i)
axs[1].set_ylim(0.3, 1.8)
axs[1].legend(fontsize=12, loc="upper right")
save(fig, "fig21_1_bright_over_mge")

# 2. completeness and selection
fig, axs = plt.subplots(1, 2, figsize=(15, 5.6))
g = res.get("gaia_match", {})
if "error" not in g:
    for (k, lab), col in zip((("hst_found_frac_G0_17", r"$G<17$"), ("hst_found_frac_G17_18", r"$17<G<18$"),
                              ("hst_found_frac_G18_19", r"$18<G<19$")), C):
        n, f = np.array(g[k]["n"]), np.array(g[k]["frac"])
        s = n >= 20
        axs[0].errorbar(RM[s], f[s], np.sqrt(np.clip(f[s] * (1 - f[s]), 1e-4, None) / n[s]), color=col, marker="o", ms=5,
                        label=f"Gaia {lab} found in HST")
    gf = np.array(g["gaia_found_frac_F814W_lt_tracer"])
    s = np.array(P["lt18.5_no_pm_cut"]["n"]) >= 20
    axs[1].plot(RM[s], gf[s], "o-", color=C[3], ms=5, label=r"HST $<18.5$ found in Gaia DR3")
nf = np.array(res["frac_F606W_lt19_without_F814W"])
s = COV > 0.05
axs[0].plot(RM[s], 1 - nf[s], "s--", color="0.5", ms=5, label=r"$F606W<19$ with $F814W$")
lf = res["lf_18_18p5_over_lt18_norm"]
axs[1].errorbar(RM[s], np.array(lf["ratio"])[s], np.array(lf["err"])[s], color="k", marker="D", ms=5,
                label=r"$N(18\mbox{--}18.5)/N(<18)$, norm.")
axs[1].plot(RM[s], np.array(res["hq_frac_of_bright"])[s], "^-", color=C[1], ms=5, label="HQ fraction")
axs[1].plot(RM[s], np.array(res["clean_removed_frac"])[s], "v-", color=C[2], ms=5, label="removed by QFIT/o cut")
axs[0].set_ylabel("fraction")
axs[0].set_ylim(0.0, 1.05)
axs[1].set_ylim(0.0, 1.6)
for i, ax in enumerate(axs):
    logx(ax)
    ax.set_xlabel(r"$R$ (arcsec)")
    letter(ax, i)
    if i == 0:
        ax.legend(fontsize=11, loc="lower right")
axs[1].legend(fontsize=11, loc="lower left", bbox_to_anchor=(0.0, 0.22))
axs[1].set_ylim(0.0, 1.6)
save(fig, "fig21_2_completeness")

# 3. colour / quality splits and magnitude groups
fig, axs = plt.subplots(1, 2, figsize=(15, 5.6))
# (a) subsets relative to all F814W < 18.5 stars, normalised over 100-150": the F606W-based quantities (colour,
# QFIT, o) do not cover R > ~150", so the 200-350" normalisation of the other panels is not usable here
nb = np.array(P["lt18.5"]["n"], float)
w15 = (E[:-1] >= 100) & (E[1:] <= 150)
print("subset / all bright, norm. 100-150 arcsec:")
for (k, lab), col, mk, dx in zip((("lt18.5_blue", "blue half"), ("lt18.5_red", "red half"), ("lt18.5_clean", "QFIT/o clean"),
                                  ("lt18.5_hq", "HQ kinematic")), C[1:], "sD^v", (.96, 1.04, .92, 1.08)):
    n = np.array(P[k]["n"], float)
    c = n[w15].sum() / nb[w15].sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        y = n / nb / c
        e = y * np.sqrt(1 / np.maximum(n, 1) + 1 / np.maximum(nb, 1))
    s = (n >= 10) & (E[1:] <= 150)
    axs[0].errorbar(RM[s] * dx, y[s], e[s], color=col, marker=mk, ms=5, lw=1.5, label=lab)
    for lo, hi in ((0, 10), (10, 30), (30, 100)):
        m = (E[:-1] >= lo) & (E[1:] <= hi)
        r = n[m].sum() / nb[m].sum() / c
        print(f"  {k} {lo}-{hi}: {r:.3f} +- {r * np.sqrt(1 / n[m].sum() + 1 / nb[m].sum()):.3f}")
for (k, lab), col, mk, dx in zip((("-inf_17", r"$<17$"), ("17.5_18", "17.5--18"), ("18_18.5", "18--18.5"),
                                  ("19_20", "19--20"), ("20_21", "20--21"), ("21_22", "21--22")), C, "osD^v<", (1, .96, 1.04, .92, 1.08, 1.12)):
    prof(axs[1], k, col, lab, mk, dx)
for i, ax in enumerate(axs):
    logx(ax)
    ax.axhline(1, color="0.5", ls=":", lw=1)
    ax.set_xlabel(r"$R$ (arcsec)")
    letter(ax, i)
    ax.legend(fontsize=11, loc="lower center", ncol=2)
axs[0].set_ylabel(r"subset / all $F814W<18.5$ (norm.\ 100--150$''$)")
axs[1].set_ylabel(r"$n_\star / \Sigma_{\rm MGE}$ (norm.)")
axs[0].set_ylim(0.6, 1.4)
axs[1].set_ylim(0.4, 2.0)
save(fig, "fig21_3_splits")

# 4. mass-segregation prediction
sp = res["segregation_prediction"]
fig, ax = plt.subplots(figsize=(9, 5.6))
prof(ax, "lt18.5", "k", r"measured, $F814W<18.5$")
rg = np.array(sp["R_arcsec"])
for (k, lab), col, ls in zip((("k1.02", r"$k=1.02$"), ("k1.04", r"$k=1.04$"), ("k_meas_mean", r"$k$ = measured mean"),
                              ("k_meas_R", r"$k(R)$ measured")), C[1:], ("--", "--", "-", "-.")):
    key = f"no_imbh__{k}"
    if key in sp:
        ax.plot(rg, sp[key], color=col, ls=ls, lw=2, label=f"Jeans prediction, {lab}")
ax.axhline(1, color="0.5", ls=":", lw=1)
logx(ax)
ax.set_xlabel(r"$R$ (arcsec)")
ax.set_ylabel(r"$\Sigma_{\rm bright}/\Sigma_{\rm MGE}$ (norm.)")
ax.legend(fontsize=11, loc="upper right")
save(fig, "fig21_4_segregation_prediction")

# 5. Jeans consistency
jt = res["jeans"].get("no_imbh", {})
fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
for ax, kname, lab in zip(axs, ("lt18.5", "all"), (r"$F814W<18.5$ stars", "all magnitudes")):
    a = jt.get(f"mge__{kname}")
    b = jt.get(f"bright__{kname}")
    if a is None:
        continue
    ax.errorbar(a["R_arcsec"], a["sigma_obs"], a["e_obs"], color="k", marker="o", ls="none", ms=5, label=f"observed, {lab}")
    ax.plot(a["R_arcsec"], a["sigma_model_scaled"], color=C[1], lw=2, label=rf"MGE tracer, $\chi^2={a['chi2']:.0f}$")
    ax.plot(b["R_arcsec"], b["sigma_model_scaled"], color=C[2], lw=2, ls="--", label=rf"bright tracer, $\chi^2={b['chi2']:.0f}$")
    ax.set_xscale("log")
    ax.set_xticks([3, 10, 30, 100, 300])
    ax.set_xticklabels(["3", "10", "30", "100", "300"])
    ax.grid(ls="--", alpha=0.3)
    ax.set_xlabel(r"$R$ (arcsec)")
    ax.legend(fontsize=11, loc="lower left")
axs[0].set_ylabel(r"$\sigma$ (km\,s$^{-1}$)")
for i, ax in enumerate(axs):
    letter(ax, i)
save(fig, "fig21_5_jeans")

# 6. 2D residual map and flattening
fig, axs = plt.subplots(1, 2, figsize=(15, 6.2))
ext = z["extent"]
im = axs[0].imshow(np.log10(z["resid_map"]), origin="lower", extent=[ext[0], ext[1], ext[0], ext[1]], cmap="RdBu_r",
                   vmin=-0.3, vmax=0.3)
axs[0].set_xlabel(r"$x$ (West, arcsec)")
axs[0].set_ylabel(r"$y$ (North, arcsec)")
lim = 500
axs[0].set_xlim(-lim, lim)
axs[0].set_ylim(-lim, lim)
cb = fig.colorbar(im, ax=axs[0], fraction=0.046)
cb.set_label(r"$\log_{10}(n_\star / \Sigma_{\rm MGE})$")
for (k, lab), col, mk, dx in zip((("shape_lt18.5", r"$F814W<18.5$"), ("shape_19_21", "19--21")), C[1:], "os", (0.98, 1.02)):
    sh = res[k]
    ok = np.array(sh["R_mid"]) >= 60  # inside ~60" the profile is too flat for the m = 2 estimator (e_q > 0.15)
    axs[1].errorbar(np.array(sh["R_mid"])[ok] * dx, np.array(sh["q_stars"])[ok], np.array(sh["e_q"])[ok], color=col,
                    marker=mk, ms=6, ls="none", label=f"stars {lab}")
sh = res["shape_lt18.5"]
ok = np.array(sh["R_mid"]) >= 60
axs[1].plot(np.array(sh["R_mid"])[ok], np.array(sh["q_mge"])[ok], color="k", lw=2, label="MGE, same pixels")
axs[1].set_xscale("log")
axs[1].set_ylim(0.6, 1.1)
axs[1].set_xticks([70, 100, 150, 200])
axs[1].set_xticklabels(["70", "100", "150", "200"])
axs[1].grid(ls="--", alpha=0.3)
axs[1].set_xlabel(r"$R$ (arcsec)")
axs[1].set_ylabel(r"$b/a$ (m = 2 moment)")
axs[1].legend(fontsize=12, loc="lower left")
for i, ax in enumerate(axs):
    letter(ax, i)
save(fig, "fig21_6_shape")
print("figures written to", OUT)
