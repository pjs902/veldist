#!/usr/bin/env python3
"""Figures for doc 20 from equip_results.json / equip_apertures.npz (node; MATPLOTLIBRC = copy of the user's rc).
Usage: plot_equipartition.py OUTDIR"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
res = json.loads((HERE / "equip_results.json").read_text())
z = np.load(HERE / "equip_apertures.npz")
mm = res["mass_model"]
iso_mag = np.array([float(k) for k in mm["mass_at"]])
iso_m = np.array(list(mm["mass_at"].values()))


def mass(mag):
    return np.interp(mag, iso_mag, iso_m)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# 1. sigma ratio vs mass, per annulus (R and T)
ann = res["ratios_prod_base"]
cols = plt.cm.viridis(np.linspace(0, 0.9, len(ann)))
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
for a, col in zip(ann, cols):
    b = a["bins"]
    if not b:
        continue
    x = np.array([mass(q["mag_med"]) for q in b])
    for ax, k in zip(axs, ("R", "T")):
        y = np.array([q[f"ratio_{k}"] for q in b])
        e = y * np.array([q[f"e_lnratio_{k}"] for q in b])
        lab = f"{a['R'][0]:g}--{a['R'][1]:g}" if a["R"][1] < 1e3 else f"$>{a['R'][0]:g}$"
        ax.errorbar(x, y, e, color=col, marker="o", ms=5, lw=1.5, label=lab)
for ax, k in zip(axs, ("radial", "tangential")):
    ax.axhline(1, color="0.5", ls=":", lw=1)
    ax.set_xlabel(r"stellar mass ($M_\odot$)")
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax.grid(ls="--", alpha=0.3)
    ax.text(0.04, 0.93, f"({'ab'[k == 'tangential']}) {k}", transform=ax.transAxes)
axs[0].set_ylabel(r"$\sigma(m)/\sigma_{\rm ref}$")
axs[1].legend(title=r"$R$ (arcsec)", fontsize=12, title_fontsize=13, ncol=3, loc="lower left")
save(fig, "fig20_1_sigma_ratio_vs_mass")

# 2. eta per annulus and the linear fit in log R
fig, ax = plt.subplots(figsize=(8.5, 5.4))
per = res["eta_prod"]["per_annulus"]
for k, col, mk, dx in (("R", "#1b76d2", "o", 0.97), ("T", "#dc8969", "s", 1.03), ("RT", "k", "D", 1.0)):
    rr = np.array([p["R_med"] for p in per if k in p]) * dx
    ax.errorbar(rr, [p[k]["eta"] for p in per if k in p], [p[k]["e_eta"] for p in per if k in p], color=col, marker=mk,
                ms=6, ls="none", label={"R": "radial", "T": "tangential", "RT": "both"}[k])
e = res["eta_prod"]["eta_R_RT"]
rg = np.geomspace(10, 450, 100)
ax.plot(rg, e["e0"] + e["e1"] * np.log10(rg / 100), color="k", lw=1.5)
ax.axhline(0, color="0.5", ls=":", lw=1)
ax.set_xscale("log")
ax.set_xlabel(r"$R$ (arcsec)")
ax.set_ylabel(r"$\eta$ in $\sigma \propto m^{-\eta}$")
ax.grid(ls="--", alpha=0.3)
ax.legend(fontsize=14)
save(fig, "fig20_2_eta_vs_R")

# 3. magnitude mix per aperture and predicted all-star bias
R, mix, edges = z["R"], z["mix"], z["mix_edges"]
n = mix.sum(1)
lo, hi = edges[:-1], edges[1:]  # mix columns: one per magnitude bin, then a last "no F814W" column
grp = {r"$F814W<17.5$": hi <= 17.5, "17.5--19": (lo >= 17.5) & (hi <= 19), "19--21": (lo >= 19) & (hi <= 21), r"$>21$": lo >= 21}
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
for (lab, sel), col in zip(grp.items(), ("k", "#1b76d2", "#dc8969", "#483e8c")):
    f = mix[:, :-1][:, sel].sum(1) / np.maximum(n, 1)
    axs[0].plot(R, f, ".", color=col, ms=3, mew=0, alpha=0.35)
    rb = np.geomspace(4, 800, 18)
    med = [np.median(f[(R >= a) & (R < b)]) if ((R >= a) & (R < b)).sum() > 3 else np.nan for a, b in zip(rb[:-1], rb[1:])]
    axs[0].plot(np.sqrt(rb[:-1] * rb[1:]), med, "-", color=col, label=lab)
axs[0].set_ylabel("fraction of aperture stars")
axs[1].plot(R, 100 * z["delta_all"], ".", color="k", ms=3, mew=0)
axs[1].set_ylabel(r"predicted $\sigma$ bias, all stars (\%)")
for i, ax in enumerate(axs):
    ax.set_xscale("log")
    ax.set_xlabel(r"aperture $R$ (arcsec)")
    ax.grid(ls="--", alpha=0.3)
    ax.text(0.04, 0.93, f"({'ab'[i]})", transform=ax.transAxes)
axs[0].set_ylim(0, 0.8)
axs[0].legend(fontsize=13, loc="upper right", ncol=2)
save(fig, "fig20_3_mix_and_bias")

# 4. cut choice
cuts = res["cuts"]
xc = np.array([float(c["cut"]) if c["cut"] != "inf" else 24.5 for c in cuts])
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
axs[0].semilogy(xc, [max(c["chi2_raw"], 1e-3) for c in cuts], "o-", color="#1b76d2", label="raw")
axs[0].semilogy(xc, [max(c["chi2_shape"], 1e-3) for c in cuts], "s-", color="k", label="mean removed")
axs[0].axhline(1, color="#dc8969", ls="--", lw=1.5)
axs[0].set_ylabel(r"predicted bias $\chi^2$")
axs[0].legend(fontsize=14)
axs[1].plot(xc, np.array([c["n_stars"] for c in cuts]) / 1e3, "o-", color="k")
axs[1].set_ylabel(r"stars kept ($10^3$)")
for i, ax in enumerate(axs):
    ax.set_xlabel(r"$F814W$ limit (24.5 = no cut)")
    ax.grid(ls="--", alpha=0.3)
    ax.text(0.04, 0.93, f"({'ab'[i]})", transform=ax.transAxes)
save(fig, "fig20_4_cut_choice")

# 5. number density of magnitude groups relative to the MGE
fig, ax = plt.subplots(figsize=(8.5, 5.4))
for k, col, lab in (("lt17p5", "k", r"$F814W<17.5$"), ("17p5_19", "#1b76d2", "17.5--19"), ("19_21", "#dc8969", "19--21"),
                    ("21_23", "#483e8c", "21--23")):
    d = z[f"dens_{k}"]
    rb = np.geomspace(4, 800, 18)
    med = [np.median(d[(R >= a) & (R < b)]) if ((R >= a) & (R < b)).sum() > 3 else np.nan for a, b in zip(rb[:-1], rb[1:])]
    ax.plot(np.sqrt(rb[:-1] * rb[1:]), med, "o-", color=col, ms=5, label=lab)
ax.set_xscale("log")
ax.set_yscale("log")
ax.axhline(1, color="0.5", ls=":", lw=1)
ax.set_xlabel(r"aperture $R$ (arcsec)")
ax.set_ylabel(r"$n_\star / \Sigma_{\rm MGE}$ (norm.\ 100--300$''$)")
ax.set_yticks([0.3, 0.5, 1.0, 1.5])
ax.set_yticklabels(["0.3", "0.5", "1.0", "1.5"])
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xticks([10, 30, 100, 300])
ax.set_xticklabels(["10", "30", "100", "300"])
ax.grid(ls="--", alpha=0.3)
ax.legend(fontsize=14)
save(fig, "fig20_5_density_over_mge")
print("figures written to", OUT)
