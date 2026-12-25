#!/usr/bin/env python3
"""Generate Figure C: HST PM empirical vs veldist diagnostic (global matplotlibrc, no rcParams)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DIR = Path("/Users/pesmith/research/veldist/experiments/fitstat/figs/multinomial_ab")


def main() -> None:
    d_emp = json.loads((DIR / "ab_hst_emp_vs_veldist.json").read_text())
    d_sm = json.loads((DIR / "hst_smooth_denom_ab.json").read_text())
    models = d_sm["models"]
    nll = d_sm["nll_exact_shape"]
    tests = d_sm["tests"]

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8))

    # Panel (a): correlation r and kappa across HST estimators
    ax = axes[0]
    items = [
        (r"veldist raw $\sigma$", "vel_raw_sigma"),
        (r"veldist floor $\sigma$", "vel_floor_max"),
        (r"veldist Pearson", "vel_pearson"),
        (r"emp / emp (Neyman)", "emp_num / emp_den (Neyman)"),
        (r"emp / vel den", "emp_num / vel_den (1/N)"),
        (r"emp / IRLS den", "emp_num / hmod012_den (IRLS)"),
        (r"emp Pearson", "emp_pearson (hmod/N)"),
        (r"emp KL", "emp_kl (2N sum h_emp ln)"),
        (r"KDE ($1.0\,$cell)", "kde1.0_num / kde1.0_den"),
    ]
    labels = [it[0] for it in items]
    rs = [tests[it[1]]["r"] for it in items]
    ks = [tests[it[1]]["kappa"] for it in items]
    y = np.arange(len(items))
    colors = ["C3" if r < 0 else ("C1" if r < 0.5 else "C2") for r in rs]
    ax.axvline(0, color="0.5", lw=0.8)
    ax.barh(y, rs, color=colors, alpha=0.88)
    for yi, ri, ki in zip(y, rs, ks):
        xtxt = ri + 0.03 if ri >= 0 else ri - 0.03
        ha = "left" if ri >= 0 else "right"
        ax.text(xtxt, yi, rf"$\kappa={ki:+.2f}$", va="center", ha=ha, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlim(-0.92, 1.35)
    ax.set_xlabel(r"Correlation $r$ vs exact $-2\ln L_{\mathrm{shape}}$")
    ax.set_title(r"(a) HST PM Estimators" + "\n" + r"($r$ and slope $\kappa$)")

    # Panel (b): Radial 2D kurtosis of real stars vs Schwarzschild models vs veldist
    ax = axes[1]
    rings = [r"$0$--$30^{\prime\prime}$", r"$30$--$100^{\prime\prime}$", r"$100$--$200^{\prime\prime}$", r"$200$--$400^{\prime\prime}$"]
    xr = np.arange(len(rings))
    kv = [r["kurt_med"] for r in d_emp["data_moments"]["h_vel"]]
    ke = [r["kurt_med"] for r in d_emp["data_moments"]["h_emp"]]
    km_all = np.array([[r["kurt_med"] for r in d_emp["models"][m]["moments"]] for m in models])
    ax.axhline(2.0, color="0.45", ls=":", lw=1.1, label=r"2D Gaussian ($K=2.00$)")
    ax.plot(xr, kv, "o-", color="C3", lw=2.0, ms=7, label=r"veldist \texttt{PM\_2dhist} (\texttt{gaussian\_core})")
    ax.plot(xr, ke, "s-", color="C0", lw=2.0, ms=7, label=r"Real HST stars ($h_{\mathrm{emp}}$)")
    ax.fill_between(xr, km_all.min(0), km_all.max(0), color="C2", alpha=0.25)
    ax.plot(xr, np.median(km_all, axis=0), "^--", color="C2", lw=1.8, ms=6, label=r"6 Schwarzschild models ($h_{\mathrm{mod}}$)")
    ax.set_xticks(xr)
    ax.set_xticklabels(rings, fontsize=11)
    ax.set_ylim(1.66, 2.06)
    ax.set_ylabel(r"2D kurtosis $\langle v^4 \rangle / \langle v^2 \rangle^2$")
    ax.set_title(r"(b) \texttt{gaussian\_core} Prior" + "\n" + r"Wipes Out Platykurtosis")
    ax.legend(loc="center right", fontsize=9)

    # Panel (c): Pairwise scatter vs exact -2lnL
    ax = axes[2]
    xs = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            xs.append(nll[models[i]] - nll[models[j]])
    xs_a = np.array(xs)
    xline = np.linspace(xs_a.min(), xs_a.max(), 50)
    ax.axhline(0, color="0.7", lw=0.8)
    ax.axvline(0, color="0.7", lw=0.8)
    ax.plot(xline, xline, ":", color="0.4", lw=1.0, label=r"$1:1$ ($\kappa=1$)")
    for key, lbl, col, mk in [
        ("vel_floor_max", r"veldist floor ($\kappa=-0.07, r=-0.40$)", "C3", "o"),
        ("emp_pearson (hmod/N)", r"emp Pearson ($\kappa=+0.60, r=+0.65$)", "C0", "s"),
        ("emp_kl (2N sum h_emp ln)", r"emp KL ($\kappa=+0.60, r=+0.76$)", "C1", "D"),
        ("kde1.0_num / kde1.0_den", r"KDE $1.0$c ($\kappa=+0.74, r=+0.83$)", "C2", "^"),
    ]:
        vd = tests[key]["values"]
        ys = np.array([vd[models[i]] - vd[models[j]] for i in range(len(models)) for j in range(i + 1, len(models))])
        ax.scatter(xs_a, ys, s=30, color=col, marker=mk, alpha=0.82, label=lbl)
    ax.set_xlabel(r"$\Delta(-2\ln L_{\mathrm{exact,shape}})$")
    ax.set_ylabel(r"$\Delta\chi^2$ or $\Delta\mathrm{KL}$ (HST)")
    ax.set_title(r"(c) Pairwise Contrast vs" + "\n" + r"Exact Per-Star $-2\ln L$")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    fig.suptitle(r"HST PM Diagnostic: Separating \texttt{veldist} Gaussian-Core Bias from Neyman Sparse-Count Bias")
    fig.tight_layout(rect=(0, 0, 1, 0.90), w_pad=2.8)
    fig.savefig(DIR / "fig_c_hst_emp_vs_veldist.png", dpi=180, bbox_inches="tight")
    fig.savefig(DIR / "fig_c_hst_emp_vs_veldist.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {DIR / 'fig_c_hst_emp_vs_veldist'}.{{png,pdf}}")


if __name__ == "__main__":
    main()
