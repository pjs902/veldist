#!/usr/bin/env python3
"""Plot the 1D M_BH and f_{M,sBH} counterfactual slices (batch_d5494 vs 007_001)
exposing the baseline un-floored intrinsic-mass + ridge_lambda=0.03 bias.

Strictly respects global ~/.matplotlib/matplotlibrc.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("/Users/pesmith/research/veldist/experiments/fitstat/inference/grid_v2_figs")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Verified exact values from batch_d5494/NGC5139_output/all_models.ecsv + 007_001 (baseline Grid v1)
    # Fixed parameters: q=0.4723, p=0.9612, u=0.9997, rscale_sbh=0.7206, ml=2.9149, D=5.494 kpc
    mbh = np.array([100.0, 3162.3, 5500.0, 12287.2, 30000.0])
    kin_mbh = np.array([549182.6, 550606.4, 551762.4, 554663.0, 565015.9])
    tot_mbh = np.array([575494.0, 579658.4, 582940.5, 590228.0, 603804.5])
    mass_mbh = tot_mbh - kin_mbh

    # Fixed M_BH = 12,287 Msun, varying f_{M,sBH}
    fm = np.array([1.961, 2.50, 3.00])
    kin_fm = np.array([554663.0, 561341.2, 574208.4])
    tot_fm = np.array([590228.0, 596437.8, 609395.0])
    mass_fm = tot_fm - kin_fm

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), constrained_layout=True)

    # Panel (a): 1D M_BH slice
    ax = axes[0]
    ax.plot(mbh, kin_mbh - kin_mbh[3], "o-", color="C0", lw=2.2, ms=7, label=r"$\Delta \chi^2_{\rm kin}$ (baseline solver)")
    ax.plot(mbh, mass_mbh - mass_mbh[3], "s--", color="C3", lw=2.0, ms=6.5, label=r"$\Delta \chi^2_{\rm mass,3D}$ (un-floored 1\% grid)")
    ax.axvline(12287.2, color="0.45", lw=1.0, ls=":")
    ax.axhline(0.0, color="0.45", lw=0.9, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel(r"$M_{\rm BH}$ [$M_\odot$]")
    ax.set_ylabel(r"$\Delta \chi^2$ vs 007\_001")
    ax.set_title(r"(a) Baseline 1D $M_{\rm BH}$ Slice")
    ax.legend(loc="upper left", frameon=True, fontsize=11)
    ax.text(
        0.97,
        0.05,
        (
            "Baseline Grid v1 bug:\n"
            r"$\chi^2_{\rm mass}$ rises $+12{,}477$ ($100 \to 30\mathrm{k}\,M_\odot$)" + "\n"
            r"biasing $\chi^2_{\rm kin}$ by $-5{,}480$."
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.75", alpha=0.92),
    )

    # Panel (b): 1D f_{M,sBH} slice
    ax = axes[1]
    ax.plot(fm, kin_fm - kin_fm[0], "o-", color="C0", lw=2.2, ms=7, label=r"$\Delta \chi^2_{\rm kin}$")
    ax.plot(fm, mass_fm - mass_fm[0], "s--", color="C3", lw=2.0, ms=6.5, label=r"$\Delta \chi^2_{\rm mass,3D}$")
    ax.axvline(2.0, color="0.45", lw=1.0, ls="--", label=r"Grid v1 upper prior ($f_M=2.0$)")
    ax.axhline(0.0, color="0.45", lw=0.9, ls=":")
    ax.set_xlabel(r"$f_{M,\mathrm{sBH}}$ ($\times 4.59\times 10^4\,M_\odot$)")
    ax.set_ylabel(r"$\Delta \chi^2$ vs 007\_001")
    ax.set_title(r"(b) 1D $f_{M,\mathrm{sBH}}$ Slice")
    ax.legend(loc="upper left", frameon=True, fontsize=11)
    ax.text(
        0.97,
        0.05,
        (
            r"$\chi^2_{\rm mass}$ flat ($-370$) while" + "\n"
            r"$\chi^2_{\rm kin}$ rises $+19{,}545$:" + "\n"
            r"$f_{M,\rm sBH} \le 2.0$ bounded."
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.75", alpha=0.92),
    )

    out_png = OUT_DIR / "counterfactual_slices_d5494.png"
    out_pdf = OUT_DIR / "counterfactual_slices_d5494.pdf"
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
