#!/usr/bin/env python3
"""Diagnostic figure for the Gaia DR4 outer tangential-anisotropy failure.

Strictly respects global ~/.matplotlib/matplotlibrc (zero rcParams overrides).

Shows:
  (a) Radial sigma_T / sigma_R across HST PM + Gaia PM: Data vs 007_001 (w=1),
      w_gaia=10, w_gaia=50 (if present), and gaia_only ceiling.
  (b) Separate Gaia PM sigma_T(R) and sigma_R(R) profiles showing that w_gaia=10
      and gaia_only nail sigma_T to 0.1 km/s while sigma_R hits a hard +0.7..+1.3 km/s
      virial/potential wall.
  (c) Outer Gaia mu_T Moors kurtosis (apocenter pile-up signature): +0.166 collapses
      to +0.037 under w_gaia=10.
"""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INF_DIR = "/Users/pesmith/research/veldist/experiments/fitstat/inference"
RES_JSON = os.path.join(INF_DIR, "gaia_aniso_results.json")
OUT_PNG = os.path.join(INF_DIR, "gaia_anisotropy_diagnosis.png")


def _ring_centers(rings):
    return np.array([0.5 * (r["r0"] + r["r1"]) for r in rings], dtype=float)


def main():
    d = json.load(open(RES_JSON))
    base = d["007_001_baseline"]

    r_hst = _ring_centers(base["hst_pm_data_rings"])
    r_gaia = _ring_centers(base["gaia_pm_data_rings"])

    runs = [
        ("007_001_baseline", r"\texttt{007\_001} ($w_{\rm Gaia}=1$)", "#1f77b4", "-", "s"),
        ("007_001_wgaia_10", r"$w_{\rm Gaia}=10$ (HST intact)", "#d95f02", "-", "^"),
        ("007_001_wgaia_50", r"$w_{\rm Gaia}=50$", "#7570b3", "-.", "v"),
        ("007_001_gaia_only", r"Gaia-only + MGE (ceiling)", "#1b785f", "--", "D"),
    ]
    runs = [r for r in runs if r[0] in d]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.2), constrained_layout=True)

    # Panel (a): sigma_T / sigma_R across HST + Gaia
    ax = axes[0]
    ax.axhline(1.0, color="0.5", ls=":", lw=1.1)
    ax.plot(r_hst, [r["med_ratio"] for r in base["hst_pm_data_rings"]], "ko-", lw=2.0, ms=5.5, label="Data (HST + Gaia DR4)", zorder=6)
    ax.plot(r_gaia, [r["med_ratio"] for r in base["gaia_pm_data_rings"]], "ko-", lw=2.0, ms=5.5, zorder=6)
    for key, lab, col, ls, mk in runs:
        v = d[key]
        ax.plot(r_hst, [r["med_ratio"] for r in v["hst_pm_mod_rings"]], color=col, ls=ls, marker=mk, lw=1.8, ms=5, label=lab)
        ax.plot(r_gaia, [r["med_ratio"] for r in v["gaia_pm_mod_rings"]], color=col, ls=ls, marker=mk, lw=1.8, ms=5)
    ax.set_xscale("log")
    ax.set_xlim(18.0, 2200.0)
    ax.set_ylim(0.74, 1.17)
    ax.set_xlabel(r"Projected Radius $R$ [arcsec]")
    ax.set_ylabel(r"$\sigma_T / \sigma_R$")
    ax.set_title(r"(a) Anisotropy Profile (HST + Gaia)")
    ax.legend(loc="lower left", fontsize=8.8, frameon=True)
    ax.grid(True, which="both", alpha=0.22)

    # Panel (b): Gaia PM sigma_R (filled) and sigma_T (open) separately
    ax = axes[1]
    ax.plot(r_gaia, [r["med_sigR"] for r in base["gaia_pm_data_rings"]], "ko-", lw=2.0, ms=6, label=r"Data $\sigma_R$ (filled) / $\sigma_T$ (open)", zorder=6)
    ax.plot(r_gaia, [r["med_sigT"] for r in base["gaia_pm_data_rings"]], "ko--", lw=1.6, ms=6, mfc="white", zorder=6)
    for key, lab, col, ls, mk in runs:
        if key == "007_001_wgaia_50":
            continue
        v = d[key]
        ax.plot(r_gaia, [r["med_sigR"] for r in v["gaia_pm_mod_rings"]], color=col, ls="-", marker=mk, lw=1.8, ms=5, label=lab)
        ax.plot(r_gaia, [r["med_sigT"] for r in v["gaia_pm_mod_rings"]], color=col, ls="--", marker=mk, lw=1.5, ms=5, mfc="white")
    ax.set_xlim(380.0, 1950.0)
    ax.set_ylim(5.2, 13.6)
    ax.set_xlabel(r"Projected Radius $R$ [arcsec]")
    ax.set_ylabel(r"Gaia PM Dispersion [km s$^{-1}$]")
    ax.set_title(r"(b) $\sigma_T$ Matches; $\sigma_R$ Hits Virial Wall")
    ax.legend(loc="upper right", fontsize=8.8, frameon=True)
    ax.grid(True, alpha=0.22)

    # Panel (c): Outer Gaia mu_T Moors kurtosis (apocenter spike)
    ax = axes[2]
    ax.axhline(0.0, color="0.5", ls=":", lw=1.1)
    ax.plot(r_gaia, [r["med_moors_T"] for r in base["gaia_pm_data_rings"]], "ko-", lw=2.0, ms=5.5, label="Gaia DR4 data", zorder=6)
    for key, lab, col, ls, mk in runs:
        v = d[key]
        ax.plot(r_gaia, [r["med_moors_T"] for r in v["gaia_pm_mod_rings"]], color=col, ls=ls, marker=mk, lw=1.8, ms=5, label=lab)
    ax.set_xlim(380.0, 1950.0)
    ax.set_ylim(-0.07, 0.20)
    ax.set_xlabel(r"Projected Radius $R$ [arcsec]")
    ax.set_ylabel(r"$\mu_T$ Moors Kurtosis (Excess)")
    ax.set_title(r"(c) Apocenter $\mu_T$ Kurtosis Spike")
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)
    ax.grid(True, alpha=0.22)

    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
