#!/usr/bin/env python3
"""Plot the counterfactual control proof of triaxial box-orbit chaos vs inner IMBH signal.

Inherits the user's global matplotlibrc untouched (no rcParams overrides).
Reads:
  - counterfactual_summary.json (cf01..cf06 at exact 007_001 geometry)
  - diff_cf01_vs_701.json (per-dataset and radial HST PM breakdown)
Writes:
  - counterfactual_box_chaos_proof.png
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main() -> None:
    cf = json.loads((HERE / "counterfactual_summary.json").read_text())
    df = json.loads((HERE / "diff_cf01_vs_701.json").read_text())

    base_kin = float(cf["base_kinchi2"])
    base_mass = float(df["007_001_mbh12k"]["chi2_by_tag"]["intrinsic/"]) + float(
        df["007_001_mbh12k"]["pm_chi2"]
    )
    base_mbh = float(cf["base_007_001"]["m-bh"])
    base_fm = float(cf["base_007_001"]["mscale-sbh"])

    # Build 1D M_BH slice (including 007_001)
    mbh_pts = [(base_mbh, 0.0, 0.0)]
    fm_pts = [(base_fm, 0.0, 0.0)]
    for r in cf["results"]:
        tag = r["tag"]
        dk = float(r["kinchi2"]) - base_kin
        dm = float(r["mass_chi2"]) - base_mass
        if "mbh_" in tag:
            mbh_pts.append((float(r["m_bh"]), dk, dm))
        elif "fM_" in tag:
            fm_pts.append((float(r["fM_sbh"]), dk, dm))

    mbh_pts.sort(key=lambda x: x[0])
    fm_pts.sort(key=lambda x: x[0])

    mbh_x = np.array([p[0] for p in mbh_pts]) / 1e3
    mbh_dk = np.array([p[1] for p in mbh_pts]) / 1e3
    mbh_dm = np.array([p[2] for p in mbh_pts]) / 1e3

    # Convert fM_sBH to added dark mass relative to 007_001 (1.0 * M_sBH_fid = 46.78k Msun)
    msbh_fid_k = 46.78
    fm_x = np.array([p[0] for p in fm_pts])
    fm_dM_k = (fm_x - base_fm) * msbh_fid_k
    fm_dk = np.array([p[1] for p in fm_pts]) / 1e3
    fm_dm = np.array([p[2] for p in fm_pts]) / 1e3

    # Radial HST PM diff (cf01 minus 007_001)
    ra_list = df["007_001_mbh12k"]["hst_rings"]
    rb_list = df["cf01_mbh100"]["hst_rings"]
    labels = [f"{a['r0']}--{a['r1']}''" for a in ra_list]
    dchi2_ring = np.array([b["chi2"] - a["chi2"] for a, b in zip(ra_list, rb_list)])
    n_ring = np.array([a["n"] for a in ra_list], dtype=float)
    dchi2_per_bin = dchi2_ring / n_ring
    # Also note remaining 16 HST bins (320-372.5") + Gaia PM
    hst_sum_diff = float(df["cf01_mbh100"]["hst_ap_chi2_sum"]) - float(
        df["007_001_mbh12k"]["hst_ap_chi2_sum"]
    )
    rem_hst = hst_sum_diff - float(dchi2_ring.sum())
    gaia_diff = float(df["cf01_mbh100"]["chi2_by_tag"]["set3/"]) - float(
        df["007_001_mbh12k"]["chi2_by_tag"]["set3/"]
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6), constrained_layout=True)

    # Panel (a): 1D M_BH sweep at fixed 007_001 geometry
    ax = axes[0]
    ax.axhline(0.0, color="0.55", lw=0.9, ls="--", zorder=1)
    ax.plot(mbh_x, mbh_dk, "o-", color="#0072B2", lw=2.0, ms=6.5, label=r"$\Delta \chi^2_{\mathrm{kin}}$")
    ax.plot(mbh_x, mbh_dm, "s--", color="#D55E00", lw=2.0, ms=6.0, label=r"$\Delta \chi^2_{\mathrm{mass}}$ (3D grid)")
    ax.axvline(base_mbh / 1e3, color="0.35", lw=0.9, ls=":", zorder=1)
    ax.set_xlabel(r"Central Point Mass $M_{\mathrm{BH}}\ [10^3\,M_\odot]$")
    ax.set_ylabel(r"$\Delta \chi^2$ relative to \texttt{007\_001} [$10^3$]")
    ax.set_title(r"(a) Point-Mass IMBH Sweep")
    ax.legend(loc="upper left", frameon=True)
    ax.text(
        0.97,
        0.07,
        r"Monotonic rise in BOTH $\chi^2_{\mathrm{mass}}$"
        "\n"
        r"($+12.5\mathrm{k}$) \& $\chi^2_{\mathrm{kin}}$ ($+15.8\mathrm{k}$)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75", alpha=0.92),
    )

    # Panel (b): Control test — adding +48k Msun of distributed sBH leaves mass_chi2 FLAT!
    ax = axes[1]
    ax.axhline(0.0, color="0.55", lw=0.9, ls="--", zorder=1)
    ax.plot(fm_x, fm_dk, "o-", color="#0072B2", lw=2.0, ms=6.5, label=r"$\Delta \chi^2_{\mathrm{kin}}$")
    ax.plot(fm_x, fm_dm, "s--", color="#D55E00", lw=2.0, ms=6.0, label=r"$\Delta \chi^2_{\mathrm{mass}}$ (3D grid)")
    ax.set_xlabel(r"Distributed sBH Mass Scale $f_{M,\mathrm{sBH}}$")
    ax.set_ylabel(r"$\Delta \chi^2$ relative to \texttt{007\_001} [$10^3$]")
    ax.set_title(r"(b) Control: Extended sBH Sweep")
    ax.legend(loc="upper left", frameon=True)
    ax.text(
        0.97,
        0.16,
        r"$+48.6\times 10^3\,M_\odot$ extended sBHs:"
        "\n"
        r"$\Delta\chi^2_{\mathrm{mass}} \approx 0$ (flat to $<0.5\mathrm{k}$!)"
        "\n"
        r"$\Rightarrow$ Point-mass cusp drives chaos",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75", alpha=0.92),
    )

    # Panel (c): Radial HST PM + Gaia PM split (cf01_mbh_100 minus 007_001)
    ax = axes[2]
    all_labels = labels + [r"Gaia PM" "\n" r"($400$--$2000''$)"]
    all_vals_k = np.append(dchi2_ring, gaia_diff) / 1e3
    x_pos = np.arange(len(all_labels))
    colors = ["#D55E00" if v > 0 else "#0072B2" for v in all_vals_k]
    ax.axhline(0.0, color="0.2", lw=1.0)
    bars = ax.bar(x_pos, all_vals_k, color=colors, edgecolor="0.2", linewidth=0.7, width=0.68)
    for i, (b, val) in enumerate(zip(bars, all_vals_k)):
        if i < len(dchi2_per_bin):
            lbl = f"{dchi2_per_bin[i]:+.0f}/bin"
        else:
            lbl = f"{val:+.2f}k"
        va = "bottom" if val >= 0 else "top"
        dy = 0.14 if val >= 0 else -0.14
        ax.text(b.get_x() + b.get_width() / 2.0, val + dy, lbl, ha="center", va=va, fontsize=7.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(all_labels, fontsize=8.0, rotation=22, ha="right")
    ax.set_ylabel(r"$\Delta \chi^2$ (\texttt{100} $-$ \texttt{12.3k}) [$10^3$]")
    ax.set_title(r"(c) Radial Split ($100$ vs $12.3\mathrm{k}\,M_\odot$)")
    ax.set_ylim(-4.35, 2.25)
    ax.text(
        0.03,
        0.95,
        r"$R < 100''$: $+3.17\mathrm{k}$ worse w/o IMBH",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        color="#A03800",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D55E00", alpha=0.9),
    )
    ax.text(
        0.03,
        0.05,
        r"$R > 100''$: $-8.04\mathrm{k}$ outer chaos relief"
        "\n"
        + r"(excl.\ 16 bins $>320''$: $" + f"{rem_hst/1e3:+.2f}" + r"\mathrm{k}$)",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        color="#004C7A",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#0072B2", alpha=0.9),
    )

    out_png = HERE / "counterfactual_box_chaos_proof.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
