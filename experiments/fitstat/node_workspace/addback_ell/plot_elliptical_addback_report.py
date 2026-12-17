"""Generate publication-quality figures for Report 24 (elliptical DR4 HST add-back).

Uses the user's global ~/.matplotlib/matplotlibrc (text.usetex=True, 22 pt serif).
Reads ONLY compact summary JSONs (no raw Gaia DR4 star tables).

Usage:
  python plot_elliptical_addback_report.py --json-dir <dir> --fig-dir <dir> [--pack-diff-json <path>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

import elliptical_addback as ea  # noqa: E402


def plot_fig1_cf_and_vcurve(p1b: dict[str, Any], p2: dict[str, Any], out_path: Path) -> None:
    """Fig 1: (a) Direct DR4 - DR3/FPR rotation bias (AGIS vs CF); (b) fitted V(m) rotation curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7.5), layout="constrained")

    # Panel (a): DR4 - DR3/FPR med_dTw vs R
    by_r = p1b["dr4_vs_dr3"]["by_R"]
    for orig, label, color, marker in [
        ("AGIS", r"DR4 AGIS $-$ DR3/FPR", "#1f77b4", "o"),
        ("CF_tableC1", r"DR4 CF (Table C.1) $-$ DR3/FPR", "#d62728", "s"),
    ]:
        rows = [r for r in by_r if r["origin"] == orig]
        rmid = [0.5 * sum(map(float, r["R_bin"].split("-"))) for r in rows]
        dtw = [r["med_dTw"] for r in rows]
        ax1.plot(rmid, dtw, f"{marker}-", color=color, label=label, ms=10)
    ax1.axhline(0.0, color="0.3", lw=1.5, ls="--")
    ax1.axvline(180.0, color="0.4", lw=2.0, ls=":")
    ax1.axvspan(180.0, 390.0, color="#d62728", alpha=0.07)
    ax1.text(192.0, -0.042, r"CF excluded ($R > 180''$)", color="#a01a1a", fontsize=17)
    ax1.set_xlabel(r"Radius $R$ [arcsec]")
    ax1.set_ylabel(r"$\Delta \mu_{T,\mathrm{West}}$ (DR4 $-$ DR3/FPR) [mas yr$^{-1}$]")
    ax1.set_xlim(0.0, 385.0)
    ax1.set_ylim(-0.055, 0.095)
    ax1.legend(loc="upper left", fontsize=17, frameon=True)
    ax1.set_title(r"(a) Direct star-by-star DR4 vs.\ DR3/FPR", loc="left")

    # Panel (b): Rotation curves V(m) with 1-sigma band
    pf = p2["primary_fit"]
    ell = pf["elliptical"]
    cir = pf["circular"]
    m_grid = np.linspace(0.0, 380.0, 300)
    c_ell = np.asarray(ell["popt"][:5], float)
    c_cir = np.asarray(cir["popt"][:5], float)
    c_leg = ea.legacy_to_scaled_coeffs(ea.LEGACY_POLY_COEFFS)
    pcov_c = np.asarray(ell["pcov"], float)[:5, :5]

    # Exact polynomial uncertainty band on V(m)
    u = m_grid / ea.R_SCALE_ARCSEC
    design = np.column_stack([u, u**2, u**3, u**4, u**5])
    v_ell = design @ c_ell
    v_ell_sd = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", design, pcov_c, design), 0.0, None))
    v_cir = design @ c_cir
    v_leg = design @ c_leg
    q_k = float(ell["q_k"])
    # Azimuthally averaged tangential speed of elliptical model ~ 0.5 * (1 + q_k) * V_ell(m)
    v_ell_avg = 0.5 * (1.0 + q_k) * v_ell

    ax2.fill_between(m_grid, v_ell - v_ell_sd, v_ell + v_ell_sd, color="#2ca02c", alpha=0.22)
    ax2.plot(m_grid, v_ell, "-", color="#2ca02c", label=rf"DR4 Elliptical $V(m)$ ($q_k={q_k:.3f}$)")
    ax2.plot(m_grid, v_ell_avg, "--", color="#2ca02c", alpha=0.85, label=r"DR4 Elliptical $\langle \mu_T \rangle$")
    ax2.plot(m_grid, v_cir, "-.", color="#1f77b4", label=r"DR4 Circular ($q_k=1$)")
    ax2.plot(m_grid, v_leg, ":", color="0.25", label=r"Legacy 1D (H\"aberle+24 + B18)")

    # Overlay Gaia DR4 kin_cut outer points (3-6.5' = 180-390") for context
    kc_r = np.array([210.0, 270.0, 345.0])
    kc_vt = np.array([0.2657, 0.2648, 0.2513])
    kc_ev = np.array([0.0238, 0.0241, 0.0154])
    ax2.errorbar(kc_r, kc_vt, yerr=kc_ev, fmt="kD", ms=8, capsize=4, label=r"Gaia DR4 \texttt{kin\_cut}")

    ax2.set_xlabel(r"Elliptical radius $m$ or circular radius $R$ [arcsec]")
    ax2.set_ylabel(r"Plane-of-sky rotation [mas yr$^{-1}$]")
    ax2.set_xlim(0.0, 385.0)
    ax2.set_ylim(0.0, 0.36)
    ax2.legend(loc="lower right", fontsize=16, frameon=True)
    ax2.set_title(r"(b) Fitted rotation profile", loc="left")

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_pinwheel(pin: dict[str, Any], p2: dict[str, Any], out_path: Path) -> None:
    """Fig 2: Ellipticity-aware residual maps for Legacy 1D, DR4 Circular, and DR4 Elliptical."""
    fig, axes = plt.subplots(1, 3, figsize=(23, 7.8), sharex=True, sharey=True, layout="constrained")
    pf = p2["primary_fit"]["elliptical"]
    q_k = float(pf["q_k"])
    pa_k = float(pf["pa_k_deg"])
    pa_rad = np.radians(pa_k)
    # Major-axis unit vector in (x_east, y_north): (+sin PA, +cos PA); minor: (-cos PA, +sin PA)
    ph = np.linspace(0.0, 2.0 * np.pi, 200)
    norm = TwoSlopeNorm(vmin=-0.09, vcenter=0.0, vmax=0.09)

    panels = [
        ("legacy_1d", r"(a) Legacy 1D add-back"),
        ("dr4_circular", r"(b) DR4 Circular ($q_k=1$)"),
        ("dr4_elliptical", rf"(c) DR4 Elliptical ($q_k={q_k:.2f}$, PA$={pa_k:.1f}^\circ$)"),
    ]
    sc_last = None
    for ax, (key, title) in zip(axes, panels, strict=True):
        rows = pin["sector_maps"][key]
        xe = np.array([r["x_east"] for r in rows]) / 60.0
        yn = np.array([r["y_north"] for r in rows]) / 60.0
        re = np.array([r["res_e"] for r in rows])
        rn = np.array([r["res_n"] for r in rows])
        r_ell = np.array([r["res_R_ell"] for r in rows])
        # Iso-m ellipses in arcmin
        for mm in (1.5, 3.0, 4.5):
            xp = mm * np.cos(ph)
            yp = mm * q_k * np.sin(ph)
            # In x-West: ux=-sin(PA), uy=cos(PA) -> in x-East: ex = -(-sin PA xp - cos PA yp) = sin PA xp + cos PA yp
            ex = np.sin(pa_rad) * xp + np.cos(pa_rad) * yp
            ey = np.cos(pa_rad) * xp - np.sin(pa_rad) * yp
            ax.plot(ex, ey, color="0.65", lw=1.2, ls="--", zorder=1)
        sc_last = ax.scatter(xe, yn, c=r_ell, cmap="RdBu_r", norm=norm, s=260, edgecolor="0.2", lw=0.8, zorder=2)
        qv = ax.quiver(xe, yn, re, rn, angles="xy", scale_units="xy", scale=0.14, width=0.006, color="k", zorder=3)
        if key == "legacy_1d":
            ax.quiverkey(
                qv,
                0.16,
                0.06,
                0.05,
                r"$0.05\;\mathrm{mas\,yr}^{-1}$",
                labelpos="E",
                coordinates="axes",
                fontproperties={"size": 16},
            )
        fm = pin["fourier_m2"][key]["mu_R_ell_m2"]
        ax.text(
            0.03,
            0.96,
            rf"$A_{{2,R}} = {fm['amp2']:.4f} \pm {fm['e_amp2']:.4f}$ ({fm['snr_m2']:.1f}$\sigma$)",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=17,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "alpha": 0.88, "ec": "0.5"},
        )
        ax.set_title(title, loc="left")
        ax.set_xlabel(r"$\Delta \mathrm{RA}$ [arcmin]")
        ax.set_aspect("equal")
    axes[0].set_ylabel(r"$\Delta \mathrm{Dec}$ [arcmin]")
    axes[0].set_xlim(5.8, -5.8)  # East to the left
    axes[0].set_ylim(-5.8, 5.8)
    cbar = fig.colorbar(sc_last, ax=axes, shrink=0.88, pad=0.015)
    cbar.set_label(r"Elliptical radial residual $\Delta \mu_{R,\mathrm{ell}}$ [mas yr$^{-1}$]")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_mocks_and_cv(p2: dict[str, Any], out_path: Path) -> None:
    """Fig 3: (a) Gate 2 100-mock pcov 68% coverage & normalised bias; (b) Gate 3 8-fold spatial CV."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7.2), layout="constrained")

    em = p2["gate2_mocks"]["elliptical_injected"]
    labels = [
        r"$c_1$",
        r"$c_2$",
        r"$c_3$",
        r"$c_4$",
        r"$c_5$",
        r"$q_k$",
        r"$\mathrm{PA}_k$",
        r"$\Delta\mu_E$",
        r"$\Delta\mu_N$",
        r"$\ln s$",
        r"$\delta\mu_{E,\mathrm{CF}}$",
        r"$\delta\mu_{N,\mathrm{CF}}$",
    ]
    idx = np.arange(len(em["names"]))
    cov68 = np.asarray(em["coverage_68pct"], float)
    sd_rat = np.asarray(em["sd_ratio_emp_over_pcov"], float)

    ax1.bar(idx - 0.18, cov68, width=0.36, color="#1f77b4", alpha=0.85, label=r"$1\sigma$ coverage (target $0.68$)")
    ax1.bar(
        idx + 0.18,
        sd_rat,
        width=0.36,
        color="#ff7f0e",
        alpha=0.85,
        label=r"$\sigma_{\mathrm{emp}} / \sigma_{\mathrm{pcov}}$ (target $1.0$)",
    )
    ax1.axhline(0.6827, color="#1f77b4", ls="--", lw=1.8)
    ax1.axhline(1.0, color="#ff7f0e", ls=":", lw=1.8)
    ax1.set_xticks(idx)
    ax1.set_xticklabels(labels[: len(idx)], rotation=35, ha="right", fontsize=17)
    ax1.set_ylim(0.0, 1.35)
    ax1.set_ylabel(r"Coverage fraction / $\sigma$ ratio")
    ax1.legend(loc="upper right", fontsize=16, frameon=True)
    ax1.set_title(rf"(a) Gate 2: {em['n_mocks']} elliptical mocks", loc="left")

    cv = p2["primary_fit"]["spatial_kfold_cv8"]
    d2 = 2.0 * np.asarray(cv["delta_ll_folds"], float)
    folds = np.arange(1, len(d2) + 1)
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in d2]
    ax2.bar(folds, d2, color=colors, edgecolor="k", lw=1.0, alpha=0.88)
    ax2.axhline(0.0, color="k", lw=1.5)
    ax2.set_xticks(folds)
    ax2.set_xlabel(r"Held-out angular wedge ($45^\circ$ each)")
    ax2.set_ylabel(r"Held-out $\Delta(2\ln L)$ (Elliptical $-$ Circular)")
    ax2.set_ylim(min(-16.0, float(np.min(d2)) - 5.0), float(np.max(d2)) + 16.0)
    ax2.text(
        0.03,
        0.95,
        rf"Total $\Delta(2\ln L) = {cv['delta_2lnL_total']:+.1f}$ ({cv['folds_ell_wins']}/8 wedges win)",
        transform=ax2.transAxes,
        va="top",
        fontsize=18,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "alpha": 0.92, "ec": "0.5"},
    )
    ax2.set_title(r"(b) Gate 3: 8-fold spatial cross-validation", loc="left")

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_unc_and_diff(p2: dict[str, Any], pack_diff: dict[str, Any], out_path: Path) -> None:
    """Fig 4: (a) §4 sigma(v_add) vs R; (b) per-bin old-vs-new HST veldist2d mean/sigma diff."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7.2), layout="constrained")

    unc = p2["sec4_uncertainty"]
    r_mids = [0.5 * (row["r_lo"] + row["r_hi"]) for row in unc["S1_stat_sd_1d_kms_by_R"]]
    s1_sd = [row["med_sd_kms"] for row in unc["S1_stat_sd_1d_kms_by_R"]]
    ap_sd = [row["med_stat_kms"] for row in unc["per_aperture_stat_err_kms_by_R"]]

    ax1.plot(r_mids, ap_sd, "ko-", label=r"Per-aperture stat.\ error $\sigma/\sqrt{N_b}$")
    ax1.plot(r_mids, s1_sd, "s-", color="#2ca02c", label=r"DR4 elliptical S1 $\sigma(v_{\mathrm{add}})$")
    ax1.axhline(
        0.010 * ea.KMS_PER_MASYR,
        color="#1f77b4",
        ls="--",
        label=r"S4 syst.\ ($0.010\;\mathrm{mas\,yr}^{-1} = 0.26\;\mathrm{km\,s}^{-1}$)",
    )
    ax1.axhline(
        0.026 * ea.KMS_PER_MASYR,
        color="#d62728",
        ls=":",
        label=r"S3 syst.\ ($0.026\;\mathrm{mas\,yr}^{-1} = 0.68\;\mathrm{km\,s}^{-1}$)",
    )
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Radius $R$ [arcsec]")
    ax1.set_ylabel(r"Velocity uncertainty [km s$^{-1}$]")
    ax1.set_xlim(0.0, 380.0)
    ax1.set_ylim(0.05, 2.0)
    ax1.legend(loc="lower right", fontsize=15, frameon=True)
    ax1.set_title(r"(a) Add-back uncertainty vs.\ aperture error", loc="left")

    # Panel (b): binned old-vs-new veldist2d mean and sigma diff
    rb = np.asarray(pack_diff["r_bin"], float)
    dm1 = np.asarray(pack_diff["dm1_kms"], float)
    dm2 = np.asarray(pack_diff["dm2_kms"], float)
    ds1 = np.asarray(pack_diff["ds1_kms"], float)
    ds2 = np.asarray(pack_diff["ds2_kms"], float)
    ax2.scatter(rb, dm1, s=12, alpha=0.35, color="#1f77b4", label=r"$\Delta\langle \mathrm{pm}_1 \rangle$")
    ax2.scatter(rb, dm2, s=12, alpha=0.35, color="#d62728", label=r"$\Delta\langle \mathrm{pm}_2 \rangle$")
    ax2.scatter(rb, ds1, s=10, alpha=0.25, color="#2ca02c", label=r"$\Delta\sigma_1$")
    ax2.scatter(rb, ds2, s=10, alpha=0.25, color="#9467bd", label=r"$\Delta\sigma_2$")
    ax2.axhline(0.0, color="k", lw=1.2, ls="--")
    ax2.set_xlabel(r"Aperture radius $R$ [arcsec]")
    ax2.set_ylabel(r"New $-$ Old HST pack [km s$^{-1}$]")
    ax2.set_xlim(0.0, 380.0)
    ax2.legend(loc="upper left", ncol=2, fontsize=16, markerscale=2.2, frameon=True)
    ax2.set_title(r"(b) Per-bin HST \texttt{veldist2d} diff (1,406 bins)", loc="left")

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Generate Report 24 figures from compact JSON outputs."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json-dir", type=Path, required=True)
    ap.add_argument("--fig-dir", type=Path, required=True)
    ap.add_argument("--pack-diff-json", type=Path, default=None)
    args = ap.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    p1b = json.loads((args.json_dir / "phase1b_diag.json").read_text())
    p2 = json.loads((args.json_dir / "phase2_final_summary.json").read_text())
    pin = json.loads((args.json_dir / "pinwheel_maps.json").read_text())

    plot_fig1_cf_and_vcurve(p1b, p2, args.fig_dir / "fig1_cf_vs_agis_and_vcurve.png")
    plot_fig2_pinwheel(pin, p2, args.fig_dir / "fig2_pinwheel_residuals.png")
    plot_fig3_mocks_and_cv(p2, args.fig_dir / "fig3_mock_recovery_and_cv.png")
    print(f"Wrote Figs 1-3 to {args.fig_dir}")
    if args.pack_diff_json is not None and args.pack_diff_json.exists():
        pd_data = json.loads(args.pack_diff_json.read_text())
        plot_fig4_unc_and_diff(p2, pd_data, args.fig_dir / "fig4_uncertainty_and_pack_diff.png")
        print(f"Wrote Fig 4 to {args.fig_dir}")


if __name__ == "__main__":
    main()
