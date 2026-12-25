#!/usr/bin/env python3
"""Generate publication-quality diagnostic figures for Report 23 (Data Pack v2 audit).

Reads only aggregated audit outputs:
  - experiments/fitstat/pack_v2/audit_summary.json
  - experiments/fitstat/pack_v2/audit_plot_data.npz
Writes PNG figures (using the user's global ~/.matplotlib/matplotlibrc unmodified):
  - figs/fig1_lvm_vs_rvs_coverage_overlap.png
  - figs/fig2_lvm_vs_rvs_health_consistency.png
  - figs/fig3_tidal_kinematics_membership.png
  - figs/fig4_tidal_density_mge_isophotes.png

Run: conda run -n main python experiments/fitstat/pack_v2/make_audit_figs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter
import numpy as np


def _set_log_r_ticks(ax: plt.Axes, ticks: list[float]) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.xaxis.set_minor_formatter(NullFormatter())

HERE = Path(__file__).resolve().parent
FIGS = HERE / "figs"
FIGS.mkdir(parents=True, exist_ok=True)


def _add_tidal_markers(ax: plt.Axes, *, unit: str = "arcmin", label: bool = False) -> None:
    scale = 1.0 if unit == "arcsec" else 1.0 / 60.0
    ax.axvspan(2165.0 * scale, 2766.0 * scale, color="orange", alpha=0.15, zorder=0,
               label=(r"$r_{J,\mathrm{peri}}$ ($36'\text{--}46'$)" if label else None))
    ax.axvline(2400.0 * scale, color="firebrick", ls="--", lw=2.0, zorder=2,
               label=(r"$R_{\mathrm{eq}} = 40'$ ($2400''$)" if label else None))


def make_fig1(summary: dict, z: np.lib.npyio.NpzFile) -> None:
    """Fig 1: Footprints, RVS flux share per LVM bin, and Fisher information density."""
    fig, axes = plt.subplots(1, 3, figsize=(23, 7.4))

    # (a) Sky footprints (arcmin, East left via invert_xaxis)
    ax = axes[0]
    ax.scatter(z["pix_gaia_x"] / 60.0, z["pix_gaia_y"] / 60.0, s=2, color="0.88", edgecolors="none",
               rasterized=True, label=r"Gaia PM ($69$ bins, $R\le 40'$)")
    ax.scatter(z["pix_rvs18_x"] / 60.0, z["pix_rvs18_y"] / 60.0, s=14, color="dodgerblue", alpha=0.45,
               edgecolors="none", rasterized=True, label=r"RVS-18 ($R\ge 6'$)")
    ax.scatter(z["pix_lvm_x"] / 60.0, z["pix_lvm_y"] / 60.0, s=7, color="firebrick", alpha=0.45,
               edgecolors="none", rasterized=True, label=r"LVM ($107$ bins, $4'\text{--}15'$)")
    ax.scatter(z["pix_muse_x"] / 60.0, z["pix_muse_y"] / 60.0, s=2, color="k", alpha=0.7,
               edgecolors="none", rasterized=True, label=r"MUSE ($166$ bins, $\le 5.6'$)")
    th = np.linspace(0, 2 * np.pi, 360)
    ax.plot(40.0 * np.cos(th), 40.0 * np.sin(th), color="firebrick", ls="--", lw=1.8, label=r"$R_{\mathrm{eq}}=40'$")
    ax.set_aspect("equal")
    ax.set_xlim(55, -55)  # East to left
    ax.set_ylim(-58, 52)
    ax.set_xlabel(r"$x_{\mathrm{East}}$ [arcmin]")
    ax.set_ylabel(r"$y_{\mathrm{North}}$ [arcmin]")
    ax.set_title(r"(a) Sky footprints", loc="left")
    ax.legend(loc="lower left", fontsize=12.5, markerscale=2.2)

    # (b) RVS flux share per LVM bin vs radius
    ax = axes[1]
    r_lvm = z["lvm_r"] / 60.0
    f_rp = z["lvm_f_rvs_RP"] * 100.0
    f_g = z["lvm_f_rvs_G"] * 100.0
    in36 = z["lvm_r"] < 362.0
    ax.scatter(r_lvm[~in36], f_rp[~in36], s=55, color="dodgerblue", label=r"Outer $71$ bins ($G_{\mathrm{RP}}$)")
    ax.scatter(r_lvm[in36], f_rp[in36], s=55, color="firebrick", marker="s", label=r"Inner $36$ bins ($G_{\mathrm{RP}}$)")
    ax.axhline(float(np.median(f_rp)), color="k", ls="--", lw=2.0,
               label=rf"Median $G_{{\mathrm{{RP}}}}$ = {np.median(f_rp):.1f}\%")
    ax.axhline(float(np.median(f_g)), color="gray", ls=":", lw=2.0,
               label=rf"Median $G$ = {np.median(f_g):.1f}\%")
    ax.axvline(6.0, color="0.4", ls="-.", lw=1.5)
    ax.set_xlabel(r"LVM bin radius $R$ [arcmin]")
    ax.set_ylabel(r"RVS keep flux share [\%]")
    ax.set_ylim(0, 82)
    ax.set_xlim(3.5, 16.0)
    ax.set_title(r"(b) RVS flux share in LVM bins", loc="left")
    ax.legend(loc="upper right", fontsize=15)

    # (c) Fisher information I_v = sum(1/sigma_v^2) by radial annulus
    ax = axes[2]
    rows = summary["fisher_info_by_annulus"][:6]  # 0 to 2700"
    labels = [r"$0\text{--}4'$", r"$4\text{--}6'$", r"$6\text{--}10'$", r"$10\text{--}15'$", r"$15\text{--}30'$", r"$30\text{--}45'$"]
    x = np.arange(len(rows))
    w = 0.21
    ax.bar(x - 1.5 * w, [r["muse_Iv"] for r in rows], width=w, color="k", label=r"MUSE")
    ax.bar(x - 0.5 * w, [r["rvs18_Iv"] for r in rows], width=w, color="dodgerblue", label=r"RVS-18")
    ax.bar(x + 0.5 * w, [r["lvm_eff_RP_Iv"] for r in rows], width=w, color="firebrick", label=r"LVM ($\sigma_{\mathrm{shot}}$)")
    ax.bar(x + 1.5 * w, [r["lvm_eff_emp_Iv"] for r in rows], width=w, color="orange", label=r"LVM (emp. floor)")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 200)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=16)
    ax.set_xlabel(r"Radial annulus")
    ax.set_ylabel(r"Mean-$v$ Fisher info $I_v$ [(km\,s$^{-1}$)$^{-2}$]")
    ax.set_title(r"(c) Mean-$v$ information per annulus", loc="left")
    ax.legend(loc="upper right", fontsize=15)

    fig.savefig(FIGS / "fig1_lvm_vs_rvs_coverage_overlap.png")
    plt.close(fig)


def make_fig2(summary: dict, z: np.lib.npyio.NpzFile) -> None:
    """Fig 2: LVM shot-noise regression, LVM-vs-RVS overlap, RVS per-bin chi2, RVS blending."""
    fig, axes = plt.subplots(2, 2, figsize=(17, 13.5))

    # (a) LVM excess variance vs sigma^2 / N_eff,RP
    ax = axes[0, 0]
    resid = z["lvm_resid_012"]
    dv = z["lvm_dv"]
    y_exc = resid**2 - dv**2
    x_shot = z["lvm_sigma_shot_RP"] ** 2
    in36 = z["lvm_r"] < 362.0
    ax.scatter(x_shot[~in36], y_exc[~in36], s=45, color="dodgerblue", alpha=0.8, label=r"Outer $71$ bins")
    ax.scatter(x_shot[in36], y_exc[in36], s=45, color="firebrick", marker="s", alpha=0.8, label=r"Inner $36$ bins")
    xx = np.linspace(0, max(x_shot.max() * 1.05, 16.0), 100)
    reg = summary["model012_error_health"]["lvm"]["reg_excess_vs_sigma2_over_neff_RP"]
    ax.plot(xx, xx, "k--", lw=2.0, label=r"Theory: slope $=1$, intercept $=0$")
    ax.plot(xx, reg["intercept_kms2"] + reg["slope"] * xx, color="seagreen", lw=2.5,
            label=rf"Fit: $a={reg['intercept_kms2']:.1f}\pm{reg['e_intercept_kms2']:.1f}$, $b={reg['slope']:.2f}\pm{reg['e_slope']:.2f}$")
    ax.set_xlim(0, 16)
    ax.set_ylim(-2, 32)
    ax.set_xlabel(r"Predicted shot variance $\sigma_{\mathrm{LOS}}^2 / N_{\mathrm{eff,RP}}$ [km$^2$\,s$^{-2}$]")
    ax.set_ylabel(r"Excess variance $(v_{\mathrm{LVM}}-v_{\mathrm{mod}})^2 - dv^2$ [km$^2$\,s$^{-2}$]")
    ax.set_title(r"(a) LVM error-model test (model 012\_002)", loc="left")
    ax.legend(loc="upper right", fontsize=14)

    # (b) LVM vs perspective-corrected RVS in overlapping LVM bins
    ax = axes[0, 1]
    v0_lvm = summary["lvm_vs_rvs_consistency"]["dipoles"]["lvm_all107_eff_RP"]["v0_dipole"]
    v0_rvs = summary["lvm_vs_rvs_consistency"]["dipoles"]["rvs_all_persp_corr"]["v0_dipole"]
    v_lvm = z["lvm_v"] - v0_lvm
    v_rvs = z["lvm_rvs_v_iv"] - v0_rvs
    ev_rvs = z["lvm_rvs_ev_iv"]
    ev_lvm = z["lvm_dv_eff_RP"]
    ok = np.isfinite(v_rvs) & (z["lvm_n_rvs"] >= 3)
    ax.errorbar(v_rvs[ok & ~in36], v_lvm[ok & ~in36], xerr=ev_rvs[ok & ~in36], yerr=ev_lvm[ok & ~in36],
                fmt="o", ms=5, lw=1.0, color="dodgerblue", alpha=0.75, label=r"Outer $71$ bins")
    ax.errorbar(v_rvs[ok & in36], v_lvm[ok & in36], xerr=ev_rvs[ok & in36], yerr=ev_lvm[ok & in36],
                fmt="s", ms=5, lw=1.0, color="firebrick", alpha=0.75, label=r"Inner $36$ bins")
    lim = 15.0
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=1.8)
    cons = summary["lvm_vs_rvs_consistency"]
    ax.text(0.04, 0.86,
            rf"$r = {cons['corr_lvm_vs_rvs_iv']:.2f}$, $\chi^2/\mathrm{{bin}} = {cons['chi2_per_bin_eff_RP']:.2f}$",
            transform=ax.transAxes, fontsize=17)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"Persp.-corr.\ RVS mean $v$ in LVM bin [km\,s$^{-1}$]")
    ax.set_ylabel(r"LVM $v_{\mathrm{corr}}$ [km\,s$^{-1}$]")
    ax.set_title(r"(b) LVM vs RVS overlap consistency", loc="left")
    ax.legend(loc="lower right", fontsize=15)

    # (c) RVS per-bin chi2 decomposition (model 012_002)
    ax = axes[1, 0]
    pb = sorted(summary["model012_error_health"]["rvs"]["per_bin"], key=lambda r: r["r_arcsec"])
    idx = np.arange(len(pb))
    core = np.array([b["chi2_core"] for b in pb])
    tail = np.array([b["chi2_tail"] for b in pb])
    ax.bar(idx, core, color="dodgerblue", label=r"Core cells ($|v-\bar{v}|\le 2\sigma$)")
    ax.bar(idx, tail, bottom=core, color="firebrick", label=r"Tail cells ($|v-\bar{v}|>2\sigma$)")
    ax.axhline(26.0, color="k", ls="--", lw=1.8, label=r"$\chi^2 = 26$ ($1.0$/cell)")
    # Annotate the 3 outlier bins
    for j, b in enumerate(pb):
        if b["chi2_total"] > 150:
            tag = rf"$N={b['n_stars']}$" + (rf", $\Delta v_p={b['dv_persp']:+.1f}$" if abs(b["dv_persp"]) > 1.0 else "")
            ha = "right" if j >= len(pb) - 2 else "center"
            xj = j + 0.4 if ha == "right" else j
            ax.text(xj, b["chi2_total"] + 8, tag, ha=ha, va="bottom", fontsize=12.5)
    ax.set_xticks(idx)
    ax.set_xticklabels([f"{b['r_arcsec']/60:.0f}'" for b in pb], fontsize=13, rotation=45)
    ax.set_ylim(0, 385)
    ax.set_xlabel(r"RVS-18 bins (sorted by centroid $R$)")
    ax.set_ylabel(r"Per-bin $\chi^2$ ($26$ cells/bin)")
    ax.set_title(r"(c) RVS $\chi^2$ breakdown (median $30.8 = 1.18$/cell)", loc="left")
    ax.legend(loc="upper left", fontsize=14)

    # (d) RVS (G - G_RVS) spectral blending excess vs radius
    ax = axes[1, 1]
    br = summary["rvs_inner_blending_and_muse_pairs"]["blend_by_radius"]
    rmid = [0.5 * (b["r0"] + b["r1"]) / 60.0 for b in br]
    f04 = [100.0 * b["frac_gt_0p4"] for b in br]
    f06 = [100.0 * b["frac_gt_0p6"] for b in br]
    ax.plot(rmid, f04, "o-", color="firebrick", label=r"Blend excess $>0.4$ mag")
    ax.plot(rmid, f06, "s--", color="dodgerblue", label=r"Blend excess $>0.6$ mag")
    ax.axvline(6.0, color="k", ls="--", lw=2.0, label=r"Pack inner cut $R=6'$ ($360''$)")
    _set_log_r_ticks(ax, [1, 2, 5, 10, 20, 50])
    ax.set_xlim(1.0, 60.0)
    ax.set_ylim(-3, 95)
    ax.set_xlabel(r"Radius $R$ [arcmin]")
    ax.set_ylabel(r"Blended RVS fraction [\%]")
    ax.set_title(r"(d) RVS crowding/blending vs radius", loc="left")
    ax.legend(loc="upper right", fontsize=15)

    fig.savefig(FIGS / "fig2_lvm_vs_rvs_health_consistency.png")
    plt.close(fig)


def make_fig3(summary: dict) -> None:
    """Fig 3: Gaia DR4 PM & RVS radial kinematics, anisotropy, mean flow, and membership vs R."""
    fig, axes = plt.subplots(2, 2, figsize=(17, 13.5))
    td = summary["gaia_dr4_membership_and_tidal"]
    pm = td["pm_radial_kinematics"]
    rvs = [r for r in td["rvs_radial_kinematics_and_membership"] if np.isfinite(r["sig_los_kms"])]

    r_pm = np.array([r["r_mid_arcsec"] / 60.0 for r in pm])
    r_rvs = np.array([r["r_mid_arcsec"] / 60.0 for r in rvs])

    # (a) Velocity dispersions
    ax = axes[0, 0]
    _add_tidal_markers(ax, unit="arcmin", label=True)
    ax.errorbar(r_pm, [r["sigR_kms"] for r in pm], [r["e_sigR_kms"] for r in pm],
                fmt="o-", ms=6, color="k", label=r"DR4 PM $\sigma_R$")
    ax.errorbar(r_pm, [r["sigT_kms"] for r in pm], [r["e_sigT_kms"] for r in pm],
                fmt="s--", ms=6, color="dodgerblue", label=r"DR4 PM $\sigma_T$")
    ax.errorbar(r_rvs, [r["sig_los_kms"] for r in rvs], [r["e_sig_los_kms"] for r in rvs],
                fmt="^:", ms=7, color="seagreen", label=r"DR4 RVS $\sigma_{\mathrm{LOS}}$")
    _set_log_r_ticks(ax, [3, 5, 10, 20, 40, 70])
    ax.set_xlim(2.5, 80.0)
    ax.set_ylim(0, 19.5)
    ax.set_xlabel(r"Radius $R$ [arcmin]")
    ax.set_ylabel(r"Velocity dispersion $\sigma$ [km\,s$^{-1}$]")
    ax.set_title(r"(a) Dispersion profiles out to $R_{\max}$", loc="left")
    ax.legend(loc="lower left", fontsize=14)

    # (b) Anisotropy sigma_T / sigma_R
    ax = axes[0, 1]
    _add_tidal_markers(ax, unit="arcmin", label=False)
    ratio = np.array([r["sigT_over_sigR"] for r in pm])
    e_rat = ratio * np.hypot(
        np.array([r["e_sigR_kms"] / r["sigR_kms"] for r in pm]),
        np.array([r["e_sigT_kms"] / r["sigT_kms"] for r in pm]),
    )
    ax.errorbar(r_pm, ratio, e_rat, fmt="o-", ms=6, color="k", label=r"DR4 PM $\sigma_T / \sigma_R$")
    ax.axhline(1.0, color="0.5", ls=":", lw=1.8)
    _set_log_r_ticks(ax, [3, 5, 10, 20, 40, 70])
    ax.set_xlim(2.5, 80.0)
    ax.set_ylim(0.75, 1.60)
    ax.set_xlabel(r"Radius $R$ [arcmin]")
    ax.set_ylabel(r"Anisotropy $\sigma_T / \sigma_R$")
    ax.set_title(r"(b) Proper-motion anisotropy", loc="left")
    ax.legend(loc="upper left", fontsize=16)

    # (c) Mean radial/tangential PM flow and RVS rotation
    ax = axes[1, 0]
    _add_tidal_markers(ax, unit="arcmin", label=False)
    ax.errorbar(r_pm, [r["vR_kms"] for r in pm], [r["e_vR_kms"] for r in pm],
                fmt="o-", ms=6, color="firebrick", label=r"DR4 PM $\langle v_R \rangle$")
    ax.errorbar(r_pm, [-r["vT_kms"] for r in pm], [r["e_vT_kms"] for r in pm],
                fmt="s-", ms=6, color="dodgerblue", label=r"DR4 PM $-\langle v_T \rangle$ (rot.)")
    ax.errorbar(r_rvs, [r["v_rot_kms"] for r in rvs], [r["e_v_rot_kms"] for r in rvs],
                fmt="^--", ms=6, color="seagreen", label=r"DR4 RVS $V_{\mathrm{rot}}$")
    ax.axhline(0.0, color="0.5", ls=":", lw=1.5)
    _set_log_r_ticks(ax, [3, 5, 10, 20, 40, 70])
    ax.set_xlim(2.5, 80.0)
    ax.set_ylim(-2.5, 9.5)
    ax.set_xlabel(r"Radius $R$ [arcmin]")
    ax.set_ylabel(r"Mean velocity [km\,s$^{-1}$]")
    ax.set_title(r"(c) Mean flow and rotation vs radius", loc="left")
    ax.legend(loc="upper right", fontsize=14)

    # (d) Membership purity & field contamination vs R
    ax = axes[1, 1]
    _add_tidal_markers(ax, unit="arcmin", label=False)
    ax.plot(r_pm, [100.0 * r["frac_p05_09"] for r in pm], "o-", color="k",
            label=r"PM: frac.\ with $0.5 < P < 0.9$")
    pm_mem = td["pm_membership_by_r"]
    r_pmm = [0.5 * (r["r0_arcmin"] + r["r1_arcmin"]) for r in pm_mem if np.isfinite(r["exp_contam_frac"])]
    c_pmm = [100.0 * r["exp_contam_frac"] for r in pm_mem if np.isfinite(r["exp_contam_frac"])]
    ax.plot(r_pmm, c_pmm, "s--", color="dodgerblue", label=r"PM pack ($P>0.9$): $\langle 1-P\rangle$")
    r_rvsc = [r["r_mid_arcsec"] / 60.0 for r in td["rvs_radial_kinematics_and_membership"] if np.isfinite(r["exp_contam_frac"])]
    c_rvsc = [100.0 * r["exp_contam_frac"] for r in td["rvs_radial_kinematics_and_membership"] if np.isfinite(r["exp_contam_frac"])]
    ax.plot(r_rvsc, c_rvsc, "^:", color="seagreen", label=r"RVS keep: $\langle 1-P\rangle$")
    _set_log_r_ticks(ax, [3, 5, 10, 20, 40, 70])
    ax.set_yscale("log")
    ax.set_xlim(2.5, 80.0)
    ax.set_ylim(0.01, 50.0)
    ax.set_xlabel(r"Radius $R$ [arcmin]")
    ax.set_ylabel(r"Contamination / $P<0.9$ fraction [\%]")
    ax.set_title(r"(d) Membership purity vs radius", loc="left")
    ax.legend(loc="upper left", fontsize=14)

    fig.savefig(FIGS / "fig3_tidal_kinematics_membership.png")
    plt.close(fig)


def make_fig4(summary: dict, z: np.lib.npyio.NpzFile) -> None:
    """Fig 4: DR4 surface density, MGE outer Gaussians, log-slope break, and isophote b/a & PA."""
    fig, axes = plt.subplots(2, 2, figsize=(17, 13.5))
    td = summary["gaia_dr4_membership_and_tidal"]
    r_sd = z["sd_r_mid"] / 60.0
    sb_d = z["sd_sigma_tied"]
    e_sb = z["sd_e_sigma_tied"]
    sb_m = z["sd_mge_sb"]
    comp = z["sd_mge_comp"]

    # (a) Surface density + MGE + outer Gaussians
    ax = axes[0, 0]
    _add_tidal_markers(ax, unit="arcmin", label=True)
    ax.errorbar(r_sd, sb_d, e_sb, fmt="o", ms=5, color="k", label=r"DR4 members ($\sum P$, $G<20$)")
    ax.plot(r_sd, sb_m, "-", color="dodgerblue", lw=2.5, label=r"MGE (\texttt{dr4\_floor2})")
    ax.plot(r_sd, comp[-3], ":", color="seagreen", lw=1.8, label=r"$\sigma = 502''$ ($23.6\%$ $L$)")
    ax.plot(r_sd, comp[-2], "-.", color="mediumpurple", lw=1.8, label=r"$\sigma = 867''$ ($4.7\%$ $L$)")
    ax.plot(r_sd, comp[-1], "--", color="firebrick", lw=2.0, label=r"$\sigma = 1773''$ ($0.48\%$ $L$)")
    _set_log_r_ticks(ax, [3, 5, 10, 20, 40, 80])
    ax.set_yscale("log")
    ax.set_xlim(3.0, 105.0)
    ax.set_ylim(1e-4, 5e3)
    ax.set_xlabel(r"Radius $R$ [arcmin]")
    ax.set_ylabel(r"Surface brightness [$L_\odot\,\mathrm{pc}^{-2}$]")
    ax.set_title(r"(a) Surface density \& outer MGE", loc="left")
    ax.legend(loc="lower left", fontsize=13)

    # (b) Logarithmic slope d ln Sigma / d ln R
    ax = axes[0, 1]
    _add_tidal_markers(ax, unit="arcmin", label=False)
    ax.plot(r_sd, z["sd_dlnS"], "o-", ms=5, color="k", label=r"DR4 members $d\ln\Sigma/d\ln R$")
    ax.plot(r_sd, z["sd_dlnM"], "--", color="dodgerblue", lw=2.5, label=r"MGE $d\ln\Sigma/d\ln R$")
    _set_log_r_ticks(ax, [3, 5, 10, 20, 40, 80])
    ax.set_xlim(3.0, 105.0)
    ax.set_ylim(-9.5, 0.0)
    ax.set_xlabel(r"Radius $R$ [arcmin]")
    ax.set_ylabel(r"Logarithmic slope $d\ln\Sigma / d\ln R$")
    ax.set_title(r"(b) Outer profile break beyond $R\approx 45'$", loc="left")
    ax.legend(loc="lower left", fontsize=15)

    # (c) Isophote axis ratio b/a(R)
    iso = td["isophotes_dr4_counts"]
    r_iso = np.array([x["r_mid"] / 60.0 for x in iso])
    ba = np.array([x["b_over_a"] for x in iso])
    e_ba = np.array([x["e_b_over_a"] for x in iso])
    pa = np.array([x["pa_deg"] for x in iso])
    e_pa = np.array([x["e_pa_deg"] for x in iso])

    ax = axes[1, 0]
    _add_tidal_markers(ax, unit="arcmin", label=False)
    ax.errorbar(r_iso, ba, e_ba, fmt="o-", ms=7, color="k", label=r"DR4 counts ($m=2$)")
    ax.axhline(1.0, color="0.6", ls=":", lw=1.5)
    _set_log_r_ticks(ax, [5, 10, 20, 40, 80])
    ax.set_xlim(5.0, 85.0)
    ax.set_ylim(0.73, 1.03)
    ax.set_xlabel(r"Radius $R$ [arcmin]")
    ax.set_ylabel(r"Isophote axis ratio $b/a$")
    ax.set_title(r"(c) Tidal re-flattening beyond $R\approx 42'$", loc="left")
    ax.legend(loc="lower left", fontsize=15)

    # (d) Isophote major-axis PA(R)
    ax = axes[1, 1]
    _add_tidal_markers(ax, unit="arcmin", label=False)
    ax.errorbar(r_iso, pa, e_pa, fmt="o-", ms=7, color="k", label=r"DR4 counts major-axis PA")
    ax.axhline(104.3, color="dodgerblue", ls="--", lw=2.0, label=r"Kinematic PA = $104.3^\circ$")
    ax.axhline(125.0, color="seagreen", ls=":", lw=2.0, label=r"Outer wing PA $\approx 125^\circ$")
    _set_log_r_ticks(ax, [5, 10, 20, 40, 80])
    ax.set_xlim(5.0, 85.0)
    ax.set_ylim(90, 165)
    ax.set_xlabel(r"Radius $R$ [arcmin]")
    ax.set_ylabel(r"Major-axis PA [deg, N through E]")
    ax.set_title(r"(d) Isophote PA twist ($5.8\sigma$ at $52'\text{--}63'$)", loc="left")
    ax.legend(loc="upper left", fontsize=14)

    fig.savefig(FIGS / "fig4_tidal_density_mge_isophotes.png")
    plt.close(fig)


def main() -> None:
    summary = json.loads((HERE / "audit_summary.json").read_text())
    z = np.load(HERE / "audit_plot_data.npz")
    make_fig1(summary, z)
    make_fig2(summary, z)
    make_fig3(summary)
    make_fig4(summary, z)
    print("Wrote 4 figures to", FIGS)


if __name__ == "__main__":
    main()
