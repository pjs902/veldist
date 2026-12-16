#!/usr/bin/env python3
"""Plot & verify Option-B Multi-Mass U-Shaped M/L(r) template for omega Cen (Grid v2).

Strictly respects the user's global ~/.matplotlib/matplotlibrc (never overrides rcParams).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

LOCAL_DIR = Path("/Users/pesmith/research/veldist/experiments/fitstat/inference/grid_v2_figs")
DATA_JSON = LOCAL_DIR / "option_b_mge_fit.json"
MGE_LUM_ECSV = LOCAL_DIR / "mge.ecsv"

DIST_KPC = 5.494
ARCSEC_TO_PC = DIST_KPC * 1e3 * np.pi / (180.0 * 3600.0)


def _deproject_oblate_rho(
    r_as: np.ndarray,
    I: np.ndarray,
    sig: np.ndarray,
    q_obs: np.ndarray,
    inc_deg: float = 47.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Axisymmetric oblate deprojection at inclination i (typical omega Cen i ~ 47 deg):
    returns (rho_equator(r), rho_pole(r)) in [units/pc^3].
    """
    cos2i = np.cos(np.deg2rad(inc_deg)) ** 2
    sin2i = 1.0 - cos2i
    q_intr = np.sqrt(np.clip((q_obs**2 - cos2i) / sin2i, 0.15**2, 0.9999**2))
    sig_pc = sig * ARCSEC_TO_PC
    # rho0 = I * q_obs / (sqrt(2*pi) * sig_pc * q_intr)
    rho0 = I * q_obs / (np.sqrt(2.0 * np.pi) * sig_pc * q_intr)
    rho_eq = np.sum(rho0[:, None] * np.exp(-0.5 * (r_as[None, :] / sig[:, None]) ** 2), axis=0)
    rho_po = np.sum(
        rho0[:, None] * np.exp(-0.5 * (r_as[None, :] / (sig[:, None] * q_intr[:, None])) ** 2),
        axis=0,
    )
    return rho_eq, rho_po


def main() -> None:
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    d = json.loads(DATA_JSON.read_text())
    t_lum = Table.read(MGE_LUM_ECSV, format="ascii.ecsv")
    I_lum = np.asarray(t_lum["I"], dtype=float)
    sig_lum = np.asarray(t_lum["sigma"], dtype=float)
    q_lum = np.asarray(t_lum["q"], dtype=float)

    fid = d["fid_d017"]
    low = d["low_d012"]
    hi = d["high_d023"]
    u = d["u_curve_demo"]

    r = np.asarray(fid["r_grid"])
    I_seg = np.asarray(fid["I_seg"])
    sig_seg = np.asarray(fid["sig_seg"])
    q_seg = np.full(len(I_seg), 0.9999)

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.6), constrained_layout=True)

    # --- Panel (a): Non-BH LIMEPY f_U(r) & MGE fit accuracy ---
    ax = axes[0, 0]
    ax.fill_between(
        r,
        low["f_u_target"],
        hi["f_u_target"],
        color="C0",
        alpha=0.18,
        label=r"oMEGACat VI $1\sigma$ bracket",
    )
    ax.plot(r, fid["f_u_target"], color="C0", lw=2.2, label=rf"LIMEPY fiducial ($\delta={fid['delta']:.2f}$, no BH)")
    ax.plot(
        r,
        fid["f_u_fit"],
        color="C3",
        lw=1.8,
        ls="--",
        label=rf"Spherical MGE ($N_G={fid['n_kept']}$, max {100*fid['max_rel_err_fu']:.2f}\%)",
    )
    ax.axhline(1.0, color="0.45", lw=1.0, ls=":")
    ax.axvline(57.9, color="0.55", lw=0.9, ls="-.")
    ax.axvline(429.1, color="0.55", lw=0.9, ls=":")
    ax.text(63, 1.015, r"$r_c$", fontsize=11, color="0.35")
    ax.text(460, 1.015, r"$r_{\rm HL}$", fontsize=11, color="0.35")
    ax.set_xscale("log")
    ax.set_xlim(2.0, 2600.0)
    ax.set_ylim(0.96, max(1.55, float(np.max(hi["f_u_target"])) + 0.08))
    ax.set_xlabel(r"3D Radius $r$ [arcsec]")
    ax.set_ylabel(r"Non-BH $(M/L)(r) / \Upsilon_0$")
    ax.set_title(r"(a) Non-BH Segregation Template $f_U(r)$")
    ax.legend(loc="upper left", frameon=True, fontsize=10.5)
    ax.text(
        0.97,
        0.05,
        (
            f"oMEGACat VI: $\\eta(30'')=0.088\\pm0.017$, $\\eta(287'')=0.049\\pm0.009$\n"
            f"Template ($\\delta={fid['delta']:.2f}$): $\\eta(30'')={fid['eta_30']:.3f}$, $\\eta(287'')={fid['eta_287']:.3f}$\n"
            f"$\\Delta M_{{\\rm seg}}/M_{{\\rm lum}} = +{100*fid['extra_mass_frac']:.1f}\\%$, "
            f"$r_t = {fid['rt_arcsec']:.0f}''$"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.75", alpha=0.92),
    )

    # --- Panel (b): Full Physical U-Shaped Total (M/L)_r(r) ---
    ax = axes[0, 1]
    r_u = np.asarray(u["r_as"])
    ax.plot(r_u, u["ml_local_tot"], color="C0", lw=2.3, label=r"Local $(M/L)_{\rm tot}(r)$ (IMBH+sBH+LIMEPY)")
    ax.plot(r_u, u["ml_cum_tot"], color="C1", lw=2.0, ls="-.", label=r"Cumulative $M_{\rm tot}(<r)/L(<r)$")
    ax.plot(r_u, u["ml_local_nonbh"], color="C2", lw=1.7, ls="--", label=r"Non-BH stellar+WD+NS ($\alpha_{\rm seg}=1$)")
    ax.axhline(2.91, color="0.4", lw=1.2, ls=":", label=r"Constant-$M/L$ baseline ($\Upsilon_r = 2.91$)")
    ax.axhspan(2.55, 3.05, color="0.85", alpha=0.35, label=r"Lit.\ global valley (Baumgardt 17 / Dickson 24)")
    ax.set_xscale("log")
    ax.set_xlim(2.0, 2600.0)
    ax.set_ylim(2.1, 6.2)
    ax.set_xlabel(r"3D Radius $r$ [arcsec]")
    ax.set_ylabel(r"$(M/L)_r$ [$M_\odot / L_{\odot,r}$]")
    ax.set_title(r"(b) Physical U-Shaped $(M/L)_r(r)$")
    ax.legend(loc="upper right", frameon=True, fontsize=10.0)

    # --- Panel (c): Enclosed Mass & Relative Fit Residuals ---
    ax = axes[1, 0]
    m_lum = np.asarray(fid["M_lum_cum"]) * u["ml_demo"]
    m_tot = np.asarray(fid["M_tot_fit"]) * u["ml_demo"]
    ax.plot(r, m_tot / 1e6, color="C0", lw=2.2, label=r"Option B non-BH ($\Upsilon_0=2.65, \alpha=1$)")
    ax.plot(r, m_lum / 1e6, color="0.45", lw=1.6, ls="--", label=r"Constant-$M/L$ ($\Upsilon_0=2.65, \alpha=0$)")
    ax.set_xscale("log")
    ax.set_xlim(2.0, 2600.0)
    ax.set_xlabel(r"3D Radius $r$ [arcsec]")
    ax.set_ylabel(r"Enclosed Non-BH Mass [$10^6\,M_\odot$]")
    ax.set_title(r"(c) Enclosed Mass \& MGE Residuals")
    ax.legend(loc="upper left", frameon=True, fontsize=10.5)

    ax_r = ax.twinx()
    rel_fu = 100.0 * (np.asarray(fid["f_u_fit"]) - np.asarray(fid["f_u_target"])) / np.asarray(fid["f_u_target"])
    ax_r.plot(r, rel_fu, color="C3", lw=1.4, alpha=0.85, label=r"$\Delta f_U / f_U$ [\%]")
    ax_r.axhline(1.0, color="C3", lw=0.8, ls=":", alpha=0.5)
    ax_r.axhline(-1.0, color="C3", lw=0.8, ls=":", alpha=0.5)
    ax_r.set_ylim(-3.5, 3.5)
    ax_r.set_ylabel(r"MGE Residual $\Delta f_U / f_U$ [\%]", color="C3")
    ax_r.tick_params(axis="y", colors="C3")

    # --- Panel (d): Pole-to-Equator Flattening & Local M/L Isotropy Check ---
    ax = axes[1, 1]
    rho_eq_lum, rho_po_lum = _deproject_oblate_rho(r, I_lum, sig_lum, q_lum, inc_deg=47.0)
    rho_eq_seg, rho_po_seg = _deproject_oblate_rho(r, I_seg, sig_seg, q_seg, inc_deg=47.0)

    q_dens_lum = rho_po_lum / rho_eq_lum
    q_dens_optb = (rho_po_lum + rho_po_seg) / (rho_eq_lum + rho_eq_seg)

    I_bad = I_lum.copy()
    w_bad = 1.0 / (1.0 + (sig_lum / 250.0) ** 2)
    I_bad *= 0.78 + 0.35 * w_bad
    rho_eq_bad, rho_po_bad = _deproject_oblate_rho(r, I_bad, sig_lum, q_lum, inc_deg=47.0)
    aniso_bad = ((rho_po_bad / rho_po_lum) / (rho_eq_bad / rho_eq_lum) - 1.0) * 100.0

    ax.plot(r, q_dens_lum, color="0.35", lw=1.8, ls="--", label=r"Constant-$M/L$ $\rho_{\rm pole}/\rho_{\rm eq}$ ($i=47^\circ$)")
    ax.plot(r, q_dens_optb, color="C0", lw=2.2, label=r"Option B $\rho_{\rm pole}/\rho_{\rm eq}$ (G10 intact)")
    ax.axvline(192.1, color="C4", lw=1.0, ls=":")
    ax.text(210, 0.42, r"G10 ($192''$)", fontsize=10.5, color="C4")
    ax.set_xscale("log")
    ax.set_xlim(2.0, 2600.0)
    ax.set_ylim(0.35, 1.12)
    ax.set_xlabel(r"3D Radius $r$ [arcsec]")
    ax.set_ylabel(r"$\rho_{\rm pole}(r) / \rho_{\rm eq}(r)$")
    ax.set_title(r"(d) Pole-to-Equator Integrity (Zero G10 Distortion)")
    ax.legend(loc="lower left", frameon=True, fontsize=10.2)
    ax.text(
        0.97,
        0.05,
        (
            f"At G10 ($r=192''$):\n"
            f"Option B $\\Delta(\\rho_{{\\rm po}}/\\rho_{{\\rm eq}})$ = "
            f"{100*(np.interp(192.1, r, q_dens_optb/q_dens_lum)-1):+.2f}\\%\n"
            f"(vs rejected G10-scaling: {np.interp(192.1, r, aniso_bad):+.1f}\\%)"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.75", alpha=0.92),
    )

    out_pdf = LOCAL_DIR / "option_b_ml_verification.pdf"
    out_png = LOCAL_DIR / "option_b_ml_verification.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
