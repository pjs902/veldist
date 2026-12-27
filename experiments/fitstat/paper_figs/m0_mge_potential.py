#!/usr/bin/env python3
"""Paper figure m0: 2D luminous MGE fit (surface brightness + b/a) and 3D dark-remnant density families.

usage: python m0_mge_potential.py MGE_CURVES.npz PACK_DIR [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Panel (a): Radial surface brightness Sigma_r(R) across JWST, HST F814W<22, Gaia DR4 SEA, and Gaia DR4 S8,
           comparing the joint 2D MGE (mge_pot_2d_v2) and 2D segregation tracer (mge_lum_2d_v2) to the legacy 1D refit.
Panel (b): 2D isophote axial ratio b/a(R) across HST S12, Gaia DR4 SEA (PA=104.3 deg), Gaia DR4 S8 outer, and
           unfitted Geyer+83 (check-only), comparing the joint 2D MGE to the legacy 1D refit.
Panel (c): Sphericalized 3D mass density rho(r) of the stellar potential (Upsilon_r = 2.30) and the three
           tested dark-remnant families (Flat-core Plummer, CMC remnants, Hollow core) normalized to
           M_sBH = 2.0e5 Msun, plus the IMBH sphere of influence (r_infl ~ 3.4").
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402


def _mge_rho_sph(
    path: Path, r_arcsec: np.ndarray, *, target_mass_msun: float | None = None, scale_m: float = 1.0, scale_r: float = 1.0
) -> np.ndarray:
    """Sphericalized 3D density rho(r) [Msun / pc^3] of a DYNAMITE MGE file."""
    tbl = Table.read(fs.uses(path))
    i0 = np.asarray(tbl["I"], dtype=float)
    sig = np.asarray(tbl["sigma"], dtype=float)
    q = np.asarray(tbl["q"], dtype=float)
    s_pc = sig * scale_r * np.sqrt(q) * fs.PC_PER_ARCSEC
    l_k = 2.0 * np.pi * i0 * q * (sig * fs.PC_PER_ARCSEC) ** 2
    if target_mass_msun is not None:
        m_k = l_k * (target_mass_msun / float(np.sum(l_k)))
    else:
        m_k = l_k * scale_m
    r_pc = r_arcsec * fs.PC_PER_ARCSEC
    return np.sum(
        (m_k[None, :] / ((2.0 * np.pi) ** 1.5 * s_pc[None, :] ** 3))
        * np.exp(-0.5 * (r_pc[:, None] / s_pc[None, :]) ** 2),
        axis=1,
    )


def main() -> None:
    curves_path = Path(sys.argv[1])
    pack = Path(sys.argv[2])
    out_name = sys.argv[3] if len(sys.argv) > 3 else "m0_mge_potential"

    fs.reset_inputs()
    z = np.load(fs.uses(curves_path), allow_pickle=True)

    r = np.asarray(z["r_grid"], float)
    sb_pot = np.asarray(z["sb_pot"], float)
    sb_lum = np.asarray(z["sb_lum"], float)
    ba_pot = np.asarray(z["ba_pot"], float)
    ba_lum = np.asarray(z["ba_lum"], float)

    fig, ax = plt.subplots(1, 3, figsize=(fs.WIDE, 5.4), layout="constrained")

    # Panel (a): Surface brightness profile
    ax[0].errorbar(
        z["jw_r"], z["jw_sb"], yerr=z["jw_err"], fmt="s", ms=5.2,
        color=fs.PALETTE["teal"], mec="k", mew=0.65, elinewidth=1.0, label="JWST", zorder=4,
    )
    ax[0].errorbar(
        z["hst_r"], z["hst_sb"], yerr=z["hst_err"], fmt="o", ms=5.8,
        color=fs.PALETTE["blue"], mec="k", mew=0.65, elinewidth=1.0, label=r"\textit{HST}", zorder=5,
    )
    ax[0].errorbar(
        z["gaia_r"], z["gaia_sb"], yerr=z["gaia_err"], fmt="D", ms=5.5,
        color=fs.PALETTE["orange"], mec="k", mew=0.65, elinewidth=1.0, label=r"\textit{Gaia} DR4", zorder=5,
    )
    ax[0].errorbar(
        z["s8_r"][::4], z["s8_sb"][::4], yerr=z["s8_err"][::4], fmt="^", ms=4.5,
        color=fs.PALETTE["grey"], alpha=0.80, elinewidth=0.8, label=r"\textit{Gaia} outer", zorder=3,
    )
    ax[0].plot(r, sb_lum, ls=":", lw=2.0, color=fs.PALETTE["ochre"], label="2D tracer", zorder=7)
    ax[0].plot(r, sb_pot, ls="-", lw=2.2, color="k", label="Joint 2D MGE", zorder=8)
    fs.mark_rhl(ax[0], y_frac=0.95, ha="left")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlim(1.0, 5000.0)
    ax[0].set_ylim(2e-3, 7e4)
    ax[0].set_xlabel(r"Projected radius $R$ (arcsec)")
    ax[0].set_ylabel(r"$\Sigma_r$ ($L_{\odot,r}\,\mathrm{pc}^{-2}$)")
    fs.add_pc_top_axis(ax[0], label=r"Projected radius $R$ (pc)")

    # Panel (b): 2D isophote axial ratio b/a(R)
    tier = z["shp_hst_tier"]
    safe = tier == "safe"
    caut = tier == "caution"
    ax[1].errorbar(
        z["shp_hst_r"][safe], z["shp_hst_q"][safe], yerr=z["shp_hst_e"][safe], fmt="o", ms=6.2,
        color=fs.PALETTE["blue"], mec="k", mew=0.65, elinewidth=1.0, zorder=6,
    )
    ax[1].errorbar(
        z["shp_hst_r"][caut], z["shp_hst_q"][caut], yerr=z["shp_hst_e"][caut], fmt="o", ms=5.8,
        mfc="w", mec=fs.PALETTE["blue"], mew=1.2, elinewidth=0.9, label=r"\textit{HST} (edge)", zorder=5,
    )
    ax[1].errorbar(
        z["shp_sea_r"], z["shp_sea_q"], yerr=z["shp_sea_e"], fmt="D", ms=6.0,
        color=fs.PALETTE["orange"], mec="k", mew=0.65, elinewidth=1.0, zorder=7,
    )
    ax[1].errorbar(
        z["shp_s8_r"], z["shp_s8_q"], yerr=z["shp_s8_e"], fmt="^", ms=6.5,
        color=fs.PALETTE["grey"], mec="k", mew=0.65, elinewidth=1.0, zorder=6,
    )
    ax[1].errorbar(
        z["shp_geyer_r"], z["shp_geyer_q"], yerr=z["shp_geyer_e"], fmt="s", ms=4.8,
        mfc="none", mec="0.50", mew=1.0, elinewidth=0.8, alpha=0.85, label="Geyer+83", zorder=4,
    )
    ax[1].plot(r, ba_lum, ls=":", lw=2.0, color=fs.PALETTE["ochre"], zorder=7)
    ax[1].plot(r, ba_pot, ls="-", lw=2.2, color="k", zorder=8)
    fs.mark_rhl(ax[1], y_frac=0.96, ha="left")
    ax[1].set_xscale("log")
    ax[1].set_xlim(18.0, 3500.0)
    ax[1].set_ylim(0.76, 1.035)
    ax[1].set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax[1].set_xlabel(r"Semimajor axis $R$ (arcsec)")
    ax[1].set_ylabel(r"Isophote axial ratio $b/a$")
    fs.add_pc_top_axis(ax[1], label=r"Semimajor axis $R$ (pc)")

    # Panel (c): 3D mass density profiles of stars vs three dark-remnant families (direct color-matched labels)
    r3 = np.geomspace(1.0, 2500.0, 300)
    pot_file = curves_path.parent / "mge_pot_2d_v2.ecsv"
    if not pot_file.exists():
        pot_file = pack / "mge_pot_2d_v2.ecsv"
    if not pot_file.exists():
        pot_file = pack / "mge_refit_sea.ecsv"
    rho_star = _mge_rho_sph(pot_file, r3, scale_m=2.30)
    rho_flat = _mge_rho_sph(pack / "mge_plummer_a92_unit1e5.ecsv", r3, target_mass_msun=1.976e5, scale_r=80.0 / 92.0)
    rho_cmc = _mge_rho_sph(pack / "mge_sbh_cmc5e3.ecsv", r3, target_mass_msun=1.976e5)
    rho_hol = _mge_rho_sph(pack / "mge_cmc_no_centre.ecsv", r3, target_mass_msun=1.976e5)

    ax[2].plot(r3, rho_star, color=fs.PALETTE["grey"], lw=2.4, zorder=5)
    ax[2].plot(r3, rho_flat, color=fs.PALETTE["blue"], lw=2.2, ls="-", zorder=6)
    ax[2].plot(r3, rho_cmc, color=fs.PALETTE["orange"], lw=2.2, ls="--", zorder=7)
    ax[2].plot(r3, rho_hol, color=fs.PALETTE["teal"], lw=2.2, ls="-.", zorder=6)
    ax[2].axvline(12.1, color="#9A6300", ls=":", lw=1.6, zorder=1)
    ax[2].text(
        15.0, 0.05, r"$r_{\rm infl}=12.1''$",
        transform=ax[2].get_xaxis_transform(), color="#7D4F00", fontsize=14.0, ha="left", va="bottom",
        bbox={"fc": "white", "ec": "none", "alpha": 0.90, "pad": 1.0}, zorder=10,
    )
    # Direct color-matched curve labels in clean open regions
    ax[2].text(160.0, 9.0e2, "Stars", color=fs.PALETTE["grey"], fontsize=14.0, ha="left", va="bottom")
    ax[2].text(15.0, 2.5e5, "Cuspy CMC", color=fs.PALETTE["orange"], fontsize=14.0, ha="left", va="bottom")
    ax[2].text(1.3, 1.4e4, "Cored CMC", color=fs.PALETTE["teal"], fontsize=14.0, ha="left", va="top")
    ax[2].text(1.3, 4.5e2, "Flat-core\nsBHs", color=fs.PALETTE["blue"], fontsize=14.0, ha="left", va="top")
    fs.mark_rhl(ax[2], y_frac=0.95, ha="left")
    ax[2].set_xscale("log")
    ax[2].set_yscale("log")
    ax[2].set_xlim(1.0, 2500.0)
    ax[2].set_ylim(1e-3, 1.8e7)
    ax[2].set_xlabel(r"3D radius $r$ (arcsec)")
    ax[2].set_ylabel(r"3D density $\rho(r)$ ($M_\odot\,\mathrm{pc}^{-3}$)")
    fs.add_pc_top_axis(ax[2], label=r"3D radius $r$ (pc)")

    fs.letters(ax)
    h0, l0 = ax[0].get_legend_handles_labels()
    h1, l1 = ax[1].get_legend_handles_labels()
    fig.legend(
        h0 + h1,
        l0 + l1,
        loc="outside upper left",
        ncol=4,
        frameon=False,
        fontsize=14.5,
        columnspacing=1.1,
        borderaxespad=0.25,
    )
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf}")


if __name__ == "__main__":
    main()
