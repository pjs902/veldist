"""Paper figure r4: intrinsic orbital structure of the best-fit nearly axisymmetric model.

usage: python r4_orbits.py R5_BETA.npz R4_LAMBDAZ.npz [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402


def main() -> None:
    beta_path = Path(sys.argv[1])
    lz_path = Path(sys.argv[2])
    out_name = sys.argv[3] if len(sys.argv) > 3 else "r4_orbits"

    fs.reset_inputs()
    b = np.load(fs.uses(beta_path), allow_pickle=True)
    o = np.load(fs.uses(lz_path), allow_pickle=True)

    fig, ax = plt.subplots(1, 3, figsize=(fs.WIDE, 5.2), layout="constrained")

    # Panel (a): Spherical shell anisotropy beta_r(r)
    r_m = np.asarray(b["r_prof_mass"], float)
    beta_r = np.asarray(b["beta_r"], float)
    ok = (r_m < 1800.0) & (r_m > 1.0) & np.isfinite(beta_r)
    ax[0].plot(r_m[ok], beta_r[ok], marker="o", color="k", mec="k", mfc="k", lw=2.0)
    ax[0].axhline(0.0, color="k", lw=0.9)
    ax[0].axvline(fs.R_HL_ARCSEC, color="0.45", ls=":", lw=1.2, zorder=1)
    ax[0].text(fs.R_HL_ARCSEC * 0.86, 0.94, r"$R_{\rm HL}$ (2D)", transform=ax[0].get_xaxis_transform(), ha="right", va="top", color="0.22", fontsize=11.5)
    ax[0].set_xscale("log")
    ax[0].set_xlim(1.3, 2000.0)
    ax[0].set_ylim(-0.6, 0.65)
    ax[0].set_yticks([-0.5, -0.25, 0.0, 0.25, 0.5])
    ax[0].set_xlabel(r"3D radius $r$ (arcsec)")
    ax[0].set_ylabel(r"$\beta_r = 1 - (\sigma_\theta^2+\sigma_\phi^2)/(2\sigma_r^2)$")
    ax[0].text(0.96, 0.95, "radial", transform=ax[0].transAxes, ha="right", va="top", color="0.20", fontsize=12.5)
    ax[0].text(0.96, 0.05, "tangential", transform=ax[0].transAxes, ha="right", va="bottom", color="0.20", fontsize=12.5)
    ax[0].text(0.04, 0.05, "Reference model", transform=ax[0].transAxes, ha="left", va="bottom", color="0.20", fontsize=12.0)
    fs.add_pc_top_axis(ax[0], label="3D radius $r$ (pc)")

    # Panel (b): Meridional beta_r(r, latitude) on matching log-r axis
    ax[1].set_facecolor("0.92")
    R, z_m, beta_mer, mass = b["R_mer"], b["z_mer"], b["beta_mer"], b["mass_mer"]
    r_mer = np.hypot(R, z_m)
    good = np.isfinite(beta_mer) & (mass / np.nanmax(mass) > 1e-3) & (r_mer < 1800.0) & (r_mer > 10.0)
    sc = ax[1].scatter(
        r_mer[good],
        np.degrees(np.arctan2(z_m, R))[good],
        c=beta_mer[good],
        cmap="coolwarm",
        vmin=-0.6,
        vmax=0.6,
        s=95,
        marker="s",
        lw=0,
        rasterized=True,
    )
    cb = fig.colorbar(sc, ax=ax[1], location="top", pad=0.04, fraction=0.065, ticks=[-0.6, -0.3, 0.0, 0.3, 0.6], extend="both")
    fs.style_colorbar(cb, r"Meridional $\beta_r(r, |b|)$", labelsize=17.0, ticksize=14.5, labelpad=6.0)
    ax[1].axvline(fs.R_HL_ARCSEC, color="0.15", ls=":", lw=1.4, zorder=8)
    ax[1].text(
        fs.R_HL_ARCSEC * 1.12, 0.08, r"$R_{\rm HL}$ (2D)",
        transform=ax[1].get_xaxis_transform(), ha="left", va="bottom", color="0.15", fontsize=11.5,
        bbox={"fc": "white", "ec": "none", "alpha": 0.92, "pad": 1.2}, zorder=15,
    )
    ax[1].text(
        0.04, 0.85, "Grey: low-mass\ncells (masked)",
        transform=ax[1].transAxes, ha="left", va="top", color="0.18", fontsize=11.0,
        bbox={"fc": "white", "ec": "none", "alpha": 0.90, "pad": 1.4}, zorder=12,
    )
    ax[1].set_xscale("log")
    ax[1].set_xlim(10.0, 2000.0)
    ax[1].set_xlabel(r"3D radius $r$ (arcsec)")
    ax[1].set_ylabel(r"Meridional latitude $|b|$ (deg)")
    ax[1].set_yticks([0, 30, 60, 90])

    # Panel (c): Co-/counter-rotating short-axis tube and box orbit weight fractions (mask < 0.4% mass bins consistently with Panel b)
    edges = np.asarray(o["r_edges"], float)
    rc = np.sqrt(edges[1:] * edges[:-1])
    tot = o["w_co"] + o["w_counter"] + o["w_box"]
    okb = (tot >= 4e-3) & (rc <= 2600.0)
    for key, lab, col, mk in (
        ("w_co", "Co-rot. tubes", fs.PALETTE["blue"], "o"),
        ("w_counter", "Counter-rot. tubes", fs.PALETTE["orange"], "s"),
        ("w_box", "Box orbits", fs.PALETTE["grey"], "^"),
    ):
        ax[2].plot(
            rc[okb],
            (o[key] / np.where(okb, tot, 1.0))[okb],
            marker=mk,
            color=col,
            mec="k",
            mfc=col,
            lw=1.8,
            label=lab,
        )
    ax[2].axvline(fs.R_HL_ARCSEC, color="0.45", ls=":", lw=1.2, zorder=1)
    ax[2].text(fs.R_HL_ARCSEC * 0.88, 0.08, r"$R_{\rm HL}$ (2D)", transform=ax[2].get_xaxis_transform(), ha="right", va="bottom", color="0.22", fontsize=11.5, bbox={"fc": "white", "ec": "none", "alpha": 0.90, "pad": 1.0}, zorder=10)
    ax[2].set_xscale("log")
    ax[2].set_xlim(55.0, 2600.0)
    ax[2].set_ylim(-0.04, 1.15)
    ax[2].set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax[2].set_xlabel(r"Mean orbital radius $\bar{r}$ (arcsec)")
    ax[2].set_ylabel("Orbit mass-weight fraction")
    leg2 = ax[2].legend(
        frameon=True, facecolor="white", framealpha=0.96, edgecolor="none",
        loc="upper right", bbox_to_anchor=(0.99, 1.00), fontsize=9.2, handlelength=1.4, handletextpad=0.4,
    )
    leg2.set_zorder(15)
    sec2 = fs.add_pc_top_axis(ax[2], label=r"Mean orbital radius $\bar{r}$ (pc)")
    sec2.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50]))
    sec2.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    sec2.xaxis.set_minor_formatter(NullFormatter())

    fs.letters([ax[0]])
    fs.letters([ax[1]], on_map=True, start=1)
    fs.letters([ax[2]], start=2)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf}")


if __name__ == "__main__":
    main()
