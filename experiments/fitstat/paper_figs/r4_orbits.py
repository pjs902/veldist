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
    ax[0].plot(r_m[ok], beta_r[ok], marker="o", color="k", mec="k", mfc="k", lw=2.2)
    ax[0].axhline(0.0, color="k", lw=0.9)
    fs.mark_rhl(ax[0], y_frac=0.95, ha="right")
    ax[0].set_xscale("log")
    ax[0].set_xlim(1.3, 2000.0)
    ax[0].set_ylim(-0.6, 0.65)
    ax[0].set_yticks([-0.5, -0.25, 0.0, 0.25, 0.5])
    ax[0].set_xlabel(r"3D radius $r$ (arcsec)")
    ax[0].set_ylabel(r"$\beta_r = 1 - (\sigma_\theta^2+\sigma_\phi^2)/(2\sigma_r^2)$")
    ax[0].text(0.04, 0.80, "radial", transform=ax[0].transAxes, ha="left", va="top", color="0.20", fontsize=14.5)
    ax[0].text(0.04, 0.05, "tangential", transform=ax[0].transAxes, ha="left", va="bottom", color="0.20", fontsize=14.5)
    fs.add_pc_top_axis(ax[0], label="3D radius $r$ (pc)")

    # Panel (b): Meridional beta_r(r, latitude) as seamless pcolormesh (no white waffle grid!)
    ax[1].set_facecolor("0.91")
    R, z_m, beta_mer, mass = b["R_mer"], b["z_mer"], b["beta_mer"], b["mass_mer"]
    r_mer = np.hypot(R, z_m)
    lat_mer = np.degrees(np.arctan2(z_m, R))
    good = np.isfinite(beta_mer) & (mass / np.nanmax(mass) > 1e-3) & (r_mer < 1800.0) & (r_mer > 10.0)
    if r_mer.ndim == 2:
        r_med = np.nanmedian(r_mer, axis=1)
        l_med = np.nanmedian(lat_mer, axis=0)
        re = np.empty(len(r_med) + 1)
        re[1:-1] = np.sqrt(r_med[:-1] * r_med[1:])
        re[0] = r_med[0] ** 2 / re[1]
        re[-1] = r_med[-1] ** 2 / re[-2]
        le = np.empty(len(l_med) + 1)
        le[1:-1] = 0.5 * (l_med[:-1] + l_med[1:])
        le[0] = max(0.0, l_med[0] - 0.5 * (l_med[1] - l_med[0]))
        le[-1] = min(90.0, l_med[-1] + 0.5 * (l_med[-1] - l_med[-2]))
        grid_v = np.where(good, beta_mer, np.nan)
        sc = ax[1].pcolormesh(re, le, grid_v.T, cmap="coolwarm", vmin=-0.6, vmax=0.6, shading="flat", edgecolors="none", rasterized=True)
    else:
        sc = ax[1].scatter(
            r_mer[good], lat_mer[good], c=beta_mer[good], cmap="coolwarm", vmin=-0.6, vmax=0.6, s=160, marker="s", lw=0, rasterized=True
        )
    cb = fig.colorbar(sc, ax=ax[1], location="top", pad=0.04, fraction=0.075, ticks=[-0.6, -0.3, 0.0, 0.3, 0.6], extend="both")
    fs.style_colorbar(cb, r"Meridional $\beta_r(r, |b|)$", labelsize=16.5, ticksize=14.0, labelpad=5.0)
    fs.mark_rhl(ax[1], y_frac=0.14, ha="left")
    ax[1].set_xscale("log")
    ax[1].set_xlim(10.0, 1800.0)
    ax[1].set_ylim(0.0, 90.0)
    ax[1].set_xlabel(r"3D radius $r$ (arcsec)")
    ax[1].set_ylabel(r"Meridional latitude $|b|$ (deg)")
    ax[1].set_yticks([0, 30, 60, 90])

    # Panel (c): Co-/counter-rotating short-axis tube and box orbit weight fractions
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
            lw=2.0,
            label=lab,
        )
    fs.mark_rhl(ax[2], y_frac=0.22, ha="right")
    ax[2].set_xscale("log")
    ax[2].set_xlim(55.0, 2600.0)
    ax[2].set_ylim(-0.04, 1.28)
    ax[2].set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax[2].set_xlabel(r"Mean orbital radius $\bar{r}$ (arcsec)")
    ax[2].set_ylabel("Orbit mass-weight fraction")
    leg2 = ax[2].legend(
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="none",
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        fontsize=13.0,
        handlelength=1.4,
        handletextpad=0.4,
        labelspacing=0.3,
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
