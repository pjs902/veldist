"""Paper figure r4: intrinsic orbital structure of the best-fit nearly axisymmetric model.

usage: python r4_orbits.py R5_BETA.npz R4_LAMBDAZ.npz [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402


def main() -> None:
    beta_path = Path(sys.argv[1])
    lz_path = Path(sys.argv[2])
    out_name = sys.argv[3] if len(sys.argv) > 3 else "r4_orbits"

    fs.reset_inputs()
    b = np.load(fs.uses(beta_path), allow_pickle=True)
    o = np.load(fs.uses(lz_path), allow_pickle=True)

    fig, ax = plt.subplots(1, 3, figsize=(fs.WIDE, 4.9), layout="constrained")

    # Panel (a): Spherical shell anisotropy beta_r(r)
    r_m = np.asarray(b["r_prof_mass"], float)
    beta_r = np.asarray(b["beta_r"], float)
    ok = (r_m < 1500.0) & (r_m > 1.0) & np.isfinite(beta_r)
    ax[0].plot(r_m[ok], beta_r[ok], marker="o", color=fs.PALETTE["blue"], mec="k", mfc=fs.PALETTE["blue"], lw=1.9)
    ax[0].axhline(0.0, color="k", lw=0.9)
    ax[0].axvline(287.0, color="0.45", ls=":", lw=1.1)
    ax[0].set_xscale("log")
    ax[0].set_xlim(1.0, 1600.0)
    ax[0].set_ylim(-0.6, 0.6)
    ax[0].set_yticks([-0.5, -0.25, 0.0, 0.25, 0.5])
    ax[0].set_xlabel(r"3D radius $r$ (arcsec)")
    ax[0].set_ylabel(r"$\beta_r$")
    ax[0].text(0.96, 0.94, "radial", transform=ax[0].transAxes, ha="right", va="top", color="0.35", fontsize=11)
    ax[0].text(0.96, 0.05, "tangential", transform=ax[0].transAxes, ha="right", va="bottom", color="0.35", fontsize=11)

    # Panel (b): Meridional beta_r(R, z)
    R, z_m, beta_mer, mass = b["R_mer"], b["z_mer"], b["beta_mer"], b["mass_mer"]
    good = np.isfinite(beta_mer) & (mass / np.nanmax(mass) > 1e-3) & (np.hypot(R, z_m) < 1500.0)
    sc = ax[1].scatter(
        np.log10(np.hypot(R, z_m)[good]),
        np.degrees(np.arctan2(z_m, R))[good],
        c=beta_mer[good],
        cmap="PuOr_r",
        vmin=-0.6,
        vmax=0.6,
        s=95,
        marker="s",
        lw=0,
        rasterized=True,
    )
    cb = fig.colorbar(sc, ax=ax[1], location="top", pad=0.03, fraction=0.06, ticks=[-0.6, -0.3, 0.0, 0.3, 0.6])
    cb.set_label(r"$\beta_r$")
    ax[1].set_xlabel(r"$\log_{10}\, r$ (arcsec)")
    ax[1].set_ylabel("Latitude (deg)")
    ax[1].set_xticks([1.5, 2.0, 2.5, 3.0])
    ax[1].set_yticks([0, 30, 60, 90])

    # Panel (c): Co-/counter-rotating tube and box orbit weight fractions
    edges = np.asarray(o["r_edges"], float)
    rc = np.sqrt(edges[1:] * edges[:-1])
    tot = o["w_co"] + o["w_counter"] + o["w_box"]
    # Require >= 0.05% mass per radial bin to suppress single-orbit noise inside the core
    okb = (tot >= 5e-4) & (rc <= 2600.0)
    for key, lab, col, mk in (
        ("w_co", "Co-rotating tubes", fs.PALETTE["blue"], "o"),
        ("w_counter", "Counter-rotating tubes", fs.PALETTE["orange"], "s"),
        ("w_box", "Boxes", fs.PALETTE["grey"], "^"),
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
    ax[2].axvline(287.0, color="0.45", ls=":", lw=1.1)
    ax[2].set_xscale("log")
    ax[2].set_xlim(25.0, 2800.0)
    ax[2].set_ylim(0.0, 1.15)
    ax[2].set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax[2].set_xlabel("Mean orbital radius (arcsec)")
    ax[2].set_ylabel("Orbit weight fraction")
    ax[2].legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=11.5)

    fs.letters([ax[0]])
    fs.letters([ax[1]], on_map=True, start=1)
    fs.letters([ax[2]], start=2)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf}")


if __name__ == "__main__":
    main()
