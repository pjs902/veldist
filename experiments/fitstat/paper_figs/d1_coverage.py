"""Paper figure d1: spatial coverage of the four kinematic datasets (bin centres) and their radial ranges.

usage: python d1_coverage.py PACK_DIR [OUT_NAME] [OUTER_DIR]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402


def main() -> None:
    P = Path(sys.argv[1])
    out_name = sys.argv[2] if len(sys.argv) > 2 else "d1_coverage"
    outer_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None

    fs.reset_inputs()
    hst = np.load(fs.uses(P / "hst_veldist_pm_2dhist.npz"))
    gaia = np.load(fs.uses(P / "gaia_veldist_pm_2dhist.npz"))
    muse = Table.read(fs.uses(P / "veldist_kinematics.ecsv"))
    rvs = Table.read(fs.uses(P / "rvs_veldist_kinematics.ecsv"))

    sets = [
        (r"\textit{Gaia} DR4 RVS", np.asarray(rvs["xbin"], float), np.asarray(rvs["ybin"], float), fs.DATASET_COLOR["rvs"], "D", 44),
        (r"\textit{Gaia} DR4 PM", np.asarray(gaia["xbin"], float), np.asarray(gaia["ybin"], float), fs.DATASET_COLOR["gaia_pm"], "s", 34),
        ("MUSE LOS", np.asarray(muse["xbin"], float), np.asarray(muse["ybin"], float), fs.DATASET_COLOR["muse"], "o", 26),
        (r"\textit{HST} PM", np.asarray(hst["xbin"], float), np.asarray(hst["ybin"], float), fs.DATASET_COLOR["hst_pm"], "o", 7),
    ]
    if outer_dir is not None and outer_dir.is_dir():
        outer_specs = [
            ("ziliotto", "Ziliotto+26 PM", fs.PALETTE["ochre"], "v"),
            ("scalco_f2f3", "Scalco+21 PM", "#7570b3", "^"),
            ("bellini_f1", "Bellini+18 PM", "0.35", "P"),
        ]
        for stem, lab, col, mk in outer_specs:
            p_out = outer_dir / f"{stem}_veldist_pm_2dhist.npz"
            if p_out.exists():
                z = np.load(fs.uses(p_out))
                sets.insert(2, (lab, np.asarray(z["xbin"], float), np.asarray(z["ybin"], float), col, mk, 32))

    fig, ax = plt.subplots(1, 2, figsize=(fs.WIDE, 5.8), layout="constrained", width_ratios=[1.05, 1.15])
    for lab, x, y, col, mk, sz in sets:
        is_hst = "HST" in lab
        is_muse = "MUSE" in lab
        if is_hst:
            ax[0].scatter(x, y, s=4, c=col, marker=mk, edgecolors="none", linewidths=0.0, label=lab, zorder=5)
        elif is_muse:
            ax[0].scatter(x, y, s=28, facecolors="none", edgecolors=col, marker=mk, linewidths=1.1, label=lab, zorder=6)
        else:
            ax[0].scatter(x, y, s=sz, c=col, marker=mk, edgecolors="k", linewidths=0.7, label=lab, zorder=4)

    ax[0].set_aspect("equal")
    ax[0].invert_xaxis()
    ax[0].set_xlim(2350, -2350)
    ax[0].set_ylim(-2350, 2350)
    ax[0].set_xticks([-2000, -1000, 0, 1000, 2000])
    ax[0].set_yticks([-2000, -1000, 0, 1000, 2000])
    ax[0].set_xlabel(r"$x$ (arcsec, East)")
    ax[0].set_ylabel(r"$y$ (arcsec, North)")

    order = sets[::-1]
    for k, (lab, x, y, col, _, _) in enumerate(order):
        r = np.hypot(x, y)
        ax[1].plot([r.min(), r.max()], [k, k], color=col, lw=8.5, solid_capstyle="butt")
        if r.max() < 500.0:
            ax[1].text(r.max() * 1.15, k, f"{lab}: {len(r)} bins", va="center", ha="left", fontsize=11.5)
        else:
            ax[1].text(r.min() * 0.86, k, f"{lab}: {len(r)} bins", va="center", ha="right", fontsize=11.5)
    ax[1].axvline(287.0, color="0.4", ls=":", lw=1.3)
    ax[1].text(287.0 * 0.86, 1.55, r"$r_{\rm HL} = 287''$", color="0.3", ha="right", va="center")
    ax[1].set_xscale("log")
    ax[1].set_xlim(2.5, 3200.0)
    ax[1].set_ylim(-0.7, len(order) - 0.1)
    ax[1].set_yticks([])
    ax[1].set_xlabel(r"Projected radius of bin centers $R$ (arcsec)")

    fs.letters(ax)
    handles, labels = ax[0].get_legend_handles_labels()
    for h, lab in zip(handles, labels, strict=True):
        if "HST" in lab:
            h.set_sizes([36.0])
            h.set_edgecolors("k")
            h.set_linewidths(0.7)
    fs.legend_above(fig, handles=handles, labels=labels, ncol=min(4, len(sets)))
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print("saved", pdf, {s[0]: len(s[1]) for s in sets})


if __name__ == "__main__":
    main()
