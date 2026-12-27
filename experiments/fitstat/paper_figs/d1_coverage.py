"""Paper figure d1: spatial coverage of the four fitted kinematic datasets plus unfitted validation sets.

usage: python d1_coverage.py PACK_DIR [OUT_NAME] [OUTER_DIR] [LVM_ECSV]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from matplotlib.patches import Patch, Polygon
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402


def main() -> None:
    P = Path(sys.argv[1])
    out_name = sys.argv[2] if len(sys.argv) > 2 else "d1_coverage"
    outer_dir = Path(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "-" else None
    lvm_path = Path(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "-" else None

    fs.reset_inputs()
    hst = np.load(fs.uses(P / "hst_veldist_pm_2dhist.npz"))
    gaia = np.load(fs.uses(P / "gaia_veldist_pm_2dhist.npz"))
    muse = Table.read(fs.uses(P / "veldist_kinematics.ecsv"))
    rvs = Table.read(fs.uses(P / "rvs_veldist_kinematics.ecsv"))

    # (label, x, y, n_stars, color, marker, size, fitted)
    def _n_los(ecsv_p: Path) -> int:
        sp = ecsv_p.with_name(ecsv_p.stem + "_stars.npz")
        if sp.exists():
            return int(len(np.load(sp)["LOS_star_aperture"]))
        return 0

    n_hst = int(np.asarray(hst["nstarbin"]).sum())
    n_gaia = int(np.asarray(gaia["nstarbin"]).sum())
    n_muse = _n_los(P / "veldist_kinematics.ecsv") or 24925
    n_rvs = _n_los(P / "rvs_veldist_kinematics.ecsv") or 1525

    sets: list[tuple[str, np.ndarray, np.ndarray, int, str, str, float, bool]] = [
        (r"\textit{Gaia} DR4 RVS", np.asarray(rvs["xbin"], float), np.asarray(rvs["ybin"], float), n_rvs, fs.DATASET_COLOR["rvs"], "D", 44, True),
        (r"\textit{Gaia} DR4 PM", np.asarray(gaia["xbin"], float), np.asarray(gaia["ybin"], float), n_gaia, fs.DATASET_COLOR["gaia_pm"], "s", 34, True),
        ("MUSE LOS", np.asarray(muse["xbin"], float), np.asarray(muse["ybin"], float), n_muse, fs.DATASET_COLOR["muse"], "o", 26, True),
        (r"\textit{HST} PM", np.asarray(hst["xbin"], float), np.asarray(hst["ybin"], float), n_hst, fs.DATASET_COLOR["hst_pm"], "s", 14, True),
    ]
    if lvm_path is not None and lvm_path.exists():
        lvm = Table.read(fs.uses(lvm_path))
        sets.insert(
            2,
            ("SDSS-V LVM LOS (unfitted)", np.asarray(lvm["x"], float), np.asarray(lvm["y"], float), 0, fs.PALETTE["rose"], "o", 26, False),
        )
    if outer_dir is not None and outer_dir.is_dir():
        outer_specs = [
            ("ziliotto", "Ziliotto+26 PM", fs.DATASET_COLOR["ziliotto"], "v"),
            ("scalco_f2f3", "Scalco+21 PM", fs.DATASET_COLOR["scalco"], "^"),
            ("bellini_f1", "Bellini+18 PM", fs.DATASET_COLOR["bellini"], "P"),
        ]
        for stem, lab, col, mk in outer_specs:
            p_out = outer_dir / f"{stem}_veldist_pm_2dhist.npz"
            if p_out.exists():
                z = np.load(fs.uses(p_out))
                sets.insert(2, (lab, np.asarray(z["xbin"], float), np.asarray(z["ybin"], float), int(np.asarray(z["nstarbin"]).sum()), col, mk, 32, True))

    fig, ax = plt.subplots(1, 2, figsize=(fs.WIDE, 5.8), layout="constrained", width_ratios=[1.0, 1.32])
    leg_handles = []
    for lab, x, y, _, col, mk, sz, fitted in sets:
        is_hst = "HST" in lab
        is_muse = "MUSE" in lab
        is_lvm = "LVM" in lab
        is_bel = "Bellini" in lab
        short_lab = lab.replace(" (unfitted)", "").replace("SDSS-V ", "")
        if is_hst or is_muse or is_lvm:
            pts = np.column_stack([x, y])
            hull = ConvexHull(pts)
            verts = pts[hull.vertices]
            if is_lvm:
                poly = Polygon(verts, closed=True, facecolor=col, edgecolor=col, alpha=0.14, lw=1.5, ls="--", zorder=3)
                ax[0].add_patch(poly)
                ax[0].add_patch(Polygon(verts, closed=True, facecolor="none", edgecolor=col, lw=1.6, ls="--", zorder=4))
                leg_handles.append(Patch(facecolor=col, edgecolor=col, alpha=0.35, ls="--", lw=1.4, label="LVM LOS (unfitted)"))
            elif is_hst:
                ax[0].add_patch(Polygon(verts, closed=True, facecolor=col, edgecolor=col, alpha=0.34, lw=1.5, zorder=5))
                leg_handles.append(Patch(facecolor=col, edgecolor=col, alpha=0.65, lw=1.3, label=short_lab))
            else:
                ax[0].add_patch(Polygon(verts, closed=True, facecolor="none", edgecolor=col, lw=2.2, zorder=6))
                leg_handles.append(Patch(facecolor="none", edgecolor=col, lw=2.2, label=short_lab))
        elif is_bel:
            h = ax[0].scatter(x, y, s=48, c=col, marker=mk, edgecolors="k", linewidths=0.8, label=short_lab, zorder=10)
            leg_handles.append(h)
        else:
            h = ax[0].scatter(x, y, s=sz, c=col, marker=mk, edgecolors="k", linewidths=0.75, label=short_lab, zorder=5 if fitted else 6)
            leg_handles.append(h)

    # Mark Libralato+18 F1 background-galaxy absolute PM tie field on top of Bellini+18 so both are clearly visible
    ra0, dec0 = 201.696833, -47.479569
    x_f1 = (201.405500 - ra0) * np.cos(np.radians(dec0)) * 3600.0
    y_f1 = (-47.666722 - dec0) * 3600.0
    r_f1 = float(np.hypot(x_f1, y_f1))
    h_f1 = ax[0].scatter([x_f1], [y_f1], s=210, marker="*", c="w", edgecolors="k", linewidths=1.3, label="Libralato+18 F1 (unfitted)", zorder=14)
    leg_handles.append(h_f1)

    ax[0].set_aspect("equal")
    ax[0].invert_xaxis()
    ax[0].set_xlim(2300, -2300)
    ax[0].set_ylim(-2300, 2300)
    ax[0].set_xticks([-2000, -1000, 0, 1000, 2000])
    ax[0].set_yticks([-2000, -1000, 0, 1000, 2000])
    ax[0].tick_params(axis="x", labelsize=16.5)
    ax[0].set_xlabel(r"$x$ East (arcsec)")
    ax[0].set_ylabel(r"$y$ North (arcsec)")

    order = sets[::-1]
    txt_kw = {"va": "center", "fontsize": 13.2, "bbox": {"fc": "white", "ec": "none", "alpha": 0.92, "pad": 1.4}, "zorder": 15}
    for k, (lab, x, y, n_st, col, _, _, fitted) in enumerate(order):
        r = np.hypot(x, y)
        if fitted:
            ax[1].plot([r.min(), r.max()], [k, k], color=col, lw=9.5, solid_capstyle="butt", zorder=4)
        else:
            ax[1].plot([r.min(), r.max()], [k, k], color=col, lw=9.5, alpha=0.35, solid_capstyle="butt", zorder=4)
            ax[1].plot([r.min(), r.max()], [k, k], color=col, lw=2.0, ls="--", solid_capstyle="butt", zorder=5)
        n_k = math.floor(n_st / 100.0 + 0.5) / 10.0
        short = lab.replace("SDSS-V ", "")
        n_txt = f"{len(r):,} bins, {n_k:.1f}k" if n_st >= 1000 else f"{len(r):,} bins"
        if r.max() < 500.0:
            ax[1].text(r.max() * 1.15, k, f"{short} ({n_txt})", ha="left", **txt_kw)
        else:
            ax[1].text(r.min() * 0.80, k, f"{short} ({n_txt})", ha="right", **txt_kw)
    k_f1 = len(order)
    ax[1].scatter([r_f1], [k_f1], s=170, marker="*", c="w", edgecolors="k", linewidths=1.2, zorder=8)
    ax[1].text(r_f1 * 0.82, k_f1, "Libralato+18 F1 (unfitted)", ha="right", **txt_kw)
    ax[1].axvline(fs.R_HL_ARCSEC, color="0.45", ls=":", lw=1.4, zorder=1)
    ax[1].text(
        fs.R_HL_ARCSEC * 1.14,
        k_f1 + 0.65,
        r"$r_{\rm HL} = 287''$",
        color="0.25",
        ha="left",
        va="center",
        fontsize=fs.NOTE_FS,
        bbox={"fc": "white", "ec": "none", "alpha": 0.92, "pad": 1.2},
        zorder=15,
    )
    ax[1].set_xscale("log")
    ax[1].set_xlim(2.0, 5800.0)
    ax[1].set_ylim(-0.8, k_f1 + 1.15)
    ax[1].set_yticks([])
    ax[1].set_xlabel(r"Projected radius $R$ (arcsec)")
    fs.add_pc_top_axis(ax[1], label="Projected radius $R$ (pc)")

    fs.letters(ax)
    fs.legend_above(
        fig,
        handles=leg_handles,
        labels=[h.get_label() for h in leg_handles],
        ncol=5,
        fontsize=14.5,
        columnspacing=1.1,
    )
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print("saved", pdf, {s[0]: len(s[1]) for s in sets})


if __name__ == "__main__":
    main()
