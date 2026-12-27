"""Paper figure m4: rotation under the two treatments of the HST proper motions (relative vs addback).

usage: python m4_rotation.py M4_ROTATION.npz [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402


def main() -> None:
    src = Path(sys.argv[1])
    out_name = sys.argv[2] if len(sys.argv) > 2 else "m4_rotation"
    fs.reset_inputs()
    z = np.load(fs.uses(src), allow_pickle=True)

    C = {"relative": fs.PALETTE["teal"], "addback": fs.PALETTE["rose"]}
    fig, ax = plt.subplots(1, 2, figsize=(fs.WIDE, 5.6), layout="constrained", sharex=True)
    gap_lo, gap_hi = float(z["nodata_gap"][0]), float(z["nodata_gap"][1])
    for a in ax:
        a.axvspan(gap_lo, gap_hi, color="0.90", lw=0, zorder=0)
        a.set_xscale("log")
        a.set_xlabel(r"Projected radius $R$ (arcsec)")
        fs.mark_rhl(a, y_frac=0.96, ha="right")
        fs.add_pc_top_axis(a, label=r"Projected radius $R$ (pc)")
    ax[0].text(np.sqrt(gap_lo * gap_hi), 0.3, "No-data\ngap", ha="center", va="bottom", fontsize=11.0, color="0.25")

    for s, col, lab in (
        ("hst_pm", fs.DATASET_COLOR["hst_pm"], r"\textit{HST} PM (\textit{Gaia}-anchored)"),
        ("gaia_pm", fs.DATASET_COLOR["gaia_pm"], r"\textit{Gaia} DR4 PM"),
    ):
        r, d, e = (z[f"ml308_{s}_muT_{k}"] for k in ("r", "data", "data_err"))
        ax[0].errorbar(r, -d, e, color=col, marker="s", mec="k", mfc=col, ls="none", capsize=0, label=lab, zorder=5)
    ax[0].errorbar(
        z["omegacat_ring_r"], -z["omegacat_ring_muT"], z["omegacat_ring_err"],
        color=fs.DATASET_COLOR["hst_pm"], marker="D", mec=fs.DATASET_COLOR["hst_pm"], mew=1.4, mfc="w", ls="none",
        capsize=0, label=r"\textit{Gaia} PMs in \textit{HST} overlap rings", zorder=4,
    )

    for tag, ls in (("ml308", "-"), ("ml275", "--")):
        for fit in ("relative", "addback"):
            for s in ("hst_pm", "gaia_pm"):
                k = f"{tag}_{s}_muT"
                if f"{k}_r" not in z.files:
                    continue
                r, d, e, m = z[f"{k}_r"], z[f"{k}_data"], z[f"{k}_data_err"], z[f"{k}_model_{fit}"]
                ax[0].plot(r, -m, color=C[fit], ls=ls, lw=1.9)
                # Unified sign convention: Data - Model (with data uncertainties!)
                ax[1].errorbar(
                    r, -(d - m), e, color=C[fit], ls=ls, lw=1.6, marker="s", mec="k",
                    mfc=C[fit] if s == "hst_pm" else "w", ms=5.8, capsize=0, elinewidth=0.9,
                )

    ax[0].set_ylabel(r"Plane-of-sky $\langle v_T \rangle$ (km s$^{-1}$)")
    ax[0].set_ylim(-1.4, 10.5)
    ax[0].set_yticks([0, 2, 4, 6, 8, 10])
    ax[0].text(
        0.97, 0.04, r"PMs at $d = 5.494$ kpc ($+v_T$: CCW)",
        transform=ax[0].transAxes, ha="right", va="bottom", fontsize=11.0, color="0.22",
        bbox={"fc": "white", "ec": "none", "alpha": 0.92, "pad": 1.4}, zorder=10,
    )
    ax[1].set_ylabel(r"Data $-$ Model $\Delta\langle v_T\rangle$ (km s$^{-1}$)")
    ax[1].axhline(0.0, color="k", lw=0.9)
    ax[1].set_ylim(-4.5, 3.5)
    ax[1].set_yticks([-4, -3, -2, -1, 0, 1, 2, 3])
    ax[1].text(
        0.03, 0.04,
        "No-remnant diagnostic tests\n" + r"Filled squares: \textit{HST} PM; open squares: \textit{Gaia} DR4 PM",
        transform=ax[1].transAxes, ha="left", va="bottom", fontsize=11.5, color="0.20",
        bbox={"fc": "white", "ec": "none", "alpha": 0.94, "pad": 1.8}, zorder=10,
    )

    # Column-first ordering for ncol=4 so Row 1 = Data (3 items + spacer) and Row 2 = Models (4 items)
    h_data, l_data = ax[0].get_legend_handles_labels()
    spacer = Line2D([], [], color="none", label="")
    h_row1 = [*h_data, spacer]
    h_row2 = [
        Line2D([], [], color=C["relative"], ls="-", lw=1.9, label=r"Free-rot. fit ($\Upsilon_r=3.08\,M_\odot/L_{\odot,r}$)"),
        Line2D([], [], color=C["relative"], ls="--", lw=1.9, label=r"Free-rot. fit ($\Upsilon_r=2.75$)"),
        Line2D([], [], color=C["addback"], ls="-", lw=1.9, label=r"\textit{Gaia}-anchored fit ($\Upsilon_r=3.08$)"),
        Line2D([], [], color=C["addback"], ls="--", lw=1.9, label=r"\textit{Gaia}-anchored fit ($\Upsilon_r=2.75$)"),
    ]
    interleaved = [h for pair in zip(h_row1, h_row2, strict=True) for h in pair]
    fs.legend_above(fig, handles=interleaved, labels=[h.get_label() for h in interleaved], ncol=4)
    fs.letters(ax)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print("saved", pdf)


if __name__ == "__main__":
    main()
