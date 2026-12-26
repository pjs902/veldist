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

    C = {"relative": fs.TWO[0], "addback": fs.TWO[1]}
    fig, ax = plt.subplots(1, 2, figsize=(fs.WIDE, 5.2), layout="constrained", sharex=True)
    for a in ax:
        a.axvspan(*z["nodata_gap"], color="0.9", lw=0, zorder=0)
        a.set_xscale("log")
        a.set_xlabel(r"Projected radius $R$ (arcsec)")

    for s, mk, mfc, lab in (
        ("hst_pm", "o", "k", r"\textit{HST} (addback)"),
        ("gaia_pm", "s", "w", r"\textit{Gaia}"),
    ):
        r, d, e = (z[f"ml308_{s}_muT_{k}"] for k in ("r", "data", "data_err"))
        ax[0].errorbar(r, -d, e, color="k", marker=mk, mec="k", mfc=mfc, ls="none", capsize=0, label=lab, zorder=5)
    ax[0].errorbar(
        z["omegacat_ring_r"], -z["omegacat_ring_muT"], z["omegacat_ring_err"],
        color="0.35", marker="D", mec="k", mfc="w", ls="none", capsize=0, label="oMEGACat rings", zorder=4,
    )

    for tag, ls in (("ml308", "-"), ("ml275", "--")):
        for fit in ("relative", "addback"):
            for s in ("hst_pm", "gaia_pm"):
                k = f"{tag}_{s}_muT"
                if f"{k}_r" not in z.files:
                    continue
                r, d, m = z[f"{k}_r"], z[f"{k}_data"], z[f"{k}_model_{fit}"]
                ax[0].plot(r, -m, color=C[fit], ls=ls)
                ax[1].plot(r, -(m - d), color=C[fit], ls=ls, marker="o" if s == "hst_pm" else "s", mec="k", mfc=C[fit], ms=6)

    ax[0].set_ylabel(r"$\langle \mu_T \rangle$ (km s$^{-1}$)")
    ax[0].set_ylim(-0.9, 10.5)
    ax[0].set_yticks([0, 2, 4, 6, 8, 10])
    ax[1].set_ylabel(r"Model $-$ data (km s$^{-1}$)")
    ax[1].axhline(0.0, color="k", lw=0.9)
    ax[1].set_ylim(-3.5, 4.5)
    ax[1].set_yticks([-3, -2, -1, 0, 1, 2, 3, 4])

    h_data, l_data = ax[0].get_legend_handles_labels()
    h_fit = [
        Line2D([], [], color=C["relative"], ls="-", label="Relative fit"),
        Line2D([], [], color=C["addback"], ls="-", label="Addback fit"),
        Line2D([], [], color="0.25", ls="-", label=r"$\Upsilon_r = 3.08$"),
        Line2D([], [], color="0.25", ls="--", label=r"$\Upsilon_r = 2.75$"),
    ]
    fs.legend_above(fig, handles=h_data + h_fit, labels=l_data + [h.get_label() for h in h_fit], ncol=4)
    fs.letters(ax)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print("saved", pdf)


if __name__ == "__main__":
    main()
