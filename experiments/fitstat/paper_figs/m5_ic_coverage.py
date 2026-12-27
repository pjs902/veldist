"""Paper figure m5: action-space coverage of orbit starting points (orbitstart vs action-space grid).

usage: python m5_ic_coverage.py CANDIDATES_NPZ [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402


def main() -> None:
    src = Path(sys.argv[1])
    out_name = sys.argv[2] if len(sys.argv) > 2 else "m5_ic_coverage"
    fs.reset_inputs()
    z = np.load(fs.uses(src), allow_pickle=True)

    xb, yb = np.linspace(-1.0, 1.0, 41), np.linspace(0.0, 1.0, 21)
    lJ = np.array([np.median(np.log10(np.abs(z["A_J"][e]).sum(-1))) for e in range(z["A_J"].shape[0])])

    fig, ax = plt.subplots(1, 3, figsize=(fs.WIDE, 4.9), layout="constrained", width_ratios=[1.0, 1.0, 1.15])
    fig.get_layout_engine().set(w_pad=0.08, wspace=0.06)
    for a, key, tag in ((ax[0], "A", "Default\nDYNAMITE grid"), (ax[1], "C", "Action-space\ngrid")):
        tri = Polygon([(-1.0, 0.0), (0.0, 1.0), (1.0, 0.0)], closed=True, facecolor="none", edgecolor="k", lw=1.3, zorder=5)
        a.add_patch(tri)
        # Fill NaN/masked boundary cells straddling |J_phi| + J_r = 1 from their interior neighbor so polygon clip is flush
        ma = np.array(z[f"{key}_ma"].T, dtype=float, copy=True)
        for _ in range(2):
            bad = ~np.isfinite(ma)
            if not np.any(bad):
                break
            fill = ma.copy()
            for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                sh = np.roll(np.roll(ma, dy, axis=0), dx, axis=1)
                if dy == -1:
                    sh[-1, :] = np.nan
                elif dy == 1:
                    sh[0, :] = np.nan
                if dx == -1:
                    sh[:, -1] = np.nan
                elif dx == 1:
                    sh[:, 0] = np.nan
                take = ~np.isfinite(fill) & np.isfinite(sh)
                fill[take] = sh[take]
            ma = fill
        im = a.pcolormesh(xb, yb, ma, cmap="viridis", vmin=0.0, vmax=1.0, rasterized=True)
        im.set_clip_path(tri)
        a.text(0.95, 0.95, tag, transform=a.transAxes, ha="right", va="top", color="k", linespacing=1.08, fontsize=12.5)
        a.set_xlim(-1.05, 1.05)
        a.set_ylim(-0.02, 1.12)
        a.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        a.set_xlabel(r"$J_\phi / J_{\rm tot}$")
    ax[0].set_ylabel(r"$J_r / J_{\rm tot}$")
    ax[0].text(
        0.50, 0.04, r"$J_{\rm tot} = |J_\phi| + J_r + J_z$",
        transform=ax[0].transAxes, ha="center", va="bottom", fontsize=11.8,
        bbox={"fc": "white", "ec": "none", "alpha": 0.88, "pad": 1.4}, zorder=10,
    )
    ax[1].set_yticklabels([])
    cb = fig.colorbar(im, ax=ax[:2], location="top", pad=0.04, fraction=0.065, ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    fs.style_colorbar(cb, "Fraction of energy shells covering cell", labelsize=17.5, ticksize=15.0, labelpad=6.0)

    for key, lab, col, mk in (
        ("A", "Default DYNAMITE grid", fs.TWO[1], "s"),
        ("C", "Action-space grid", fs.TWO[0], "o"),
    ):
        ax[2].plot(lJ, z[f"{key}_fa"], marker=mk, color=col, mec="k", mfc=col, label=lab)
    ax[2].set_ylim(0.0, 1.22)
    ax[2].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax[2].set_xlabel(r"Energy shell median $\log_{10} J_{\rm tot}$ (pc km s$^{-1}$)")
    ax[2].set_ylabel("Covered fraction of\naction triangle")
    ax[2].legend(frameon=False, loc="lower left", fontsize=12.0)

    fs.letters(ax[:2], on_map=True)
    fs.letters([ax[2]], start=2)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} | median covered A={np.median(z['A_fa']):.2f} C={np.median(z['C_fa']):.2f}")


if __name__ == "__main__":
    main()
