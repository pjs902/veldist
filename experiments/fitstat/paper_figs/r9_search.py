"""Paper figure r9 (appendix): parameter grid exploration across Grid 1 and Grid 2.

usage: python r9_search.py P1_GRID_TABLE.json [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Shows full-covariance kinematic objective Delta(-2 ln L) as a function of physical IMBH mass,
stellar M/L, physical dark-remnant total mass and scale radius, and intrinsic shape (q, p)
across both independent start grids and all three dark-remnant families (flat-core, CMC, hollow-core).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402

# Template unit masses (1e5 Msun) and characteristic radii (arcsec) from pack_p1_final MGEs
UNIT_MASS_1E5 = {"flat": 1.0, "cmc": 0.46783, "hollow": 0.44281}
UNIT_RAD_ARC = {"flat": 92.0, "cmc": 99.27, "hollow": 110.52}


def main() -> None:
    src = Path(sys.argv[1])
    out_name = sys.argv[2] if len(sys.argv) > 2 else "r9_search"

    fs.reset_inputs()
    rows = json.loads(fs.uses(src).read_text())
    rows = [r for r in rows if np.isfinite(r.get("kinchi2", np.nan))]
    if not rows:
        msg = f"No finite kinchi2 entries in {src}"
        raise ValueError(msg)

    kmin_by_grid = {
        g: min(float(r["kinchi2"]) for r in rows if int(r["grid"]) == g)
        for g in {int(r["grid"]) for r in rows}
    }
    for r in rows:
        fam = str(r["family"])
        r["dchi2"] = float(r["kinchi2"]) - kmin_by_grid[int(r["grid"])]
        r["m_bh_1e4"] = float(r["m_bh"]) / 1e4
        r["m_sbh_1e5"] = float(r["mscale_sbh"]) * UNIT_MASS_1E5[fam]
        r["r_sbh_arc"] = float(r["rscale_sbh"]) * UNIT_RAD_ARC[fam]

    panels = [
        ("m_bh_1e4", r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)"),
        ("ml", r"$\Upsilon_r$ ($M_\odot/L_{\odot,r}$)"),
        ("m_sbh_1e5", r"Dark-remnant mass $M_{\rm sBH}$ ($10^5\,M_\odot$)"),
        ("r_sbh_arc", r"Dark-remnant scale radius (arcsec)"),
        ("q_stars", r"Intrinsic flattening $q$"),
        ("p_stars", r"Intermediate axis ratio $p$"),
    ]

    fig, ax = plt.subplots(2, 3, figsize=(fs.WIDE, 8.0), layout="constrained", sharey=True)
    ax_flat = ax.ravel()

    groups = (
        ("flat", 1, "Flat core (Grid 1)", fs.PALETTE["blue"], "o", True),
        ("flat", 2, "Flat core (Grid 2)", fs.PALETTE["blue"], "o", False),
        ("cmc", 1, "CMC (Grid 1)", fs.PALETTE["orange"], "s", True),
        ("cmc", 2, "CMC (Grid 2)", fs.PALETTE["orange"], "s", False),
        ("hollow", 1, "Hollow core (Grid 1)", fs.PALETTE["teal"], "^", True),
    )

    for a, (key, xlab) in zip(ax_flat, panels, strict=True):
        for fam, grid_id, lab, col, mk, filled in groups:
            sub = [r for r in rows if r["family"] == fam and int(r["grid"]) == grid_id]
            if not sub:
                continue
            xs = np.array([float(r[key]) for r in sub])
            ys = np.array([float(r["dchi2"]) for r in sub])
            a.scatter(
                xs,
                ys,
                marker=mk,
                s=52,
                color=col if filled else "w",
                edgecolors="k" if filled else col,
                linewidths=1.1 if filled else 1.5,
                zorder=4 if filled else 5,
                label=lab if key == "m_bh_1e4" else None,
            )
        a.set_xlabel(xlab)
        a.set_yscale("symlog", linthresh=25.0)
        a.set_ylim(-4.5, 4500.0)

    ax[0, 0].set_ylabel(r"$\Delta(-2\ln\mathcal{L})$ (per grid)")
    ax[1, 0].set_ylabel(r"$\Delta(-2\ln\mathcal{L})$ (per grid)")
    fs.legend_above(fig, ax[0, 0], ncol=5)
    fs.letters(ax_flat, on_map=True)

    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} ({len(rows)} models, min kinchi2 by grid={kmin_by_grid})")


if __name__ == "__main__":
    main()
