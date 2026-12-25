"""Paper figure r9 (appendix): parameter grid exploration across Grid 1 and Grid 2.

usage: python r9_search.py P1_GRID_TABLE.json [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Shows full-covariance kinematic objective Delta(-2 ln L) as a function of IMBH mass, stellar M/L,
dark-remnant mass and core scale, and intrinsic shape (q, p) across both independent start grids
and both dark-remnant families (flat-cored Plummer and CMC).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402


def main() -> None:
    src = Path(sys.argv[1])
    out_name = sys.argv[2] if len(sys.argv) > 2 else "r9_search"

    fs.reset_inputs()
    rows = json.loads(fs.uses(src).read_text())
    rows = [r for r in rows if np.isfinite(r.get("kinchi2", np.nan))]
    if not rows:
        msg = f"No finite kinchi2 entries in {src}"
        raise ValueError(msg)

    kmin = min(float(r["kinchi2"]) for r in rows)
    for r in rows:
        r["dchi2"] = float(r["kinchi2"]) - kmin

    panels = [
        ("m_bh_1e4", r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)", False),
        ("ml", r"$\Upsilon$ ($M_\odot/L_\odot$)", False),
        ("mscale_sbh", r"Dark-remnant mass scale", False),
        ("rscale_sbh", r"Dark-remnant radius scale", False),
        ("q_stars", r"Intrinsic flattening $q$", False),
        ("p_stars", r"Intermediate axis ratio $p$", False),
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

    for a, (key, xlab, logx) in zip(ax_flat, panels, strict=True):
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
        if logx:
            a.set_xscale("log")
        a.set_xlabel(xlab)
        a.set_yscale("symlog", linthresh=25.0)
        a.set_ylim(-2.0, 2200.0)

    ax[0, 0].set_ylabel(r"$\Delta(-2\ln\mathcal{L})$")
    ax[1, 0].set_ylabel(r"$\Delta(-2\ln\mathcal{L})$")
    fs.legend_above(fig, ax[0, 0], ncol=5)
    fs.letters(ax_flat)

    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} ({len(rows)} models, min kinchi2={kmin:.2f})")


if __name__ == "__main__":
    main()
