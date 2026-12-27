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

    # Use a SINGLE global baseline across all models so Flat core, CMC, and Hollow core are directly comparable!
    kmin_global = min(float(r["kinchi2"]) for r in rows)
    for r in rows:
        fam = str(r["family"])
        r["dchi2"] = float(r["kinchi2"]) - kmin_global
        r["m_bh_1e4"] = float(r["m_bh"]) / 1e4
        r["m_sbh_1e5"] = float(r["mscale_sbh"]) * UNIT_MASS_1E5[fam]
        r["r_sbh_arc"] = float(r["rscale_sbh"]) * UNIT_RAD_ARC[fam]

    panels = [
        ("m_bh_1e4", r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)"),
        ("ml", r"$\Upsilon_r$ ($M_\odot/L_{\odot,r}$)"),
        ("m_sbh_1e5", r"Dark-remnant mass $M_{\rm sBH}$ ($10^5\,M_\odot$)"),
        ("r_sbh_arc", r"Dark-remnant scale radius $a_{\rm sBH}$ (arcsec)"),
        ("q_stars", r"Intrinsic flattening $q$"),
        ("p_stars", r"Intermediate axis ratio $p$"),
    ]

    fig, ax = plt.subplots(2, 3, figsize=(fs.WIDE, 8.2), layout="constrained", sharey=True)
    ax_flat = ax.ravel()

    groups = (
        ("flat", 1, "Flat core (Orbit Grid 1)", fs.PALETTE["blue"], "o", True),
        ("flat", 2, "Flat core (Orbit Grid 2)", fs.PALETTE["blue"], "o", False),
        ("cmc", 1, "Cluster Monte Carlo (Grid 1)", fs.PALETTE["orange"], "s", True),
        ("cmc", 2, "Cluster Monte Carlo (Grid 2)", fs.PALETTE["orange"], "s", False),
        ("hollow", 1, "Cored-CMC (Orbit Grid 1)", fs.PALETTE["teal"], "^", True),
    )

    # Identify the reference flat-core point model closest to (M_IMBH=3.0e4, ML=2.30, M_sBH=1.98e5, a_sBH=80")
    flat_rows = [r for r in rows if r["family"] == "flat" and int(r["grid"]) == 1]
    flag_row = min(
        flat_rows,
        key=lambda r: (r["m_bh_1e4"] - 3.0) ** 2 + ((r["ml"] - 2.30) / 0.05) ** 2 + (r["m_sbh_1e5"] - 1.98) ** 2 + ((r["r_sbh_arc"] - 80.0) / 15.0) ** 2,
    )

    for a, (key, xlab) in zip(ax_flat, panels, strict=True):
        for fam, grid_id, lab, col, mk, filled in groups:
            sub = [r for r in rows if r["family"] == fam and int(r["grid"]) == grid_id]
            if not sub:
                continue
            xs = np.array([float(r[key]) for r in sub])
            ys = np.array([float(r["dchi2"]) for r in sub])
            is_hol = fam == "hollow"
            a.scatter(
                xs,
                ys,
                marker=mk,
                s=76 if is_hol else 48,
                color=col if filled else "w",
                edgecolors="w" if is_hol else ("k" if filled else col),
                linewidths=1.2 if is_hol else (1.0 if filled else 1.5),
                zorder=10 if is_hol else (4 if filled else 5),
                label=lab if key == "m_bh_1e4" else None,
            )
        a.scatter(
            [float(flag_row[key])],
            [float(flag_row["dchi2"])],
            marker="*",
            s=195,
            color="k",
            edgecolors="w",
            linewidths=0.7,
            zorder=9,
            label="Reference model (incl. fast stars)" if key == "m_bh_1e4" else None,
        )
        a.set_xlabel(xlab)
        a.set_yscale("symlog", linthresh=25.0)
        a.set_ylim(-5.0, 55000.0)
        a.set_yticks([0, 10, 25, 100, 1000, 10000])
        a.set_yticklabels(["0", "10", "25", r"$10^2$", r"$10^3$", r"$10^4$"])
        a.axhline(25.0, color="0.72", ls=":", lw=0.9, zorder=1)
    ax[1, 2].set_xlim(0.9735, 1.0008)

    fig.supylabel(r"7-dataset bulk $\Delta(-2\ln\mathcal{L})$ (no fast stars; linear $<25$, log $\ge 25$)", fontsize=14.5)
    fs.legend_above(fig, ax[0, 0], ncol=3)
    fs.letters(ax_flat, on_map=False)

    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} ({len(rows)} models, global min kinchi2={kmin_global:.2f})")


if __name__ == "__main__":
    main()
