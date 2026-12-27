#!/usr/bin/env python3
"""Generate publication-quality 2-panel validation figure for the joint 2D MGE (Paper I v2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FIG_SCRIPTS = Path(__file__).resolve().parents[1] / "paper_figs"
if str(FIG_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(FIG_SCRIPTS))

import figstyle_ocen as fs  # noqa: E402

SCRATCH_DIR = Path(
    "/Users/pesmith/.gemini/antigravity-cli/brain/"
    "a09b0d89-676f-4190-bd68-a8516ebdc677/scratch/p1_v2"
)


def main() -> None:
    fs.reset_inputs()
    curves_path = fs.uses(SCRATCH_DIR / "mge_2d_v2_curves.npz")
    report_path = fs.uses(SCRATCH_DIR / "mge_2d_v2_report.json")
    z = np.load(curves_path, allow_pickle=True)
    rep = json.loads(report_path.read_text())

    r = z["r_grid"]
    sb_pot = z["sb_pot"]
    sb_lum = z["sb_lum"]
    sb_old = z["sb_old"]
    ba_pot = z["ba_pot"]
    ba_lum = z["ba_lum"]
    ba_old = z["ba_old"]

    fig, (ax0, ax1) = plt.subplots(
        1,
        2,
        figsize=(fs.WIDE, 5.4),
        gridspec_kw={"wspace": 0.22},
    )

    # Panel (a): Radial surface brightness profile
    ax0.errorbar(
        z["jw_r"],
        z["jw_sb"],
        yerr=z["jw_err"],
        fmt="s",
        ms=5.0,
        color=fs.PALETTE["teal"],
        mec="black",
        mew=0.6,
        ecolor=fs.PALETTE["teal"],
        elinewidth=1.0,
        label=r"JWST ($<20''$)",
        zorder=4,
    )
    ax0.errorbar(
        z["hst_r"],
        z["hst_sb"],
        yerr=z["hst_err"],
        fmt="o",
        ms=5.5,
        color=fs.PALETTE["blue"],
        mec="black",
        mew=0.6,
        ecolor=fs.PALETTE["blue"],
        elinewidth=1.0,
        label=r"HST $F814W<22$",
        zorder=5,
    )
    ax0.errorbar(
        z["gaia_r"],
        z["gaia_sb"],
        yerr=z["gaia_err"],
        fmt="D",
        ms=5.2,
        color=fs.PALETTE["orange"],
        mec="black",
        mew=0.6,
        ecolor=fs.PALETTE["orange"],
        elinewidth=1.0,
        label=r"Gaia DR4 SEA ($G<19$)",
        zorder=5,
    )
    ax0.errorbar(
        z["s8_r"][::4],
        z["s8_sb"][::4],
        yerr=z["s8_err"][::4],
        fmt=".",
        ms=4.0,
        color=fs.PALETTE["grey"],
        alpha=0.75,
        ecolor=fs.PALETTE["grey"],
        elinewidth=0.7,
        label=r"Gaia DR4 S8 ($20'\text{--}72'$)",
        zorder=3,
    )
    ax0.plot(r, sb_old, ls="--", lw=1.6, color=fs.PALETTE["rose"], label="Legacy 1D refit", zorder=6)
    ax0.plot(r, sb_lum, ls=":", lw=1.8, color=fs.PALETTE["ochre"], label=r"2D tracer ($F814W<18.5$)", zorder=7)
    ax0.plot(r, sb_pot, ls="-", lw=2.1, color="black", label="New 2D MGE (pot)", zorder=8)
    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_xlim(1.0, 5000.0)
    ax0.set_ylim(2e-4, 2e4)
    ax0.set_xlabel(r"Projected radius $R$ (arcsec)")
    ax0.set_ylabel(r"$\Sigma_r$ ($L_{\odot,r}\,\mathrm{pc}^{-2}$)")
    ax0.legend(frameon=False, loc="lower left", fontsize=10, ncol=1)

    # Panel (b): 2D isophote axial ratio b/a(R)
    tier = z["shp_hst_tier"]
    safe = tier == "safe"
    caut = tier == "caution"
    ax1.errorbar(
        z["shp_hst_r"][safe],
        z["shp_hst_q"][safe],
        yerr=z["shp_hst_e"][safe],
        fmt="o",
        ms=6.2,
        color=fs.PALETTE["blue"],
        mec="black",
        mew=0.7,
        ecolor=fs.PALETTE["blue"],
        elinewidth=1.1,
        label=r"HST S12 (safe)",
        zorder=6,
    )
    ax1.errorbar(
        z["shp_hst_r"][caut],
        z["shp_hst_q"][caut],
        yerr=z["shp_hst_e"][caut],
        fmt="o",
        ms=5.8,
        mfc="white",
        mec=fs.PALETTE["blue"],
        mew=1.2,
        ecolor=fs.PALETTE["blue"],
        elinewidth=0.9,
        label=r"HST S12 (caution)",
        zorder=5,
    )
    ax1.errorbar(
        z["shp_sea_r"],
        z["shp_sea_q"],
        yerr=z["shp_sea_e"],
        fmt="D",
        ms=6.0,
        color=fs.PALETTE["orange"],
        mec="black",
        mew=0.7,
        ecolor=fs.PALETTE["orange"],
        elinewidth=1.1,
        label=r"Gaia DR4 SEA ($\mathrm{PA}=104.3^\circ$)",
        zorder=7,
    )
    ax1.errorbar(
        z["shp_s8_r"],
        z["shp_s8_q"],
        yerr=z["shp_s8_e"],
        fmt="^",
        ms=6.5,
        color=fs.PALETTE["teal"],
        mec="black",
        mew=0.7,
        ecolor=fs.PALETTE["teal"],
        elinewidth=1.1,
        label=r"Gaia DR4 S8 outer",
        zorder=6,
    )
    ax1.errorbar(
        z["shp_geyer_r"],
        z["shp_geyer_q"],
        yerr=z["shp_geyer_e"],
        fmt="s",
        ms=4.8,
        mfc="none",
        mec=fs.PALETTE["grey"],
        mew=1.0,
        ecolor=fs.PALETTE["grey"],
        elinewidth=0.8,
        alpha=0.85,
        label=r"Geyer+83 (check-only)",
        zorder=4,
    )
    ax1.plot(r, ba_old, ls="--", lw=1.7, color=fs.PALETTE["rose"], label="Legacy 1D refit", zorder=6)
    ax1.plot(r, ba_lum, ls=":", lw=1.8, color=fs.PALETTE["ochre"], label=r"2D tracer", zorder=7)
    ax1.plot(r, ba_pot, ls="-", lw=2.2, color="black", label="New 2D MGE", zorder=8)
    ax1.set_xscale("log")
    ax1.set_xlim(20.0, 3500.0)
    ax1.set_ylim(0.76, 1.03)
    ax1.set_xlabel(r"Semimajor axis $R$ (arcsec)")
    ax1.set_ylabel(r"Isophote axial ratio $b/a$")
    ax1.legend(frameon=False, loc="lower right", fontsize=9.5, ncol=2)

    fs.letters([ax0, ax1])
    out_pdf = SCRATCH_DIR / "mge_2d_v2_validation.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_pdf.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    sel = rep["selected"]
    print(f"Saved {out_pdf} (selected={sel}, i_min={rep['candidates'][sel]['sanity']['i_min_deg']} deg)")


if __name__ == "__main__":
    main()
