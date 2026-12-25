"""Paper figure r6: calibrated IMBH mass constraints from bulk kinematics and fast stars.

usage: python r6_imbh_profile.py R3_8_SUMMARY.json R3_10_FINAL.json [OUT_NAME] [P1_GRID_SCORES.json]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Panel (a): central HST binned likelihood contrast D(M_IMBH) across Grid 1 and Grid 2 vs R3-10
           end-to-end refitted mock bands (truth 0, 3e4, 5e4 Msun).
Panel (b): joint Delta(-2 ln L) combining calibrated bulk kinematics and the 12 central fast-moving
           stars (A-L; plus A-G comparison) in the exact oblate axisymmetric MGE potential.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402


def _load_obs_series(r310: dict, grid_scores: dict | None, cut_key: str) -> tuple[dict[float, float], dict[float, float]]:
    """Return ({M_BH: D_obs} for Grid 1, {M_BH: D_obs} for Grid 2)."""
    if grid_scores is not None and cut_key in grid_scores:
        g1 = {float(k): float(v) for k, v in grid_scores[cut_key].get("grid1", {}).items()}
        g2 = {float(k): float(v) for k, v in grid_scores[cut_key].get("grid2", {}).items()}
        return g1, g2
    cut = r310["cuts"][cut_key]
    g1 = {float(k): float(v) for k, v in cut["observed_grid1"].items()}
    g2 = {float(k): float(v) for k, v in cut.get("observed_grid2", {}).items()}
    return g1, g2


def main() -> None:
    r38_path = Path(sys.argv[1])
    r310_path = Path(sys.argv[2])
    out_name = sys.argv[3] if len(sys.argv) > 3 else "r6_imbh_profile"
    grid_path = Path(sys.argv[4]) if len(sys.argv) > 4 else None

    fs.reset_inputs()
    r38 = json.loads(fs.uses(r38_path).read_text())
    r310 = json.loads(fs.uses(r310_path).read_text())
    grid_scores = json.loads(fs.uses(grid_path).read_text()) if grid_path is not None and grid_path.exists() else None

    fig, ax = plt.subplots(1, 2, figsize=(fs.WIDE, 5.4), layout="constrained")

    # --- Panel (a): Central HST binned contrast D(M_IMBH) vs R3-10 mock bands ---
    a0 = ax[0]
    g1_185, g2_185 = _load_obs_series(r310, grid_scores, "18.5_c0")
    g1_195, g2_195 = _load_obs_series(r310, grid_scores, "19.5_c0")
    mocks_185 = r310["cuts"]["18.5_c0"]["mocks"]

    # R3-10 mock bands for F814W < 18.5 at M = 3e4 and 5e4 (anchored at 0 for M = 0)
    xm_mock = np.array([0.0, 3.0, 5.0])
    mu0 = np.array([0.0, mocks_185["30000"]["truth_0"][0], mocks_185["50000"]["truth_0"][0]])
    sd0 = np.array([0.0, mocks_185["30000"]["truth_0"][1], mocks_185["50000"]["truth_0"][1]])
    mum = np.array([0.0, mocks_185["30000"]["truth_m"][0], mocks_185["50000"]["truth_m"][0]])
    sdm = np.array([0.0, mocks_185["30000"]["truth_m"][1], mocks_185["50000"]["truth_m"][1]])

    a0.fill_between(xm_mock, mu0 - sd0, mu0 + sd0, color=fs.PALETTE["rose"], alpha=fs.BAND, lw=0)
    a0.plot(xm_mock, mu0, color=fs.PALETTE["rose"], ls="--", lw=1.6, label=r"Mocks: truth $M_{\rm IMBH}=0$")
    a0.fill_between(xm_mock, mum - sdm, mum + sdm, color=fs.PALETTE["teal"], alpha=fs.BAND, lw=0)
    a0.plot(xm_mock, mum, color=fs.PALETTE["teal"], ls="-.", lw=1.6, label=r"Mocks: truth $=M_{\rm test}$")

    # Observed points (Grid 1 filled, Grid 2 open)
    for gdict, filled, tag in ((g1_185, True, "Grid 1"), (g2_185, False, "Grid 2")):
        xs = np.array(sorted(gdict)) / 1e4
        ys = np.array([gdict[m] for m in sorted(gdict)])
        a0.plot(
            xs,
            ys,
            color=fs.PALETTE["blue"],
            ls="-" if filled else ":",
            marker="o",
            mec="k",
            mfc=fs.PALETTE["blue"] if filled else "w",
            lw=1.8 if filled else 1.2,
            zorder=5,
            label=rf"$F814W<18.5$ ({tag})",
        )
    xs19 = np.array(sorted(g1_195)) / 1e4
    ys19 = np.array([g1_195[m] for m in sorted(g1_195)])
    a0.plot(
        xs19,
        ys19,
        color=fs.PALETTE["orange"],
        ls="-",
        marker="s",
        mec="k",
        mfc=fs.PALETTE["orange"],
        lw=1.6,
        zorder=4,
        label=r"$F814W<19.5$ (Grid 1)",
    )

    a0.axhline(0.0, color="k", lw=0.9)
    a0.set_xlim(-0.25, 5.35)
    a0.set_ylim(-30.0, 52.0)
    a0.set_xticks([0, 1, 2, 3, 4, 5])
    a0.set_yticks([-20, 0, 20, 40])
    a0.set_xlabel(r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)")
    a0.set_ylabel(r"Central contrast $D(M_{\rm IMBH})$")
    a0.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.90), fontsize=11)

    # --- Panel (b): Joint bulk + 12 fast-star likelihood in exact oblate MGE potential ---
    a1 = ax[1]
    x_grid = np.asarray(r38["mass_grid_msun"], float) / 1e4
    s_al = r38["samples"]["AL"]
    s_ag = r38["samples"]["AG"]

    # Fast-star exact oblate curve (12 stars A-L) + stray-rate uncertainty band
    a1.fill_between(x_grid, s_al["fast_band_lo"], s_al["fast_band_hi"], color=fs.PALETTE["ochre"], alpha=fs.BAND, lw=0)
    a1.plot(x_grid, s_al["fast_flat_full"], color=fs.PALETTE["ochre"], ls="--", lw=1.8, label="Fast stars (A--L, full)")
    a1.plot(x_grid, s_al["fast_flat_floor"], color=fs.PALETTE["grey"], ls=":", lw=1.5, label="Fast stars (bound floor)")

    # Joint curves: F814W < 18.5 (primary, A-L), F814W < 19.5 (A-L), and A-G comparison
    for cut_key, sample_dict, col, ls, mk, lab in (
        ("cut_18_5", s_al, fs.PALETTE["blue"], "-", "o", r"Joint A--L ($F814W<18.5$)"),
        ("cut_19_5", s_al, fs.PALETTE["orange"], "-", "s", r"Joint A--L ($F814W<19.5$)"),
        ("cut_18_5", s_ag, fs.PALETTE["teal"], "-.", "^", r"Joint A--G ($F814W<18.5$)"),
    ):
        rows = sample_dict[cut_key]
        xm = np.array([r["mass_msun"] / 1e4 for r in rows])
        ym = np.array([r["joint_full"] for r in rows])
        ye = np.array([r["binned_cal_err"] for r in rows])
        # Smooth PCHIP curve connecting calibrated joint evaluations
        xx = np.linspace(xm.min(), xm.max(), 200)
        yy = np.maximum(PchipInterpolator(xm, ym)(xx), 0.0)
        a1.plot(xx, yy, color=col, ls=ls, lw=2.0 if col == fs.PALETTE["blue"] else 1.6, zorder=4)
        a1.errorbar(
            xm,
            ym,
            yerr=np.where(ye > 0, ye, np.nan),
            fmt=mk,
            color=col,
            mec="k",
            mfc=col,
            capsize=0,
            lw=1.2,
            zorder=5,
            label=lab,
        )

    for lvl, txt in ((4.0, r"$2\sigma$"), (9.0, r"$3\sigma$")):
        a1.axhline(lvl, color="0.5", ls=":", lw=1.0)
        a1.text(5.85, lvl + 0.8, txt, ha="right", va="bottom", color="0.35", fontsize=11.5)

    a1.set_xlim(-0.45, 6.1)
    a1.set_ylim(-1.8, 46.0)
    a1.set_xticks([0, 1, 2, 3, 4, 5, 6])
    a1.set_yticks([0, 10, 20, 30, 40])
    a1.set_xlabel(r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)")
    a1.set_ylabel(r"$\Delta(-2\ln\mathcal{L})$")
    a1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, 0.99), fontsize=10.5)

    fs.letters([ax[0]])
    fs.letters([ax[1]], on_map=True, start=1)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf}")


if __name__ == "__main__":
    main()
