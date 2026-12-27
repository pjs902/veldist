"""Combined Paper I IMBH figure: central bulk contrast D(M_IMBH) + 5D GP posterior p(M_IMBH).

Replaces the redundant separate r6_imbh_profile + r6_gp_posterior figures with a single
two-panel figure showing both the mock-calibrated central HST constraint (upper mass bound)
and the full 5D GP marginalized IMBH posterior combining bulk kinematics + 12 fast stars.

usage: python r6_imbh_combined.py R3_10_FINAL.json GRID_SCORES.json GP_POSTERIORS.npz GP_SUMMARY.json [OUT_NAME]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from r6_gp_posteriors import _kde_reflected  # noqa: E402
from r6_imbh_profile import _load_obs_series  # noqa: E402


def main() -> None:
    r310_path = Path(sys.argv[1])
    grid_path = Path(sys.argv[2]) if sys.argv[2] != "-" else None
    npz_path = Path(sys.argv[3])
    summ_path = Path(sys.argv[4])
    out_name = sys.argv[5] if len(sys.argv) > 5 else "r6_imbh_combined"

    fs.reset_inputs()
    r310 = json.loads(fs.uses(r310_path).read_text())
    grid_scores = json.loads(fs.uses(grid_path).read_text()) if grid_path is not None and grid_path.exists() else None
    z = np.load(fs.uses(npz_path))
    summ = json.loads(fs.uses(summ_path).read_text())

    fig, ax = plt.subplots(1, 2, figsize=(fs.WIDE, 5.2), layout="constrained")

    # --- Panel (a): Central HST contrast D(M_IMBH) vs matched mock bands ---
    a0 = ax[0]
    g1_185, g2_185, err_185 = _load_obs_series(r310, grid_scores, "18.5_c0")
    mocks_185 = r310["cuts"]["18.5_c0"]["mocks"]

    xm_mock = np.array([0.0, 3.0, 5.0])
    mu0 = np.array([0.0, mocks_185["30000"]["truth_0"][0], mocks_185["50000"]["truth_0"][0]])
    sd0 = np.array([0.0, mocks_185["30000"]["truth_0"][1], mocks_185["50000"]["truth_0"][1]])
    mum = np.array([0.0, mocks_185["30000"]["truth_m"][0], mocks_185["50000"]["truth_m"][0]])
    sdm = np.array([0.0, mocks_185["30000"]["truth_m"][1], mocks_185["50000"]["truth_m"][1]])

    a0.fill_between(xm_mock, mu0 - sd0, mu0 + sd0, color=fs.PALETTE["rose"], alpha=fs.BAND, lw=0)
    a0.plot(xm_mock, mu0, color=fs.PALETTE["rose"], ls="--", lw=1.7, label=r"Mocks ($\pm 1\sigma$): truth $M_{\rm IMBH}=0$ (CMC)")
    a0.fill_between(xm_mock, mum - sdm, mum + sdm, color=fs.PALETTE["teal"], alpha=fs.BAND, lw=0)
    a0.plot(xm_mock, mum, color=fs.PALETTE["teal"], ls="-.", lw=1.7, label=r"Mocks ($\pm 1\sigma$): truth $=M_{\rm IMBH}$")

    for gdict, filled, tag in ((g1_185, True, "Orbit Grid 1"), (g2_185, False, "Orbit Grid 2")):
        xs = np.array(sorted(gdict)) / 1e4
        ys = np.array([gdict[m] for m in sorted(gdict)])
        ye = np.array([err_185.get(m, np.nan) for m in sorted(gdict)]) if filled else None
        a0.errorbar(
            xs,
            ys,
            yerr=ye,
            color=fs.PALETTE["blue"],
            ls="-" if filled else ":",
            marker="o",
            mec="k",
            mfc=fs.PALETTE["blue"] if filled else "w",
            capsize=0,
            lw=1.7 if filled else 1.2,
            zorder=5 if filled else 6,
            label=rf"Observed $F814W<18.5$ ({tag})",
        )

    a0.axhline(0.0, color="k", lw=0.9)
    a0.text(
        0.04, 0.035,
        r"$D = \Delta(-2\ln\mathcal{L})_{R<30''}$ vs.\ no-IMBH CMC (lower = better)" + "\n"
        + r"Bulk stars disfavor $M_{\rm IMBH} \ge 5\times 10^4\,M_\odot$",
        transform=a0.transAxes, ha="left", va="bottom", fontsize=9.6, color="0.18",
        bbox={"fc": "white", "ec": "none", "alpha": 0.94, "pad": 1.8},
    )
    a0.set_xlim(-0.25, 5.35)
    ylo = min(-34.0, float(np.min(mum - sdm)) - 8.0)
    yhi = max(48.0, float(np.max(mu0 + sd0)) + 8.0)
    a0.set_ylim(ylo, yhi)
    a0.set_xticks([0, 1, 2, 3, 4, 5])
    a0.set_xlabel(r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)")
    a0.set_ylabel(r"Central $R<30''$ $\Delta(-2\ln\mathcal{L})$ contrast $D$")
    a0.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.90), fontsize=9.2)

    # --- Panel (b): 5D GP marginalized posterior p(M_IMBH | data) ---
    a1 = ax[1]
    m = np.asarray(z["m_grid"], float) / 1e4
    ep_pdfs = np.asarray(z["ep5d_joint_cusp_185_pdfs"], float) * 1e4
    p16, p84 = np.percentile(ep_pdfs, [16, 84], axis=0)

    specs = [
        ("joint_cusp_185", r"Joint: bulk + fast stars ($F814W<18.5$, cusp DF)", fs.PALETTE["blue"], "-", 2.3),
        ("joint_cusp_195", r"Joint: bulk + fast stars ($F814W<19.5$, cusp DF)", fs.PALETTE["orange"], "-", 1.9),
        ("joint_floor_185", r"Joint: bulk + fast stars ($v<v_{\rm esc}$ floor)", fs.PALETTE["teal"], "-.", 1.9),
        ("cal_bulk_185", r"Flat-core bulk only (no fast stars)", fs.PALETTE["grey"], "--", 1.7),
    ]
    a1.fill_between(m, p16, p84, color="0.72", alpha=0.35, lw=0, zorder=1, label=r"GP + mock epistemic (68\%, blue)")

    mb = summ["pocomc_5d"]["joint_cusp_185"]["m_bh"]
    pdf_main = _kde_reflected(np.asarray(z["samples_joint_cusp_185"], float)[:, 0] / 1e4, m, lo=0.0, hi=5.5, bw=0.16)
    in68 = (m >= mb["lo68"] / 1e4) & (m <= mb["hi68"] / 1e4)
    a1.fill_between(m[in68], 0.0, pdf_main[in68], color=fs.PALETTE["blue"], alpha=0.25, lw=0, zorder=2, label=r"68\% credible interval (blue)")

    ymax = float(max(np.max(p84), np.max(pdf_main)))
    for key, lab, col, ls, lw in specs:
        s_m = np.asarray(z[f"samples_{key}"], float)[:, 0] / 1e4
        bw = 0.24 if key == "cal_bulk_185" else 0.16
        y = _kde_reflected(s_m, m, lo=0.0, hi=5.5, bw=bw)
        ymax = max(ymax, float(np.max(y)))
        a1.plot(m, y, color=col, ls=ls, lw=lw, label=lab, zorder=4 if key == "joint_cusp_185" else 3)

    med_m = mb["median"] / 1e4
    a1.plot([med_m, med_m], [0.0, ymax * 1.12], color=fs.PALETTE["blue"], ls=":", lw=1.4, zorder=3)
    a1.text(
        med_m - 0.14, ymax * 1.16,
        "Median\n" + rf"${med_m:.2f}\times 10^4\,M_\odot$",
        color=fs.PALETTE["blue"], fontsize=10.2, ha="right", va="top",
        bbox={"fc": "white", "ec": "none", "alpha": 0.90, "pad": 1.2}, zorder=6,
    )
    a1.set_xlim(0.0, 5.5)
    a1.set_ylim(0.0, ymax * 1.62)
    a1.set_xticks([0, 1, 2, 3, 4, 5])
    a1.set_xlabel(r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)")
    a1.set_ylabel("Marginal posterior " + r"$p(M_{\rm IMBH}\mid\mathrm{data})$" + "\n" + r"($(10^4\,M_\odot)^{-1}$)")
    leg1 = a1.legend(frameon=True, facecolor="white", framealpha=0.96, edgecolor="none", loc="upper right", fontsize=8.4)
    leg1.set_zorder(15)

    fs.letters(list(ax))
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf}")


if __name__ == "__main__":
    main()
