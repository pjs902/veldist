"""Paper figure r6: calibrated IMBH mass constraints from bulk kinematics and fast stars.

usage: python r6_imbh_profile.py R3_8_SUMMARY.json R3_10_FINAL.json [OUT_NAME] [P1_GRID_SCORES.json]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Panel (a): central HST binned likelihood contrast D(M_IMBH) for F814W < 18.5 across Grid 1 and Grid 2
           compared strictly against the matched F814W < 18.5 R3-10 end-to-end refitted mock bands.
Panel (b): joint Delta(-2 ln L) combining calibrated bulk kinematics (F814W < 18.5 and < 19.5) and
           the 12 central fast-moving stars (A-L) under both the cusp-DF full likelihood and the
           DF-free boundness floor in the exact oblate MGE potential (r_t = 2904"), pairing M = 0
           consistently with the no-IMBH CMC potential.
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


def _load_obs_series(r310: dict, grid_scores: dict | None, cut_key: str) -> tuple[dict[float, float], dict[float, float], dict[float, float]]:
    """Return ({M_BH: D} Grid 1, {M_BH: D} Grid 2, {M_BH: star_err})."""
    if grid_scores is not None and cut_key in grid_scores:
        g1 = {float(k): float(v) for k, v in grid_scores[cut_key].get("grid1", {}).items()}
        g2 = {float(k): float(v) for k, v in grid_scores[cut_key].get("grid2", {}).items()}
        ekey = cut_key.replace("_c0", "_err")
        err = {
            float(k): 0.5 * (float(grid_scores[ekey]["grid1"][k]) + float(grid_scores[ekey]["grid2"][k]))
            for k in grid_scores[cut_key].get("grid1", {})
            if ekey in grid_scores and k in grid_scores[ekey].get("grid1", {})
        }
        return g1, g2, err
    cut = r310["cuts"][cut_key]
    g1 = {float(k): float(v) for k, v in cut["observed_grid1"].items()}
    g2 = {float(k): float(v) for k, v in cut.get("observed_grid2", {}).items()}
    return g1, g2, {}


def _joint_curve(
    r38: dict,
    r310: dict,
    grid_scores: dict | None,
    cut_key: str,
    sample_key: str,
    *,
    mode: str = "full",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (M_BH/1e4, Delta(-2 ln L)_joint) pairing M=0 consistently with CMC fast-star curve."""
    sample_dict = r38["samples"][sample_key]
    r38_cut_key = "cut_18_5" if cut_key.startswith("18.5") else "cut_19_5"
    if grid_scores is None or cut_key not in grid_scores:
        rows = sample_dict[r38_cut_key]
        col = "joint_full" if mode == "full" else "joint_floor"
        return np.array([r["mass_msun"] / 1e4 for r in rows]), np.array([r[col] for r in rows])

    mocks = r310["cuts"][cut_key]["mocks"]
    anc_m, anc_b, anc_s = [0.0], [0.0], []
    for mk in ("30000", "50000"):
        m0, s0 = mocks[mk]["truth_0"]
        mm, sm = mocks[mk]["truth_m"]
        anc_m.append(float(mk))
        anc_b.append(0.5 * (m0 + mm))
        anc_s.append(2.0 * (m0 - mm) / (0.5 * (s0**2 + sm**2)))

    ms = np.array(sorted(float(k) for k in grid_scores[cut_key]["grid1"]), float)
    d_mean = np.array([0.5 * (grid_scores[cut_key]["grid1"][str(int(m))] + grid_scores[cut_key]["grid2"][str(int(m))]) for m in ms])
    bias = np.interp(ms, anc_m, anc_b)
    scale = np.interp(ms, anc_m[1:], anc_s)
    l_bin = scale * (d_mean - bias)

    mg = np.asarray(r38["mass_grid_msun"], float)
    fast_flat = np.asarray(sample_dict[f"fast_flat_{mode}"], float)
    fast_cmc = np.asarray(sample_dict[f"fast_cmc_{mode}"], float)
    # Pair M=0 consistently with the no-IMBH CMC reference potential (matching r3_8_joint.py)
    f_fast = np.interp(ms, mg, fast_flat)
    f_fast[ms == 0.0] = float(fast_cmc[0])

    j_tot = l_bin + f_fast
    j_tot -= j_tot.min()
    return ms / 1e4, j_tot


def main() -> None:
    r38_path = Path(sys.argv[1])
    r310_path = Path(sys.argv[2])
    out_name = sys.argv[3] if len(sys.argv) > 3 else "r6_imbh_profile"
    grid_path = Path(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "-" else None

    fs.reset_inputs()
    r38 = json.loads(fs.uses(r38_path).read_text())
    r310 = json.loads(fs.uses(r310_path).read_text())
    grid_scores = json.loads(fs.uses(grid_path).read_text()) if grid_path is not None and grid_path.exists() else None

    fig, ax = plt.subplots(1, 2, figsize=(fs.WIDE, 5.4), layout="constrained")

    # --- Panel (a): Central HST binned contrast D(M_IMBH) for F814W < 18.5 vs matched 18.5 mocks ---
    a0 = ax[0]
    g1_185, g2_185, err_185 = _load_obs_series(r310, grid_scores, "18.5_c0")
    mocks_185 = r310["cuts"]["18.5_c0"]["mocks"]

    xm_mock = np.array([0.0, 3.0, 5.0])
    mu0 = np.array([0.0, mocks_185["30000"]["truth_0"][0], mocks_185["50000"]["truth_0"][0]])
    sd0 = np.array([0.0, mocks_185["30000"]["truth_0"][1], mocks_185["50000"]["truth_0"][1]])
    mum = np.array([0.0, mocks_185["30000"]["truth_m"][0], mocks_185["50000"]["truth_m"][0]])
    sdm = np.array([0.0, mocks_185["30000"]["truth_m"][1], mocks_185["50000"]["truth_m"][1]])

    a0.fill_between(xm_mock, mu0 - sd0, mu0 + sd0, color=fs.PALETTE["rose"], alpha=fs.BAND, lw=0)
    a0.plot(xm_mock, mu0, color=fs.PALETTE["rose"], ls="--", lw=1.7, label=r"Mocks: truth $M_{\rm IMBH}=0$ (CMC)")
    a0.fill_between(xm_mock, mum - sdm, mum + sdm, color=fs.PALETTE["teal"], alpha=fs.BAND, lw=0)
    a0.plot(xm_mock, mum, color=fs.PALETTE["teal"], ls="-.", lw=1.7, label=r"Mocks: truth $=M_{\rm test}$")

    for gdict, filled, tag in ((g1_185, True, "Grid 1"), (g2_185, False, "Grid 2")):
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
    a0.set_xlim(-0.25, 5.35)
    a0.set_ylim(-32.0, 48.0)
    a0.set_xticks([0, 1, 2, 3, 4, 5])
    a0.set_yticks([-20, 0, 20, 40])
    a0.set_xlabel(r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)")
    a0.set_ylabel(r"Central contrast $D(M_{\rm IMBH})$")
    a0.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.90), fontsize=10.8)

    # --- Panel (b): Joint bulk + 12 fast-star likelihood (cusp-DF full vs DF-free boundness floor) ---
    a1 = ax[1]
    x_grid = np.asarray(r38["mass_grid_msun"], float) / 1e4
    s_al = r38["samples"]["AL"]

    a1.fill_between(x_grid, s_al["fast_band_lo"], s_al["fast_band_hi"], color=fs.PALETTE["ochre"], alpha=fs.BAND, lw=0)
    a1.plot(x_grid, s_al["fast_flat_full"], color=fs.PALETTE["ochre"], ls="--", lw=1.7, label="Fast stars A--L (cusp DF)")
    a1.plot(x_grid, s_al["fast_flat_floor"], color=fs.PALETTE["grey"], ls=":", lw=1.6, label="Fast stars A--L (bound floor)")

    joint_specs = (
        ("18.5_c0", "AL", "full", fs.PALETTE["blue"], "-", "o", r"Joint A--L cusp DF ($F814W<18.5$)"),
        ("18.5_c0", "AL", "floor", fs.PALETTE["teal"], "-.", "D", r"Joint A--L bound floor ($F814W<18.5$)"),
        ("19.5_c0", "AL", "full", fs.PALETTE["orange"], "-", "s", r"Joint A--L cusp DF ($F814W<19.5$)"),
    )
    for ckey, skey, mode, col, ls, mk, lab in joint_specs:
        xm, ym = _joint_curve(r38, r310, grid_scores, ckey, skey, mode=mode)
        xx = np.linspace(xm.min(), xm.max(), 240)
        yy = np.maximum(PchipInterpolator(xm, ym)(xx), 0.0)
        a1.plot(xx, yy, color=col, ls=ls, lw=2.0 if col == fs.PALETTE["blue"] else 1.6, zorder=4)
        a1.plot(xm, ym, ls="none", marker=mk, color=col, mec="k", mfc=col, ms=6.5, zorder=5, label=lab)
        print(f"  joint {ckey} {skey} {mode}: " + " ".join(f"{x:.1f}:{y:.1f}" for x, y in zip(xm, ym, strict=True)))

    for lvl, txt in ((4.0, r"$2\sigma$"), (9.0, r"$3\sigma$")):
        a1.axhline(lvl, color="0.5", ls=":", lw=1.0)
        a1.text(5.85, lvl + 0.7, txt, ha="right", va="bottom", color="0.35", fontsize=11.5)

    a1.set_xlim(-0.35, 6.0)
    a1.set_ylim(-1.8, 44.0)
    a1.set_xticks([0, 1, 2, 3, 4, 5, 6])
    a1.set_yticks([0, 10, 20, 30, 40])
    a1.set_xlabel(r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)")
    a1.set_ylabel(r"$\Delta(-2\ln\mathcal{L})$")
    a1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, 0.99), fontsize=9.8)

    fs.letters([ax[0]])
    a1.text(0.03, 0.04, "(b)", transform=a1.transAxes, ha="left", va="bottom", zorder=20)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf}")


if __name__ == "__main__":
    main()
