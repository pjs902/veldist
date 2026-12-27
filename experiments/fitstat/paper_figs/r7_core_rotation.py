"""Paper figure r7: rotation of the core along the bulk axis, from the raw Nitschai+2023 MUSE catalogue.

usage: python r7_core_rotation.py [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402

sys.path.insert(0, "/Users/pesmith/research/omegaCen/counter_rotation")
from nitschai_core import CUTS, load, pa_profile, proj_amp, xyv  # noqa: E402

EDGES = np.array([0, 5, 10, 15, 20, 30, 45, 70, 110, 170, 260], dtype=float)
NPERM = 1000


def main() -> None:
    fs.reset_inputs()
    fs.uses("/Users/pesmith/research/omegaCen/counter_rotation/nitschai_core.py")
    t = load()
    fig, ax = plt.subplots(figsize=(fs.COLUMN, 5.2), layout="constrained")
    rng = np.random.default_rng(0)

    specs = (
        ("strict", "Strict HQ cut", fs.DATASET_COLOR["muse"], "o"),
        ("pechetti_like", "Intermediate (Pechetti-like)", fs.PALETTE["grey"], "s"),
        ("magacc", "Magnitude-only cut", fs.PALETTE["ochre"], "D"),
    )
    for k, (cut, lab, col, mk) in enumerate(specs):
        x, y, v, e = xyv(t, CUTS[cut](t))
        r = np.hypot(x, y)
        th = np.deg2rad(pa_profile(x, y, v, e, edges=np.array([40.0, 400.0]), min_points=30)["pa_deg"][0])
        rc, amp, sig = [], [], []
        for lo, hi in zip(EDGES[:-1], EDGES[1:], strict=True):
            m = (r >= lo) & (r < hi)
            if m.sum() < 50:
                continue
            obs = proj_amp(x[m], y[m], v[m], e[m], th)
            null = [proj_amp(x[m], y[m], v[m][rng.permutation(m.sum())], e[m], th) for _ in range(NPERM)]
            rc.append(np.median(r[m]))
            amp.append(obs)
            sig.append(np.std(null))
        rc_a, amp_a, sig_a = map(np.array, (rc, amp, sig))
        if cut == "pechetti_like":
            r_band = np.concatenate([[rc_a[0] * 0.85], rc_a, [rc_a[-1] * 1.12]])
            s_band = np.concatenate([[sig_a[0]], sig_a, [sig_a[-1]]])
            ax.fill_between(
                r_band, -2 * s_band, 2 * s_band, color="0.86", lw=0, zorder=0,
                label=r"Null $2\sigma$ permutation band (Intermediate cut)",
            )
        n20 = int((r < 20.0).sum())
        ax.errorbar(
            rc_a * (1.0 + 0.05 * (k - 1)),
            amp_a,
            sig_a,
            color=col,
            marker=mk,
            mec="k",
            mfc=col,
            ls="none",
            capsize=0,
            label=rf"{lab} ($N_{{<20''}} = {n20}$)",
            zorder=4 + k,
        )
        print(cut, " ".join(f"{q:.0f}:{b:+.2f}+-{c:.2f}" for q, b, c in zip(rc_a, amp_a, sig_a, strict=True)))

    ax.axhline(0.0, color="k", lw=1.0, zorder=1)
    ax.axvspan(1.5, 20.0, color=fs.PALETTE["ochre"], alpha=0.14, lw=0, zorder=0)
    ax.text(18.8, -4.3, r"Pechetti+24 ($R < 20''$)", color="0.3", ha="right", va="bottom", fontsize=9.8)
    ax.set_xscale("log")
    ax.set_xlim(1.8, 280.0)
    ax.set_ylim(-4.6, 9.8)
    ax.set_yticks([-4, -2, 0, 2, 4, 6, 8])
    ax.set_xlabel(r"Projected radius $R$ (arcsec)")
    ax.set_ylabel(r"MUSE $V_{\rm rot,LOS}$ along $\mathrm{PA}=104.3^\circ$ (km s$^{-1}$)")
    ax.legend(frameon=False, loc="upper left", fontsize=9.2)
    fs.add_pc_top_axis(ax, label="Projected radius $R$ (pc)")

    out_name = sys.argv[1] if len(sys.argv) > 1 else "r7_core_rotation"
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print("saved", pdf)


if __name__ == "__main__":
    main()
