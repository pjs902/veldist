"""Paper figure r12: proper motions predicted by hold-out fits at fixed potential.

usage: python r12_holdout.py PACK_DIR HOLDOUT_HISTS.npz [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
HOLDOUT_HISTS.npz carries '{set}|data' and '{set}|model|{joint,nohst,nogaia,los}' for hst_pm and gaia_pm.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from d2_maps import pm_moments  # noqa: E402
from d3_profiles import annuli, mean_err  # noqa: E402


def main() -> None:
    pack = Path(sys.argv[1])
    hists_path = Path(sys.argv[2])
    out_name = sys.argv[3] if len(sys.argv) > 3 else "r12_holdout"

    fs.reset_inputs()
    z = np.load(fs.uses(hists_path), allow_pickle=True)

    fig, ax = plt.subplots(2, 2, figsize=(fs.WIDE, 8.2), layout="constrained", sharex="row")

    curve_specs = (
        ("joint", "Joint (all 4 main sets)", {"color": "k", "lw": 2.4, "ls": "-"}),
        ("nohst", r"Without \textit{HST} PM", {"color": fs.DATASET_COLOR["hst_pm"], "lw": 1.7, "ls": "-."}),
        ("nogaia", r"Without \textit{Gaia} DR4 PM", {"color": fs.DATASET_COLOR["gaia_pm"], "lw": 1.9, "ls": ":"}),
        ("los", "LOS only (MUSE + RVS)", {"color": fs.DATASET_COLOR["muse"], "lw": 1.9, "ls": "--"}),
    )

    rmse_summary: dict[str, float] = {}
    for r, (s, stem, nm) in enumerate(
        (
            ("hst_pm", "hst_veldist", r"\textit{HST} PM"),
            ("gaia_pm", "gaia_veldist", r"\textit{Gaia} DR4 PM"),
        )
    ):
        npz = fs.uses(pack / f"{stem}_pm_2dhist.npz")
        d = pm_moments(npz, z[f"{s}|data"])
        g = annuli(d["R"], 75 if s == "hst_pm" else 14)

        def _aniso(
            mom: dict[str, np.ndarray],
            d_ref: dict[str, np.ndarray] = d,
            g_ref: list[np.ndarray] = g,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            r_a, st, et = mean_err(d_ref["R"], mom["st"], g_ref)
            _, sr, er = mean_err(d_ref["R"], mom["sr"], g_ref)
            q = st / sr
            return r_a, q, q * np.hypot(et / st, er / sr)

        for c, (is_aniso, ql) in enumerate(((True, r"$\sigma_T / \sigma_R$"), (False, r"$\langle v_T\rangle$ (km s$^{-1}$)"))):
            a = ax[r, c]
            rr, mm, ee = _aniso(d) if is_aniso else mean_err(d["R"], d["mt"], g)
            a.errorbar(rr, mm, ee, ls="none", marker="o", color="k", mec="k", mfc="w", capsize=0, zorder=5, label="Observed data" if (r == 0 and c == 0) else None)
            for tag, lab, kw in curve_specs:
                key = f"{s}|model|{tag}"
                if key not in z.files:
                    continue
                m = pm_moments(npz, z[key])
                _, pred, _ = _aniso(m) if is_aniso else mean_err(d["R"], m["mt"], g)
                a.plot(rr, pred, label=lab if (r == 0 and c == 0) else None, **kw)
                rmse_summary[f"{s}_{tag}_{'aniso' if c == 0 else 'mt'}"] = float(np.sqrt(np.mean((mm - pred) ** 2)))
            a.set_xscale("log")
            a.set_ylabel(f"{nm} {ql}")
            a.set_xlabel(r"Projected radius $R$ (arcsec)")
            a.tick_params(axis="x", which="both", top=False)
            if r == 0:
                a.xaxis.set_major_locator(FixedLocator([40, 60, 100, 200, 300]))
                a.xaxis.set_major_formatter(FormatStrFormatter("%g"))
                a.xaxis.set_minor_formatter(NullFormatter())
                sec = fs.add_pc_top_axis(a, label=r"Projected radius $R$ (pc)")
                sec.xaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 7]))
                sec.xaxis.set_major_formatter(FormatStrFormatter("%g"))
                sec.xaxis.set_minor_formatter(NullFormatter())
            else:
                a.xaxis.set_major_locator(FixedLocator([500, 700, 1000, 1500, 2000]))
                a.xaxis.set_major_formatter(FormatStrFormatter("%g"))
                a.xaxis.set_minor_formatter(NullFormatter())
                sec = fs.add_pc_top_axis(a, label=r"Projected radius $R$ (pc)")
                sec.xaxis.set_major_locator(FixedLocator([15, 25, 35, 50]))
                sec.xaxis.set_major_formatter(FormatStrFormatter("%g"))
                sec.xaxis.set_minor_formatter(NullFormatter())
        ax[r, 0].axhline(1.0, color="k", lw=0.9)
        ax[r, 1].axhline(0.0, color="k", lw=0.9)
    ax[0, 0].text(
        0.97, 0.94, "Fixed best-fit potential\n(re-solved orbit weights)",
        transform=ax[0, 0].transAxes, ha="right", va="top", fontsize=12.0, color="0.20",
        bbox={"fc": "white", "ec": "none", "alpha": 0.94, "pad": 1.8}, zorder=10,
    )
    ax[0, 1].text(
        0.97, 0.05, r"$+v_T$: CCW ($d = 5.494$ kpc)",
        transform=ax[0, 1].transAxes, ha="right", va="bottom", fontsize=11.5, color="0.22",
        bbox={"fc": "white", "ec": "none", "alpha": 0.94, "pad": 1.6}, zorder=10,
    )
    ax[0, 0].set_ylim(0.78, 1.12)
    ax[0, 1].set_ylim(-0.4, 8.8)
    ax[1, 0].set_ylim(0.76, 1.20)
    ax[1, 1].set_ylim(-2.0, 7.8)

    fs.legend_above(fig, ax[0, 0], ncol=5)
    fs.letters(ax.flat, on_map=True)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} | rmse={ {k: round(v, 3) for k, v in rmse_summary.items()} }")


if __name__ == "__main__":
    main()
