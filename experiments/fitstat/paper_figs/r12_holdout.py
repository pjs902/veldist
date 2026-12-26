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
        ("joint", "Joint (all 4 datasets)", {"color": "k", "lw": 2.2, "ls": "-"}),
        ("nohst", r"Without \textit{HST}", {"color": fs.PALETTE["blue"], "lw": 1.9, "ls": "-"}),
        ("nogaia", r"Without \textit{Gaia} PM", {"color": fs.PALETTE["teal"], "lw": 1.9, "ls": ":"}),
        ("los", "LOS only (MUSE + RVS)", {"color": fs.PALETTE["orange"], "lw": 1.9, "ls": "--"}),
    )

    rmse_summary: dict[str, float] = {}
    for r, (s, stem, nm, dcol) in enumerate(
        (
            ("hst_pm", "hst_veldist", r"\textit{HST}", fs.DATASET_COLOR["hst_pm"]),
            ("gaia_pm", "gaia_veldist", r"\textit{Gaia}", fs.DATASET_COLOR["gaia_pm"]),
        )
    ):
        npz = fs.uses(pack / f"{stem}_pm_2dhist.npz")
        d = pm_moments(npz, z[f"{s}|data"])
        g = annuli(d["R"], 75 if s == "hst_pm" else 14)

        def _aniso(mom: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            r_a, st, et = mean_err(d["R"], mom["st"], g)
            _, sr, er = mean_err(d["R"], mom["sr"], g)
            q = st / sr
            return r_a, q, q * np.hypot(et / st, er / sr)

        for c, (is_aniso, ql) in enumerate(((True, r"$\sigma_T / \sigma_R$"), (False, r"$\langle\mu_T\rangle$ (km s$^{-1}$)"))):
            a = ax[r, c]
            rr, mm, ee = _aniso(d) if is_aniso else mean_err(d["R"], d["mt"], g)
            a.errorbar(rr, mm, ee, ls="none", marker="o", color=dcol, mec="k", mfc="w", capsize=0, zorder=5, label="Data" if (r == 0 and c == 0) else None)
            for tag, lab, kw in curve_specs:
                key = f"{s}|model|{tag}"
                if key not in z.files:
                    continue
                m = pm_moments(npz, z[key])
                _, pred, _ = _aniso(m) if is_aniso else mean_err(d["R"], m["mt"], g)
                a.plot(rr, pred, label=lab if (r == 0 and c == 0) else None, **kw)
                rmse_summary[f"{s}_{tag}_{'aniso' if c == 0 else 'mt'}"] = float(np.sqrt(np.mean((mm - pred) ** 2)))
            a.set_xscale("log")
            if r == 0:
                a.set_xticks([40, 60, 100, 200, 300])
                a.set_xticklabels(["40", "60", "100", "200", "300"])
            else:
                a.set_xticks([600, 1000, 1500, 2000])
                a.set_xticklabels(["600", "1000", "1500", "2000"])
            a.xaxis.set_minor_formatter(plt.NullFormatter())
            a.set_ylabel(f"{nm} {ql}")
            if r == 1:
                a.set_xlabel(r"Projected radius $R$ (arcsec)")
        ax[r, 0].axhline(1.0, color="k", lw=0.9)
        ax[r, 1].axhline(0.0, color="k", lw=0.9)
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
