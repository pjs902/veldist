"""Paper figure r12: proper motions predicted by hold-out fits at fixed reference potential.

usage: python r12_holdout.py PACK_DIR HOLDOUT_HISTS.npz [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Compact 2-panel full-radius layout showing (a) projected anisotropy sigma_T/sigma_R and
(b) mean tangential velocity <v_T> for Joint (4-set), Without local PM (omitting HST inside
R_HL and omitting Gaia DR4 outside R_HL), and LOS only (MUSE + Gaia DR4 RVS).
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

    fig, axes = plt.subplots(1, 2, figsize=(fs.WIDE, 5.1), layout="constrained")
    ax0, ax1 = axes[0], axes[1]

    rmse_summary: dict[str, float] = {}
    for s, stem, n_per, local_tag, mk, d_col, d_lab in (
        ("hst_pm", "hst_veldist", 75, "nohst", "s", fs.DATASET_COLOR["hst_pm"], r"\textit{HST} PM data"),
        ("gaia_pm", "gaia_veldist", 14, "nogaia", "o", fs.DATASET_COLOR["gaia_pm"], r"\textit{Gaia} DR4 PM data"),
    ):
        npz = fs.uses(pack / f"{stem}_pm_2dhist.npz")
        d = pm_moments(npz, z[f"{s}|data"])
        g = annuli(d["R"], n_per)

        def _aniso(
            mom: dict[str, np.ndarray],
            d_ref: dict[str, np.ndarray] = d,
            g_ref: list[np.ndarray] = g,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            r_a, st, et = mean_err(d_ref["R"], mom["st"], g_ref)
            _, sr, er = mean_err(d_ref["R"], mom["sr"], g_ref)
            q = st / sr
            return r_a, q, q * np.hypot(et / st, er / sr)

        rr_a, qd, qe = _aniso(d)
        rr_v, vd, ve = mean_err(d["R"], d["mt"], g)
        ax0.errorbar(rr_a, qd, qe, ls="none", marker=mk, ms=5.5, color=d_col, mec="k", mfc=d_col, capsize=0, zorder=5, label=d_lab)
        ax1.errorbar(rr_v, vd, ve, ls="none", marker=mk, ms=5.5, color=d_col, mec="k", mfc=d_col, capsize=0, zorder=5)

        # Compute full RMS summary across all 4 tags (for manuscript text)
        for tag in ("joint", "nohst", "nogaia", "los"):
            key = f"{s}|model|{tag}"
            if key not in z.files:
                continue
            m = pm_moments(npz, z[key])
            _, qm, _ = _aniso(m)
            _, vm, _ = mean_err(d["R"], m["mt"], g)
            rmse_summary[f"{s}_{tag}_aniso"] = float(np.sqrt(np.mean((qd - qm) ** 2)))
            rmse_summary[f"{s}_{tag}_mt"] = float(np.sqrt(np.mean((vd - vm) ** 2)))

        # Plot only the 3 visually distinct curves per radial domain
        plot_specs = (
            ("joint", "Reference (4-set joint)", {"color": "k", "lw": 2.2, "ls": "-"}),
            (local_tag, "Without local PM", {"color": fs.PALETTE["rose"], "lw": 1.8, "ls": "-."}),
            ("los", "LOS only (MUSE + RVS)", {"color": fs.DATASET_COLOR["muse"], "lw": 1.9, "ls": "--"}),
        )
        for tag, lab, kw in plot_specs:
            key = f"{s}|model|{tag}"
            if key not in z.files:
                continue
            m = pm_moments(npz, z[key])
            _, qm, _ = _aniso(m)
            _, vm, _ = mean_err(d["R"], m["mt"], g)
            ax0.plot(rr_a, qm, label=lab if s == "hst_pm" else None, **kw)
            ax1.plot(rr_v, vm, **kw)

    ax0.axhline(1.0, color="k", lw=0.9)
    ax1.axhline(0.0, color="k", lw=0.9)
    for a in axes:
        fs.mark_rhl(a, y_frac=0.96, ha="left")
        a.set_xscale("log")
        a.set_xlim(32.0, 2200.0)
        a.set_xlabel(r"Projected radius $R$ (arcsec)")
        fs.add_pc_top_axis(a, label=r"Projected radius $R$ (pc)")

    ax0.set_ylim(0.76, 1.20)
    ax0.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2])
    ax0.set_ylabel(r"Projected PM anisotropy $\sigma_T / \sigma_R$")
    ax0.text(
        0.04, 0.05, "Fixed reference potential\n(re-solved orbit weights)",
        transform=ax0.transAxes, ha="left", va="bottom", fontsize=10.8, color="0.20",
        bbox={"fc": "white", "ec": "none", "alpha": 0.92, "pad": 1.6}, zorder=10,
    )

    ax1.set_ylim(-1.6, 8.8)
    ax1.set_yticks([0, 2, 4, 6, 8])
    ax1.set_ylabel(r"Plane-of-sky rotation $\langle v_T\rangle$ (km s$^{-1}$)")
    ax1.text(
        0.04, 0.05, r"$d = 5.494$ kpc ($+v_T$: CCW)",
        transform=ax1.transAxes, ha="left", va="bottom", fontsize=10.8, color="0.22",
        bbox={"fc": "white", "ec": "none", "alpha": 0.92, "pad": 1.6}, zorder=10,
    )

    fs.legend_above(fig, ax0, ncol=5)
    fs.letters(axes)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} | rmse={ {k: round(v, 3) for k, v in rmse_summary.items()} }")


if __name__ == "__main__":
    main()
