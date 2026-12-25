"""Plot Test 2c: Phase-locked T1x orbit-level observables (LOSVD, PM, qgrid),
energy conservation, retries, and force/sampling cost split (DOP853 vs DPRKN8).

Inputs:
  experiments/fitstat/dprkn8/batch1/t1x_summary.json
  experiments/fitstat/dprkn8/batch1/split_summary.json
Outputs:
  experiments/fitstat/dprkn8/figs/fig04_t1x_observables.{png,pdf}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
B1 = BASE / "batch1"
FIGS = BASE / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

C_DOP = "#222222"
C_D76 = "#0072B2"
C_ORG = "#E69F00"
C_GRN = "#009E73"
C_RED = "#D55E00"
SHELLS = (1, 3, 6, 10, 15, 20, 25, 30)


def main() -> None:
    d = json.loads((B1 / "t1x_summary.json").read_text())
    sp = json.loads((B1 / "split_summary_v2.json").read_text())["avg"]
    per_tag = d["per_tag"]
    run_stats = {(r["var"], r["tag"]): r for r in d["run_stats"]}

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.8), constrained_layout=True)
    x = np.arange(len(SHELLS))
    xlbl = [f"E{e:02d}" for e in SHELLS]

    # Panel (a): Absolute per-bundle median LOSVD L1 (CODE vs NOISE_DOP vs NOISE_RKN)
    ax = axes[0, 0]
    for fam, flbl, ls, mk in [("orblib", "Tube", "-", "o"), ("orblibbox", "Box", "--", "s")]:
        c_v = [per_tag[f"{fam}_E{e:02d}"]["CODE_RKN_vs_DOP"]["losvd"]["med"] for e in SHELLS]
        nd_v = [per_tag[f"{fam}_E{e:02d}"]["NOISE_DOP"]["losvd"]["med"] for e in SHELLS]
        nr_v = [per_tag[f"{fam}_E{e:02d}"]["NOISE_RKN"]["losvd"]["med"] for e in SHELLS]
        ax.semilogy(x, c_v, color=C_D76, linestyle=ls, marker=mk, markersize=6, label=f"{flbl} CODE (RKN vs DOP)")
        ax.semilogy(x, nd_v, color=C_DOP, linestyle=ls, marker=mk, markersize=5, alpha=0.85, label=f"{flbl} NOISE (DOP $0.98\\times$)")
        ax.semilogy(x, nr_v, color=C_GRN, linestyle=ls, marker=mk, markersize=5, alpha=0.85, label=f"{flbl} NOISE (RKN $0.98\\times$)")
    ax.set_xticks(x, xlbl)
    ax.set_xlabel("Energy shell", fontsize=13)
    ax.set_ylabel(r"Median LOSVD $L_1$ difference", fontsize=13)
    ax.set_ylim(2.0e-5, 2.5e-1)
    ax.set_title(r"(a) Absolute LOSVD $L_1$: CODE vs same-code noise", fontsize=14)
    ax.legend(ncol=2, fontsize=9.2, loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.25)

    # Panel (b): Library-total CODE / NOISE_DOP ratios (bundle & coherent) + per-shell Box ratios
    ax = axes[0, 1]
    obs_keys = [("losvd", "LOSVD", C_D76), ("pm", "PM", C_GRN), ("qgrid", "qgrid", C_ORG)]
    r = d["ratios"]
    bx = np.arange(len(obs_keys))
    w = 0.24
    b_dop = [r[k]["code_over_noise_dop_bundle"] for k, _, _ in obs_keys]
    c_dop = [r[k]["code_over_noise_dop_coherent"] for k, _, _ in obs_keys]
    nr_nd = [
        d["total"]["NOISE_RKN"][k][0] / max(d["total"]["NOISE_DOP"][k][0], 1e-30)
        for k, _, _ in obs_keys
    ]
    b1 = ax.bar(bx - w, b_dop, width=w, color=C_D76, label=r"Total CODE / NOISE$_{\rm DOP}$ (bundle)")
    b2 = ax.bar(bx, c_dop, width=w, color=C_ORG, label=r"Total CODE / NOISE$_{\rm DOP}$ (coherent)")
    b3 = ax.bar(bx + w, nr_nd, width=w, color=C_GRN, label=r"Total NOISE$_{\rm RKN}$ / NOISE$_{\rm DOP}$")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.03,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=10.5,
            )
    ax.axhline(1.0, color="0.3", linestyle=":", linewidth=1.3)
    ax.set_xticks(bx, [lbl for _, lbl, _ in obs_keys])
    ax.set_ylabel(r"Library-total $L_1$ ratio", fontsize=13)
    ax.set_ylim(0, 2.05)
    ax.set_title(r"(b) Total observable parity \& noise (8,640 dithers)", fontsize=14)
    ax.legend(fontsize=9.8, loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel (c): Accepted-dither median & p99 |dE/E0| per shell + retries
    ax = axes[1, 0]
    tot_ret_dop = sum(run_stats[("dop853_new", f"{f}_E{e:02d}")]["retries"] for f in ("orblib", "orblibbox") for e in SHELLS)
    tot_ret_rkn = sum(run_stats[("dprkn8", f"{f}_E{e:02d}")]["retries"] for f in ("orblib", "orblibbox") for e in SHELLS)
    for fam, flbl, mk in [("orblib", "Tube", "o"), ("orblibbox", "Box", "s")]:
        dop_med = [run_stats[("dop853_new", f"{fam}_E{e:02d}")]["dE_abs_med"] for e in SHELLS]
        rkn_med = [run_stats[("dprkn8", f"{fam}_E{e:02d}")]["dE_abs_med"] for e in SHELLS]
        dop_p99 = [run_stats[("dop853_new", f"{fam}_E{e:02d}")]["dE_abs_p99"] for e in SHELLS]
        rkn_p99 = [run_stats[("dprkn8", f"{fam}_E{e:02d}")]["dE_abs_p99"] for e in SHELLS]
        ls = "-" if fam == "orblib" else "--"
        ax.semilogy(x, dop_med, color=C_DOP, linestyle=ls, marker=mk, markersize=6, label=f"DOP853 {flbl} med")
        ax.semilogy(x, rkn_med, color=C_D76, linestyle=ls, marker=mk, markersize=6, label=f"DPRKN8 {flbl} med")
        ax.semilogy(x, dop_p99, color=C_DOP, linestyle=ls, alpha=0.32, linewidth=1.1)
        ax.semilogy(x, rkn_p99, color=C_D76, linestyle=ls, alpha=0.32, linewidth=1.1)
    ax.axhline(1e-2, color=C_RED, linestyle=":", linewidth=1.3, label="1\\% energy gate")
    ax.text(
        0.03,
        0.06,
        f"Retries (8,640 dithers): DOP853 = {tot_ret_dop}, DPRKN8 = {tot_ret_rkn}",
        transform=ax.transAxes,
        fontsize=10.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "0.6", "alpha": 0.92},
    )
    ax.set_xticks(x, xlbl)
    ax.set_xlabel("Energy shell", fontsize=13)
    ax.set_ylabel(r"Accepted $|\Delta E / E_0|$ (med / p99)", fontsize=13)
    ax.set_ylim(2.5e-7, 2.5e-2)
    ax.set_title(r"(c) Per-shell energy conservation (540 dithers/shell)", fontsize=14)
    ax.legend(ncol=2, fontsize=9.2, loc="lower left", bbox_to_anchor=(0.0, 0.16), frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.25)

    # Panel (d): Per-shell nfcn reduction (DOP853 / DPRKN8) + E15 force vs sampling split
    ax = axes[1, 1]
    for fam, flbl, mk, col in [("orblib", "Tube", "o", C_D76), ("orblibbox", "Box", "s", C_RED)]:
        nf_rat = [
            run_stats[("dop853_new", f"{fam}_E{e:02d}")]["nfcn"]
            / max(run_stats[("dprkn8", f"{fam}_E{e:02d}")]["nfcn"], 1)
            for e in SHELLS
        ]
        cpu_rat = [
            run_stats[("dop853_new", f"{fam}_E{e:02d}")]["cpu_s"]
            / max(run_stats[("dprkn8", f"{fam}_E{e:02d}")]["cpu_s"], 1e-6)
            for e in SHELLS
        ]
        ax.plot(x, nf_rat, color=col, linestyle="-", marker=mk, markersize=6.5, linewidth=2.0, label=f"{flbl} $n_{{\\rm fcn}}$ ratio")
        ax.plot(x, cpu_rat, color=col, linestyle="--", marker=mk, markersize=5.0, alpha=0.65, label=f"{flbl} single-core CPU ratio")
    ax.axhline(1.0, color="0.3", linestyle=":", linewidth=1.2)
    # Extract E15 box force/sampling split
    b_dop_500 = sp["orblibbox"]["dop853"]["500"]["cpu_s"]
    b_dop_50k = sp["orblibbox"]["dop853"]["50000"]["cpu_s"]
    b_rkn_500 = sp["orblibbox"]["dprkn8"]["500"]["cpu_s"]
    b_rkn_50k = sp["orblibbox"]["dprkn8"]["50000"]["cpu_s"]
    f_samp_dop = 100.0 * max(b_dop_50k - b_dop_500, 0.0) / b_dop_50k
    f_samp_rkn = 100.0 * max(b_rkn_50k - b_rkn_500, 0.0) / b_rkn_50k
    ax.text(
        0.03,
        0.04,
        f"E15 Box ABBA split (samp 500 vs 50k): samp+hist = {f_samp_dop:.1f}\\% (DOP), {f_samp_rkn:.1f}\\% (RKN)\n"
        f"Pure ODE (500): {b_dop_500:.1f}s vs {b_rkn_500:.1f}s ({b_dop_500/b_rkn_500:.2f}$\\times$) | "
        f"Full (50k): {b_dop_50k:.1f}s vs {b_rkn_50k:.1f}s ({b_dop_50k/b_rkn_50k:.2f}$\\times$)",
        transform=ax.transAxes,
        fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "0.6", "alpha": 0.92},
    )
    ax.set_xticks(x, xlbl)
    ax.set_xlabel("Energy shell", fontsize=13)
    ax.set_ylabel(r"Ratio (DOP853 / DPRKN8)", fontsize=13)
    ax.set_ylim(0.50, 2.15)
    ax.set_title(r"(d) Per-shell $n_{\rm fcn}$ reduction and CPU speedup", fontsize=14)
    ax.legend(ncol=2, fontsize=9.5, loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        r"Test 2c: Phase-locked T1x on 012\_002 (8 shells $\times$ 2 families $\times$ 20 bundles = 8,640 dithers; "
        r"DOP853 vs 0de7c1c = 0.00)",
        fontsize=14,
    )
    for ext in ("png", "pdf"):
        out = FIGS / f"fig04_t1x_observables.{ext}"
        fig.savefig(out, dpi=180)
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
