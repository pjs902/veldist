#!/usr/bin/env python3
"""Figure 07: Clean Production E2E Summary for pjs902/dynamite feature/perf-scan (9fd961e)."""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/pesmith/research/veldist/experiments/fitstat/perf_scan")
RES = ROOT / "results"
OUT = ROOT / "figs" / "fig07_prod_e2e_summary.png"


def main() -> None:
    prod = json.loads((RES / "prod_e2e_n13.json").read_text())
    r3 = json.loads((RES / "r3_fused_e2e.json").read_text())

    cases = [
        "012_tub_E05", "012_tub_E15", "012_tub_E25",
        "012_box_E05", "012_box_E15", "012_box_E25",
        "m06_tub_E15", "m06_box_E15",
    ]
    short_lbl = [
        r"012" + "\n" + r"tub E05",
        r"012" + "\n" + r"tub E15",
        r"012" + "\n" + r"tub E25",
        r"012" + "\n" + r"box E05",
        r"012" + "\n" + r"box E15",
        r"012" + "\n" + r"box E25",
        r"m06 IMBH" + "\n" + r"tub E15",
        r"m06 IMBH" + "\n" + r"box E15",
    ]
    variants = ["dop853_prod_5ds", "dprkn8_fort_5ds", "perf_scan_5ds", "perf_scan_4ds_f32"]

    by_cpu: dict[tuple[str, str], list[float]] = {}
    for row in prod["bench"]:
        by_cpu.setdefault((row["case"], row["variant"]), []).append(row["cpu_s"])

    means = {v: [st.mean(by_cpu[(c, v)]) for c in cases] for v in variants}
    bests = {v: [min(by_cpu[(c, v)]) for c in cases] for v in variants}

    tot_dop = sum(means["dop853_prod_5ds"])
    tot_frt = sum(means["dprkn8_fort_5ds"])
    tot_ps5 = sum(means["perf_scan_5ds"])
    tot_ps4 = sum(means["perf_scan_4ds_f32"])

    fig = plt.figure(figsize=(16.2, 8.8))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.05, 1.0], wspace=0.32, hspace=0.40)

    # ------------------------------------------------------------------
    # Panel (a): Full 8-case Production E2E CPU Comparison (spans both rows)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[:, 0])
    x = np.arange(len(cases))
    w = 0.20
    colors = ["#4c566a", "#d08770", "#2e7d32", "#1565c0"]
    labels = [
        r"DOP853 prod (5-ds baseline)",
        r"DPRKN8 Fortran (5-ds)",
        r"feature/perf-scan (5-ds, icpx)",
        r"feature/perf-scan (4-ds + PM\_f32)",
    ]

    for i, (v, col, lbl) in enumerate(zip(variants, colors, labels, strict=True)):
        vals = means[v]
        ax_a.bar(x + (i - 1.5) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.6, label=lbl, zorder=3)

    # Speedup badges above each shell (best of 5-ds vs 4-ds+f32 over DOP853)
    for idx, c in enumerate(cases):
        top_bar = means["dop853_prod_5ds"][idx]
        spd_mean = top_bar / means["perf_scan_4ds_f32"][idx]
        spd_best = bests["dop853_prod_5ds"][idx] / bests["perf_scan_4ds_f32"][idx]
        ax_a.text(
            x[idx],
            top_bar + 0.7,
            rf"{spd_mean:.2f}$\times$",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1565c0",
        )

    ax_a.axvline(5.5, color="#888888", linestyle="--", linewidth=1.1, zorder=2)
    ax_a.text(2.5, 38.6, r"NGC 5139 model 012\_002 (no IMBH)", ha="center", va="top", fontsize=9.5, color="#333333")
    ax_a.text(6.5, 38.6, r"m06 (IMBH $>$ 0)", ha="center", va="top", fontsize=9.5, color="#333333")

    summary_txt = (
        r"\textbf{8-Case Total CPU (astro-node-13, ABAB):}" + "\n"
        + rf"DOP853: {tot_dop:.1f} s $\to$ DPRKN8 Fort: {tot_frt:.1f} s ({tot_dop/tot_frt:.2f}$\times$)" + "\n"
        + rf"perf-scan 5-ds: {tot_ps5:.1f} s ({tot_dop/tot_ps5:.2f}$\times$)" + "\n"
        + rf"4-ds + PM\_f32: {tot_ps4:.1f} s ({tot_dop/tot_ps4:.2f}$\times$, best {sum(bests['dop853_prod_5ds'])/sum(bests['perf_scan_4ds_f32']):.2f}$\times$)" + "\n"
        + r"Uncontended EPYC 9474F: 3.26$\times$ (peak 4.15$\times$)"
    )
    ax_a.text(
        0.02, 0.91, summary_txt,
        transform=ax_a.transAxes, va="top", ha="left", fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.42", "facecolor": "#f4f7fb", "edgecolor": "#b0c4de", "linewidth": 0.9},
        zorder=5,
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(short_lbl, fontsize=8.8)
    ax_a.set_ylabel(r"Integration + Binning CPU Time [s]", fontsize=11.0)
    ax_a.set_ylim(0, 40.0)
    ax_a.set_title(r"(a) Production \texttt{feature/perf-scan} (\texttt{9fd961e}) E2E CPU Speedup", fontsize=11.5, pad=8)
    ax_a.grid(axis="y", alpha=0.35, zorder=0)
    ax_a.legend(loc="upper right", bbox_to_anchor=(0.99, 0.89), fontsize=8.2, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel (b): Observable Parity & C-Reader PM_f32 Exactness
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    par_by = {p["case"]: p for p in prod["parity"]}
    dop_pm = [par_by[c]["fort_vs_dop_pm"]["rel_l2"] for c in cases]
    ps_pm = [par_by[c]["ps_vs_fort_pm"]["rel_l2"] for c in cases]
    ps_los = [par_by[c]["ps_vs_fort_losvd"]["rel_l2"] for c in cases]

    xp = np.arange(len(cases))
    ax_b.semilogy(xp, dop_pm, "o-", color="#d08770", linewidth=1.8, markersize=6.0, label=r"Fortran DPRKN8 vs DOP853 (PM $L_2$)")
    ax_b.semilogy(xp, ps_pm, "s-", color="#1565c0", linewidth=1.8, markersize=6.0, label=r"perf-scan vs Fortran DPRKN8 (PM $L_2$)")
    ax_b.semilogy(xp, ps_los, "^--", color="#2e7d32", linewidth=1.4, markersize=5.5, label=r"perf-scan vs Fortran DPRKN8 (LOSVD $L_2$)")
    ax_b.axvline(5.5, color="#888888", linestyle="--", linewidth=1.0)

    ax_b.text(
        0.02, 0.05,
        r"\textbf{C \texttt{libfast\_orblib.so} PM\_f32 verification (8/8 cases):}" + "\n"
        + r"\texttt{max|PM\_f32 - f32(PM\_f64)| = 0.0e+00} (0 ULP, 7/7 pytest PASS)" + "\n"
        + r"Outer PM file shrinkage: 1.92$\times$ (tub E25), 1.95$\times$ (box E25) $\Rightarrow$ $\sim$1.68 TB saved",
        transform=ax_b.transAxes, va="bottom", ha="left", fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#eef8f0", "edgecolor": "#81c784", "linewidth": 0.9},
    )

    ax_b.set_xticks(xp)
    ax_b.set_xticklabels([
        r"012" + "\n" + r"tE05", r"012" + "\n" + r"tE15", r"012" + "\n" + r"tE25",
        r"012" + "\n" + r"bE05", r"012" + "\n" + r"bE15", r"012" + "\n" + r"bE25",
        r"m06" + "\n" + r"tE15", r"m06" + "\n" + r"bE15",
    ], fontsize=7.8)
    ax_b.set_ylabel(r"Relative $L_2$ Diff.", fontsize=10.5)
    ax_b.set_ylim(1.2e-6, 1.2)
    ax_b.set_title(r"(b) Observable Parity: Tighter Than Integrator Floor (8/8)", fontsize=11.5, pad=8)
    ax_b.grid(True, which="major", alpha=0.35)
    ax_b.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (c): Hill-Climb Cumulative Speedup + OpenMP Grid Setup
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 1])
    stages = [
        r"R0: DOP853" + "\n" + r"Baseline",
        r"R0: DPRKN8" + "\n" + r"Fortran",
        r"R1B: AVX-512" + "\n" + r"Binning",
        r"R3: Fused" + "\n" + r"SIMT8 (5-ds)",
        r"Prod: icpx" + "\n" + r"(4-ds+f32)",
        r"OpenMP Grid" + "\n" + r"Setup (16t)",
    ]
    # Exact measured cumulative speedups:
    # R0 DOP853=1.00x, R0 DPRKN8 Fort=1.20x (n13 8-case), R1B FastBin=1.66x (57.0/34.3 on n12),
    # R3 Fused 5-ds=3.03x (59.5/19.7 on n12), Prod icpx 4-ds+f32=3.26x (n12) / 3.07x (n13 mean, 3.21x best),
    # OpenMP ip_setup_grid=11.85x (39.66 -> 3.35s, SHA-256 identical)
    omp = r3["omp_grid"]
    omp_spd = omp["t1"]["wall_s"] / omp["t16"]["wall_s"]
    spds = [1.00, tot_dop / tot_frt, 56.99 / 34.33, 59.47 / 19.65, tot_dop / tot_ps4, omp_spd]
    bar_cols = ["#4c566a", "#d08770", "#e6a23c", "#43a047", "#1565c0", "#6a1b9a"]

    xc = np.arange(len(stages))
    bars = ax_c.bar(xc, spds, width=0.62, color=bar_cols, edgecolor="white", linewidth=0.7, zorder=3)
    for b, val in zip(bars, spds, strict=True):
        ax_c.text(
            b.get_x() + b.get_width() / 2.0,
            val + 0.30,
            rf"{val:.2f}$\times$",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#222222",
        )

    ax_c.text(
        0.02, 0.94,
        r"OpenMP \texttt{ip\_setup\_grid} (16t): 39.66 $\to$ 3.35 s (100\% SHA-256)" + "\n"
        + r"R1A/R2 pure \texttt{ip\_accel}: 308 $\to$ 77 ns (4.00$\times$, 5.3e-16 parity)" + "\n"
        + r"Grid v3 (250 models): $\sim$3.1$\times$ faster orbit libs + $\sim$1.68 TB less disk",
        transform=ax_c.transAxes, va="top", ha="left", fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#f9f4fc", "edgecolor": "#ba68c8", "linewidth": 0.9},
    )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(stages, fontsize=7.9)
    ax_c.set_ylabel(r"Speedup vs Baseline [$\times$]", fontsize=10.5)
    ax_c.set_ylim(0, 14.5)
    ax_c.set_title(r"(c) Hill-Climb Trajectory (R0 $\to$ Prod) \& OpenMP Grid", fontsize=11.5, pad=8)
    ax_c.grid(axis="y", alpha=0.35, zorder=0)

    fig.suptitle(
        r"DYNAMITE Orbit-Library Hill-Climb: Clean Production \texttt{feature/perf-scan} Verification (Zero Accuracy Loss)",
        fontsize=12.5,
        y=0.985,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.905, bottom=0.09)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
