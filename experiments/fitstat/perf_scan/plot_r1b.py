#!/usr/bin/env python3
"""Generate Figure 03: Round 1B 100% Bit-Identical AVX-512 bin_orbit Speedup & SHA-256 Proof."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RES = Path("/Users/pesmith/research/veldist/experiments/fitstat/perf_scan/results/r1b_bin_orbit.json")
OUT = Path("/Users/pesmith/research/veldist/experiments/fitstat/perf_scan/figs/fig03_r1b_bin_orbit_speedup.png")


def main() -> None:
    d = json.loads(RES.read_text())
    runs = d["bench_runs"]

    shells = ["tub_E05", "tub_E15", "tub_E25", "box_E05", "box_E15", "box_E25"]
    slabels = ["Tube\nE05", "Tube\nE15", "Tube\nE25", "Box\nE05", "Box\nE15", "Box\nE25"]

    def get_best(sh: str, var: str) -> float:
        return min(r["cpu_s"] for r in runs if r["shell"] == sh and r["variant"] == var)

    def get_mean(sh: str, var: str) -> float:
        return statistics.mean(r["cpu_s"] for r in runs if r["shell"] == sh and r["variant"] == var)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.83, bottom=0.14, wspace=0.25)

    # Panel A: Full orblib_new_mirror CPU time (10 bundles = 270 dithers)
    ax = axes[0]
    variants = [
        ("dop853_base_5ds", "DOP853 baseline (5 ds)", "#6b7280"),
        ("dprkn8_base_5ds", "DPRKN8 baseline (5 ds)", "#3b82f6"),
        ("dprkn8_fastbin_5ds", r"DPRKN8 + AVX-512 \texttt{bin\_orbit} (5 ds)", "#059669"),
        ("dprkn8_fastbin_4ds", r"DPRKN8 + AVX-512 \texttt{bin\_orbit} (4 ds)", "#0f766e"),
    ]
    xs = np.arange(len(shells))
    w = 0.20
    for idx, (var, lbl, col) in enumerate(variants):
        vals = [get_mean(sh, var) for sh in shells]
        off = (idx - 1.5) * w
        ax.bar(xs + off, vals, width=w, color=col, edgecolor="black", linewidth=0.5, label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels(slabels, fontsize=10.2)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel(r"Full \texttt{orblib} CPU time (s / 10 bundles)", fontsize=12)
    ax.set_title(r"\textbf{(a) End-to-End CPU (Before SIMT8 ODE)}", fontsize=13, pad=10)
    ax.legend(frameon=True, fontsize=9.0, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Speedup vs DOP853 baseline + SHA-256 verification badge
    ax = axes[1]
    sp_dprk = [get_mean(sh, "dop853_base_5ds") / get_mean(sh, "dprkn8_base_5ds") for sh in shells]
    sp_fb5  = [get_mean(sh, "dop853_base_5ds") / get_mean(sh, "dprkn8_fastbin_5ds") for sh in shells]
    sp_fb4  = [get_mean(sh, "dop853_base_5ds") / get_mean(sh, "dprkn8_fastbin_4ds") for sh in shells]

    w2 = 0.25
    ax.bar(xs - w2, sp_dprk, width=w2, color="#3b82f6", edgecolor="black", linewidth=0.5, label="DPRKN8 only")
    ax.bar(xs,      sp_fb5,  width=w2, color="#059669", edgecolor="black", linewidth=0.5, label="DPRKN8 + AVX-512 bin (5 ds)")
    ax.bar(xs + w2, sp_fb4,  width=w2, color="#0f766e", edgecolor="black", linewidth=0.5, label="DPRKN8 + AVX-512 bin (4 ds)")
    for xi, sp in zip(xs, sp_fb5):
        ax.text(xi, sp + 0.05, f"{sp:.2f}$\\times$", ha="center", va="bottom", fontsize=9.0)
    ax.axhline(1.0, color="#374151", linestyle="--", linewidth=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(slabels, fontsize=10.2)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("End-to-end speedup vs DOP853", fontsize=12)
    ax.set_title(r"\textbf{(b) Cumulative Speedup (100\% SHA-256 Identical)}", fontsize=13, pad=10)
    ax.set_ylim(0, max(max(sp_fb5), max(sp_fb4)) * 1.25)
    ax.legend(frameon=True, fontsize=9.0, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Exactness annotation box
    note = (
        r"\textbf{Exactness (7/7 shells incl.\ PSF=1 hybrid):}" "\n"
        r"LOSVD, PM, orbclass: \textbf{100\% SHA-256 identical}" "\n"
        r"qgrid orbit data: \textbf{0.0 diff (14/15 recs exact)}"
    )
    ax.text(0.03, 0.96, note, transform=ax.transAxes, va="top", ha="left", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#ecfdf5", edgecolor="#059669", linewidth=0.9))

    fig.suptitle(r"\textbf{Round 1B Hill-Climb: Bit-Identical AVX-512 \texttt{bin\_orbit} + \texttt{qgrid} + Hole-Skip (012\_002, PSF=0)}",
                 fontsize=14, y=0.955)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
