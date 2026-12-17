#!/usr/bin/env python3
"""Figure 05: Round 3 Fused SIMT8 + AVX-512 bin_orbit + OpenMP ip_setup_grid E2E summary."""
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RES = Path("/Users/pesmith/research/veldist/experiments/fitstat/perf_scan/results")
FIGS = Path("/Users/pesmith/research/veldist/experiments/fitstat/perf_scan/figs")
FIGS.mkdir(parents=True, exist_ok=True)

r3 = json.loads((RES / "r3_fused_e2e.json").read_text())

shells = ["tub_E05", "tub_E15", "tub_E25", "box_E05", "box_E15", "box_E25"]
slabels = [r"Tub $E_{05}$", r"Tub $E_{15}$", r"Tub $E_{25}$",
           r"Box $E_{05}$", r"Box $E_{15}$", r"Box $E_{25}$"]
variants = [
    ("dop853_prod_5ds", r"DOP853 (prod)", "#7f7f7f"),
    ("dprkn8_fort_5ds", r"DPRKN8 (Fortran)", "#1f77b4"),
    ("r3_fused_d76_5ds", r"R3 Fused (Dense76)", "#ff7f0e"),
    ("r3_fused_f76_5ds", r"R3 Fused (FREE76)", "#2ca02c"),
    ("r3_fused_f76_4ds", r"R3 Fused (4-ds Pack v2)", "#d62728"),
]

by = {}
for row in r3["bench"]:
    by.setdefault((row["shell"], row["variant"]), []).append(row["cpu_s"])

means = {v: [statistics.mean(by[(s, v)]) for s in shells] for v, _, _ in variants}
tots = {v: sum(means[v]) for v, _, _ in variants}

fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.2))
fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.19, wspace=0.28)

# ---- Panel (a): 6-shell E2E CPU time ----
ax = axes[0]
x = np.arange(len(shells))
w = 0.165
for idx, (vkey, vlab, col) in enumerate(variants):
    offs = (idx - 2) * w
    vals = means[vkey]
    ax.bar(x + offs, vals, width=w, color=col, edgecolor="black", linewidth=0.5, label=vlab)

for i, s in enumerate(shells):
    best5 = min(means["r3_fused_d76_5ds"][i], means["r3_fused_f76_5ds"][i])
    sp = means["dop853_prod_5ds"][i] / best5
    top_y = max(means["dop853_prod_5ds"][i], means["dprkn8_fort_5ds"][i])
    ax.text(i, top_y + 0.65, rf"$\mathbf{{{sp:.2f}\times}}$", ha="center", va="bottom",
            fontsize=11, color="#1b5e20")

ax.set_xticks(x)
ax.set_xticklabels(slabels, fontsize=11, rotation=18)
ax.set_ylabel(r"End-to-End CPU Time (s)", fontsize=13)
ax.set_title(r"(a) Full \texttt{orblib\_new\_mirror} E2E (270 dithers)", fontsize=13.5, pad=10)
ax.set_ylim(0, 24.5)
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=9.5, loc="upper left", frameon=True)

# ---- Panel (b): 6-Shell Aggregate Speedup + OpenMP Grid Build ----
ax = axes[1]
stages = [
    r"DOP853\\(prod)",
    r"DPRKN8\\(Fortran)",
    r"R3 Fused\\(Dense76)",
    r"R3 Fused\\(FREE76)",
    r"R3 Fused\\(4-ds v2)",
    r"Grid Setup\\(16t OMP)",
]
base_tot = tots["dop853_prod_5ds"]
omp = r3["omp_grid"]
speedups = [
    1.0,
    base_tot / tots["dprkn8_fort_5ds"],
    base_tot / tots["r3_fused_d76_5ds"],
    base_tot / tots["r3_fused_f76_5ds"],
    base_tot / tots["r3_fused_f76_4ds"],
    omp["t1"]["wall_s"] / omp["t16"]["wall_s"],
]
cols = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
xp = np.arange(len(stages))
bars = ax.bar(xp, speedups, width=0.62, color=cols, edgecolor="black", linewidth=0.6)
ax.axvline(4.5, color="black", linestyle="--", linewidth=1.0, alpha=0.6)
for b, sp in zip(bars, speedups):
    ax.text(b.get_x() + b.get_width() / 2, sp + 0.25, rf"${sp:.2f}\times$",
            ha="center", va="bottom", fontsize=11.5)
ax.text(5.0, 9.2, r"SHA-256\\identical\\($39.7\to 3.35\,$s)",
        ha="center", va="top", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f3e5f5", ec="#9467bd", lw=0.8))
ax.set_xticks(xp)
ax.set_xticklabels(stages, fontsize=10)
ax.set_ylabel(r"Speedup vs Production Baseline ($\times$)", fontsize=13)
ax.set_title(r"(b) 6-Shell Total CPU \& OpenMP Grid Setup", fontsize=13.5, pad=10)
ax.set_ylim(0, 13.6)
ax.grid(axis="y", alpha=0.3)

# ---- Panel (c): End-to-End Observable Parity (PM Hist Rel L2) ----
ax = axes[2]
par_by = {p["shell"]: p for p in r3["parity"]}
y_dop = [par_by[s]["fort_vs_dop_pm"]["rel_l2"] for s in shells]
y_f76 = [par_by[s]["f76_vs_fort_pm"]["rel_l2"] for s in shells]
y_d76 = [par_by[s]["d76_vs_fort_pm"]["rel_l2"] for s in shells]
y_los = [par_by[s]["f76_vs_fort_losvd"]["rel_l2"] for s in shells]

ax.plot(x, y_dop, "o-", color="#7f7f7f", linewidth=2.0, markersize=7,
        label=r"DPRKN8 Fort vs DOP853 (PM)")
ax.plot(x, y_d76, "s--", color="#ff7f0e", linewidth=1.8, markersize=7,
        label=r"R3 Dense76 vs Fort (PM)")
ax.plot(x, y_f76, "^:", color="#2ca02c", linewidth=2.0, markersize=7,
        label=r"R3 FREE76 vs Fort (PM)")
ax.plot(x, y_los, "d-", color="#1f77b4", linewidth=1.6, markersize=6,
        label=r"R3 FREE76 vs Fort (LOSVD)")

ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(slabels, fontsize=11, rotation=18)
ax.set_ylabel(r"Relative $L_2$ Histogram Difference", fontsize=13)
ax.set_title(r"(c) End-to-End Observable Parity Proof", fontsize=13.5, pad=10)
ax.set_ylim(1e-5, 8e-1)
ax.grid(True, which="both", alpha=0.25)
ax.legend(fontsize=9.5, loc="upper left", frameon=True)
ax.annotate(r"Chaotic box\\divergence\\($<$\,DOP853 floor)",
            xy=(4, y_f76[4]), xytext=(3.65, 2.8e-4),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
            fontsize=9.5, ha="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.4", lw=0.7))

fig.suptitle(
    r"Round 3 Fused C++20/AVX-512 Engine + OpenMP Grid Setup: "
    r"$3.03\times$–$4.15\times$ Full E2E Speedup with Verified Observable Parity",
    fontsize=15.5, y=0.96,
)
out = FIGS / "fig05_r3_fused_e2e_waterfall.png"
fig.savefig(out, dpi=180)
print(f"SAVED -> {out}")
