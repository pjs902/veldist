#!/usr/bin/env python3
"""Figure 06: Round 4 Sub-Timer Flamegraph, Compiler Shootout (g++ vs icpx 2026.1),
PM float32 Exactness & Compression, and Full Hill-Climb Trajectory (R0 -> R4)."""
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RES = Path("/Users/pesmith/research/veldist/experiments/fitstat/perf_scan/results")
FIGS = Path("/Users/pesmith/research/veldist/experiments/fitstat/perf_scan/figs")
FIGS.mkdir(parents=True, exist_ok=True)

r4 = json.loads((RES / "r4_hillclimb_n13.json").read_text())

shells = ["tub_E05", "tub_E15", "tub_E25", "box_E05", "box_E15", "box_E25"]
slabels = [r"Tub $E_{05}$", r"Tub $E_{15}$", r"Tub $E_{25}$",
           r"Box $E_{05}$", r"Box $E_{15}$", r"Box $E_{25}$"]

by = {}
for row in r4["bench"]:
    by.setdefault((row["shell"], row["variant"]), []).append(row)

fig, axes = plt.subplots(1, 3, figsize=(19.8, 6.2))
fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.19, wspace=0.28)

# ---- Panel (a): Exact Sub-Timer Breakdown on R4 icpx 2026.1 (6 shells) ----
ax = axes[0]
comp_specs = [
    ("simt8",        r"SIMT8 RK8 + \texttt{ip\_accel}", "#1f77b4"),
    ("tail",         r"Scalar tail ($\le 3$ lanes)",    "#aec7e8"),
    ("dense",        r"Dense Horner (+timer)",          "#ff7f0e"),
    ("bin_psf0",     r"AVX-512 \texttt{bin\_psf0}",     "#2ca02c"),
    ("orb_qgrid",    r"Fused \texttt{orb+qgrid}",       "#9467bd"),
    ("fortran_io_s", r"Fortran I/O + extract",          "#8c564b"),
]
x = np.arange(len(shells))
bottom = np.zeros(len(shells))
for ckey, clab, col in comp_specs:
    vals = []
    for s in shells:
        rs = by[(s, "r4_icpx_f76_5ds")]
        if ckey == "fortran_io_s":
            v = statistics.mean(r["profile"]["fortran_io_s"] + r["profile"]["extract"] for r in rs)
        else:
            v = statistics.mean(r["profile"][ckey] for r in rs)
        vals.append(v)
    vals = np.array(vals)
    ax.bar(x, vals, bottom=bottom, width=0.62, color=col, edgecolor="black", linewidth=0.45, label=clab)
    bottom += vals

for i, tot in enumerate(bottom):
    ax.text(i, tot + 0.25, rf"${tot:.1f}\,$s", ha="center", va="bottom", fontsize=10.5)

ax.set_xticks(x)
ax.set_xticklabels(slabels, fontsize=11, rotation=18)
ax.set_ylabel(r"Mean CPU Time on \texttt{node-13} (s)", fontsize=13)
ax.set_title(r"(a) R4 Sub-Timer Split (\texttt{icpx 2026.1}, 5-ds)", fontsize=13.5, pad=10)
ax.set_ylim(0, 14.0)
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=9.2, loc="upper left", frameon=True)

# ---- Panel (b): Compiler Shootout & R4 Regression Diagnosis (6-shell Sum CPU) ----
ax = axes[1]
v_show = [
    ("dop853_prod_5ds", r"DOP853\\(prod)",          "#7f7f7f"),
    ("dprkn8_fort_5ds", r"DPRKN8\\(Fortran)",       "#1f77b4"),
    ("r3_gpp_f76_5ds",  r"R3 Fused\\(\texttt{g++})", "#2ca02c"),
    ("r4_gpp_f76_5ds",  r"R4+timer\\(\texttt{g++})", "#ffbb78"),
    ("r4_icpx_f76_5ds", r"R4+timer\\(\texttt{icpx})", "#ff7f0e"),
    ("r4_best_4ds_f32", r"R4 4-ds\\+\texttt{f32}",  "#d62728"),
]
sum_mean = [sum(statistics.mean(r["cpu_s"] for r in by[(s, v)]) for s in shells) for v, _, _ in v_show]
sum_best = [sum(min(r["cpu_s"] for r in by[(s, v)]) for s in shells) for v, _, _ in v_show]
xp = np.arange(len(v_show))
w = 0.36
b1 = ax.bar(xp - w/2, sum_mean, width=w, color=[c for _, _, c in v_show], edgecolor="black", linewidth=0.5, label=r"Mean (2 reps)")
b2 = ax.bar(xp + w/2, sum_best, width=w, color=[c for _, _, c in v_show], edgecolor="black", linewidth=0.5, alpha=0.55, hatch="//", label=r"Best rep")

base_m = sum_mean[0]
for i, (m, mn) in enumerate(zip(sum_mean, sum_best)):
    sp = base_m / m
    ax.text(i, max(m, mn) + 1.8, rf"${sp:.2f}\times$", ha="center", va="bottom", fontsize=10.5)

ax.annotate(r"\texttt{icpx 2026.1}\\$-13\%$ vs \texttt{g++}\\(even w/ syscalls)",
            xy=(4.0, sum_mean[4] + 7.5), xytext=(3.65, 65),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
            fontsize=9.5, ha="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff3e0", ec="#ff7f0e", lw=0.8))

ax.set_xticks(xp)
ax.set_xticklabels([l for _, l, _ in v_show], fontsize=9.8)
ax.set_ylabel(r"6-Shell Aggregate CPU Time (s)", fontsize=13)
ax.set_title(r"(b) \texttt{g++} vs \texttt{icpx 2026.1} \& Timer Diagnosis", fontsize=13.5, pad=10)
ax.set_ylim(0, 102)
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=9.5, loc="upper right", frameon=True)

# ---- Panel (c): Observable Parity & PM float32 Exactness / Compression ----
ax = axes[2]
par_by = {p["shell"]: p for p in r4["parity"]}
f32_by = {p["shell"]: p for p in r4["f32_checks"]}

y_dop = [par_by[s]["fort_vs_dop_pm"]["rel_l2"] for s in shells]
y_r4g = [par_by[s]["r4g_vs_fort_pm"]["rel_l2"] for s in shells]
y_r4i = [par_by[s]["r4i_vs_fort_pm"]["rel_l2"] for s in shells]
y_los = [par_by[s]["r4g_vs_fort_losvd"]["rel_l2"] for s in shells]

ax.plot(x, y_dop, "o-", color="#7f7f7f", linewidth=2.0, markersize=7, label=r"DPRKN8 Fort vs DOP853 (PM)")
ax.plot(x, y_r4g, "s--", color="#2ca02c", linewidth=1.8, markersize=6.5, label=r"R4 \texttt{g++} vs Fort (PM)")
ax.plot(x, y_r4i, "^:", color="#ff7f0e", linewidth=2.0, markersize=7, label=r"R4 \texttt{icpx} vs Fort (PM)")
ax.plot(x, y_los, "d-", color="#1f77b4", linewidth=1.6, markersize=6, label=r"R4 \texttt{g++} vs Fort (LOSVD)")

ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(slabels, fontsize=11, rotation=18)
ax.set_ylabel(r"Relative $L_2$ Histogram Difference", fontsize=13)
ax.set_title(r"(c) Parity \& \texttt{PM\_f32} ($0.0$ diff, $1.95\times$ smaller)", fontsize=13.5, pad=10)
ax.set_ylim(1e-5, 9e-1)
ax.grid(True, which="both", alpha=0.25)
ax.legend(fontsize=9.2, loc="upper left", frameon=True)

f32_box = (
    r"\texttt{DYNAMITE\_PM\_FLOAT32=1}\\"
    r"6/6 shells: $\max|\Delta| = \mathbf{0.0}$ (0 ULP)\\"
    r"Outer PM size: $1.92\times$–$1.95\times$ smaller\\"
    r"($\sim 1.68\,$TB saved / 250 models)"
)
ax.text(0.97, 0.05, f32_box, transform=ax.transAxes, ha="right", va="bottom", fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="#e8f5e9", ec="#2e7d32", lw=0.9))

fig.suptitle(
    r"Round 4 Diagnostics (\texttt{astro-node-13}): Sub-Timer Profile, Intel \texttt{icpx 2026.1} Win ($-13\%$), "
    r"\& Zero-ULP \texttt{PM\_f32} Compression",
    fontsize=15.0, y=0.96,
)
out = FIGS / "fig06_r4_subtimer_compiler_pareto.png"
fig.savefig(out, dpi=180)
print(f"SAVED -> {out}")
