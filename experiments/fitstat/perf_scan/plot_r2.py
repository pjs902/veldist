#!/usr/bin/env python3
"""Generate Figure 04: Round 2 AoSoA Layout D (AVX-512 512-bit) & RKN6/8/12 Work-Precision Shootout."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LOG = Path("/Users/pesmith/research/veldist/experiments/fitstat/perf_scan/results/perf_r2_n12.log")
R1A = Path("/Users/pesmith/research/veldist/experiments/fitstat/perf_scan/results/r1a_force_ode.json")
OUT = Path("/Users/pesmith/research/veldist/experiments/fitstat/perf_scan/figs/fig04_r2_layout_rkn_shootout.png")


def main() -> None:
    import json
    txt = LOG.read_text()
    r1a = json.loads(R1A.read_text())

    # Parse Round 2 force timings
    lnames = {0: "C", 1: "D", 2: "D_pf", 3: "D_r"}
    f_ns = {}
    f_par = {}
    for m in re.finditer(r"R2_FORCE_PARITY_L(\d):\s*([0-9.Ee+-]+)", txt):
        f_par[lnames[int(m.group(1))]] = float(m.group(2))
    for m in re.finditer(r"R2_FORCE_NS_L(\d):\s*([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", txt):
        vals = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
        f_ns[lnames[int(m.group(1))]] = (min(vals), sorted(vals)[1])

    # Parse Round 2 ODE timings
    ode = []
    pat = re.compile(
        r"R2_ODE\s+(\S+)\s+(\S+)\s+r(\d)\s+s=\s*([0-9.]+)\s+nfcn=\s*(\d+)\s+nstep=\s*(\d+)\s+nrej=\s*(\d+)\s+dE_end=\s*([0-9.Ee+-]+)\s+dE_dns=\s*([0-9.Ee+-]+)"
    )
    for m in pat.finditer(txt):
        ode.append({
            "shell": m.group(1), "variant": m.group(2), "rep": int(m.group(3)),
            "sec": float(m.group(4)), "nfcn": int(m.group(5)),
            "dE_end": float(m.group(8)), "dE_dns": float(m.group(9)),
        })

    def get_best(sh: str, var: str) -> float:
        return min(r["sec"] for r in ode if r["shell"] == sh and r["variant"] == var)

    def get_r1a_fort(sh: str) -> float:
        return min(r["sec"] for r in r1a["ode"] if r["shell"] == sh and r["variant"] == "fort_dprkn8_d76")

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.2))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.14, wspace=0.28)

    # Panel A: Force kernel progression Fortran -> R1A C -> R2 D / D_pf / D_r
    ax = axes[0]
    fort_min = r1a["force"]["ns_per_call"]["fort_nfw1"]["min"]
    fort_med = r1a["force"]["ns_per_call"]["fort_nfw1"]["median"]
    items = [
        ("Fortran\nRef", fort_min, fort_med, None, "#6b7280"),
        ("R1A Vec8\nLayout C", f_ns["C"][0], f_ns["C"][1], f_par["C"], "#3b82f6"),
        ("R2 AoSoA\nLayout D", f_ns["D"][0], f_ns["D"][1], f_par["D"], "#10b981"),
        ("R2 AoSoA\nD+Prefetch", f_ns["D_pf"][0], f_ns["D_pf"][1], f_par["D_pf"], "#047857"),
        ("R2 AoSoA\nLayout $D_r$", f_ns["D_r"][0], f_ns["D_r"][1], f_par["D_r"], "#0d9488"),
    ]
    x = np.arange(len(items))
    ax.bar(x, [it[1] for it in items], width=0.58, color=[it[4] for it in items], edgecolor="black", linewidth=0.7, label="Best of 3 ABAB")
    ax.scatter(x, [it[2] for it in items], color="#111827", s=34, zorder=5, label="Median of 3")
    for xi, (_, mn, md, p, _) in zip(x, items):
        sp = fort_min / mn
        lbl = f"{sp:.2f}$\\times$" + (f"\n({p:.1e})" if p is not None else "")
        ax.text(xi, max(mn, md) + 12, lbl, ha="center", va="bottom", fontsize=9.2)
    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in items], fontsize=9.6)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("Force evaluation time (ns / call)", fontsize=12)
    ax.set_title(r"\textbf{(a) AoSoA 512-bit \texttt{ip\_accel} (4.0$\times$)}", fontsize=13, pad=10)
    ax.set_ylim(0, fort_med * 1.26)
    ax.legend(frameon=True, fontsize=9.0, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Speedup vs Fortran DPRKN8 across 6 shells (R1A C vs R2 D/D_pf vs RKN6 vs RKN12)
    ax = axes[1]
    shells = ["tub_E05", "tub_E15", "tub_E25", "box_E05", "box_E15", "box_E25"]
    slabels = ["Tube\nE05", "Tube\nE15", "Tube\nE25", "Box\nE05", "Box\nE15", "Box\nE25"]
    xs = np.arange(len(shells))
    w = 0.19
    bars_spec = [
        ("rkn6_Dpf_1e5", "SIMT8 DPRKN6 (5 stg)", "#f59e0b"),
        ("rkn12_Dpf_1e5", "SIMT8 DPRKN12 (17 stg)", "#ef4444"),
        ("rkn8_C_1e5", "SIMT8 DPRKN8 Lay. C", "#3b82f6"),
        ("rkn8_Dpf_1e5", "SIMT8 DPRKN8 Lay. D+pf", "#047857"),
    ]
    for idx, (var, lbl, col) in enumerate(bars_spec):
        sps = [get_r1a_fort(sh) / get_best(sh, var) for sh in shells]
        off = (idx - 1.5) * w
        ax.bar(xs + off, sps, width=w, color=col, edgecolor="black", linewidth=0.5, label=lbl)
        if var == "rkn8_Dpf_1e5":
            for xi, sp in zip(xs + off, sps):
                ax.text(xi, sp + 0.08, f"{sp:.2f}$\\times$", ha="center", va="bottom", fontsize=8.8)
    ax.axhline(1.0, color="#374151", linestyle="--", linewidth=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(slabels, fontsize=9.8)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("Pure ODE speedup vs Fortran DPRKN8", fontsize=12)
    ax.set_title(r"\textbf{(b) RKN Order \& Layout Speedup}", fontsize=13, pad=10)
    ax.set_ylim(0, 4.45)
    ax.legend(frameon=True, fontsize=8.4, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Work-Precision Pareto (Box E15 + Tube E15: CPU sec vs max |dE/E| dense)
    ax = axes[2]
    pareto_vars = [
        ("rkn8_Dpf_1e5", "DPRKN8-FREE76 (Lay. D)", "#047857", "s"),
        ("rkn6_Dpf_1e5", r"DPRKN6 ($10^{-5}$)", "#f59e0b", "o"),
        ("rkn6_Dpf_1e6", r"DPRKN6 ($10^{-6}$)", "#d97706", "D"),
        ("rkn12_Dpf_1e5", "DPRKN12 (Hermite-5)", "#dc2626", "^"),
    ]
    for sh, sh_lbl, ls in [("box_E15", "Box E15 (270 dith.)", "-"), ("tub_E15", "Tube E15 (270 dith.)", "--")]:
        pts_x, pts_y = [], []
        for var, lbl, col, mk in pareto_vars:
            r1 = [r for r in ode if r["shell"] == sh and r["variant"] == var and r["rep"] == 1][0]
            t_best = get_best(sh, var)
            de = max(r1["dE_end"], r1["dE_dns"])
            ax.scatter(t_best, de, s=85, color=col, marker=mk, edgecolor="black", linewidth=0.7,
                       label=lbl if sh == "box_E15" else None, zorder=5)
            pts_x.append(t_best); pts_y.append(de)
        # Annotate cluster
        ax.annotate(sh_lbl, xy=(pts_x[0], pts_y[0]), xytext=(pts_x[0] * 1.12, pts_y[0] * 0.45),
                    fontsize=8.8, arrowprops=dict(arrowstyle="->", color="#374151", lw=0.8))
    ax.axhline(1e-2, color="#dc2626", linestyle=":", linewidth=1.1, label=r"1\% retry threshold")
    ax.set_yscale("log")
    ax.set_xlabel("Pure ODE time (s / 270 dithers)", fontsize=12)
    ax.set_ylabel(r"Max $|\Delta E / E_0|$ (endpoint \& dense)", fontsize=12)
    ax.set_title(r"\textbf{(c) Work-Precision Pareto ($C^2$ Spline)}", fontsize=13, pad=10)
    ax.tick_params(labelsize=10.5)
    ax.set_ylim(1e-7, 2e-1)
    ax.set_xlim(0.4, 6.2)
    ax.legend(frameon=True, fontsize=8.3, loc="lower right")
    ax.grid(True, which="both", alpha=0.25)

    fig.suptitle(r"\textbf{Round 2 Hill-Climb: AoSoA AVX-512 Force Kernel \& RKN6/8/12 Work-Precision Proof (012\_002, Zen 4)}",
                 fontsize=14, y=0.955)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
