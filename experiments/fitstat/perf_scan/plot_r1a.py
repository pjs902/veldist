#!/usr/bin/env python3
"""Generate Figure 02: Round 1A C++20 AVX-512 Force & 8-Lane SIMT DPRKN8 Speedup + Parity."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RES = Path("/Users/pesmith/research/veldist/experiments/fitstat/perf_scan/results/r1a_force_ode.json")
OUT = Path("/Users/pesmith/research/veldist/experiments/fitstat/perf_scan/figs/fig02_r1a_force_ode_speedup.png")


def main() -> None:
    d = json.loads(RES.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.2))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.14, wspace=0.28)

    # --- Panel A: Force kernel ns/call & machine-epsilon parity ---
    ax = axes[0]
    ns = d["force"]["ns_per_call"]
    par = d["force"]["parity"]
    order = [
        ("fort_nfw1", "Fort\nNFW1"),
        ("fort_nfw0", "Fort\nNFW0"),
        ("cpp_scal_A_nfw0", "AVX2\nScal A"),
        ("cpp_scal_B_nfw0", "AVX2\nScal B"),
        ("cpp_vec8_A_nfw0", "AVX-512\nVec8 A"),
        ("cpp_vec8_C_nfw0", "AVX-512\nVec8 C"),
    ]
    labels = [lbl for _, lbl in order]
    meds = [ns[k]["median"] for k, _ in order]
    mins = [ns[k]["min"] for k, _ in order]
    colors = ["#6b7280", "#94a3b8", "#3b82f6", "#2563eb", "#059669", "#047857"]
    x = np.arange(len(order))
    ax.bar(x, mins, width=0.60, color=colors, edgecolor="black", linewidth=0.7, label="Best of 3 ABAB")
    ax.scatter(x, meds, color="#111827", zorder=5, s=34, label="Median of 3")
    base_ns = mins[0]
    for xi, (k, _), mn, md in zip(x, order, mins, meds):
        sp = base_ns / mn
        p_txt = f"{sp:.2f}$\\times$"
        if k in par:
            p_txt += f"\n({par[k]:.1e})"
        ax.text(xi, max(mn, md) + 12, p_txt, ha="center", va="bottom", fontsize=9.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("Time per force call (ns)", fontsize=12)
    ax.set_title(r"\textbf{(a) \texttt{ip\_accel} Kernel \& Parity}", fontsize=13, pad=10)
    ax.set_ylim(0, max(meds) * 1.28)
    ax.legend(frameon=True, fontsize=9.2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # --- Panel B: Real-Orbit ODE Speedup over Fortran DPRKN8 (012_002 E05/E15/E25) ---
    ax = axes[1]
    shells = ["tub_E05", "tub_E15", "tub_E25", "box_E05", "box_E15", "box_E25"]
    slabels = ["Tube\nE05", "Tube\nE15", "Tube\nE25", "Box\nE05", "Box\nE15", "Box\nE25"]
    ode_rows = d["ode"]

    def get_best(sh: str, var: str) -> float:
        return min(r["sec"] for r in ode_rows if r["shell"] == sh and r["variant"] == var)

    v_list = [
        ("cpp_scal_d76_n1", "C++ Scalar D76", "#60a5fa"),
        ("cpp_simt8_d76_n1", "SIMT8 D76 (NFW on)", "#10b981"),
        ("cpp_simt8_d76_n0", "SIMT8 D76 (NFW off)", "#059669"),
        ("cpp_simt8_f76_n0", "SIMT8 FREE76 (0 extra)", "#0f766e"),
    ]
    xs = np.arange(len(shells))
    w = 0.19
    for idx, (var, lbl, col) in enumerate(v_list):
        sp_vals = [get_best(sh, "fort_dprkn8_d76") / get_best(sh, var) for sh in shells]
        off = (idx - 1.5) * w
        ax.bar(xs + off, sp_vals, width=w, color=col, edgecolor="black", linewidth=0.5, label=lbl)
        if var == "cpp_simt8_f76_n0":
            for xi, sp in zip(xs + off, sp_vals):
                ax.text(xi, sp + 0.07, f"{sp:.2f}$\\times$", ha="center", va="bottom", fontsize=9.0)
    ax.axhline(1.0, color="#374151", linestyle="--", linewidth=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(slabels, fontsize=9.8)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("Speedup vs Fortran DPRKN8", fontsize=12)
    ax.set_title(r"\textbf{(b) Real-Orbit ODE Speedup}", fontsize=13, pad=10)
    ax.set_ylim(0, 3.85)
    ax.legend(frameon=True, fontsize=8.8, loc="upper left", ncol=1)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel C: Accuracy proof — max |dE/E| (endpoint & dense output) ---
    ax = axes[2]
    acc_vars = [
        ("fort_dprkn8_d76", "Fort DPRKN8 D76", "o", "#6b7280"),
        ("cpp_simt8_d76_n0", "SIMT8 D76", "s", "#2563eb"),
        ("cpp_simt8_f76_n0", "SIMT8 FREE76", "^", "#0f766e"),
    ]
    for idx, (var, lbl, mk, col) in enumerate(acc_vars):
        de_end = []
        de_dns = []
        for sh in shells:
            r1 = [r for r in ode_rows if r["shell"] == sh and r["variant"] == var and r["rep"] == 1][0]
            de_end.append(r1["dE_end"])
            de_dns.append(r1["dE_dns"])
        jitter = (idx - 1) * 0.16
        ax.scatter(xs + jitter, de_end, marker=mk, s=70, color=col, edgecolor="black", linewidth=0.6,
                   label=f"{lbl} (end)", zorder=4)
        ax.scatter(xs + jitter, de_dns, marker=mk, s=75, facecolors="none", edgecolors=col, linewidth=1.5,
                   label=f"{lbl} (dense)" if idx == 2 else None, zorder=5)
    ax.axhline(1e-2, color="#dc2626", linestyle=":", linewidth=1.2, label=r"1\% retry threshold")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(slabels, fontsize=9.8)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel(r"Max $|\Delta E / E_0|$ (270 dithers)", fontsize=12)
    ax.set_title(r"\textbf{(c) Energy Conservation Parity}", fontsize=13, pad=10)
    ax.set_ylim(5e-7, 3e-2)
    ax.legend(frameon=True, fontsize=8.6, loc="lower right")
    ax.grid(axis="y", which="both", alpha=0.25)

    fig.suptitle(r"\textbf{Round 1A Hill-Climb: C++20 AVX-512 Force Kernel \& 8-Lane SIMT DPRKN8 (012\_002, Zen 4)}",
                 fontsize=14.5, y=0.955)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
