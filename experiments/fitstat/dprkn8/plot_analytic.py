"""Plot Test 2a: analytic-potential convergence, tolerance sweeps, and work-precision curves.

Inputs:
  experiments/fitstat/dprkn8/analytic_tol_sweep.csv
  experiments/fitstat/dprkn8/analytic_fixed_h.csv
Outputs:
  experiments/fitstat/dprkn8/figs/fig01_analytic_convergence.{png,pdf}
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

BASE = Path(__file__).resolve().parent
FIGS = BASE / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette (keeps global matplotlibrc untouched)
C_DOP = "#222222"
C_BROKEN = "#D55E00"
C_HERM = "#E69F00"
C_FREE = "#CC79A7"
C_D76 = "#0072B2"
C_D87 = "#009E73"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def _col(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows], dtype=float)


def _slope(x: np.ndarray, y: np.ndarray, i0: int = 2, i1: int = 3) -> float:
    return float(np.log(y[i0] / y[i1]) / np.log(x[i0] / x[i1]))


def main() -> None:
    tol_rows = _read_csv(BASE / "analytic_tol_sweep.csv")
    fh_rows = _read_csv(BASE / "analytic_fixed_h.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.8), constrained_layout=True)

    # Panel (a): Fixed-step convergence order (Kepler e=0.5)
    ax = axes[0, 0]
    curves_fh = [
        ("DPRKN8_broken", "err_q_end", r"DPRKN8 broken $a_{62}$ ($q_{\rm end}$)", C_BROKEN, "--", "x"),
        ("DPRKN8_hermite", "max_v_dense", r"DPRKN8 + Hermite ($v_{\rm dense}$)", C_HERM, "-.", "^"),
        ("DPRKN8_free65", "max_v_dense", r"DPRKN8 + Free65 ($v_{\rm dense}$)", C_FREE, ":", "d"),
        ("DPRKN8_dense76", "max_v_dense", r"DPRKN8 + Dense76 ($v_{\rm dense}$)", C_D76, "-", "s"),
        ("DPRKN8_dense76", "max_q_dense", r"DPRKN8 + Dense76 ($q_{\rm dense}$)", C_D87, "-", "o"),
        ("DPRKN8_dense76", "err_q_end", r"DPRKN8 endpoint ($q_{\rm end}$)", C_DOP, "--", None),
    ]
    for var, col, lbl, c, ls, mk in curves_fh:
        sub = [r for r in fh_rows if r["variant"] == var]
        h = _col(sub, "h")
        y = _col(sub, col)
        p = _slope(h, y)
        ax.loglog(h, y, color=c, linestyle=ls, marker=mk, markersize=6, label=f"{lbl} ($p={p:.1f}$)")
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xticks([0.025, 0.05, 0.1, 0.2, 0.4])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_xlabel(r"Fixed step size $h$ [rad]")
    ax.set_ylabel(r"Max error over 1 orbit")
    ax.set_title(r"(a) Fixed-step order (Kepler $e=0.5$)", fontsize=15)
    ax.legend(fontsize=10, loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (b): Dense energy error vs tolerance on eccentric Kepler e=0.9 (10 periods)
    ax = axes[0, 1]
    kep9 = [r for r in tol_rows if r["case"] == "kepler_e09"]
    styles = [
        ("DOP853", "DOP853 (CONTD8)", C_DOP, "-", "o"),
        ("DPRKN8_broken", r"DPRKN8 broken $a_{62}$", C_BROKEN, "--", "x"),
        ("DPRKN8_hermite", r"DPRKN8 + Hermite (cubic $v$)", C_HERM, "-.", "^"),
        ("DPRKN8_free65", "DPRKN8 + Free65 (0 extra)", C_FREE, ":", "d"),
        ("DPRKN8_dense76", "DPRKN8 + Dense76 (1 extra)", C_D76, "-", "s"),
        ("DPRKN8_dense87", "DPRKN8 + Dense87 (3 extra)", C_D87, "--", "v"),
    ]
    for var, lbl, c, ls, mk in styles:
        sub = [r for r in kep9 if r["variant"] == var]
        ax.loglog(_col(sub, "tol"), _col(sub, "max_E_dense"), color=c, linestyle=ls, marker=mk, markersize=6, label=lbl)
    ax.axvline(1e-5, color="0.45", linestyle=":", linewidth=1.3)
    ax.text(6.5e-6, 3e-1, r"prod $10^{-5}$", fontsize=10, color="0.3", ha="left")
    ax.invert_xaxis()
    ax.set_xlabel(r"Tolerance $\mathrm{RTOL}=\mathrm{ATOL}$")
    ax.set_ylabel(r"Max dense-output $|\Delta E / E_0|$")
    ax.set_title(r"(b) Dense energy error (Kepler $e=0.9$, 10 orbits)", fontsize=15)
    ax.legend(fontsize=10, loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (c): Work-precision (max dense v error vs nfcn) on Isochrone rosette
    ax = axes[1, 0]
    iso = [r for r in tol_rows if r["case"] == "isochrone"]
    for var, lbl, c, ls, mk in styles:
        sub = [r for r in iso if r["variant"] == var]
        nf = _col(sub, "nfcn")
        yv = _col(sub, "max_v_dense")
        tols = _col(sub, "tol")
        ax.loglog(nf, yv, color=c, linestyle=ls, marker=mk, markersize=6, label=lbl)
        m5 = np.isclose(tols, 1e-5)
        if var in ("DOP853", "DPRKN8_dense76"):
            ax.scatter(nf[m5], yv[m5], s=140, facecolors="none", edgecolors=c, linewidths=2.2, zorder=5)
    ax.set_xlabel(r"Force evaluations $n_{\rm fcn}$ (10 periods)")
    ax.set_ylabel(r"Max dense-output $|\Delta \mathbf{v}|$")
    ax.set_title(r"(c) Work--precision: Isochrone ($b=1$, rings = $10^{-5}$)", fontsize=15)
    ax.legend(fontsize=10, loc="lower left", bbox_to_anchor=(0.38, 0.02), frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (d): Work-precision (global position error vs nfcn) on Harmonic 3D & Kepler e=0.5
    ax = axes[1, 1]
    for case, case_lbl, ls_mod in [("kepler_e05", r"Kepler $e=0.5$", "-"), ("harmonic3d", "Harmonic 3D", "--")]:
        sub_c = [r for r in tol_rows if r["case"] == case]
        for var, lbl, c, mk in [
            ("DOP853", "DOP853", C_DOP, "o"),
            ("DPRKN8_dense76", "DPRKN8 Dense76", C_D76, "s"),
            ("DPRKN8_broken", r"DPRKN8 broken $a_{62}$", C_BROKEN, "x"),
        ]:
            sub = [r for r in sub_c if r["variant"] == var]
            ax.loglog(
                _col(sub, "nfcn"),
                _col(sub, "max_q_dense"),
                color=c,
                linestyle=ls_mod,
                marker=mk,
                markersize=6,
                label=f"{lbl} ({case_lbl})",
            )
    ax.set_xlabel(r"Force evaluations $n_{\rm fcn}$")
    ax.set_ylabel(r"Max dense-output $|\Delta \mathbf{q}|$")
    ax.set_title(r"(d) Work--precision: Kepler $e=0.5$ and 3D Harmonic", fontsize=15)
    ax.legend(fontsize=10, loc="lower left", bbox_to_anchor=(0.35, 0.02), frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        r"Test 2a: Analytic-potential verification of DPRKN8 (fixed $a_{62}$ + Dense76) vs DOP853",
        fontsize=17,
    )
    for ext in ("png", "pdf"):
        out = FIGS / f"fig01_analytic_convergence.{ext}"
        fig.savefig(out, dpi=180)
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
