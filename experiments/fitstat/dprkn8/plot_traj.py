"""Plot Test 2b: Real omega Cen (012_002) trajectory overlays (before/after),
200-period energy & Lz conservation, and regular vs chaotic divergence.

Inputs:
  experiments/fitstat/dprkn8/batch1/traj_out/traj_summary.csv
  experiments/fitstat/dprkn8/batch1/traj_out/traj_{5p,200p}_*.csv
Outputs:
  experiments/fitstat/dprkn8/figs/fig02_trajectories_before_after.{png,pdf}
  experiments/fitstat/dprkn8/figs/fig03_conservation_and_divergence.{png,pdf}
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
TRAJ_DIR = BASE / "batch1" / "traj_out"
FIGS = BASE / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

C_REF = "#999999"
C_DOP = "#222222"
C_NOISE = "#777777"
C_BROKEN = "#D55E00"
C_HERM = "#E69F00"
C_D76 = "#0072B2"
C_GREEN = "#009E73"


def _load_traj(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows], dtype=float) for k in rows[0]}


def plot_fig02() -> None:
    orbits = [
        ("imbh_box", "IMBH-skimming inner box"),
        ("mid_tube", "Mid-grid regular tube (E15)"),
        ("mid_box", "Mid-grid chaotic box (E15)"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(15.0, 13.5), constrained_layout=True)

    for r_idx, (oname, otitle) in enumerate(orbits):
        ref = _load_traj(TRAJ_DIR / f"traj_5p_{oname}_dop853_ref.csv")
        dop = _load_traj(TRAJ_DIR / f"traj_5p_{oname}_dop853_1e5.csv")
        brk = _load_traj(TRAJ_DIR / f"traj_5p_{oname}_dprkn8_broken.csv")
        rkn = _load_traj(TRAJ_DIR / f"traj_5p_{oname}_dprkn8_1e5.csv")

        def _R(d: dict[str, np.ndarray]) -> np.ndarray:
            return np.hypot(d["x"], d["y"])

        projs = [
            (r"$x$ [arcsec]", r"$y$ [arcsec]", lambda d: (d["x"], d["y"])),
            (r"$x$ [arcsec]", r"$z$ [arcsec]", lambda d: (d["x"], d["z"])),
            (r"$R$ [arcsec]", r"$z$ [arcsec]", lambda d: (_R(d), d["z"])),
        ]
        for c_idx, (xl, yl, fn) in enumerate(projs):
            ax = axes[r_idx, c_idx]
            xr, yr = fn(ref)
            xd, yd = fn(dop)
            xb, yb = fn(brk)
            xk, yk = fn(rkn)
            ax.plot(xr, yr, color=C_REF, linewidth=3.4, alpha=0.7, label=r"Ref DOP853 ($10^{-12}$)")
            ax.plot(xb, yb, color=C_BROKEN, linestyle="--", linewidth=1.2, alpha=0.85, label=r"Before: broken $a_{62}$")
            ax.plot(xd, yd, color=C_DOP, linestyle=":", linewidth=1.3, label=r"DOP853 ($10^{-5}$)")
            ax.plot(xk, yk, color=C_D76, linestyle="-", linewidth=1.1, label=r"After: DPRKN8 Dense76 ($10^{-5}$)")
            ax.set_xlabel(xl)
            if c_idx == 0:
                ax.set_ylabel(f"{otitle}\n{yl}")
            else:
                ax.set_ylabel(yl)
            if r_idx == 0 and c_idx == 0:
                ax.set_title(r"$x$--$y$ projection (first 5 periods)", fontsize=14)
            elif r_idx == 0 and c_idx == 1:
                ax.set_title(r"$x$--$z$ projection", fontsize=14)
            elif r_idx == 0 and c_idx == 2:
                ax.set_title(r"$R$--$z$ meridional projection", fontsize=14)
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(True, alpha=0.2)
            if r_idx == 0 and c_idx == 2:
                ax.legend(fontsize=9.5, loc="upper right", frameon=True, framealpha=0.92)

    fig.suptitle(
        r"Test 2b: Real $\omega$ Cen (012\_002, IMBH+sBH) trajectories -- before vs after DPRKN8 fix",
        fontsize=17,
    )
    for ext in ("png", "pdf"):
        out = FIGS / f"fig02_trajectories_before_after.{ext}"
        fig.savefig(out, dpi=180)
        print(f"Saved {out}")
    plt.close(fig)


def plot_fig03() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.8), constrained_layout=True)

    # Top row: |dE/E0| vs t/T over full 200 periods for 3 key orbits
    e_orbits = [
        ("imbh_box", r"(a) Energy error: IMBH-skimming box"),
        ("mid_tube", r"(b) Energy error: Mid-grid tube (E15)"),
        ("mid_box", r"(c) Energy error: Mid-grid box (E15)"),
    ]
    arm_styles = [
        ("dprkn8_broken", r"Before: broken $a_{62}$ + Hermite", C_BROKEN, "--"),
        ("dprkn8_hermite", r"Fixed $a_{62}$ + Hermite (cubic $v$)", C_HERM, "-."),
        ("dop853_1e5", r"DOP853 ($10^{-5}$)", C_DOP, "-"),
        ("dprkn8_1e5", r"After: DPRKN8 Dense76 ($10^{-5}$)", C_D76, "-"),
        ("dop853_ref", r"Ref DOP853 ($10^{-12}$)", C_REF, ":"),
    ]
    for c_idx, (oname, title) in enumerate(e_orbits):
        ax = axes[0, c_idx]
        for arm, lbl, col, ls in arm_styles:
            d = _load_traj(TRAJ_DIR / f"traj_200p_{oname}_{arm}.csv")
            ax.semilogy(d["t_T"], np.maximum(np.abs(d["dE_rel"]), 1e-15), color=col, linestyle=ls, linewidth=1.2, label=lbl)
        ax.axhline(1e-2, color="0.35", linestyle=":", linewidth=1.0)
        ax.text(5, 1.3e-2, "1\\% gate", fontsize=9, color="0.3")
        ax.set_xlabel(r"Time $t / T_{\rm circ}$")
        ax.set_ylabel(r"$|\Delta E(t) / E_0|$")
        ax.set_ylim(1e-10, 5e-1)
        ax.set_title(title, fontsize=13)
        ax.grid(True, alpha=0.25)
        if c_idx == 1:
            ax.legend(fontsize=8.8, loc="lower right", frameon=True, framealpha=0.92)

    # Panel (d): Lz difference vs tight 1e-12 reference on regular tubes (mid_tube & outer_tube)
    ax = axes[1, 0]
    for oname, olbl, ls_orb in [("mid_tube", "E15 tube", "-"), ("outer_tube", "E25 tube", "--")]:
        ref = _load_traj(TRAJ_DIR / f"traj_200p_{oname}_dop853_ref.csv")
        lz_scale = max(float(np.median(np.abs(ref["Lz"]))), 1e-12)
        for arm, albl, col in [
            ("dop853_1e5", "DOP853", C_DOP),
            ("dprkn8_1e5", "DPRKN8 Dense76", C_D76),
            ("dprkn8_broken", r"Before (broken $a_{62}$)", C_BROKEN),
        ]:
            d = _load_traj(TRAJ_DIR / f"traj_200p_{oname}_{arm}.csv")
            n = min(len(d["Lz"]), len(ref["Lz"]))
            dlz = np.maximum(np.abs(d["Lz"][:n] - ref["Lz"][:n]) / lz_scale, 1e-14)
            ax.semilogy(d["t_T"][:n], dlz, color=col, linestyle=ls_orb, linewidth=1.2, label=f"{albl} ({olbl})")
    ax.set_xlabel(r"Time $t / T_{\rm circ}$")
    ax.set_ylabel(r"$|L_z(t) - L_{z,\rm ref}(t)| / |L_z|_{\rm med}$")
    ax.set_title(r"(d) $L_z$ accuracy on regular tubes", fontsize=13)
    ax.legend(fontsize=8.2, loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (e): Trajectory divergence vs ref on regular tube (mid_tube)
    def _plot_div(ax_t, oname: str, title: str) -> None:
        ref = _load_traj(TRAJ_DIR / f"traj_200p_{oname}_dop853_ref.csv")
        dop = _load_traj(TRAJ_DIR / f"traj_200p_{oname}_dop853_1e5.csv")
        r_rms = float(np.sqrt(np.mean(ref["x"] ** 2 + ref["y"] ** 2 + ref["z"] ** 2)))
        div_specs = [
            ("dop853_098", dop, r"Noise baseline (DOP $10^{-5}$ vs $0.98\times 10^{-5}$)", C_NOISE, "--"),
            ("dop853_1e5", ref, r"DOP853 ($10^{-5}$) vs ref ($10^{-12}$)", C_DOP, "-"),
            ("dprkn8_1e5", ref, r"DPRKN8 Dense76 ($10^{-5}$) vs ref", C_D76, "-"),
            ("dprkn8_broken", ref, r"Before: broken $a_{62}$ vs ref", C_BROKEN, ":"),
            ("dprkn8_ref", ref, r"DPRKN8 ($10^{-12}$) vs DOP853 ($10^{-12}$)", C_GREEN, "-."),
        ]
        for arm, base_d, lbl, col, ls in div_specs:
            d = _load_traj(TRAJ_DIR / f"traj_200p_{oname}_{arm}.csv")
            n = min(len(d["x"]), len(base_d["x"]))
            dr = np.sqrt(
                (d["x"][:n] - base_d["x"][:n]) ** 2
                + (d["y"][:n] - base_d["y"][:n]) ** 2
                + (d["z"][:n] - base_d["z"][:n]) ** 2
            ) / max(r_rms, 1e-12)
            ax_t.semilogy(d["t_T"][:n], np.maximum(dr, 1e-13), color=col, linestyle=ls, linewidth=1.2, label=lbl)
        ax_t.set_xlabel(r"Time $t / T_{\rm circ}$")
        ax_t.set_ylabel(r"$|\Delta \mathbf{r}(t)| / r_{\rm rms}$")
        ax_t.set_title(title, fontsize=13)
        ax_t.set_ylim(1e-12, 5.0)
        ax_t.grid(True, alpha=0.25)

    _plot_div(axes[1, 1], "mid_tube", r"(e) Divergence: regular orbit (E15 tube)")
    axes[1, 1].legend(fontsize=8.0, loc="lower right", frameon=True, framealpha=0.92)
    _plot_div(axes[1, 2], "imbh_box", r"(f) Divergence: chaotic orbit (IMBH box)")

    fig.suptitle(
        r"Test 2b: Conservation ($E$, $L_z$) and divergence over 200 periods in $\omega$ Cen (012\_002)",
        fontsize=16,
    )
    for ext in ("png", "pdf"):
        out = FIGS / f"fig03_conservation_and_divergence.{ext}"
        fig.savefig(out, dpi=180)
        print(f"Saved {out}")
    plt.close(fig)


def main() -> None:
    plot_fig02()
    plot_fig03()


if __name__ == "__main__":
    main()
