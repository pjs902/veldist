"""One-page executive summary figure for DPRKN8 Dense76 validation (fig00).

Combines all six validation pillars (2a analytic, 2b trajectories, 2c T1x observables
and energy conservation, 2d/2e full 45k-orbit statistical acceptance + 1e-7 tiebreaker,
and 3 production speedup/retries) onto a single publication-grade page.

Outputs:
  experiments/fitstat/dprkn8/figs/fig00_dprkn8_summary.{png,pdf}
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
B1 = BASE / "batch1"
B2 = BASE / "batch2"
FIGS = BASE / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

C_DOP = "#222222"
C_D76 = "#0072B2"
C_RED = "#D55E00"
C_GRN = "#009E73"
C_ORG = "#E69F00"
C_PRP = "#CC79A7"
SHELLS = (1, 3, 6, 10, 15, 20, 25, 30)


def main() -> None:
    # Load all datasets
    with (BASE / "analytic_tol_sweep.csv").open() as f:
        analytic = list(csv.DictReader(f))
    t1x = json.loads((B1 / "t1x_summary.json").read_text())
    sp = json.loads((B1 / "split_summary_v2.json").read_text())["avg"]
    d012 = json.loads((B2 / "012_002_summary.json").read_text())
    dm06 = json.loads((B2 / "m06_summary.json").read_text())
    m06_ref = json.loads((B2 / "m06_ref_1e7.json").read_text())

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.6), constrained_layout=True)

    # (a) Test 2a: Analytic dense energy error vs tol (Kepler e=0.5)
    ax = axes[0, 0]
    for var, lbl, col, ls, mk in [
        ("DPRKN8_broken", "Gemini broken ($a_{62}$)", C_RED, ":", "x"),
        ("DPRKN8_hermite", "Gemini Hermite ($O(h^4)$)", C_ORG, "--", "^"),
        ("DOP853", "DOP853 (prod.)", C_DOP, "-", "o"),
        ("DPRKN8_dense76", "DPRKN8 Dense76", C_D76, "-", "s"),
    ]:
        rows = [r for r in analytic if r["case"] == "kepler_e05" and r["variant"] == var]
        rows.sort(key=lambda r: float(r["tol"]))
        tols = [float(r["tol"]) for r in rows]
        errs = [max(float(r["max_E_dense"]), 1e-16) for r in rows]
        ax.loglog(tols, errs, color=col, linestyle=ls, marker=mk, markersize=5, linewidth=1.8, label=lbl)
    ax.axvline(1e-5, color="0.5", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Tolerance (RTOL = ATOL)", fontsize=12)
    ax.set_ylabel(r"Max dense $|\Delta E/E_0|$", fontsize=12)
    ax.set_title(r"(a) Analytic Kepler $e=0.5$ (2a)", fontsize=13)
    ax.legend(fontsize=8.5, loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.22)

    # (b) Test 2b: Real omega Cen trajectory overlay (mid_box x-y, 5 periods)
    ax = axes[0, 1]
    tdir = B1 / "traj_out"
    for arm, lbl, col, ls, lw, zo in [
        ("dop853_ref", r"Ref ($10^{-12}$)", C_GRN, "-", 2.6, 2),
        ("dprkn8_broken", r"Broken $a_{62}$", C_RED, "--", 1.2, 3),
        ("dop853_1e5", r"DOP853 $10^{-5}$", C_DOP, ":", 1.5, 4),
        ("dprkn8_1e5", r"DPRKN8 Dense76", C_D76, "-", 1.5, 5),
    ]:
        arr = np.loadtxt(tdir / f"traj_5p_mid_box_{arm}.csv", delimiter=",", skiprows=1)
        ax.plot(arr[:, 1], arr[:, 2], color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=zo, alpha=0.92)
    ax.set_aspect("equal", "box")
    ax.set_xlabel(r"$x$ [arcsec]", fontsize=12)
    ax.set_ylabel(r"$y$ [arcsec]", fontsize=12)
    ax.set_title(r"(b) Real $\omega$ Cen box trajectory (2b)", fontsize=13)
    ax.legend(fontsize=8.5, loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.22)

    # (c) Test 2c: Per-shell energy conservation (540 dithers/shell, 200 periods)
    ax = axes[0, 2]
    rs = {(r["var"], r["tag"]): r for r in t1x["run_stats"]}
    xs = np.arange(len(SHELLS))
    for fam, flbl, ls, mk in [("orblib", "Tube", "-", "o"), ("orblibbox", "Box", "--", "s")]:
        d_m = [rs[("dop853_new", f"{fam}_E{e:02d}")]["dE_abs_med"] for e in SHELLS]
        r_m = [rs[("dprkn8", f"{fam}_E{e:02d}")]["dE_abs_med"] for e in SHELLS]
        ax.semilogy(xs, d_m, color=C_DOP, linestyle=ls, marker=mk, markersize=5, label=f"DOP853 {flbl}")
        ax.semilogy(xs, r_m, color=C_D76, linestyle=ls, marker=mk, markersize=5, label=f"DPRKN8 {flbl}")
    ax.axhline(1e-2, color=C_RED, linestyle=":", linewidth=1.2)
    ax.set_xticks(xs, [f"E{e:02d}" for e in SHELLS], fontsize=9.5)
    ax.set_xlabel("Energy shell", fontsize=12)
    ax.set_ylabel(r"Median $|\Delta E/E_0|$", fontsize=12)
    ax.set_ylim(4e-7, 2.5e-2)
    ax.set_title(r"(c) Energy conservation: 20--200$\times$ tighter (2c)", fontsize=13)
    ax.legend(ncol=2, fontsize=8.3, loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(True, which="both", alpha=0.22)

    # (d) Test 2c: Library-total T1x observable ratios
    ax = axes[1, 0]
    r = t1x["ratios"]
    obs = [("losvd", "LOSVD"), ("pm", "PM"), ("qgrid", "qgrid")]
    bx = np.arange(len(obs))
    wb = 0.25
    v1 = [r[k]["code_over_noise_dop_bundle"] for k, _ in obs]
    v2 = [r[k]["code_over_noise_dop_coherent"] for k, _ in obs]
    v3 = [t1x["total"]["NOISE_RKN"][k][0] / t1x["total"]["NOISE_DOP"][k][0] for k, _ in obs]
    for off, vals, col, lbl in [
        (-wb, v1, C_D76, r"CODE/NOISE$_{\rm DOP}$ (bundle)"),
        (0.0, v2, C_ORG, r"CODE/NOISE$_{\rm DOP}$ (coh.)"),
        (+wb, v3, C_GRN, r"NOISE$_{\rm RKN}$/NOISE$_{\rm DOP}$"),
    ]:
        bars = ax.bar(bx + off, vals, width=wb, color=col, label=lbl)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                    f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(1.0, color="0.3", linestyle=":", linewidth=1.2)
    ax.set_xticks(bx, [lbl for _, lbl in obs])
    ax.set_ylabel(r"Library-total $L_1$ ratio", fontsize=12)
    ax.set_ylim(0, 1.98)
    ax.set_title(r"(d) T1x parity \& noise reduction (2c)", fontsize=13)
    ax.legend(fontsize=8.3, loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.22)

    # (e) Tests 2d/2e: Full 45k-orbit seed acceptance + 1e-7 ground truth
    ax = axes[1, 1]
    for idx, (tag, lbl, data) in enumerate([("012_002", r"012\_002", d012), ("m06", "m06", dm06)]):
        dop = [x["chi2_kin"] for x in data["runs"] if x["integrator"] == "dop853"]
        rkn = [x["chi2_kin"] for x in data["runs"] if x["integrator"] == "dprkn8"]
        mu_d, sd_d = float(np.mean(dop)), float(np.std(dop, ddof=1))
        mu_r, sd_r = float(np.mean(rkn)), float(np.std(rkn, ddof=1))
        y0 = idx * 2.0
        ax.errorbar(0.0, y0 + 0.25, xerr=2 * sd_d / np.sqrt(len(dop)), fmt="o", color=C_DOP, capsize=4, markersize=7,
                    label=r"DOP853 $10^{-5}$" if idx == 0 else None)
        ax.errorbar(mu_r - mu_d, y0 - 0.25, xerr=2 * sd_r / np.sqrt(len(rkn)), fmt="s", color=C_D76, capsize=4, markersize=7,
                    label=r"DPRKN8 $10^{-5}$" if idx == 0 else None)
        if tag == "m06":
            dx_ref = m06_ref["chi2_kin"] - mu_d
            ax.scatter([dx_ref], [y0], marker="*", s=220, color=C_GRN, edgecolor="black", lw=0.6, zorder=6,
                       label=r"DOP853 $10^{-7}$ truth")
            ax.text(dx_ref, y0 - 0.62, rf"$10^{{-7}}$ ({dx_ref:+.0f})", ha="center", fontsize=8.8, color=C_GRN)
        ax.text(-1100, y0 + 0.56, rf"{lbl}: $\overline{{\Delta\chi^2_{{\rm kin}}}}={mu_r-mu_d:+.0f}$ ($\sigma$: {sd_d:.0f}$\to${sd_r:.0f})",
                fontsize=8.8, ha="left")
    ax.axvline(0.0, color="0.4", linestyle=":", linewidth=1.1)
    ax.set_yticks([0.0, 2.0], [r"012\_002", "m06"])
    ax.set_ylim(-0.9, 3.05)
    ax.set_xlim(-1250, 5600)
    ax.set_xlabel(r"$\chi^2_{\rm kin} - \overline{\chi^2_{\rm kin}}(\mathrm{DOP853}\ 10^{-5})$", fontsize=12)
    ax.set_title(r"(e) 45k-orbit seeds \& $10^{-7}$ tiebreaker (2d/2e)", fontsize=13)
    ax.legend(fontsize=8.3, loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, axis="x", alpha=0.22)

    # (f) Performance summary: Speedup metrics (pure ODE, nfcn, CPU, 28-core wall) & retries
    ax = axes[1, 2]
    def _mean_ratio(data, field, sub=None):
        rd = [x for x in data["runs"] if x["integrator"] == "dop853"]
        rr = [x for x in data["runs"] if x["integrator"] == "dprkn8"]
        vd = np.mean([x[field] if sub is None else x[field][sub] for x in rd])
        vr = np.mean([x[field] if sub is None else x[field][sub] for x in rr])
        return float(vd / vr)

    m_labels = ["E15 Box\nODE", "012\n$n_{\\rm fcn}$", "m06\n$n_{\\rm fcn}$", "012\nWall", "m06\nWall", "m06\nCPU"]
    m_vals = [
        sp["orblibbox"]["dop853"]["500"]["cpu_s"] / sp["orblibbox"]["dprkn8"]["500"]["cpu_s"],
        _mean_ratio(d012, "log_stats", "tot_nfcn"),
        _mean_ratio(dm06, "log_stats", "tot_nfcn"),
        _mean_ratio(d012, "int_wall_s"),
        _mean_ratio(dm06, "int_wall_s"),
        _mean_ratio(dm06, "log_stats", "tot_cpu_s"),
    ]
    m_cols = [C_GRN, C_D76, C_D76, C_ORG, C_ORG, C_PRP]
    mx = np.arange(len(m_labels))
    bars = ax.bar(mx, m_vals, width=0.6, color=m_cols, alpha=0.9)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.04,
                f"{bar.get_height():.2f}$\\times$", ha="center", va="bottom", fontsize=9.2)
    ax.axhline(1.0, color="0.3", linestyle=":", linewidth=1.2)
    ax.set_xticks(mx, m_labels, fontsize=9.2)
    ax.set_ylabel("Speedup / reduction (DOP853 / DPRKN8)", fontsize=11.5)
    ax.set_ylim(0, max(m_vals) * 1.24)
    ax.text(
        0.50, 0.88,
        "Retries / 45k model: 15,000--15,600 (DOP853) $\\to$ 0 (DPRKN8)",
        transform=ax.transAxes, ha="center", fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "0.6", "alpha": 0.92},
    )
    ax.set_title(r"(f) Production speedup \& zero retries (3)", fontsize=13)
    ax.grid(True, axis="y", alpha=0.22)

    fig.suptitle(
        r"DPRKN8 (Dense76) Validation Summary --- Verdict: \textbf{ADOPT} for Grid v3 "
        r"(byte-identical DOP853 default, 20--200$\times$ tighter energy, 0 retries, 1.50$\times$ fewer $n_{\rm fcn}$)",
        fontsize=14.5,
    )
    for ext in ("png", "pdf"):
        out = FIGS / f"fig00_dprkn8_summary.{ext}"
        fig.savefig(out, dpi=180)
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
