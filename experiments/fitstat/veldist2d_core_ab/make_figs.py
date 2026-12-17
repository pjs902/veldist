"""Generate publication-quality diagnostic figures for Benchmark A (synthetic) and Benchmark B (real HST).

Uses the user's global ~/.matplotlib/matplotlibrc with NO custom rcParams overrides.
Outputs (both .pdf and .png for visual verification):
  experiments/fitstat/veldist2d_core_ab/figs/fig1_synthetic_benchmark.{pdf,png}
  experiments/fitstat/veldist2d_core_ab/figs/fig2_hst_6model_benchmark.{pdf,png}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
FIG_DIR = THIS_DIR / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_fig1(bench_a_json: Path) -> None:
    """Fig 1: Synthetic Ground-Truth Suite (3 truths x 8 realizations)."""
    data = json.loads(bench_a_json.read_text())
    truths = ("king_platy", "biv_gauss", "skew_aniso_platy")
    truth_labels = ("King\nPlatykurtic", "Bivariate\nGaussian", "Skew+Aniso\nPlatykurtic")

    methods = (
        ("gaussian_core", "Gauss core", "firebrick", "o"),
        ("gg_core", "GG core", "dodgerblue", "s"),
        ("gh_core", "GH core", "seagreen", "^"),
        ("gmrf", "GMRF", "orange", "D"),
        ("em_t0_smgg", r"EM $t{=}0$ (sm)", "mediumpurple", "v"),
        ("em_t2_smgg", r"EM $t{=}2$ (sm)", "teal", "P"),
    )

    fig, axes = plt.subplots(2, 3, figsize=(20, 12.5))
    x_pos = np.arange(len(truths))
    offsets = np.linspace(-0.30, 0.30, len(methods))

    # --- Panel (a): Held-out predictive excess -2lnL_test ---
    ax = axes[0, 0]
    for idx, (mkey, label, col, mk) in enumerate(methods):
        ys = [data["truths"][t]["summary"][mkey]["dnll_test_mean"] for t in truths]
        ye = [data["truths"][t]["summary"][mkey]["dnll_test_std"] for t in truths]
        ax.errorbar(x_pos + offsets[idx], ys, yerr=ye, fmt=mk, color=col, label=label, linestyle="none")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(truth_labels)
    ax.set_ylabel(r"Held-out $\Delta(-2\ln\mathcal{L})$")
    ax.set_title(r"(a) Predictive Likelihood Deficit")
    ax.set_yscale("log")
    ax.set_ylim(3.0, 2200.0)
    ax.legend(ncol=2, loc="upper left", fontsize=15)

    # --- Panel (b): Kurtosis bias dK ---
    ax = axes[0, 1]
    for idx, (mkey, label, col, mk) in enumerate(methods):
        ys = [data["truths"][t]["summary"][mkey]["kurt_bias_mean"] for t in truths]
        ye = [data["truths"][t]["summary"][mkey]["kurt_bias_std"] for t in truths]
        ax.errorbar(x_pos + offsets[idx], ys, yerr=ye, fmt=mk, color=col, linestyle="none")
    ax.axhline(0.0, color="k", linestyle="--", linewidth=1.2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(truth_labels)
    ax.set_ylabel(r"Kurtosis bias $\hat{K} - K_{\rm true}$")
    ax.set_title(r"(b) 2D Kurtosis Recovery")

    # --- Panel (c): Escape-tail bias P(v>50) ---
    ax = axes[0, 2]
    for idx, (mkey, label, col, mk) in enumerate(methods):
        ys = [100.0 * data["truths"][t]["summary"][mkey]["p50_bias_mean"] for t in truths]
        ye = [100.0 * data["truths"][t]["summary"][mkey]["p50_bias_std"] for t in truths]
        ax.errorbar(x_pos + offsets[idx], ys, yerr=ye, fmt=mk, color=col, linestyle="none")
    ax.axhline(0.0, color="k", linestyle="--", linewidth=1.2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(truth_labels)
    ax.set_ylabel(r"$\Delta P(v>50\,\mathrm{km\,s^{-1}})\;[\%]$")
    ax.set_title(r"(c) High-Velocity Tail Bias")

    # --- Panel (d): EM bias-variance trajectory on King platykurtic truth ---
    ax = axes[1, 0]
    em_ts = [0, 1, 2, 5, 10, 25, 100]
    king_s = data["truths"]["king_platy"]["summary"]
    em_l2 = [king_s[f"em_t{t}_smgg"]["l2_err_mean"] for t in em_ts]
    em_l2_e = [king_s[f"em_t{t}_smgg"]["l2_err_std"] for t in em_ts]
    tx = np.arange(len(em_ts))
    ax.errorbar(tx, em_l2, yerr=em_l2_e, fmt="o-", color="k", label=r"No-reg EM")
    for mkey, label, col, ls in (
        ("gaussian_core", "Gauss core", "firebrick", "--"),
        ("gg_core", "GG core", "dodgerblue", "-"),
        ("gh_core", "GH core", "seagreen", "-."),
        ("gmrf", "GMRF", "orange", ":"),
    ):
        val = king_s[mkey]["l2_err_mean"]
        ax.axhline(val, color=col, linestyle=ls, label=label)
    ax.set_xticks(tx)
    ax.set_xticklabels([str(t) for t in em_ts])
    ax.set_xlabel(r"EM deconvolution iterations $t$")
    ax.set_ylabel(r"$L_2$ error $\|\hat{h} - h_{\rm true}\|_2$")
    ax.set_title(r"(d) King Truth: EM Bias--Variance")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.42), fontsize=16)

    # --- Panel (e): Variance calibration N*sigma^2 / h_true (raw vs floor) ---
    ax = axes[1, 1]
    cal_methods = (
        ("gaussian_core", "Gauss\ncore"),
        ("gg_core", "GG\ncore"),
        ("gg_param", "GG\nparam"),
        ("gh_core", "GH\ncore"),
        ("gmrf", "GMRF"),
        ("em_t0_smgg", "EM0\nsm"),
    )
    cx = np.arange(len(cal_methods))
    raw_v = [king_s[m]["cal_raw_mean"] for m, _ in cal_methods]
    fl_v = [king_s[m]["cal_fl_mean"] for m, _ in cal_methods]
    ax.plot(cx - 0.12, raw_v, "o", color="firebrick", markerfacecolor="none", label=r"Raw $\sigma$")
    ax.plot(cx + 0.12, fl_v, "s", color="dodgerblue", label=r"Floor $\sigma^{\rm eff}$")
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1.2)
    ax.set_yscale("log")
    ax.set_xticks(cx)
    ax.set_xticklabels([lbl for _, lbl in cal_methods])
    ax.set_ylabel(r"$\mathrm{med}(N\sigma^2 / h_{\rm true})$")
    ax.set_title(r"(e) Variance Calibration (King)")
    ax.legend(loc="lower right", fontsize=17)

    # --- Panel (f): Synthetic model-discrimination kappa vs r (King truth, raw -> floor) ---
    ax = axes[1, 2]
    disc_methods = (
        ("gaussian_core", "Gauss core", "firebrick", "o"),
        ("gg_core", "GG core", "dodgerblue", "s"),
        ("gh_core", "GH core", "seagreen", "^"),
        ("gmrf", "GMRF", "orange", "D"),
        ("em_t0_ney", r"EM $t{=}0$ Ney", "gray", "x"),
        ("em_t0_smgg", r"EM $t{=}0$ sm", "mediumpurple", "v"),
    )
    for mkey, label, col, mk in disc_methods:
        kr = king_s[mkey]["kappa_raw_mean"]
        rr = king_s[mkey]["r_raw_mean"]
        kf = king_s[mkey]["kappa_fl_mean"]
        rf = king_s[mkey]["r_fl_mean"]
        if mkey.startswith("em_"):
            ax.plot(kf, rf, mk, color=col, label=label)
        else:
            ax.plot(kr, rr, mk, color=col, markerfacecolor="none")
            ax.plot(kf, rf, mk, color=col, label=label)
            ax.annotate(
                "",
                xy=(kf, rf),
                xytext=(kr, rr),
                arrowprops={"arrowstyle": "->", "color": col, "lw": 1.4, "alpha": 0.75},
            )
    ax.plot(1.0, 1.0, "*", color="k", markersize=15, label=r"Ideal $(1,1)$")
    ax.axvline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xlim(0.35, 110.0)
    ax.set_ylim(0.80, 1.015)
    ax.set_xlabel(r"Slope $\kappa$ vs exact $-2\ln\mathcal{L}$ (open: raw, filled: floor)")
    ax.set_ylabel(r"Correlation $r$")
    ax.set_title(r"(f) Model Discrimination (King)")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), ncol=2, fontsize=13.5)

    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig1_synthetic_benchmark.{ext}"
        fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {FIG_DIR / 'fig1_synthetic_benchmark.png'}", flush=True)


def make_fig2(bench_b_json: Path) -> None:
    """Fig 2: Real HST omega Cen 4-ring moments, -2lnL deficit, and 15-pair kappa/r."""
    data = json.loads(bench_b_json.read_text())
    t1 = data["tier1_full_1406"]
    t2 = data["tier2_subset_160"]
    mod_moms = data["model_moments_sub"]
    n_sub = int(data["meta"]["n_ap_subset"])
    n_full = int(data["meta"]["n_ap_full"])

    ring_x = np.arange(4)
    ring_lbl = (r"$0\text{--}30''$", r"$30\text{--}100''$", r"$100\text{--}200''$", r"$200\text{--}400''$")

    # Envelope of 6 Schwarzschild models per ring
    mod_k_lo = [min(mod_moms[m][r]["kurt_med"] for m in mod_moms) for r in range(4)]
    mod_k_hi = [max(mod_moms[m][r]["kurt_med"] for m in mod_moms) for r in range(4)]
    mod_p_lo = [min(mod_moms[m][r]["p_v_gt_50"] for m in mod_moms) for r in range(4)]
    mod_p_hi = [max(mod_moms[m][r]["p_v_gt_50"] for m in mod_moms) for r in range(4)]

    fig, axes = plt.subplots(2, 2, figsize=(18.5, 13.5))

    curves = (
        ("em_t0_smgg", r"Real stars (EM $t{=}0$)", "k", "o", "-"),
        ("gaussian_core", "Gauss core (NUTS)", "firebrick", "s", "--"),
        ("gg_core", "GG core (NUTS)", "dodgerblue", "^", "-"),
        ("gg_param", "GG param (Laplace)", "teal", "v", ":"),
        ("gh_core", "GH core (NUTS)", "seagreen", "D", "-."),
        ("gmrf", "GMRF (NUTS)", "orange", "P", "--"),
    )

    # --- Panel (a): 4-ring kurtosis K(R) ---
    ax = axes[0, 0]
    ax.fill_between(ring_x, mod_k_lo, mod_k_hi, color="gray", alpha=0.35, label="6 Schwarzschild models")
    for mkey, label, col, mk, ls in curves:
        ks = [t2[mkey]["moments"][r]["kurt_med"] for r in range(4)]
        ax.plot(ring_x, ks, marker=mk, linestyle=ls, color=col, label=label)
    ax.axhline(2.0, color="gray", linestyle=":", linewidth=1.2)
    ax.set_xticks(ring_x)
    ax.set_xticklabels(ring_lbl)
    ax.set_ylim(1.66, 2.75)
    ax.set_ylabel(r"Median 2D kurtosis $K$")
    ax.set_title(rf"(a) HST $\omega$ Cen Kurtosis Across Rings ({n_sub} bins)")
    ax.legend(loc="upper left", ncol=2, fontsize=14.5)

    # --- Panel (b): 4-ring escape tail P(v>50) ---
    ax = axes[0, 1]
    ax.fill_between(ring_x, mod_p_lo, mod_p_hi, color="gray", alpha=0.35, label="6 Schwarzschild models")
    for mkey, label, col, mk, ls in curves:
        ps = [max(t2[mkey]["moments"][r]["p_v_gt_50"], 1e-4) for r in range(4)]
        ax.plot(ring_x, ps, marker=mk, linestyle=ls, color=col, label=label)
    ax.set_yscale("log")
    ax.set_xticks(ring_x)
    ax.set_xticklabels(ring_lbl)
    ax.set_ylim(1.0e-3, 1.0e-1)
    ax.set_ylabel(r"Mean $P(v > 50\,\mathrm{km\,s^{-1}})$")
    ax.set_title(r"(b) High-Velocity Escape Tail")

    # --- Panel (c): Exact per-star -2lnL deficit vs EM-100 MLE ---
    ax = axes[1, 0]
    bar_keys = (
        ("gaussian_core", "Gauss\ncore"),
        ("gg_core", "GG\ncore"),
        ("gg_param", "GG\nparam"),
        ("gh_core", "GH\ncore"),
        ("gmrf", "GMRF"),
        ("gmrf_anchored", "GMRF\nanch"),
        ("em_t0_smgg", "EM\nt=0"),
        ("em_t2_smgg", "EM\nt=2"),
    )
    bx = np.arange(len(bar_keys))
    vals_sub = [t2[k]["dnll_vs_em100_per_bin"] for k, _ in bar_keys]
    cols = ["firebrick", "dodgerblue", "teal", "seagreen", "orange", "saddlebrown", "mediumpurple", "k"]
    ax.bar(bx, vals_sub, color=cols, alpha=0.85, edgecolor="k")
    for i_b, v_b in enumerate(vals_sub):
        ax.text(i_b, v_b + 3.0, f"{v_b:.0f}", ha="center", va="bottom", fontsize=15)
    ax.set_xticks(bx)
    ax.set_xticklabels([lbl for _, lbl in bar_keys])
    ax.set_ylim(0, 170)
    ax.set_ylabel(r"Exact $\Delta(-2\ln\mathcal{L}) / \mathrm{bin}$ vs EM-100")
    ax.set_title(rf"(c) Per-Star Likelihood Deficit ({n_sub} Stratified Bins)")

    # --- Panel (d): 15-pair kappa vs r against exact -2lnL_shape (raw -> floor) ---
    ax = axes[1, 1]
    pts_t2 = (
        ("gaussian_core", f"Gauss core ({n_sub})", "firebrick", "o"),
        ("gg_core", f"GG core ({n_sub})", "dodgerblue", "s"),
        ("gh_core", f"GH core ({n_sub})", "seagreen", "^"),
        ("gmrf", f"GMRF ({n_sub})", "orange", "D"),
    )
    for mkey, label, col, mk in pts_t2:
        vr = t2[mkey]["vs_nll_unsh"]["raw_sigma"]
        vf = t2[mkey]["vs_nll_unsh"]["floor_sigma"]
        kr, rr = vr["kappa"], vr["r"]
        kf, rf = vf["kappa"], vf["r"]
        ax.plot(kr, rr, mk, color=col, markerfacecolor="none", markersize=10)
        ax.plot(kf, rf, mk, color=col, label=label, markersize=10)
        ax.annotate(
            "",
            xy=(kf, rf),
            xytext=(kr, rr),
            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.5, "alpha": 0.75},
        )

    # Full 1,406-bin fast estimators (gg_param raw->floor, prod_gauss raw->floor, EM smooth/Neyman)
    vr_gg = t1["gg_param"]["vs_nll_unsh"]["raw_sigma"]
    vf_gg = t1["gg_param"]["vs_nll_unsh"]["floor_sigma"]
    ax.plot(vr_gg["kappa"], vr_gg["r"], "v", color="teal", markerfacecolor="none", markersize=10)
    ax.plot(vf_gg["kappa"], vf_gg["r"], "v", color="teal", label=f"GG param ({n_full})", markersize=10)
    ax.annotate(
        "",
        xy=(vf_gg["kappa"], vf_gg["r"]),
        xytext=(vr_gg["kappa"], vr_gg["r"]),
        arrowprops={"arrowstyle": "->", "color": "teal", "lw": 1.4, "alpha": 0.75},
    )

    vr_pr = t1["prod_gaussian_core"]["vs_nll_unsh"]["raw_sigma"]
    vf_pr = t1["prod_gaussian_core"]["vs_nll_unsh"]["floor_sigma"]
    ax.plot(vr_pr["kappa"], vr_pr["r"], "p", color="crimson", markerfacecolor="none", markersize=10)
    ax.plot(vf_pr["kappa"], vf_pr["r"], "p", color="crimson", label=f"Prod Gauss ({n_full})", markersize=10)
    ax.annotate(
        "",
        xy=(vf_pr["kappa"], vf_pr["r"]),
        xytext=(vr_pr["kappa"], vr_pr["r"]),
        arrowprops={"arrowstyle": "->", "color": "crimson", "lw": 1.4, "alpha": 0.75},
    )

    # Unregularized EM points (smooth GG denominator = raw_sigma; Neyman = em_t2_ney)
    em_sm2_full = t1["em_t2_smgg"]["vs_nll_unsh"]["raw_sigma"]
    em_sm2_sub = t2["em_t2_smgg"]["vs_nll_unsh"]["raw_sigma"]
    em_ney2_full = t1["em_t2_ney"]["vs_nll_unsh"]["raw_sigma"]
    ax.plot(em_sm2_sub["kappa"], em_sm2_sub["r"], "h", color="k", markersize=10, label=rf"EM $t{{=}}2$ sm ({n_sub})")
    ax.plot(em_sm2_full["kappa"], em_sm2_full["r"], "P", color="mediumpurple", markersize=10, label=rf"EM $t{{=}}2$ sm ({n_full})")
    ax.plot(em_ney2_full["kappa"], em_ney2_full["r"], "x", color="gray", markersize=10, label=rf"EM $t{{=}}2$ Ney ({n_full})")

    ax.plot(1.0, 1.0, "*", color="k", markersize=16, label=r"Ideal $(1,1)$")
    ax.axvline(1.0, color="gray", linestyle=":", linewidth=1.2)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xscale("symlog", linthresh=1.5)
    ax.set_xlim(-5.0, 45.0)
    ax.set_ylim(-0.72, 1.08)
    ax.set_xlabel(r"15-pair slope $\kappa$ vs exact $-2\ln\mathcal{L}_{\rm shape}$ (open: raw, filled: floor)")
    ax.set_ylabel(r"15-pair correlation $r$")
    ax.set_title(r"(d) 6-Model Scoring Against Exact Per-Star Likelihood")
    ax.legend(loc="lower right", ncol=2, fontsize=13)

    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig2_real_hst_benchmark.{ext}"
        fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {FIG_DIR / 'fig2_real_hst_benchmark.png'}", flush=True)


def main() -> None:
    a_path = THIS_DIR / "bench_a_results.json"
    b_path = THIS_DIR / "bench_b_results.json"
    if a_path.exists():
        make_fig1(a_path)
    if b_path.exists():
        make_fig2(b_path)


if __name__ == "__main__":
    main()
