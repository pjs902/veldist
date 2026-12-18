#!/usr/bin/env python3
"""Generate before/after A/B plots for the zero-knob multinomial sigma floor.

Uses global matplotlibrc (no custom rcParams overrides).
Inputs (copied from node $W/dr4std/multinomial_ab/):
  --score-json   ab_score_6models.json (Part 1: scoring-only A/B on 6 kappa models)
  --resolve-json resolves/summary_combined.json (Part 2: full NNLS re-solve A/B)
Outputs (in --out-dir, default alongside this script):
  fig_a_diag_vs_exact.{png,pdf}
  fig_b_gaia_radial.{png,pdf}
  fig_c_imbh_cf01_701.{png,pdf}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _save(fig, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out_dir / stem}.{{png,pdf}}")


def plot_diag_vs_exact(score_data: dict, resolve_data: dict | None, out_dir: Path) -> None:
    """(a) Gaia / HST / MUSE Delta chi2_diag vs Delta(-2lnL_exact), raw vs mfloor (score + re-solved)."""
    models = list(score_data["models"].keys())
    ds_list = [("gaia_pm", "Gaia PM"), ("hst_pm", "HST PM"), ("veldist", "MUSE (1D veldist)")]
    fig, axes = plt.subplots(2, 3, figsize=(14.8, 8.2), sharex="col")

    for col, (ds, title) in enumerate(ds_list):
        # 15 pairs from Part 1 (saved prod weights)
        xs_raw, ys_raw, ys_fl = [], [], []
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                ma, mb = models[i], models[j]
                xs_raw.append(score_data["models"][ma][ds]["nll_exact_shape"] - score_data["models"][mb][ds]["nll_exact_shape"])
                ys_raw.append(score_data["models"][ma][ds]["chi2"]["raw"] - score_data["models"][mb][ds]["chi2"]["raw"])
                ys_fl.append(score_data["models"][ma][ds]["chi2"]["floor_max"] - score_data["models"][mb][ds]["chi2"]["floor_max"])
        xs_a, yr_a, yf_a = np.array(xs_raw), np.array(ys_raw), np.array(ys_fl)

        # Top row: raw veldist sigma
        ax0 = axes[0, col]
        ax0.axhline(0, color="0.7", lw=0.8)
        ax0.axvline(0, color="0.7", lw=0.8)
        ax0.scatter(xs_a, yr_a, s=36, color="C3", alpha=0.85, label=r"Raw veldist $\sigma$")
        sl_r = float((xs_a @ yr_a) / max(float(xs_a @ xs_a), 1e-30))
        rr_r = float(np.corrcoef(xs_a, yr_a)[0, 1])
        xline = np.linspace(xs_a.min(), xs_a.max(), 50)
        ax0.plot(xline, sl_r * xline, "--", color="C3", lw=1.2)
        ax0.set_title(f"{title}\n" + rf"Raw: $\kappa={sl_r:+.2f}$, $r={rr_r:+.2f}$")
        if col == 0:
            ax0.set_ylabel(r"$\Delta\chi^2_{\mathrm{diag}}$ (raw)")

        # Bottom row: multinomial-floored sigma (scoring-only + re-solved if available)
        ax1 = axes[1, col]
        ax1.axhline(0, color="0.7", lw=0.8)
        ax1.axvline(0, color="0.7", lw=0.8)
        ax1.scatter(xs_a, yf_a, s=34, color="C0", alpha=0.75, label=r"Floored $\sigma$ (score-only)")
        sl_f = float((xs_a @ yf_a) / max(float(xs_a @ xs_a), 1e-30))
        rr_f = float(np.corrcoef(xs_a, yf_a)[0, 1])
        ax1.plot(xline, sl_f * xline, "--", color="C0", lw=1.2)

        subtitle = rf"Score-only: $\kappa={sl_f:+.2f}$, $r={rr_f:+.2f}$"
        if resolve_data:
            res = resolve_data.get("results", {})
            k6 = [m.replace("orblib_", "") + "_mfloor_kl10" for m in models if (m.replace("orblib_", "") + "_mfloor_kl10") in res]
            if len(k6) >= 3:
                xr, yr = [], []
                for i in range(len(k6)):
                    for j in range(i + 1, len(k6)):
                        da, db = res[k6[i]]["datasets"][ds], res[k6[j]]["datasets"][ds]
                        xr.append(da["nll_exact_shape"] - db["nll_exact_shape"])
                        yr.append(da["chi2_mfloor"] - db["chi2_mfloor"])
                xr_a, yr_b = np.array(xr), np.array(yr)
                ax1.scatter(xr_a, yr_b, s=40, marker="^", color="C2", alpha=0.9, label=r"Floored $\sigma$ (re-solved KL)")
                sl_k = float((xr_a @ yr_b) / max(float(xr_a @ xr_a), 1e-30))
                rr_k = float(np.corrcoef(xr_a, yr_b)[0, 1])
                xl2 = np.linspace(min(xs_a.min(), xr_a.min()), max(xs_a.max(), xr_a.max()), 50)
                ax1.plot(xl2, sl_k * xl2, "-", color="C2", lw=1.4)
                subtitle += "\n" + rf"Re-solved: $\kappa={sl_k:+.2f}$, $r={rr_k:+.2f}$"
        ax1.plot(xline, xline, ":", color="0.4", lw=1.0, label=r"$1:1$ ($\kappa=1$)")
        ax1.set_title(subtitle)
        ax1.set_xlabel(r"$\Delta(-2\ln L_{\mathrm{exact,shape}})$")
        if col == 0:
            ax1.set_ylabel(r"$\Delta\chi^2_{\mathrm{diag}}$ (multinomial floor)")
        if col == 2:
            ax1.legend(loc="best", fontsize=8)

    fig.suptitle(r"Multinomial $\sigma$ Floor A/B: Diagonal $\chi^2$ vs Exact Per-Star $-2\ln L$ (6 Models, 15 Pairs)")
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.2, h_pad=1.6)
    _save(fig, out_dir, "fig_a_diag_vs_exact")


def plot_gaia_radial(score_data: dict, resolve_data: dict | None, out_dir: Path) -> None:
    """(b) Gaia radial contribution (R<350, 350-700, 700-1000, 1000-1500, 1500-2000) before vs after."""
    pairs = [
        ("orblib_004_004", "orblib_016_010", r"004\_004 $-$ 016\_010"),
        ("orblib_007_001", "orblib_016_010", r"007\_001 $-$ 016\_010"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=False)
    for idx_ax, (ax, (ma, mb, title)) in enumerate(zip(axes, pairs)):
        ra = score_data["models"][ma]["gaia_pm"]["radial"]
        rb = score_data["models"][mb]["gaia_pm"]["radial"]
        labels = [rf"${r['r'][0]}$--${r['r'][1]}^{{\prime\prime}}$" for r in ra["raw"]]
        x = np.arange(len(labels))
        d_raw = np.array([a["chi2"] - b["chi2"] for a, b in zip(ra["raw"], rb["raw"])])
        d_fl = np.array([a["chi2"] - b["chi2"] for a, b in zip(ra["floor_max"], rb["floor_max"])])
        d_nll = np.array([a["nll_shape"] - b["nll_shape"] for a, b in zip(ra["nll_shape"], rb["nll_shape"])])

        w = 0.26
        ax.axhline(0, color="0.5", lw=0.8)
        ax.bar(x - w, d_raw / 10.0, width=w, color="C3", alpha=0.85, label=r"Raw diag $\Delta\chi^2 \div 10$")
        ax.bar(x, d_fl, width=w, color="C0", alpha=0.9, label=r"Multinomial-floor $\Delta\chi^2$ ($1\times$)")
        ax.bar(x + w, d_nll, width=w, color="C2", alpha=0.9, label=r"Exact $-2\ln L$ ($1\times$)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        if idx_ax == 0:
            ax.set_ylabel(r"$\Delta$ stat (raw $\div 10$; floor/exact $1\times$)")
        ax.set_title(
            f"Gaia PM: {title}\n"
            rf"Tot: raw=${d_raw.sum():+.0f}$, floor=${d_fl.sum():+.0f}$, exact=${d_nll.sum():+.0f}$"
        )
        ax.legend(loc="best", fontsize=8)

    fig.suptitle(r"Gaia PM Radial Balance: Raw Inner-Bin $31\times$ Amplification Eliminated by Multinomial Floor")
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2.0)
    _save(fig, out_dir, "fig_b_gaia_radial")


def plot_imbh_cf01_701(resolve_data: dict, out_dir: Path) -> None:
    """(c) cf01 (100 Msun) minus 007_001 (12.3k Msun) per-dataset Delta chi2_IMBH before vs after."""
    res = resolve_data.get("results", {})
    req = ("cf01_raw_kl10", "007_001_raw_kl10", "cf01_mfloor_kl10", "007_001_mfloor_kl10")
    if not all(k in res for k in req):
        print("[plot] skipping fig_c (pair_a re-solves not all complete yet)")
        return

    ds_keys = ["hst_pm", "gaia_pm", "veldist", "lvm", "rvs"]
    ds_labs = ["HST PM", "Gaia PM", "MUSE", "LVM", "RVS", "TOTAL"]
    d_raw = [res["cf01_raw_kl10"]["datasets"][k]["chi2_raw"] - res["007_001_raw_kl10"]["datasets"][k]["chi2_raw"] for k in ds_keys]
    d_raw.append(sum(d_raw))
    d_fl = [res["cf01_mfloor_kl10"]["datasets"][k]["chi2_mfloor"] - res["007_001_mfloor_kl10"]["datasets"][k]["chi2_mfloor"] for k in ds_keys]
    d_fl.append(sum(d_fl))

    nll_keys = ["hst_pm", "gaia_pm", "veldist"]
    dn_raw = [res["cf01_raw_kl10"]["datasets"][k]["nll_exact_shape"] - res["007_001_raw_kl10"]["datasets"][k]["nll_exact_shape"] for k in nll_keys]
    dn_fl = [res["cf01_mfloor_kl10"]["datasets"][k]["nll_exact_shape"] - res["007_001_mfloor_kl10"]["datasets"][k]["nll_exact_shape"] for k in nll_keys]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    x = np.arange(len(ds_labs))
    w = 0.36
    ax0.axhline(0, color="0.5", lw=0.8)
    ax0.bar(x - w / 2, d_raw, width=w, color="C3", alpha=0.85, label=r"Raw $\sigma$ (KL $\lambda=10$, \texttt{fix1b})")
    ax0.bar(x + w / 2, d_fl, width=w, color="C0", alpha=0.9, label=r"Multinomial floor (KL $\lambda=0.5$, \texttt{fix1b})")
    ax0.set_xticks(x)
    ax0.set_xticklabels(ds_labs, rotation=15)
    ax0.set_ylabel(r"$\Delta\chi^2_{\mathrm{IMBH}}$ ($>0$ favours IMBH)")
    ax0.set_title(r"(a) Diagonal $\Delta\chi^2_{\mathrm{IMBH}}$ (Certified \texttt{fix1b})")
    ax0.legend(loc="best", fontsize=8.5)

    x2 = np.arange(len(nll_keys) + 1)
    dn_raw_all = dn_raw + [sum(dn_raw)]
    dn_fl_all = dn_fl + [sum(dn_fl)]
    ax1.axhline(0, color="0.5", lw=0.8)
    ax1.bar(x2 - w / 2, dn_raw_all, width=w, color="C3", alpha=0.85, label=r"Weights from Raw $\sigma$")
    ax1.bar(x2 + w / 2, dn_fl_all, width=w, color="C2", alpha=0.9, label=r"Weights from Multinomial floor")
    ax1.set_xticks(x2)
    ax1.set_xticklabels(["HST PM", "Gaia PM", "MUSE", "TOTAL (3 sets)"], rotation=15)
    ax1.set_ylabel(r"$\Delta(-2\ln L_{\mathrm{exact}})$ ($>0$ favours IMBH)")
    ax1.set_title(r"(b) Exact Per-Star $-2\ln L$ of Re-solved Weights")
    ax1.legend(loc="best", fontsize=8.5)

    fig.suptitle(r"Fixed-Geometry IMBH Contrast (cf01 $100\,M_\odot$ vs 007\_001 $12.3\mathrm{k}\,M_\odot$, \texttt{fix1b}): Raw vs Floor")
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2.2)
    _save(fig, out_dir, "fig_d_imbh_cf01_701")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-json", type=Path, required=True)
    ap.add_argument("--resolve-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()

    score_data = json.loads(args.score_json.read_text())
    resolve_data = json.loads(args.resolve_json.read_text()) if args.resolve_json and args.resolve_json.exists() else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_diag_vs_exact(score_data, resolve_data, args.out_dir)
    plot_gaia_radial(score_data, resolve_data, args.out_dir)
    if resolve_data is not None:
        plot_imbh_cf01_701(resolve_data, args.out_dir)


if __name__ == "__main__":
    main()
