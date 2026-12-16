#!/usr/bin/env python3
"""Plot the Fix 1A + Fix 1B + Fix 3b (Pareto) causal proof & dynamite-v2 benchmark comparison.

Strictly respects global ~/.matplotlib/matplotlibrc (never overrides rcParams).
Reads:
  - v2_fix1ab_proof.json (cf01_mbh_100 vs 007_001 across Fix 1A, Fix 1A+1B, Fix 1A+1B+Pareto)
  - benchmark_v2_audit.json (3-model end-to-end dynamite-v2 benchmark: m100_const, m20k_const, m20k_optb)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path("/Users/pesmith/research/veldist/experiments/fitstat/inference/grid_v2_figs")


def plot_fix1ab_proof(proof_json: Path) -> None:
    d = json.loads(proof_json.read_text())
    m100 = d["cf01_mbh_100"]["regimes"]
    m12k = d["007_001"]["regimes"]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6), constrained_layout=True)

    # Panel (a): 40-shell 3D luminous mass conservation ratio across all radii
    ax = axes[0]
    for tag, lab, col, ls in [
        ("fix1a_only_mu1e5", r"Fix 1A only ($\mu=10^5$)", "C0", "--"),
        ("fix1ab_mu1e5_rho01", r"Fix 1A+1B ($\rho=0.1$)", "C1", "-"),
        ("fix1ab_pareto", r"Fix 1A+1B+Pareto", "C2", "-."),
    ]:
        if tag not in m12k:
            continue
        sh = m12k[tag]["shell_audit"]
        edges = np.asarray(sh["shell_edges_arcsec"])
        rmid = np.sqrt(np.maximum(edges[:-1], 0.15) * edges[1:])
        rat = np.asarray(sh["shell_ratios"])
        ax.plot(rmid, rat, color=col, ls=ls, lw=2.0, label=lab)
    ax.axhspan(0.98, 1.02, color="0.85", alpha=0.5, label=r"$\pm 2\%$ target band")
    ax.axhline(1.0, color="0.3", lw=1.0, ls=":")
    ax.axvline(16.7, color="0.45", lw=1.0, ls=":")
    ax.text(18.5, 1.028, r"core/outer split ($16.7''$)", fontsize=10, color="0.35")
    ax.set_xscale("log")
    ax.set_xlim(0.3, 3500.0)
    ax.set_ylim(0.945, 1.045)
    ax.set_xlabel(r"3D Shell Radius $r$ [arcsec]")
    ax.set_ylabel(r"$M_{\rm mod}(r_k) / M_{\rm obs}(r_k)$")
    ax.set_title(r"(a) 40-Shell 3D Mass Conservation (007\_001)")
    ax.legend(loc="lower left", frameon=True, fontsize=10.0)

    # Panel (b): Uncontaminated Delta chi2(M_BH=100 - 12.3k) by radial region
    ax = axes[1]
    regimes = [
        ("baseline", "Grid v1\nBaseline"),
        ("fix1a_only_mu1e5", "Fix 1A\n(uniform $w$)"),
        ("fix1ab_mu1e5_rho01", "Fix 1A+1B\n($\\rho=0.1$)"),
        ("fix1ab_pareto", "Fix 1A+1B\n+Pareto"),
    ]
    # Baseline values from verified forensic diff_cf01_vs_701.json
    base_vals = {
        "HST_in": +3171.0,
        "HST_out": -5501.0,
        "Gaia": -2535.0,
        "Total": -5480.4,
    }

    def get_deltas(key: str) -> dict[str, float]:
        if key == "baseline":
            return base_vals
        e1, e2 = m100[key], m12k[key]
        h1_in = sum(e1["hst_ring_chi2"].get(k, 0.0) for k in ("hst_0_15", "hst_15_30", "hst_30_50", "hst_50_100"))
        h2_in = sum(e2["hst_ring_chi2"].get(k, 0.0) for k in ("hst_0_15", "hst_15_30", "hst_30_50", "hst_50_100"))
        h1_out = e1["hst_ring_chi2"].get("hst_100_320", 0.0) + e1["hst_ring_chi2"].get("hst_320_400", 0.0)
        h2_out = e2["hst_ring_chi2"].get("hst_100_320", 0.0) + e2["hst_ring_chi2"].get("hst_320_400", 0.0)
        return {
            "HST_in": h1_in - h2_in,
            "HST_out": h1_out - h2_out,
            "Gaia": e1["per_ds_kin"].get("gaia_pm", 0.0) - e2["per_ds_kin"].get("gaia_pm", 0.0),
            "Total": e1["kinchi2_unweighted"] - e2["kinchi2_unweighted"],
        }

    x = np.arange(len(regimes))
    w = 0.20
    vals = [get_deltas(k) for k, _ in regimes]
    ax.bar(x - 1.5 * w, [v["HST_in"] for v in vals], w, label=r"HST $<100''$ (IMBH core)", color="#0072B2")
    ax.bar(x - 0.5 * w, [v["HST_out"] for v in vals], w, label=r"HST $>100''$", color="#E69F00")
    ax.bar(x + 0.5 * w, [v["Gaia"] for v in vals], w, label=r"Gaia DR4 PM", color="#009E73")
    ax.bar(x + 1.5 * w, [v["Total"] for v in vals], w, label=r"Total $\Delta\chi^2_{\rm kin}$", color="#222222", edgecolor="white", lw=0.6)
    ax.axhline(0.0, color="0.3", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in regimes], fontsize=10.5)
    ax.set_ylabel(r"$\Delta \chi^2_{\rm kin}(100\,M_\odot - 12.3\mathrm{k}\,M_\odot)$")
    ax.set_title(r"(b) IMBH Signal ($>0$ Favors $12.3\mathrm{k}\,M_\odot$ IMBH)")
    ax.legend(loc="lower right", frameon=True, fontsize=9.8)

    out_png = FIG_DIR / "fix1ab_causal_proof.png"
    out_pdf = FIG_DIR / "fix1ab_causal_proof.pdf"
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


def plot_benchmark_v2(bench_json: Path) -> None:
    d = json.loads(bench_json.read_text())
    mods = d["models"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), constrained_layout=True)

    # Panel (a): 40-shell mass conservation for all 3 fresh dynamite-v2 models
    ax = axes[0]
    edges = np.zeros(41)
    for i in range(1, 40):
        edges[i] = 10.0 ** (-0.5 + (3.7 - (-0.5) + np.log10(0.5)) * i / 40)
    edges[40] = 10.0 ** 5.7
    rmid = np.sqrt(np.maximum(edges[:-1], 0.15) * edges[1:])
    labels = {
        "bench_00_m100_const": r"$M_{\rm BH}=100$, Const $M/L$",
        "bench_01_m20k_const": r"$M_{\rm BH}=20\mathrm{k}$, Const $M/L$",
        "bench_02_m20k_optb": r"$M_{\rm BH}=20\mathrm{k}$, Option B",
    }
    cols = ["#0072B2", "#D55E00", "#009E73"]
    for m, col in zip(mods, cols):
        ax.plot(rmid, m["shell40_ratios"], lw=2.0, color=col, label=labels.get(m["tag"], m["tag"]))
    ax.axhspan(0.98, 1.02, color="0.85", alpha=0.5, label=r"$\pm 2\%$ band")
    ax.axhline(1.0, color="0.3", lw=1.0, ls=":")
    ax.axvline(15.0, color="0.45", lw=1.0, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(0.2, 3500.0)
    ax.set_ylim(0.925, 1.065)
    ax.set_xlabel(r"3D Shell Radius $r$ [arcsec]")
    ax.set_ylabel(r"$M_{\rm mod}(r_k) / M_{\rm obs}(r_k)$")
    ax.set_title(r"(a) 40-Shell Mass Conservation")
    ax.legend(loc="lower left", frameon=True, fontsize=9.2)

    # Panel (b): PA-corrected Gaia DR4 sigma_R and sigma_T
    ax = axes[1]
    rings0 = mods[0]["unweighted_eval"]["gaia_rings_pa_corrected"]
    r_g = [x["r_med"] for x in rings0]
    ax.plot(r_g, [x["data"]["med_sigR"] for x in rings0], "ko-", lw=2.2, label=r"Gaia DR4 $\sigma_R$")
    ax.plot(r_g, [x["data"]["med_sigT"] for x in rings0], "ko--", mfc="white", lw=1.8, label=r"Gaia DR4 $\sigma_T$")
    for m, col in zip(mods, cols):
        rg = m["unweighted_eval"]["gaia_rings_pa_corrected"]
        ax.plot([x["r_med"] for x in rg], [x["model"]["med_sigR"] for x in rg], "s-", color=col, lw=1.8, label=labels.get(m["tag"], m["tag"]) + r" ($\sigma_R$)")
        ax.plot([x["r_med"] for x in rg], [x["model"]["med_sigT"] for x in rg], "s--", mfc="white", color=col, lw=1.3)
    ax.set_xlabel(r"Projected Radius $R$ [arcsec]")
    ax.set_ylabel(r"Gaia DR4 PM Dispersion [km s$^{-1}$]")
    ax.set_title(r"(b) PA-Corrected Gaia $\sigma_R, \sigma_T$")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Panel (c): PA-corrected Gaia DR4 anisotropy sigma_T / sigma_R
    ax = axes[2]
    ax.plot(r_g, [x["data"]["sigT_over_sigR"] for x in rings0], "ko-", lw=2.3, label=r"Gaia DR4 data ($+14.3^\circ$)")
    for m, col in zip(mods, cols):
        rg = m["unweighted_eval"]["gaia_rings_pa_corrected"]
        ax.plot([x["r_med"] for x in rg], [x["model"]["sigT_over_sigR"] for x in rg], "s-", color=col, lw=1.9, label=labels.get(m["tag"], m["tag"]))
    ax.axhline(1.0, color="0.4", lw=1.0, ls=":")
    ax.set_xlabel(r"Projected Radius $R$ [arcsec]")
    ax.set_ylabel(r"$\sigma_T / \sigma_R$")
    ax.set_title(r"(c) Outer Anisotropy $\sigma_T / \sigma_R$")
    ax.legend(loc="lower right", frameon=True, fontsize=9.2)

    out_png = FIG_DIR / "benchmark_v2_summary.png"
    out_pdf = FIG_DIR / "benchmark_v2_summary.pdf"
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


def plot_d5250_diagnosis(bench_json: Path, d5250_json: Path, proof_json: Path, kam_json: Path) -> None:
    b = json.loads(bench_json.read_text())
    d5 = json.loads(d5250_json.read_text())["cf07_d5250_v2_pareto"]
    pr = json.loads(proof_json.read_text())["007_001"]["regimes"]["fix1ab_pareto"]
    km = json.loads(kam_json.read_text())["kam01_mild"]["w1"]

    m_const = b["models"][1]  # bench_01_m20k_const
    m_optb = b["models"][2]   # bench_02_m20k_optb

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), constrained_layout=True)

    # Panel (a): Fractional outer Gaia sigma_R / sigma_R,data (isolating virial wall from D scaling)
    ax = axes[0]
    def _extract_ratio(rings, key="med_sigR"):
        rs = [x["r_med"] for x in rings]
        rats = [x["model"][key] / x["data"][key] for x in rings]
        return rs, rats

    r1, q1 = _extract_ratio(m_const["unweighted_eval"]["gaia_rings_pa_corrected"])
    r2, q2 = _extract_ratio(m_optb["unweighted_eval"]["gaia_rings_pa_corrected"])
    r5, q5 = _extract_ratio(d5["unweighted_eval"]["gaia_rings_pa_corrected"])
    rk = [0.5 * (x["r0"] + x["r1"]) for x in km["gaia_pm_mod_rings"]]
    qk = [xm["med_sigR"] / xd["med_sigR"] for xm, xd in zip(km["gaia_pm_mod_rings"], km["gaia_pm_data_rings"])]

    ax.plot(r1, q1, "o-", color="#0072B2", lw=2.2, label=r"Grid v2 Const $M/L$ ($D=5.494$ kpc)")
    ax.plot(r2, q2, "s-", color="#009E73", lw=2.0, label=r"Grid v2 Option B ($\alpha_{\rm seg}=1, D=5.494$ kpc)")
    ax.plot(r5, q5, "D--", color="#D55E00", lw=2.2, label=r"cf07 Fix 1A+1B+Pareto ($D=5.25$ kpc, $\Upsilon_r=2.78$)")
    ax.plot(rk, qk, "^:", color="#CC79A7", lw=2.0, label=r"kam01\_mild ceiling (HST PM $+24\mathrm{k}$ penalty)")
    ax.axhline(1.0, color="0.25", lw=1.1, ls="-")
    ax.axhspan(0.95, 1.05, color="0.88", alpha=0.5, label=r"$\pm 5\%$ band")
    ax.set_xlabel(r"Projected Radius $R$ [arcsec]")
    ax.set_ylabel(r"Gaia DR4 $\sigma_{R,\mathrm{mod}} / \sigma_{R,\mathrm{data}}$")
    ax.set_title(r"(a) Outer Gaia $\sigma_R$ Excess Persists at $D=5.25$ kpc")
    ax.set_ylim(0.92, 1.20)
    ax.legend(loc="lower right", frameon=True, fontsize=9.0)

    # Panel (b): Per-dataset unweighted chi2 across MUSE, LVM, Gaia RVS, and Gaia PM (/10)
    ax = axes[1]
    models_bar = [
        ("007_001\n(v1 base)", {"veldist": 3947.5, "lvm": 1518.3, "rvs": 1826.6, "gaia10": 5867.2}),
        ("v2 Const\n(5.494 kpc)", {
            "veldist": m_const["unweighted_eval"]["per_ds_kin"]["veldist"],
            "lvm": m_const["unweighted_eval"]["per_ds_kin"]["lvm"],
            "rvs": m_const["unweighted_eval"]["per_ds_kin"]["rvs"],
            "gaia10": m_const["unweighted_eval"]["per_ds_kin"]["gaia_pm"] / 10.0,
        }),
        ("v2 Opt B\n(5.494 kpc)", {
            "veldist": m_optb["unweighted_eval"]["per_ds_kin"]["veldist"],
            "lvm": m_optb["unweighted_eval"]["per_ds_kin"]["lvm"],
            "rvs": m_optb["unweighted_eval"]["per_ds_kin"]["rvs"],
            "gaia10": m_optb["unweighted_eval"]["per_ds_kin"]["gaia_pm"] / 10.0,
        }),
        ("cf07 v2\n(5.25 kpc)", {
            "veldist": d5["unweighted_eval"]["per_ds_kin"]["veldist"],
            "lvm": d5["unweighted_eval"]["per_ds_kin"]["lvm"],
            "rvs": d5["unweighted_eval"]["per_ds_kin"]["rvs"],
            "gaia10": d5["unweighted_eval"]["per_ds_kin"]["gaia_pm"] / 10.0,
        }),
        ("kam01\n(ceiling)", {
            "veldist": km["chi2_by_tag"]["set0/"],
            "lvm": km["chi2_by_tag"]["set2/"],
            "rvs": km["chi2_by_tag"]["set4/"],
            "gaia10": km["chi2_by_tag"]["set3/"] / 10.0,
        }),
    ]
    x = np.arange(len(models_bar))
    w = 0.20
    ax.bar(x - 1.5 * w, [v["gaia10"] for _, v in models_bar], w, color="#0072B2", label=r"Gaia PM $\chi^2 / 10$")
    ax.bar(x - 0.5 * w, [v["veldist"] for _, v in models_bar], w, color="#E69F00", label=r"MUSE LOSVD $\chi^2$")
    ax.bar(x + 0.5 * w, [v["lvm"] for _, v in models_bar], w, color="#009E73", label=r"LVM GH $\chi^2$")
    ax.bar(x + 1.5 * w, [v["rvs"] for _, v in models_bar], w, color="#CC79A7", label=r"Gaia RVS $\chi^2$")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for lab, _ in models_bar], fontsize=9.8)
    ax.set_ylabel(r"Unweighted Dataset $\chi^2$")
    ax.set_title(r"(b) Outer \& LOS Dataset Fit Quality ($D=5.25$ vs $5.494$ kpc)")
    ax.legend(loc="upper right", frameon=True, fontsize=9.2)

    out_png = FIG_DIR / "d5250_vs_d5494_diagnosis.png"
    out_pdf = FIG_DIR / "d5250_vs_d5494_diagnosis.pdf"
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    p_proof = FIG_DIR / "v2_fix1ab_proof.json"
    p_bench = FIG_DIR / "benchmark_v2_audit.json"
    p_d5250 = FIG_DIR / "d5250_cf07_audit.json"
    p_kam = FIG_DIR / "kamann_proto_results.json"
    if p_proof.exists():
        plot_fix1ab_proof(p_proof)
    if p_bench.exists():
        plot_benchmark_v2(p_bench)
    if p_bench.exists() and p_d5250.exists() and p_proof.exists() and p_kam.exists():
        plot_d5250_diagnosis(p_bench, p_d5250, p_proof, p_kam)
