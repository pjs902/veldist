"""Generate incremental NNLS hill-climbing figures.

Strictly uses the user's global ~/.matplotlib/matplotlibrc without modifying rcParams.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path("/Users/pesmith/research/veldist/experiments/fitstat/nnls_hillclimb")
FIGS_DIR = BASE_DIR / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)


def plot_fig01_step0_baseline() -> Path:
    """Plot Step 0 plain .dat Gram breakdown (566 s) and MKL Zen 4 ISA dispatch."""
    prof_path = BASE_DIR / "step0_012_plain_kl10_prod_gram_profile.json"
    with prof_path.open() as fh:
        prof = json.load(fh)

    totals: dict[str, float] = defaultdict(float)
    for ph in prof["phases"]:
        if "seconds" in ph:
            totals[ph["name"]] += float(ph["seconds"])

    total_s = float(prof["total_seconds"])
    peak_gib = float(prof["peak_rss_gib"])

    # Aggregate into clean, physically meaningful buckets
    pm_read_pack = (
        totals["set1/kin_pack"]
        + totals["set3/read_vel_histograms"]
        + totals["set3/kin_pack"]
        + sum(v for k, v in totals.items() if k.startswith("set1/read_group") or k.startswith("set1/prj_group"))
    )
    losvd_read_dsyrk = (
        totals["set0/read_vel_histograms"]
        + totals["set0/dsyrk"]
        + totals["set2/read_vel_histograms"]
        + totals["set2/dsyrk"]
        + totals["set4/read_vel_histograms"]
        + totals["set4/dsyrk"]
        + sum(v for k, v in totals.items() if "prepare_kinematic_block" in k)
    )
    groups = [
        (r"PM \texttt{dsyrk} (HST + Gaia)", totals["set1/dsyrk"] + totals["set3/dsyrk"]),
        (r"PM read \& pack (HST + Gaia)", pm_read_pack),
        (r"Intrinsic mass \texttt{dsyrk}", totals["intrinsic/dsyrk"]),
        (r"1D LOSVD read \& \texttt{dsyrk}", losvd_read_dsyrk),
        (
            r"Finalize \& cross-matvec",
            totals["finalize"]
            + sum(v for k, v in totals.items() if "cross_matvec" in k),
        ),
    ]
    accounted = sum(v for _, v in groups)
    groups.append((r"Other / Python overhead", max(0.0, total_s - accounted)))
    groups.sort(key=lambda kv: kv[1], reverse=True)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(16.5, 6.2))

    # Left panel: horizontal bar breakdown of 566 s Gram build
    labels = [g[0] for g in groups][::-1]
    vals = [g[1] for g in groups][::-1]
    colors = ["gray", "mediumpurple", "orange", "seagreen", "dodgerblue", "firebrick"]
    y_pos = np.arange(len(labels))
    bars = ax0.barh(y_pos, vals, color=colors[: len(vals)], edgecolor="k")
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(labels)
    ax0.set_xlabel(r"Wall time [s]")
    ax0.set_title(
        rf"Step 0 Gram Build ({total_s:.0f}\,s, Peak {peak_gib:.1f}\,GiB)"
    )
    ax0.set_xlim(0, max(vals) * 1.46)
    for bar, val in zip(bars, vals):
        pct = 100.0 * val / total_s
        ax0.text(
            val + 4.5,
            bar.get_y() + bar.get_height() / 2.0,
            rf"{val:.1f}\,s ({pct:.0f}\%)",
            va="center",
            ha="left",
            fontsize=16,
        )

    # Right panel: MKL ISA dispatch probe on AMD EPYC 9454 (Zen 4), 16 threads
    isa_labels = [
        r"\texttt{AVX2}",
        r"Default",
        r"\texttt{AVX512}",
        r"\texttt{AVX512\_E4}",
    ]
    gflops = [74.0, 132.0, 143.0, 177.0]
    isa_colors = ["gray", "dodgerblue", "seagreen", "firebrick"]
    x_pos = np.arange(len(isa_labels))
    bars1 = ax1.bar(x_pos, gflops, color=isa_colors, edgecolor="k", width=0.58)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(isa_labels)
    ax1.set_ylabel(r"\texttt{dsyrk} throughput [GFLOP/s]")
    ax1.set_title(r"oneMKL Dispatch on EPYC 9454 (Zen 4, 16t)")
    ax1.set_ylim(0, 215)
    for bar, gf in zip(bars1, gflops):
        rel = gf / 132.0
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            gf + 5.0,
            rf"{gf:.0f} ({rel:.2f}$\times$)",
            va="bottom",
            ha="center",
            fontsize=16,
        )

    out_path = FIGS_DIR / "fig01_step0_baseline_breakdown.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig02_milestone2_fix1b() -> Path:
    """Plot Milestone 2 exact-KKT leaderboard on 012_kl10_fix1b (Track B + Track A E2E)."""
    data_dir = BASE_DIR / "data"
    with (data_dir / "step0_012_plain_kl10_fix1b_result.json").open() as fh:
        step0 = json.load(fh)
    with (data_dir / "track_b_v6_leaderboard.json").open() as fh:
        tb = json.load(fh)

    admm_tot = float(step0["admm_total_s"])
    admm_chol = float(step0["chol_45k_s"])
    admm_iter = float(step0["admm_iter_s"])
    admm_pol = float(step0["polish_s"])

    # Certified Track B rows on 012_kl10_fix1b, sorted fastest-first
    cert_rows = [
        r for r in tb["rows"]
        if r["regime"] == "012_kl10_fix1b" and r["certified"]
    ]
    cert_rows.sort(key=lambda r: float(r["total_s"]))

    name_map = {
        "WSEQP (c=1500)": r"\texttt{WSEQP} (0 FO)",
        "SPG-BB + diag_preg + Pol (f=25)": r"\texttt{SPG-BB} + Pol (\texttt{diag})",
        "SPG(25)+WSEQP kl_iso": r"\texttt{SPG(25)+WSEQP} (\texttt{kl\_iso})",
        "SPG(20)+WSEQP diag_preg": r"\texttt{SPG(20)+WSEQP} (\texttt{diag})",
        "SPG(25)+WSEQP none": r"\texttt{SPG(25)+WSEQP} (\texttt{none})",
        "SPG(25)+WSEQP ruiz5": r"\texttt{SPG(25)+WSEQP} (\texttt{ruiz5})",
        "SPG(35)+WSEQP diag_preg": r"\texttt{SPG(35)+WSEQP} (\texttt{diag})",
    }

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(17.5, 6.8))

    # Left panel: Track B QP solve wall time (stacked: Setup+FO / Cholesky / Active-set & Inner)
    labels = [r"Baseline \texttt{ADMM} (45k Chol)"]
    s_fo = [admm_iter]
    s_chol = [admm_chol]
    s_pol = [admm_pol]
    tots = [admm_tot]

    for r in cert_rows:
        labels.append(name_map.get(r["method"], r["method"].replace("_", r"\_")))
        fo = float(r["setup_s"]) + float(r["fo_s"])
        ch = float(r["polish_chol_s"])
        po = max(0.0, float(r["polish_s"]) - ch)
        s_fo.append(fo)
        s_chol.append(ch)
        s_pol.append(po)
        tots.append(float(r["total_s"]))

    labels = labels[::-1]
    s_fo = np.array(s_fo[::-1])
    s_chol = np.array(s_chol[::-1])
    s_pol = np.array(s_pol[::-1])
    tots = np.array(tots[::-1])
    y = np.arange(len(labels))

    ax0.barh(y, s_fo, color="dodgerblue", edgecolor="k", label=r"First-order / ADMM iters")
    ax0.barh(y, s_chol, left=s_fo, color="firebrick", edgecolor="k", label=r"Cholesky (\texttt{dpotrf})")
    ax0.barh(y, s_pol, left=s_fo + s_chol, color="seagreen", edgecolor="k", label=r"Active-set / inner QP")

    ax0.set_yticks(y)
    ax0.set_yticklabels(labels)
    ax0.set_xlabel(r"QP solve wall time [s] (16t, Zen 4)")
    ax0.set_title(r"Track B Exact-KKT QP Solve (\texttt{012\_kl10\_fix1b})")
    ax0.set_xlim(0, admm_tot * 1.36)
    for yi, tot in zip(y, tots):
        sp = admm_tot / tot
        tag = rf"{tot:.1f}\,s ($1.0\times$)" if abs(sp - 1.0) < 0.05 else rf"{tot:.1f}\,s (${sp:.1f}\times$)"
        ax0.text(tot + 3.0, yi, tag, va="center", ha="left", fontsize=15)
    ax0.legend(loc="lower right", frameon=True, fontsize=14)

    # Right panel: End-to-End wall time & Peak RAM (Baseline vs Track A v6 Matrix-Free)
    step0_e2e_wall = float(step0["wall_s"]) - float(step0["cache_save_s"])
    step0_gram = float(step0["gram_s"]) - float(step0["cache_save_s"])
    step0_other = max(0.0, step0_e2e_wall - step0_gram - admm_tot)

    # Track A v6 first exact-KKT certification on 012_kl10_fix1b
    mf_load = 47.33
    mf_fo = 13.39
    mf_gram = 250.55
    mf_solve_rest = 277.75 - 250.55
    mf_tot = 338.47
    mf_rss = 24.4

    # Track B best + uncontended Gram reference (566 s + 23.4 s = 589.4 s)
    tb_gram_uncont = 566.01
    tb_best = float(cert_rows[0]["total_s"])
    tb_e2e = tb_gram_uncont + tb_best

    x_labels = [
        r"Baseline" + "\n" + r"(54.4\,GiB)",
        r"45k Gram +" + "\n" + r"\texttt{WSEQP} (54\,GiB)",
        r"Matrix-Free v6" + "\n" + r"(24.4\,GiB)",
    ]
    x = np.arange(len(x_labels))
    w = 0.52

    b_load = np.array([step0_gram + step0_other, tb_gram_uncont, mf_load])
    b_subg = np.array([0.0, 0.0, mf_gram])
    b_solv = np.array([admm_tot, tb_best, mf_fo + mf_solve_rest])
    e2e_tots = b_load + b_subg + b_solv

    ax1.bar(x, b_load, width=w, color="steelblue", edgecolor="k", label=r"45k Gram / Compact-$A$ load")
    ax1.bar(x, b_subg, width=w, bottom=b_load, color="orange", edgecolor="k", label=r"MF sub-Gram $G_{WW}$ (v7 target)")
    ax1.bar(x, b_solv, width=w, bottom=b_load + b_subg, color="seagreen", edgecolor="k", label=r"QP solve + KKT cert")

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel(r"End-to-end NNLS wall time [s]")
    ax1.set_title(r"End-to-End Exact-KKT (\texttt{symd=0}, $|S|=3251$)")
    ax1.set_ylim(0, max(e2e_tots) * 1.24)
    for xi, tot in zip(x, e2e_tots):
        sp = step0_e2e_wall / tot
        ax1.text(
            xi,
            tot + 18.0,
            rf"{tot:.0f}\,s (${sp:.2f}\times$)",
            va="bottom",
            ha="center",
            fontsize=15,
        )
    ax1.legend(loc="upper right", frameon=True, fontsize=14)

    out_path = FIGS_DIR / "fig02_milestone2_fix1b_leaderboard.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig03_v9_breakthrough() -> Path:
    """Plot Milestone 3: Track B v7b (16.9x), Track A v9 Matrix-Free (8.5x E2E), & Zen 4 Roofline."""
    data_dir = BASE_DIR / "data"
    with (data_dir / "step0_012_plain_kl10_fix1b_result.json").open() as fh:
        step0 = json.load(fh)
    with (data_dir / "track_b_v7_leaderboard.json").open() as fh:
        tb7 = json.load(fh)
    with (data_dir / "track_a_v9_leaderboard.json").open() as fh:
        ta9 = json.load(fh)

    step0_e2e = float(step0["wall_s"]) - float(step0["cache_save_s"])
    step0_gram = float(step0["gram_s"]) - float(step0["cache_save_s"])
    admm_tot = float(step0["admm_total_s"])
    step0_other = max(0.0, step0_e2e - step0_gram - admm_tot)

    # Extract Track B v7b best on 012_kl10_fix1b and 012_ridge003_prod
    tb_fix = {r["method"]: r for r in tb7["rows"] if r["regime"] == "012_kl10_fix1b" and r["certified"]}
    tb_best = float(tb_fix["WSEQP v7b (adaptive)"]["total_s"])

    # Extract Track A v9 best (MP and pure f64)
    ta_map = {r["method"]: r for r in ta9["rows"]}
    ta_mp = ta_map["MF-WSEQP-MP v9 (f32-disc+f64-cert)"]
    ta_f64 = ta_map["MF-WSEQP v9 (pure f64 + tight-U)"]

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(20.5, 6.4))

    # Panel A: End-to-end exact-KKT progression on 012_kl10_fix1b (16t, Zen 4)
    stages = [
        r"Baseline" + "\n" + r"54.4\,GiB",
        r"v6 MF-SPG" + "\n" + r"24.4\,GiB",
        r"v7b MF" + "\n" + r"24.5\,GiB",
        r"v9 MF f64" + "\n" + r"24.5\,GiB",
        r"v9 MF-MP" + "\n" + r"24.5\,GiB",
    ]
    b_load = np.array([step0_gram + step0_other, 47.33, 49.59, float(ta_f64["load_s"]), float(ta_mp["load_s"])])
    b_subg = np.array([0.0, 250.55, 136.80, float(ta_f64["gram_sub_s"]), float(ta_mp["gram_sub_s"])])
    b_solv = np.array([
        admm_tot,
        338.47 - 47.33 - 250.55,
        203.83 - 49.59 - 136.80,
        float(ta_f64["solve_s"]) - float(ta_f64["gram_sub_s"]),
        float(ta_mp["solve_s"]) - float(ta_mp["gram_sub_s"]),
    ])
    tots_e2e = b_load + b_subg + b_solv
    x0 = np.arange(len(stages))
    w0 = 0.56
    ax0.bar(x0, b_load, width=w0, color="steelblue", edgecolor="k", label=r"45k Gram / Load")
    ax0.bar(x0, b_subg, width=w0, bottom=b_load, color="orange", edgecolor="k", label=r"Sub-Gram $G_{WW}$")
    ax0.bar(x0, b_solv, width=w0, bottom=b_load + b_subg, color="seagreen", edgecolor="k", label=r"QP + KKT cert")
    ax0.set_xticks(x0)
    ax0.set_xticklabels(stages, fontsize=14)
    ax0.set_ylabel(r"End-to-end wall time [s]")
    ax0.set_title(r"Track A E2E Hill-Climb (\texttt{012\_kl10\_fix1b})")
    ax0.set_ylim(0, max(tots_e2e) * 1.22)
    for xi, tot in zip(x0, tots_e2e):
        sp = step0_e2e / tot
        ax0.text(xi, tot + 16.0, rf"{tot:.0f}\,s" + "\n" + rf"(${sp:.1f}\times$)", va="bottom", ha="center", fontsize=14)
    ax0.legend(loc="upper right", frameon=True, fontsize=13)

    # Panel B: Track B Gram-QP solve hill-climb (16t, exact KKT, symd=0)
    tb_labels = [
        r"ADMM" + "\n" + r"(45k Chol)",
        r"v6 WSEQP" + "\n" + r"(0 FO)",
        r"v7b SPG+" + "\n" + r"WSEQP",
        r"v7b WSEQP" + "\n" + r"(adaptive)",
    ]
    tb_vals = np.array([
        admm_tot,
        23.43,
        float(tb_fix["SPG(25)+WSEQP v7b kl_iso"]["total_s"]),
        tb_best,
    ])
    tb_cols = ["firebrick", "dodgerblue", "mediumpurple", "seagreen"]
    x1 = np.arange(len(tb_labels))
    bars1 = ax1.bar(x1, tb_vals, width=0.55, color=tb_cols, edgecolor="k")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(tb_labels, fontsize=14)
    ax1.set_ylabel(r"QP solve wall time [s]")
    ax1.set_title(r"Track B QP Solve (Zero 45k Cholesky)")
    ax1.set_ylim(0, admm_tot * 1.24)
    for bar, val in zip(bars1, tb_vals):
        sp = admm_tot / val
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 4.0,
            rf"{val:.1f}\,s" + "\n" + rf"(${sp:.1f}\times$)",
            va="bottom",
            ha="center",
            fontsize=14,
        )

    # Panel C: Sustained BLAS-3 GFLOP/s on 16 AMD Zen 4 cores (EPYC 9454)
    rf_labels = [
        r"MKL Def." + "\n" + r"16t f64",
        r"MKL E4" + "\n" + r"16t f64",
        r"v7b Wave" + "\n" + r"16x1t f64",
        r"v9 Wave" + "\n" + r"16x1t f64",
        r"v9 Wave" + "\n" + r"16x1t f32",
    ]
    rf_vals = np.array([132.0, 177.0, 267.0, 328.0, 589.0])
    rf_cols = ["gray", "dodgerblue", "seagreen", "darkorange", "firebrick"]
    x2 = np.arange(len(rf_labels))
    bars2 = ax2.bar(x2, rf_vals, width=0.55, color=rf_cols, edgecolor="k")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(rf_labels, fontsize=14)
    ax2.set_ylabel(r"Sustained PM \texttt{syrk}/\texttt{gemm} [GFLOP/s]")
    ax2.set_title(r"Zen 4 AVX-512 Roofline (16 cores)")
    ax2.set_ylim(0, 690.0)
    for bar, val in zip(bars2, rf_vals):
        rel = val / 132.0
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 12.0,
            rf"{val:.0f}" + "\n" + rf"(${rel:.1f}\times$)",
            va="bottom",
            ha="center",
            fontsize=14,
        )

    out_path = FIGS_DIR / "fig03_v9_breakthrough_and_roofline.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig04_multilib_scaling() -> Path:
    """Plot Milestone 4: Thread scaling, Grid v3 batch throughput, & 3-library .bz2 validation."""
    data_dir = BASE_DIR / "data"
    with (data_dir / "multilib_scaling_results.json").open() as fh:
        rows = json.load(fh)

    sc_mp = {int(r["threads"]): r for r in rows if r["task"] == "scaling" and r["label"].startswith("g++_") and r["method"] == "MF-WSEQP-MP"}
    sc_f64 = {int(r["threads"]): r for r in rows if r["task"] == "scaling" and r["label"].startswith("g++_") and r["method"] == "MF-WSEQP-f64"}
    sc_icpx = next(r for r in rows if r["task"] == "scaling" and r["label"] == "icpx_16t")
    ml = {(r["regime"], r["method"]): r for r in rows if r["task"] == "multilib"}

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(21.0, 6.5))

    # Panel A: Thread scaling on 012_kl10_fix1b plain .dat (MF-WSEQP-MP+IR vs f64 & icpx)
    ts = np.array([8, 16, 24, 32])
    mp_e2e = np.array([sc_mp[t]["e2e_plain_s"] for t in ts])
    mp_slv = np.array([sc_mp[t]["solve_s"] for t in ts])
    ts_f64 = np.array([16, 32])
    f64_e2e = np.array([sc_f64[t]["e2e_plain_s"] for t in ts_f64])

    ax0.plot(ts, mp_e2e, "o-", color="firebrick", linewidth=2.5, markersize=8, label=r"\texttt{MP+IR} E2E (\texttt{g++})")
    ax0.plot(ts, mp_slv, "s--", color="darkorange", linewidth=2.2, markersize=7, label=r"\texttt{MP+IR} solve only")
    ax0.plot(ts_f64, f64_e2e, "^-", color="dodgerblue", linewidth=2.2, markersize=8, label=r"Pure \texttt{f64} E2E (\texttt{g++})")
    ax0.scatter([16], [sc_icpx["e2e_plain_s"]], marker="D", s=95, color="seagreen", zorder=5, label=r"\texttt{icpx} 16t E2E")
    ax0.set_xticks(ts)
    ax0.set_xlabel(r"OpenMP / MKL threads per worker")
    ax0.set_ylabel(r"Wall time [s] (\texttt{012\_kl10\_fix1b})")
    ax0.set_title(r"Thread Scaling \& Compiler (\texttt{gap}$\le 1.6\times 10^{-18}$)")
    ax0.set_ylim(0, 240)
    for t, yv in zip(ts, mp_e2e):
        ax0.text(t, yv + 8.0, rf"{yv:.0f}\,s", ha="center", va="bottom", fontsize=14, color="firebrick")
    ax0.text(32, mp_slv[-1] - 15.0, rf"{mp_slv[-1]:.0f}\,s", ha="center", va="top", fontsize=14, color="darkorange")
    ax0.legend(loc="upper right", frameon=True, fontsize=12)

    # Panel B: Effective Grid v3 NNLS throughput on 64-core pool (models/hour)
    # Baseline: 3x16t (48c, 163 GiB) @ 901.9s -> 3 * 3600 / 901.9 = 12.0 models/hr
    # MF-WSEQP-MP+IR (24.5 GiB/worker):
    #   8x8t (64c, 196 GiB) @ 202.8s -> 142.0 models/hr
    #   4x16t (64c, 98 GiB) @ 115.5s (106s uncont.) -> 124.7 models/hr (measured cont.)
    #   2x32t (64c, 49 GiB) @ 89.8s -> 80.2 models/hr
    #   6x16t (96c full node, 147 GiB) @ 115.5s -> 187.0 models/hr
    cfg_labels = [
        r"Base" + "\n" + r"3x16t",
        r"MF" + "\n" + r"2x32t",
        r"MF" + "\n" + r"4x16t",
        r"MF" + "\n" + r"8x8t",
        r"MF (96c)" + "\n" + r"6x16t",
    ]
    thr = np.array([
        3.0 * 3600.0 / 901.87,
        2.0 * 3600.0 / sc_mp[32]["e2e_plain_s"],
        4.0 * 3600.0 / sc_mp[16]["e2e_plain_s"],
        8.0 * 3600.0 / sc_mp[8]["e2e_plain_s"],
        6.0 * 3600.0 / sc_mp[16]["e2e_plain_s"],
    ])
    c_bars = ["gray", "dodgerblue", "seagreen", "darkorange", "firebrick"]
    x1 = np.arange(len(cfg_labels))
    bars1 = ax1.bar(x1, thr, width=0.56, color=c_bars, edgecolor="k")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cfg_labels, fontsize=13)
    ax1.set_ylabel(r"NNLS throughput [models / hour]")
    ax1.set_title(r"Grid v3 Batch Throughput (24.5\,GiB/worker)")
    ax1.set_ylim(0, max(thr) * 1.24)
    for bar, v in zip(bars1, thr):
        sp = v / thr[0]
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 4.0,
            rf"{v:.0f}" + "\n" + rf"(${sp:.1f}\times$)",
            va="bottom",
            ha="center",
            fontsize=13,
        )

    # Panel C: Multi-Library validation (.dat & .bz2 re-solve, 16t, ALL gap <= 1e-18!)
    lib_labels = [
        r"\texttt{012\_002}" + "\n" + r"KL10 (.dat)",
        r"\texttt{007\_001}" + "\n" + r"KL10 (.bz2)",
        r"\texttt{001\_001}" + "\n" + r"KL10 (.bz2)",
        r"\texttt{007\_001}" + "\n" + r"R0.03 (.bz2)",
    ]
    dec_v = np.array([
        0.0,
        ml[("007_kl10_fix1b", "MF-WSEQP-MP")]["bz2_decomp_s"],
        ml[("001_kl10_fix1b", "MF-WSEQP-MP")]["bz2_decomp_s"],
        ml[("007_ridge003_prod", "MF-WSEQP-MP")]["bz2_decomp_s"],
    ])
    load_v = np.array([
        sc_mp[16]["load_s"],
        ml[("007_kl10_fix1b", "MF-WSEQP-MP")]["load_s"],
        ml[("001_kl10_fix1b", "MF-WSEQP-MP")]["load_s"],
        ml[("007_ridge003_prod", "MF-WSEQP-MP")]["load_s"],
    ])
    slv_v = np.array([
        sc_mp[16]["solve_s"],
        ml[("007_kl10_fix1b", "MF-WSEQP-MP")]["solve_s"],
        ml[("001_kl10_fix1b", "MF-WSEQP-MP")]["solve_s"],
        ml[("007_ridge003_prod", "MF-WSEQP-MP")]["solve_s"],
    ])
    nnz_v = [
        sc_mp[16]["nnz"],
        ml[("007_kl10_fix1b", "MF-WSEQP-MP")]["nnz"],
        ml[("001_kl10_fix1b", "MF-WSEQP-MP")]["nnz"],
        ml[("007_ridge003_prod", "MF-WSEQP-MP")]["nnz"],
    ]
    tot_v = dec_v + load_v + slv_v
    x2 = np.arange(len(lib_labels))
    w2 = 0.54
    ax2.bar(x2, dec_v, width=w2, color="mediumpurple", edgecolor="k", label=r"\texttt{lbzip2} decompress")
    ax2.bar(x2, load_v, width=w2, bottom=dec_v, color="steelblue", edgecolor="k", label=r"Compact-$A$ load")
    ax2.bar(x2, slv_v, width=w2, bottom=dec_v + load_v, color="seagreen", edgecolor="k", label=r"\texttt{MP+IR} solve")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lib_labels, fontsize=13)
    ax2.set_ylabel(r"End-to-end wall time [s] (16t)")
    ax2.set_title(r"3-Library Validation (\texttt{symd=0}, \texttt{gap}$\le 2\times 10^{-18}$)")
    ax2.set_ylim(0, max(tot_v) * 1.24)
    for xi, tot, nnz in zip(x2, tot_v, nnz_v):
        ax2.text(xi, tot + 9.0, rf"{tot:.0f}\,s" + "\n" + rf"($|S|={nnz}$)", va="bottom", ha="center", fontsize=13)
    ax2.legend(loc="upper left", frameon=True, fontsize=12)

    out_path = FIGS_DIR / "fig04_multilib_scaling_and_accuracy.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p1 = plot_fig01_step0_baseline()
    print(f"Saved {p1}")
    p2 = plot_fig02_milestone2_fix1b()
    print(f"Saved {p2}")
    p3 = plot_fig03_v9_breakthrough()
    print(f"Saved {p3}")
    p4 = plot_fig04_multilib_scaling()
    print(f"Saved {p4}")
