"""Plot Tests 2d, 2e, and Performance 3 from full 45k-orbit Batch 2 runs.

Inputs:
  experiments/fitstat/dprkn8/batch2/012_002_summary.json
  experiments/fitstat/dprkn8/batch2/m06_summary.json
  experiments/fitstat/dprkn8/batch2/m06_ref_1e7.json
  experiments/fitstat/dprkn8/batch2/weights/*.ecsv
  experiments/fitstat/dprkn8/batch1/split_summary_v2.json
Outputs:
  experiments/fitstat/dprkn8/figs/fig05_library_and_seeds.{png,pdf}
  experiments/fitstat/dprkn8/figs/fig06_performance.{png,pdf}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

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


def _load_weights(path: Path) -> np.ndarray:
    t = Table.read(path)
    return np.asarray(t["weights"], dtype=float)


def plot_fig05() -> None:
    d012 = json.loads((B2 / "012_002_summary.json").read_text())
    dm06 = json.loads((B2 / "m06_summary.json").read_text())
    m06_ref = json.loads((B2 / "m06_ref_1e7.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0), constrained_layout=True)

    # Panel (a): Seed distributions on 012_002 & m06 + DOP853 @ 1e-7 ground truth on m06
    ax = axes[0, 0]
    for idx, (tag, lbl, data) in enumerate([
        ("012_002", r"012\_002 (best, $q=0.59$)", d012),
        ("m06", r"m06 (chaotic, $q=0.24$, $M_{\rm BH}=3.6\times 10^4\,M_\odot$)", dm06),
    ]):
        dop = [r["chi2_kin"] for r in data["runs"] if r["integrator"] == "dop853"]
        rkn = [r["chi2_kin"] for r in data["runs"] if r["integrator"] == "dprkn8"]
        mu_d = float(np.mean(dop))
        sd_d = float(np.std(dop, ddof=1)) if len(dop) > 1 else 0.0
        mu_r = float(np.mean(rkn))
        sd_r = float(np.std(rkn, ddof=1)) if len(rkn) > 1 else 0.0
        n_d, n_r = len(dop), len(rkn)
        y0 = idx * 2.1
        ax.errorbar(
            0.0, y0 + 0.25, xerr=2.0 * sd_d / np.sqrt(max(n_d, 1)),
            fmt="o", color=C_DOP, capsize=5, markersize=8,
            label=r"DOP853 $10^{-5}$ mean $\pm 2\sigma/\sqrt{n}$" if idx == 0 else None,
        )
        ax.scatter(np.array(dop) - mu_d, np.full(n_d, y0 + 0.25), color=C_DOP, s=42, alpha=0.65, zorder=4)
        ax.errorbar(
            mu_r - mu_d, y0 - 0.25, xerr=2.0 * sd_r / np.sqrt(max(n_r, 1)),
            fmt="s", color=C_D76, capsize=5, markersize=8,
            label=r"DPRKN8 $10^{-5}$ mean $\pm 2\sigma/\sqrt{n}$" if idx == 0 else None,
        )
        ax.scatter(np.array(rkn) - mu_d, np.full(n_r, y0 - 0.25), color=C_D76, s=42, alpha=0.65, zorder=4)
        if tag == "m06":
            ref_dx = m06_ref["chi2_kin"] - mu_d
            ax.scatter(
                [ref_dx], [y0], marker="*", s=260, color=C_GRN, edgecolor="black", linewidth=0.7, zorder=6,
                label=r"DOP853 $10^{-7}$ ground truth",
            )
            ax.annotate(
                rf"$10^{{-7}}$ truth ({ref_dx:+.0f})",
                xy=(ref_dx, y0), xytext=(ref_dx - 900, y0 - 0.58),
                fontsize=9.5, color=C_GRN,
                arrowprops={"arrowstyle": "->", "color": C_GRN, "lw": 1.1},
            )
        ax.text(
            0.02, 0.44 if idx == 0 else 0.90,
            rf"{lbl}: $\overline{{\Delta\chi^2_{{\rm kin}}}} = {mu_r - mu_d:+.0f}$ "
            rf"(DOP $\sigma={sd_d:.0f}$, RKN $\sigma={sd_r:.0f}$)",
            transform=ax.transAxes, ha="left", fontsize=9.8,
        )
    ax.axvline(0.0, color="0.4", linestyle=":", linewidth=1.2)
    ax.set_yticks([0.0, 2.1], [r"012\_002" + "\n" + r"($\sim 553.6$k)", r"m06" + "\n" + r"($\sim 670$k)"])
    ax.set_ylim(-0.9, 3.15)
    ax.set_xlim(-1300, 5600)
    ax.set_xlabel(r"$\chi^2_{\rm kin} - \overline{\chi^2_{\rm kin}}(\mathrm{DOP853}\ 10^{-5})$", fontsize=13)
    ax.set_title(r"(a) Multi-seed parity \& $10^{-7}$ ground-truth tiebreaker", fontsize=13.5)
    ax.legend(fontsize=9.2, loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, axis="x", alpha=0.25)

    # Panel (b): Per-dataset mean Delta chi2 / SE (012_002 vs m06)
    ax = axes[0, 1]
    ds_keys = list(d012["runs"][0]["per_dataset_chi2"].keys())
    all_keys = ds_keys + ["chi2_mass", "chi2_kin"]
    labels = ["MUSE", r"HST PM", "LVM", r"Gaia PM", "RVS", r"$\chi^2_{\rm mass}$", r"$\chi^2_{\rm kin}$"]
    xpos = np.arange(len(all_keys))
    wbar = 0.36
    for m_lbl, data, col, off in [
        (r"012\_002 (best)", d012, C_D76, -wbar / 2),
        (r"m06 (vs DOP $10^{-5}$)", dm06, C_RED, +wbar / 2),
    ]:
        dop_r = [r for r in data["runs"] if r["integrator"] == "dop853"]
        rkn_r = [r for r in data["runs"] if r["integrator"] == "dprkn8"]
        zvals = []
        for k in all_keys:
            vd = np.array([r[k] if k in r else r["per_dataset_chi2"][k] for r in dop_r])
            vr = np.array([r[k] if k in r else r["per_dataset_chi2"][k] for r in rkn_r])
            sd = float(np.sqrt(0.5 * (np.var(vd, ddof=1) + np.var(vr, ddof=1))))
            se = sd * np.sqrt(1.0 / len(vd) + 1.0 / len(vr))
            zvals.append((float(np.mean(vr) - np.mean(vd))) / max(se, 1e-6))
        ax.bar(xpos + off, zvals, width=wbar, color=col, alpha=0.88, label=m_lbl)
    ax.axhline(0.0, color="0.2", linewidth=1.0)
    ax.axhspan(-2.0, 2.0, color="0.85", alpha=0.35, zorder=0, label=r"$\pm 2\,\mathrm{SE}$ seed noise")
    ax.set_xticks(xpos, labels, rotation=18, ha="right")
    ax.set_ylabel(r"Offset $(\overline{\chi^2}_{\rm RKN} - \overline{\chi^2}_{\rm DOP}) / \mathrm{SE}$", fontsize=12.5)
    ax.set_ylim(-2.9, 8.8)
    ax.set_title(r"(b) Per-dataset $\Delta\chi^2$ (m06 shift is central HST PM $\to 10^{-7}$)", fontsize=13.5)
    ax.legend(fontsize=9.2, loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel (c): Energy-shell orbit weight distribution on 012_002 (seed 4242, Test 2d)
    ax = axes[1, 0]
    w_dop = _load_weights(B2 / "weights/012_002_s4242_dop853_weights.ecsv")
    w_rkn = _load_weights(B2 / "weights/012_002_s4242_dprkn8_weights.ecsv")
    shells = np.arange(1, 31)
    for name, wv, col, ls in [("DOP853", w_dop, C_DOP, "-"), ("DPRKN8", w_rkn, C_D76, "--")]:
        w_tube = (wv[:15000].reshape(30, 500) + wv[15000:30000].reshape(30, 500)).sum(axis=1)
        w_box = wv[30000:45000].reshape(30, 500).sum(axis=1)
        ax.plot(shells, w_tube, color=col, linestyle=ls, marker="o", markersize=4, label=f"{name} tubes")
        ax.plot(shells, w_box, color=col, linestyle=ls, marker="s", markersize=4, alpha=0.6, label=f"{name} boxes")
    s_d, s_r = w_dop > 0, w_rkn > 0
    jacc = float(np.sum(s_d & s_r) / max(np.sum(s_d | s_r), 1))
    mass_ov = float(np.sum(np.minimum(w_dop, w_rkn)))
    shell_ov = 1.0 - 0.5 * float(np.sum(np.abs(
        (w_dop[:30000].reshape(2, 30, 500).sum(axis=(0, 2)) - w_rkn[:30000].reshape(2, 30, 500).sum(axis=(0, 2)))
    )) + np.sum(np.abs(w_dop[30000:].reshape(30, 500).sum(axis=1) - w_rkn[30000:].reshape(30, 500).sum(axis=1))))
    ax.set_xlabel("Energy shell $E$ (1 = innermost, 30 = outermost)", fontsize=13)
    ax.set_ylabel("Total shell orbit weight", fontsize=13)
    ax.set_title(
        rf"(c) 012\_002 shell weights (shell overlap {shell_ov:.4f}, orbit Jaccard {jacc:.2f})",
        fontsize=13,
    )
    ax.legend(ncol=2, fontsize=9.2, loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (d): Support size (nnz) & box mass fraction across all 12 runs
    ax = axes[1, 1]
    for m_lbl, data, mk in [("012_002", d012, "o"), ("m06", dm06, "s")]:
        for integ, col, lbl_i in [("dop853", C_DOP, "DOP853"), ("dprkn8", C_D76, "DPRKN8")]:
            rs = [r for r in data["runs"] if r["integrator"] == integ]
            nnzs = [r["nnz"] for r in rs]
            bfracs = [
                float(_load_weights(B2 / f"weights/{r['run_id']}_weights.ecsv")[30000:45000].sum())
                for r in rs
            ]
            ax.scatter(
                nnzs, bfracs, color=col, marker=mk, s=95, alpha=0.88,
                label=f"{m_lbl.replace('_', r'\_')} {lbl_i}",
            )
    ax.set_xlabel(r"Active orbit support $N_{\rm nz}$ (out of 45,000)", fontsize=13)
    ax.set_ylabel("Box-orbit mass fraction", fontsize=13)
    ax.set_title(r"(d) Orbit-weight support and box fraction across seeds", fontsize=13.5)
    ax.legend(fontsize=9.5, loc="best", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        r"Tests 2d \& 2e: Production 45k-orbit libraries ($d=3$, 50k samples, 200 periods; 3 seeds $\times$ 2 integrators + $10^{-7}$ ref)",
        fontsize=14.5,
    )
    for ext in ("png", "pdf"):
        out = FIGS / f"fig05_library_and_seeds.{ext}"
        fig.savefig(out, dpi=180)
        print(f"Saved {out}")
    plt.close(fig)


def plot_fig06() -> None:
    d012 = json.loads((B2 / "012_002_summary.json").read_text())
    dm06 = json.loads((B2 / "m06_summary.json").read_text())
    sp = json.loads((B1 / "split_summary_v2.json").read_text())["avg"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0), constrained_layout=True)

    # Panel (a): Per-energy-shell CPU per orbit bundle across all 30 shells (load-matched s4243+s4244 on 012_002)
    ax = axes[0, 0]
    shells = np.arange(1, 31)
    for integ, col, ilbl in [("dop853", C_DOP, "DOP853"), ("dprkn8", C_D76, "DPRKN8")]:
        rs = [r for r in d012["runs"] if r["integrator"] == integ and r["seed"] != 4242]
        for fam, mk, flbl, ls, alpha in [("box", "s", "Box", "-", 0.95), ("tube", "o", "Tube", "--", 0.72)]:
            cpu_sh = np.mean([r["log_stats"]["per_shell_cpu"][fam] for r in rs], axis=0)
            cnt_sh = np.mean([r["log_stats"]["per_shell_count"][fam] for r in rs], axis=0)
            s_per_bundle = cpu_sh / np.maximum(cnt_sh, 1.0)
            ax.plot(
                shells, s_per_bundle, color=col, linestyle=ls,
                marker=mk, markersize=4.5, alpha=alpha, label=f"{ilbl} {flbl}",
            )
    ax.set_xlabel("Energy shell $E$ (1 = innermost, 30 = outermost)", fontsize=13)
    ax.set_ylabel("CPU time per bundle [s]", fontsize=13)
    ax.set_title(r"(a) CPU per bundle across all 30 shells (012\_002, load-matched)", fontsize=13)
    ax.legend(ncol=2, fontsize=9.5, loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (b): nfcn and retries per 45k-orbit model (012_002 and m06, tube vs box)
    ax = axes[0, 1]
    cats = [r"012\_002" + "\nTube", r"012\_002" + "\nBox", "m06\nTube", "m06\nBox"]
    x = np.arange(len(cats))
    w = 0.36
    nf_dop, nf_rkn = [], []
    for data in (d012, dm06):
        rd = [r for r in data["runs"] if r["integrator"] == "dop853"]
        rr = [r for r in data["runs"] if r["integrator"] == "dprkn8"]
        for fam in ("tube", "box"):
            nf_dop.append(np.mean([r["log_stats"][fam]["nfcn"] for r in rd]) / 1e9)
            nf_rkn.append(np.mean([r["log_stats"][fam]["nfcn"] for r in rr]) / 1e9)
    ax.bar(x - w / 2, nf_dop, width=w, color=C_DOP, label="DOP853")
    ax.bar(x + w / 2, nf_rkn, width=w, color=C_D76, label="DPRKN8 Dense76")
    for xi, (nd, nr) in enumerate(zip(nf_dop, nf_rkn)):
        ax.text(xi + w / 2, nr + 1.5, f"{nd / nr:.2f}$\\times$", ha="center", fontsize=10.5, color=C_D76)
    ax.set_xticks(x, cats)
    ax.set_ylabel(r"Force evaluations $n_{\rm fcn}$ [$10^9$ / model]", fontsize=13)
    ax.set_ylim(0, max(nf_dop) * 1.18)
    ax.set_title(r"(b) Force evaluations per 45k-orbit model (1.50$\times$ reduction)", fontsize=13.5)
    ax.legend(fontsize=10, loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel (c): Stacked CPU-h breakdown (Pure ODE vs Sampling/Histogramming from exact ABBA E15 split)
    ax = axes[1, 0]
    samp_frac = {}
    for fk, fam in [("orblib", "tube"), ("orblibbox", "box")]:
        for integ in ("dop853", "dprkn8"):
            t500 = sp[fk][integ]["500"]["cpu_s"]
            t50k = sp[fk][integ]["50000"]["cpu_s"]
            tsamp = max(t50k - t500, 0.0) / 0.99
            samp_frac[(fam, integ)] = min(max(tsamp / max(t50k, 1e-9), 0.0), 0.95)
    labels_c = [r"012\_002" + "\nDOP853", r"012\_002" + "\nDPRKN8", "m06\nDOP853", "m06\nDPRKN8"]
    xc = np.arange(4)
    force_h, samp_h, ret_txt = [], [], []
    for data in (d012, dm06):
        for integ in ("dop853", "dprkn8"):
            rs = [r for r in data["runs"] if r["integrator"] == integ]
            tc = np.mean([r["log_stats"]["tube"]["cpu_s"] for r in rs]) / 3600.0
            bc = np.mean([r["log_stats"]["box"]["cpu_s"] for r in rs]) / 3600.0
            sh = tc * samp_frac[("tube", integ)] + bc * samp_frac[("box", integ)]
            fh = (tc + bc) - sh
            force_h.append(fh)
            samp_h.append(sh)
            ret = int(round(np.mean([r["log_stats"]["tot_retries"] for r in rs])))
            ret_txt.append(f"{fh + sh:.2f} h\n({ret:,} ret)")
    ax.bar(xc, force_h, width=0.54, color=C_D76, label="ODE stepping + force evals")
    ax.bar(xc, samp_h, width=0.54, bottom=force_h, color=C_ORG, label=r"Sampling + \texttt{bin\_orbit} hist.")
    for xi, (tot_h, txt) in enumerate(zip(np.array(force_h) + np.array(samp_h), ret_txt)):
        ax.text(xi, tot_h + 0.2, txt, ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(xc, labels_c)
    ax.set_ylabel("Integration CPU [core-h / model]", fontsize=13)
    ax.set_ylim(0, max(np.array(force_h) + np.array(samp_h)) * 1.28)
    ax.set_title(r"(c) Total CPU split \& retries (ABBAAB 3-seed mean)", fontsize=13.5)
    ax.legend(fontsize=9.3, loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel (d): Interleaved ABBAAB pure 28-core integration wall time + recorded node load
    ax = axes[1, 1]
    runs_all = [("012", r) for r in d012["runs"]] + [("m06", r) for r in dm06["runs"]]
    xi = np.arange(len(runs_all))
    walls = [r["int_wall_s"] / 60.0 for _, r in runs_all]
    cols = [C_DOP if r["integrator"] == "dop853" else C_D76 for _, r in runs_all]
    loads = [0.5 * (r["load_before"][0] + r["load_after"][0]) for _, r in runs_all]
    ax.bar(xi, walls, width=0.65, color=cols, alpha=0.88)
    ax.axvline(len(d012["runs"]) - 0.5, color="0.35", linestyle="--", linewidth=1.2)
    # Compute mean wall speedup per model
    for m_idx, (mlbl, data, xmid) in enumerate([
        (r"012\_002", d012, (len(d012["runs"]) - 1) / 2.0),
        ("m06", dm06, len(d012["runs"]) + (len(dm06["runs"]) - 1) / 2.0),
    ]):
        wd = np.mean([r["int_wall_s"] for r in data["runs"] if r["integrator"] == "dop853"])
        wr = np.mean([r["int_wall_s"] for r in data["runs"] if r["integrator"] == "dprkn8"])
        ax.text(
            xmid, max(walls) * 1.07,
            rf"{mlbl}: {wd/60:.1f} vs {wr/60:.1f} min ({wd/wr:.2f}$\times$)",
            ha="center", fontsize=10.0,
        )
    ax.set_xticks(xi, [f"s{r['seed']-4241}" for _, r in runs_all], fontsize=10)
    ax.set_xlabel("ABBAAB run order (black=DOP853, blue=DPRKN8)", fontsize=12.5)
    ax.set_ylabel("Integration wall [min @ 28 c]", fontsize=13)
    ax.set_ylim(0, max(walls) * 1.22)
    ax2 = ax.twinx()
    ax2.plot(xi, loads, color=C_RED, marker="d", markersize=5, linestyle=":", linewidth=1.5, label="Node load")
    ax2.set_ylabel("Node 1-min load", color=C_RED, fontsize=12.5)
    ax2.tick_params(axis="y", colors=C_RED)
    ax2.set_ylim(0, max(loads) * 1.28)
    ax.set_title(r"(d) Interleaved 28-core integration wall time \& node load", fontsize=13.5)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        r"Performance (Test 3): DPRKN8 Dense76 vs DOP853 on 45,000-orbit $\omega$ Cen models (1.215M dithers/model)",
        fontsize=14.5,
    )
    for ext in ("png", "pdf"):
        out = FIGS / f"fig06_performance.{ext}"
        fig.savefig(out, dpi=180)
        print(f"Saved {out}")
    plt.close(fig)


def main() -> None:
    plot_fig05()
    plot_fig06()


if __name__ == "__main__":
    main()
