#!/usr/bin/env python3
"""Publication-grade diagnostic and corner plotting suite for the
Active-GP + Surrogate pocoMC DYNAMITE inference pipeline.

Generates 3 figures from an inference output directory:
  1. corner_7d.png           : 7D weighted posterior corner plot (mean-GP vs
                               GP-epistemic-marginalized, evaluated models overlaid)
  2. convergence_history.png : 4-panel active-learning convergence dashboard vs N
  3. gp_calibration.png      : 4-panel GP LOO + Phase 4 out-of-sample audit
                               (true vs pred, z-score hist, ARD lengthscales, IS weights)
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter


plt.rcParams.update({
    "text.usetex": False,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.2,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})

_NAVY = "#1b3a6b"
_CRIMSON = "#c0392b"
_TEAL = "#16837c"
_AMBER = "#d48806"
_SLATE = "#5a6872"


def _weighted_quantiles(x: np.ndarray, w: np.ndarray, qs=(0.16, 0.50, 0.84)):
    order = np.argsort(x)
    cdf = np.cumsum(w[order])
    cdf = cdf / cdf[-1]
    return np.interp(qs, cdf, x[order])


def _hpd_levels(H: np.ndarray, fracs=(0.68, 0.95)):
    """Compute density contour levels enclosing `fracs` of total mass."""
    flat = np.sort(H.ravel())[::-1]
    cdf = np.cumsum(flat)
    if cdf[-1] <= 0:
        return [0.0 for _ in fracs]
    cdf = cdf / cdf[-1]
    levels = []
    for f in fracs:
        idx = int(np.searchsorted(cdf, f))
        idx = min(idx, len(flat) - 1)
        levels.append(float(flat[idx]))
    # Ensure strictly increasing levels for matplotlib contour
    return sorted(set(levels))


def plot_corner_7d(out_dir: str) -> str:
    post_path = os.path.join(out_dir, "final_posterior.npz")
    if not os.path.exists(post_path):
        post_path = os.path.join(out_dir, "surrogate_posterior_current.npz")
    d = np.load(post_path, allow_pickle=True)
    samples = d["samples"]
    w = d["weights"]
    w = w / np.sum(w)
    cloud_th = d["cloud_theta"]
    cloud_w = d["cloud_w_marg"]
    cloud_w = cloud_w / np.sum(cloud_w)
    names = [str(x) for x in d["names"]]
    is_log = np.asarray(d["is_log"], dtype=bool)
    lo = d["lo"]
    hi = d["hi"]
    ndim = len(names)

    # Pretty axis labels (use log10 notation for logarithmic sampling coordinates)
    labels = []
    for nm, lg in zip(names, is_log):
        if nm == "m-bh":
            labels.append(r"$\log_{10}(M_{\rm BH}/M_\odot)$")
        elif nm == "mscale-sbh":
            labels.append(r"$\log_{10} f_{M,\rm sBH}$")
        elif nm == "rscale-sbh":
            labels.append(r"$\log_{10} f_{r,\rm sBH}$")
        elif nm == "ml":
            labels.append(r"$\Upsilon_r$")
        elif nm.startswith(("q-", "p-", "u-")):
            labels.append(rf"${nm.split('-')[0]}$")
        else:
            labels.append(rf"$\log_{{10}}$ {nm}" if lg else nm)

    eval_path = os.path.join(out_dir, "evaluated_models.npz")
    eval_th, eval_dy = (None, None)
    if os.path.exists(eval_path):
        ev = np.load(eval_path)
        eval_th = ev["X_theta"]
        eval_dy = ev["dy"]

    ver_path = os.path.join(out_dir, "verification_report.json")
    ver_th = None
    if os.path.exists(ver_path):
        with open(ver_path) as f:
            vr = json.load(f)
        if not vr.get("skipped", True) and vr.get("ver_theta"):
            ver_th = np.asarray(vr["ver_theta"], dtype=np.float64)

    summary_path = os.path.join(out_dir, "inference_summary.json")
    truth = None
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
        if "synthetic_truth_theta" in summary:
            truth = np.array([summary["synthetic_truth_theta"][nm] for nm in names])

    fig, axes = plt.subplots(ndim, ndim, figsize=(2.15 * ndim, 2.15 * ndim))
    plt.subplots_adjust(wspace=0.07, hspace=0.07)

    # Zoom bounds gently around [prior, or posterior +- 4 sigma clipped to prior],
    # EXCEPT always keep full prior range on m-bh so evaluated low-M_BH models
    # below the fast-star EscapeFeasibility cut remain visible!
    lims = []
    for j in range(ndim):
        if names[j] == "m-bh":
            lims.append((float(lo[j]), float(hi[j])))
            continue
        q01, q99 = _weighted_quantiles(samples[:, j], w, qs=(0.005, 0.995))
        pad = 0.25 * max(q99 - q01, 0.05 * (hi[j] - lo[j]))
        x0 = max(lo[j], q01 - pad)
        x1 = min(hi[j], q99 + pad)
        if truth is not None:
            x0 = min(x0, truth[j] - 0.1 * (x1 - x0))
            x1 = max(x1, truth[j] + 0.1 * (x1 - x0))
        lims.append((x0, x1))

    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                x0, x1 = lims[j]
                bins = np.linspace(x0, x1, 32)
                h_m, edges = np.histogram(samples[:, j], bins=bins, weights=w, density=True)
                centers = 0.5 * (edges[:-1] + edges[1:])
                h_m_s = gaussian_filter(h_m, sigma=0.9)
                ax.fill_between(centers, 0, h_m_s, color=_NAVY, alpha=0.22)
                ax.plot(centers, h_m_s, color=_NAVY, lw=1.6, label="GP mean" if i == 0 else None)

                h_e, _ = np.histogram(cloud_th[:, j], bins=bins, weights=cloud_w, density=True)
                h_e_s = gaussian_filter(h_e, sigma=1.1)
                ax.plot(centers, h_e_s, color=_CRIMSON, lw=1.3, ls="--", label="GP-marginalized" if i == 0 else None)

                q16, q50, q84 = _weighted_quantiles(cloud_th[:, j], cloud_w)
                ax.axvline(q50, color=_CRIMSON, lw=1.0, alpha=0.8)
                ax.axvline(q16, color=_CRIMSON, lw=0.8, ls=":", alpha=0.7)
                ax.axvline(q84, color=_CRIMSON, lw=0.8, ls=":", alpha=0.7)
                if truth is not None:
                    ax.axvline(truth[j], color=_TEAL, lw=1.5, ls="-", label="Synthetic truth" if i == 0 else None)

                ax.set_xlim(x0, x1)
                ax.set_yticks([])
                ax.set_title(f"{q50:.3f}$^{{+{q84-q50:.3f}}}_{{-{q50-q16:.3f}}}$", fontsize=8.5, pad=3)
            else:
                x0, x1 = lims[j]
                y0, y1 = lims[i]
                H, xedges, yedges = np.histogram2d(
                    samples[:, j], samples[:, i], bins=36, range=[[x0, x1], [y0, y1]], weights=w
                )
                H = gaussian_filter(H.T, sigma=1.1)
                xc = 0.5 * (xedges[:-1] + xedges[1:])
                yc = 0.5 * (yedges[:-1] + yedges[1:])
                lvls = _hpd_levels(H, fracs=(0.68, 0.95))
                if len(lvls) == 2 and lvls[0] < lvls[1]:
                    ax.contourf(xc, yc, H, levels=[lvls[0], lvls[1], H.max() * 1.05], colors=[_NAVY, _NAVY], alpha=[0.18, 0.42])
                    ax.contour(xc, yc, H, levels=lvls, colors=[_NAVY, _NAVY], linewidths=[1.0, 1.5])
                elif len(lvls) >= 1:
                    ax.contour(xc, yc, H, levels=lvls, colors=[_NAVY], linewidths=[1.2])

                # Overlay evaluated low-chi2 models inside window
                if eval_th is not None:
                    in_win = (
                        (eval_th[:, j] >= x0) & (eval_th[:, j] <= x1)
                        & (eval_th[:, i] >= y0) & (eval_th[:, i] <= y1)
                        & (eval_dy < 40_000.0)
                    )
                    if np.any(in_win):
                        ax.scatter(
                            eval_th[in_win, j], eval_th[in_win, i],
                            c=np.log10(np.maximum(eval_dy[in_win], 100.0)),
                            cmap="viridis_r", s=10, alpha=0.65, edgecolors="none", zorder=3,
                        )
                if ver_th is not None:
                    ax.scatter(
                        ver_th[:, j], ver_th[:, i],
                        marker="^", s=18, facecolors="none", edgecolors=_CRIMSON, lw=0.9, zorder=4,
                    )
                if truth is not None:
                    ax.axvline(truth[j], color=_TEAL, lw=0.8, alpha=0.6)
                    ax.axhline(truth[i], color=_TEAL, lw=0.8, alpha=0.6)
                    ax.plot(truth[j], truth[i], "*", color=_TEAL, ms=7, zorder=5)

                ax.set_xlim(x0, x1)
                ax.set_ylim(y0, y1)

            if i == ndim - 1:
                ax.set_xlabel(labels[j], fontsize=9.0)
                ax.tick_params(axis="x", rotation=30)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=9.0)
            elif i != j:
                ax.set_yticklabels([])

    # Top-right legend & summary panel
    leg_ax = fig.add_axes([0.62, 0.72, 0.34, 0.22])
    leg_ax.axis("off")
    handles = [
        plt.Line2D([0], [0], color=_NAVY, lw=2.0, label="GP-mean pocoMC (68% / 95%)"),
        plt.Line2D([0], [0], color=_CRIMSON, lw=1.5, ls="--", label="GP-epistemic marginalized (128 draws)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2a788e", ms=5, label=r"Evaluated models ($\Delta\chi^2 < 4\times 10^4$)"),
    ]
    if ver_th is not None:
        handles.append(plt.Line2D([0], [0], marker="^", color="w", markeredgecolor=_CRIMSON, markerfacecolor="none", ms=6, label="Phase 4 out-of-sample verified"))
    if truth is not None:
        handles.append(plt.Line2D([0], [0], marker="*", color=_TEAL, lw=1.2, ms=8, label="Synthetic ground truth"))
    leg_ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.92, fontsize=9.0)

    n_mod = summary.get("n_models_total", len(eval_dy) if eval_dy is not None else "?")
    lz = float(d["logZ"])
    lz_s = float(d["logZ_stat_err"])
    lz_e = float(d["logZ_epi_std"])
    temp = float(d["chi2_temp"])
    info_txt = (
        f"Total models: N = {n_mod}\n"
        f"Tempering: T = {temp:.0f} (warp: {summary.get('gp_warp', 'log1p')})\n"
        f"log Z = {lz:.2f} ± {lz_s:.2f} (stat) ± {lz_e:.2f} (GP epi)"
    )
    leg_ax.text(0.02, 0.08, info_txt, transform=leg_ax.transAxes, fontsize=9.0, family="monospace",
                bbox=dict(boxstyle="round,pad=0.4", fc="#f7f9fc", ec="#ccd6e0"))

    out_path = os.path.join(out_dir, "corner_7d.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_convergence_history(out_dir: str) -> Optional[str]:
    hist_path = os.path.join(out_dir, "convergence_history.json")
    if not os.path.exists(hist_path):
        return None
    with open(hist_path) as f:
        hist = json.load(f)
    if len(hist) < 2:
        return None

    summary_path = os.path.join(out_dir, "inference_summary.json")
    truth = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
        truth = summary.get("synthetic_truth_theta", {})

    ns = np.array([h["n_models"] for h in hist], dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))

    # (a) Key parameter stabilization (normalized z-score or direct theta for top 4)
    ax = axes[0, 0]
    key_params = [p for p in ("m-bh", "ml", "mscale-sbh", "q-stars") if p in hist[0]["params"]]
    colors = [_NAVY, _CRIMSON, _TEAL, _AMBER]
    for k, p in enumerate(key_params):
        m = np.array([h["params"][p]["theta_mean"] for h in hist])
        sd = np.array([h["params"][p]["theta_std"] for h in hist])
        ref = truth[p] if p in truth else m[-1]
        scale = max(sd[-1], 1e-6)
        ax.errorbar(ns + (k - 1.5) * 0.6, (m - ref) / scale, yerr=sd / scale,
                    fmt="o-", color=colors[k], lw=1.4, ms=4.5, capsize=2.5, label=p)
    ax.axhline(0.0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.axhspan(-1.0, 1.0, color="#eef2f6", alpha=0.6, zorder=0)
    ax.set_xlabel("Evaluated models $N$")
    ax.set_ylabel(r"$(\hat{\theta}_j - \theta_{\rm ref}) / \sigma_{\rm final}$")
    ax.set_title("(a) Parameter Posterior Stabilization")
    ax.legend(ncol=2, frameon=True)
    ax.grid(alpha=0.25)

    # (b) Basin LOO RMSE & GP epistemic uncertainty vs noise floor
    ax = axes[0, 1]
    loo10 = np.array([h["basin_10k_loo_rmse"] for h in hist], dtype=float)
    epi = np.array([h["median_basin_epi_dy"] for h in hist], dtype=float)
    sig_n = np.array([h["inferred_noise_chi2_at_1k"] for h in hist], dtype=float)
    ax.plot(ns, loo10, "o-", color=_NAVY, lw=1.8, label=r"Basin LOO RMSE ($\Delta\chi^2 < 10^4$)")
    ax.plot(ns, epi, "s-", color=_CRIMSON, lw=1.8, label=r"Median basin GP epistemic $\sigma_{\rm epi}$")
    ax.plot(ns, sig_n, "^--", color=_TEAL, lw=1.5, label=r"Inferred orbit noise $\hat{\sigma}_{\rm mc}$")
    ax.set_yscale("log")
    ax.set_xlabel("Evaluated models $N$")
    ax.set_ylabel(r"$\Delta\chi^2$ uncertainty")
    ax.set_title("(b) Surrogate Accuracy vs Orbit-Library Noise Floor")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25, which="both")

    # (c) Evidence logZ_abs convergence (y_min-invariant!) with stat + GP epistemic bars
    ax = axes[1, 0]
    lz = np.array([
        h["logZ_abs"] if "logZ_abs" in h else (h["logZ"] - 0.5 * h["y_min"] / h["chi2_temp"])
        for h in hist
    ], dtype=float)
    lz_rel = lz - lz[-1]
    lz_s = np.array([h["logZ_stat_err"] for h in hist], dtype=float)
    lz_e = np.array([h["logZ_epi_std"] for h in hist], dtype=float)
    ax.fill_between(ns, lz_rel - lz_e, lz_rel + lz_e, color=_CRIMSON, alpha=0.18, label=r"GP epistemic $\pm 1\sigma$")
    ax.errorbar(ns, lz_rel, yerr=lz_s, fmt="o-", color=_NAVY, lw=1.7, capsize=3, label=r"$\Delta \log Z_{\rm abs} \pm \sigma_{\rm stat}$")
    ax.axhline(0.0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.set_xlabel("Evaluated models $N$")
    ax.set_ylabel(r"$\log Z_{\rm abs}(N) - \log Z_{\rm abs, final}$")
    ax.set_title("(c) Bayesian Evidence Convergence ($y_{\\min}$-Invariant)")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)

    # (d) Stopping criteria: round-to-round shift & epi/noise ratio
    ax = axes[1, 1]
    epi_rat = np.array([h["epi_to_noise_ratio"] for h in hist], dtype=float)
    shifts = np.array([h["shift"]["max_mean_shift_sigma"] for h in hist], dtype=float)
    w_chg = np.array([h["shift"]["max_std_rel_change"] for h in hist], dtype=float)
    ax.plot(ns, epi_rat, "o-", color=_NAVY, lw=1.8, label=r"Basin $\sigma_{\rm epi}/\hat{\sigma}_{\rm mc}$")
    m_fin = np.isfinite(shifts)
    if np.any(m_fin):
        ax.plot(ns[m_fin], shifts[m_fin], "s-", color=_CRIMSON, lw=1.6, label=r"Max $|\Delta\hat\theta|/\sigma$")
        ax.plot(ns[m_fin], w_chg[m_fin], "^--", color=_AMBER, lw=1.4, label=r"Max $|\Delta\sigma|/\sigma$")
    ax.axhline(0.40, color=_NAVY, ls=":", lw=1.0, alpha=0.7)
    ax.axhline(0.10, color=_CRIMSON, ls=":", lw=1.0, alpha=0.7)
    ax.set_yscale("log")
    ax.set_xlabel("Evaluated models $N$")
    ax.set_ylabel("Dimensionless convergence metric")
    ax.set_title("(d) Active-Learning Stopping Criteria")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25, which="both")

    fig.suptitle("Active-GP + Surrogate pocoMC Convergence Dashboard", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = os.path.join(out_dir, "convergence_history.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_gp_calibration(out_dir: str) -> Optional[str]:
    loo_path = os.path.join(out_dir, "loo_diagnostics_final.json")
    if not os.path.exists(loo_path):
        loo_path = os.path.join(out_dir, "loo_diagnostics.json")
    if not os.path.exists(loo_path):
        return None
    with open(loo_path) as f:
        loo = json.load(f)

    ver = None
    ver_path = os.path.join(out_dir, "verification_report.json")
    if os.path.exists(ver_path):
        with open(ver_path) as f:
            ver = json.load(f)
        if ver.get("skipped", True):
            ver = None

    summary = {}
    sp = os.path.join(out_dir, "inference_summary.json")
    if os.path.exists(sp):
        with open(sp) as f:
            summary = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))

    # (a) True vs GP-predicted Delta-chi2 (LOO + Phase 4 out-of-sample)
    ax = axes[0, 0]
    t_loo = np.maximum(np.asarray(loo["loo_true_dy"], dtype=float), 100.0)
    p_loo = np.maximum(np.asarray(loo["loo_pred_dy"], dtype=float), 100.0)
    s_loo = np.asarray(loo["loo_pred_sd_dy"], dtype=float)
    ax.errorbar(t_loo, p_loo, yerr=np.minimum(s_loo, p_loo * 0.9), fmt="o", color=_NAVY,
                alpha=0.45, ms=4, elinewidth=0.7, label=f"Analytic LOO-CV (n={len(t_loo)})")
    if ver is not None:
        t_v = np.maximum(np.asarray(ver["true_dy"], dtype=float), 100.0)
        p_v = np.maximum(np.asarray(ver["pred_dy"], dtype=float), 100.0)
        s_v = np.asarray(ver["pred_sd_tot"], dtype=float)
        ax.errorbar(t_v, p_v, yerr=np.minimum(s_v, p_v * 0.9), fmt="^", color=_CRIMSON,
                    ms=6, lw=1.1, zorder=5, label=f"Phase 4 OOS verified (n={len(t_v)}, RMSE={ver['oos_rmse_dy']:.0f})")
    lo_xy = 100.0
    hi_xy = max(float(np.max(t_loo)), float(np.max(p_loo))) * 1.4
    ax.plot([lo_xy, hi_xy], [lo_xy, hi_xy], "k--", lw=1.0, alpha=0.7, label="1:1 exact")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo_xy, hi_xy)
    ax.set_ylim(lo_xy, hi_xy)
    ax.set_xlabel(r"True $\Delta\chi^2 + 100$")
    ax.set_ylabel(r"GP-predicted $\Delta\chi^2 + 100$")
    ax.set_title("(a) Surrogate Predictive Accuracy (LOO + Out-of-Sample)")
    ax.legend(frameon=True, loc="upper left")
    ax.grid(alpha=0.25, which="both")

    # (b) Standardized residual z-score histogram
    ax = axes[0, 1]
    z_loo = np.asarray(loo["loo_z_g"], dtype=float)
    bins = np.linspace(-4.0, 4.0, 22)
    ax.hist(np.clip(z_loo, -4, 4), bins=bins, density=True, color=_NAVY, alpha=0.35,
            edgecolor=_NAVY, label=f"LOO $z_g$ (sd={np.std(z_loo):.2f})")
    if ver is not None:
        z_v = np.asarray(ver["z_g"], dtype=float)
        ax.hist(np.clip(z_v, -4, 4), bins=bins, density=True, histtype="step", color=_CRIMSON,
                lw=2.0, label=f"Phase 4 OOS $z_g$ (mean={np.mean(z_v):+.2f}, sd={np.std(z_v):.2f})")
    xs = np.linspace(-4, 4, 200)
    ax.plot(xs, np.exp(-0.5 * xs ** 2) / np.sqrt(2 * np.pi), "k--", lw=1.3, label=r"$\mathcal{N}(0, 1)$ ideal")
    ax.set_xlabel(r"Standardized residual $z_g = (g_{\rm true} - \mu_g) / \sigma_{g,\rm tot}$")
    ax.set_ylabel("Density")
    ax.set_title("(b) GP Uncertainty Calibration")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)

    # (c) ARD lengthscales per parameter (log-scale so flat dims never crush sensitive dims)
    ax = axes[1, 0]
    ard = summary.get("ard_lengthscales") or loo.get("ard_lengthscales")
    if ard:
        items = sorted(ard.items(), key=lambda kv: kv[1])
        pnames = [kv[0] for kv in items]
        lvals = np.array([max(float(kv[1]), 1e-3) for kv in items])
        lvals_plot = np.minimum(lvals, 100.0)
        y_pos = np.arange(len(pnames))
        ax.barh(y_pos, lvals_plot, color=_TEAL, alpha=0.82)
        ax.set_xscale("log")
        ax.set_xlim(min(0.05, float(np.min(lvals_plot)) * 0.5), 900.0)
        for yp, lv, lvp in zip(y_pos, lvals, lvals_plot):
            txt = f">{100:.0f} (flat)" if lv > 100.0 else f"{lv:.2f}"
            ax.text(lvp * 1.15, yp, txt, va="center", ha="left", fontsize=8.0, color="#1f2d3d")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(pnames)
        ax.set_xlabel("ARD Matérn-5/2 lengthscale (log scale; shorter = stronger sensitivity)")
        ax.set_title("(c) Learned Parameter Sensitivity (ARD Lengthscales)")
        ax.grid(alpha=0.25, axis="x", which="both")
    else:
        ax.text(0.5, 0.5, "ARD lengthscales unavailable", ha="center", va="center")
        ax.axis("off")

    # (d) Phase 4 Importance-Sampling weight distribution
    ax = axes[1, 1]
    if ver is not None and ver.get("is_weights"):
        iw = np.sort(np.asarray(ver["is_weights"], dtype=float))[::-1]
        ax.bar(np.arange(1, len(iw) + 1), iw, color=_CRIMSON, alpha=0.78)
        ax.axhline(1.0 / len(iw), color="k", ls="--", lw=1.1, label="Uniform ideal (ESS = 100%)")
        ax.set_xlabel("Phase 4 verification model (sorted by IS weight)")
        ax.set_ylabel("Normalized importance weight $w_i$")
        ax.set_title(
            f"(d) Phase 4 Direct IS Check: ESS = {ver['is_ess']:.1f}/{len(iw)} "
            f"({100*ver['is_ess_fraction']:.1f}%)"
        )
        ax.legend(frameon=True)
        ax.grid(alpha=0.25, axis="y")
    else:
        ax.text(0.5, 0.5, "Phase 4 direct verification not run yet\n(run without --dry-run and --n-verify > 0)",
                ha="center", va="center", fontsize=10, color=_SLATE)
        ax.set_title("(d) Phase 4 Direct Importance-Sampling Check")
        ax.axis("off")

    fig.suptitle("GP Surrogate Calibration & Out-of-Sample Verification Audit", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = os.path.join(out_dir, "gp_calibration.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_corner_vesc_comparison(dir_on: str, dir_off: str, out_path: str) -> str:
    """Overlay 7D corner plot: Kinematics + Fast-Star V_esc (navy) vs Kinematics Only (crimson)."""
    def _load(dpath):
        pp = os.path.join(dpath, "final_posterior.npz")
        if not os.path.exists(pp):
            pp = os.path.join(dpath, "surrogate_posterior_current.npz")
        d = np.load(pp, allow_pickle=True)
        w = d["weights"] / np.sum(d["weights"])
        cw = d["cloud_w_marg"] / np.sum(d["cloud_w_marg"])
        return d, w, cw

    d_on, w_on, cw_on = _load(dir_on)
    d_off, w_off, cw_off = _load(dir_off)
    s_on, s_off = d_on["samples"], d_off["samples"]
    c_on, c_off = d_on["cloud_theta"], d_off["cloud_theta"]
    names = [str(x) for x in d_on["names"]]
    is_log = np.asarray(d_on["is_log"], dtype=bool)
    lo, hi = d_on["lo"], d_on["hi"]
    ndim = len(names)

    labels = []
    for nm, lg in zip(names, is_log):
        if nm == "m-bh":
            labels.append(r"$\log_{10}(M_{\rm BH}/M_\odot)$")
        elif nm == "mscale-sbh":
            labels.append(r"$\log_{10} f_{M,\rm sBH}$")
        elif nm == "rscale-sbh":
            labels.append(r"$\log_{10} f_{r,\rm sBH}$")
        elif nm == "ml":
            labels.append(r"$\Upsilon_r$")
        elif nm.startswith(("q-", "p-", "u-")):
            labels.append(rf"${nm.split('-')[0]}$")
        else:
            labels.append(rf"$\log_{{10}}$ {nm}" if lg else nm)

    eval_th, eval_dy = (None, None)
    ev_p = os.path.join(dir_on, "evaluated_models.npz")
    if os.path.exists(ev_p):
        ev = np.load(ev_p)
        eval_th, eval_dy = ev["X_theta"], ev["dy"]

    lims = []
    for j in range(ndim):
        if names[j] == "m-bh":
            lims.append((float(lo[j]), float(hi[j])))
            continue
        q01_a, q99_a = _weighted_quantiles(s_on[:, j], w_on, qs=(0.005, 0.995))
        q01_b, q99_b = _weighted_quantiles(s_off[:, j], w_off, qs=(0.005, 0.995))
        q01, q99 = min(q01_a, q01_b), max(q99_a, q99_b)
        pad = 0.22 * max(q99 - q01, 0.05 * (hi[j] - lo[j]))
        lims.append((max(float(lo[j]), q01 - pad), min(float(hi[j]), q99 + pad)))

    fig, axes = plt.subplots(ndim, ndim, figsize=(2.2 * ndim, 2.2 * ndim))
    plt.subplots_adjust(wspace=0.07, hspace=0.07)

    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                x0, x1 = lims[j]
                bins = np.linspace(x0, x1, 34)
                centers = 0.5 * (bins[:-1] + bins[1:])
                # Kinematics only (V_esc OFF)
                h_off, _ = np.histogram(c_off[:, j], bins=bins, weights=cw_off, density=True)
                h_off_s = gaussian_filter(h_off, sigma=1.0)
                ax.fill_between(centers, 0, h_off_s, color=_CRIMSON, alpha=0.14)
                ax.plot(centers, h_off_s, color=_CRIMSON, lw=1.6, ls="--")
                # Kinematics + Fast Stars (V_esc ON)
                h_on, _ = np.histogram(c_on[:, j], bins=bins, weights=cw_on, density=True)
                h_on_s = gaussian_filter(h_on, sigma=1.0)
                ax.fill_between(centers, 0, h_on_s, color=_NAVY, alpha=0.22)
                ax.plot(centers, h_on_s, color=_NAVY, lw=1.8)

                q16_on, q50_on, q84_on = _weighted_quantiles(c_on[:, j], cw_on)
                q16_off, q50_off, q84_off = _weighted_quantiles(c_off[:, j], cw_off)
                ax.axvline(q50_on, color=_NAVY, lw=1.0, alpha=0.85)
                ax.axvline(q50_off, color=_CRIMSON, lw=1.0, ls="--", alpha=0.85)
                ax.set_xlim(x0, x1)
                ax.set_yticks([])
                ax.set_title(
                    f"+$V_{{\\rm esc}}$: {q50_on:.3f}$^{{+{q84_on-q50_on:.3f}}}_{{-{q50_on-q16_on:.3f}}}$\n"
                    f"Kin only: {q50_off:.3f}$^{{+{q84_off-q50_off:.3f}}}_{{-{q50_off-q16_off:.3f}}}$",
                    fontsize=7.6, pad=3,
                )
            else:
                x0, x1 = lims[j]
                y0, y1 = lims[i]
                for samp, wt, col, ls, al in [
                    (s_off, w_off, _CRIMSON, "--", (0.08, 0.16)),
                    (s_on, w_on, _NAVY, "-", (0.16, 0.36)),
                ]:
                    H, xe, ye = np.histogram2d(samp[:, j], samp[:, i], bins=36, range=[[x0, x1], [y0, y1]], weights=wt)
                    H = gaussian_filter(H.T, sigma=1.1)
                    xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
                    lvls = _hpd_levels(H, fracs=(0.68, 0.95))
                    if len(lvls) == 2 and lvls[0] < lvls[1]:
                        ax.contourf(xc, yc, H, levels=[lvls[0], lvls[1], H.max() * 1.05], colors=[col, col], alpha=list(al))
                        ax.contour(xc, yc, H, levels=lvls, colors=[col, col], linestyles=[ls, ls], linewidths=[1.0, 1.5])
                if eval_th is not None:
                    in_win = (
                        (eval_th[:, j] >= x0) & (eval_th[:, j] <= x1)
                        & (eval_th[:, i] >= y0) & (eval_th[:, i] <= y1)
                        & (eval_dy < 40_000.0)
                    )
                    if np.any(in_win):
                        ax.scatter(
                            eval_th[in_win, j], eval_th[in_win, i],
                            c=np.log10(np.maximum(eval_dy[in_win], 100.0)),
                            cmap="viridis_r", s=9, alpha=0.60, edgecolors="none", zorder=3,
                        )
                ax.set_xlim(x0, x1)
                ax.set_ylim(y0, y1)

            if i == ndim - 1:
                ax.set_xlabel(labels[j], fontsize=9.0)
                ax.tick_params(axis="x", rotation=30)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=9.0)
            elif i != j:
                ax.set_yticklabels([])

    leg_ax = fig.add_axes([0.60, 0.72, 0.36, 0.22])
    leg_ax.axis("off")
    handles = [
        plt.Line2D([0], [0], color=_NAVY, lw=2.0, label=r"Kinematics + Fast-Star $V_{\rm esc}$ (68% / 95%)"),
        plt.Line2D([0], [0], color=_CRIMSON, lw=1.8, ls="--", label="Kinematics only — no $V_{\\rm esc}$ (68% / 95%)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2a788e", ms=5, label=r"Evaluated models ($\Delta\chi^2 < 4\times 10^4$)"),
    ]
    leg_ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.94, fontsize=9.0)
    n_mod = len(eval_dy) if eval_dy is not None else "?"
    temp = float(d_on["chi2_temp"])
    info_txt = (
        f"N = {n_mod} models | T = {temp:.0f} (log1p GP)\n"
        f"+V_esc:   logZ = {float(d_on['logZ']):.2f} ± {float(d_on['logZ_stat_err']):.2f} (stat) ± {float(d_on['logZ_epi_std']):.2f} (epi)\n"
        f"Kin only: logZ = {float(d_off['logZ']):.2f} ± {float(d_off['logZ_stat_err']):.2f} (stat) ± {float(d_off['logZ_epi_std']):.2f} (epi)"
    )
    leg_ax.text(0.02, 0.04, info_txt, transform=leg_ax.transAxes, fontsize=8.5, family="monospace",
                bbox=dict(boxstyle="round,pad=0.4", fc="#f7f9fc", ec="#ccd6e0"))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate diagnostic plots for active_gp_inference output")
    ap.add_argument("out_dir", help="Inference output directory")
    ap.add_argument("--compare-no-vesc", default=None, help="Optional second dir (escape-mode off) for V_esc overlay corner")
    args = ap.parse_args()
    p1 = plot_corner_7d(args.out_dir)
    p2 = plot_convergence_history(args.out_dir)
    p3 = plot_gp_calibration(args.out_dir)
    out_list = [p for p in (p1, p2, p3) if p]
    if args.compare_no_vesc:
        p4 = plot_corner_vesc_comparison(args.out_dir, args.compare_no_vesc, os.path.join(args.out_dir, "corner_7d_vesc_comparison.png"))
        out_list.append(p4)
    print("Generated:", out_list)


if __name__ == "__main__":
    main()
