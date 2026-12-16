#!/usr/bin/env python3
"""Publication-quality audited N=184 linlog posterior figures.

Strictly respects ~/.matplotlib/matplotlibrc (zero rcParams overrides).
Uses adaptive Silverman KDE on the 4,096-sample high-res pocoMC posteriors.
"""
from __future__ import annotations

import json
import os
import numpy as np
from scipy.special import gammainc
from scipy.stats import gaussian_kde
from scipy.ndimage import gaussian_filter
from astropy.table import Table
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INF_DIR = "/Users/pesmith/research/veldist/experiments/fitstat/inference"
POST_DIR = os.path.join(INF_DIR, "dr4grid_final_N184", "audited_linlog")
N184_DIR = os.path.join(INF_DIR, "dr4grid_final_N184")
AUDIT_DIR = os.path.join(INF_DIR, "audit_iter6")
OUT_DIR = POST_DIR


def _load_npz(name: str):
    z = np.load(os.path.join(POST_DIR, f"{name}.npz"), allow_pickle=True)
    return {k: z[k] for k in z.files}


def _silverman_kde_1d(x: np.ndarray, w: np.ndarray, grid: np.ndarray, bw_mult: float = 1.0) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    w = w / np.sum(w)
    kde = gaussian_kde(x, weights=w, bw_method="silverman")
    if bw_mult != 1.0:
        kde.set_bandwidth(kde.factor * bw_mult)
    y = kde(grid)
    area = np.trapezoid(y, grid)
    return y / area if area > 0 else y


def _wquant(vals: np.ndarray, w: np.ndarray, qs=(0.16, 0.50, 0.84)) -> np.ndarray:
    w = w / np.sum(w)
    if vals.ndim == 1:
        idx = np.argsort(vals)
        cdf = np.cumsum(w[idx])
        cdf /= cdf[-1]
        return np.interp(qs, cdf, vals[idx])
    out = np.empty((len(qs), vals.shape[1]), dtype=float)
    for j in range(vals.shape[1]):
        idx = np.argsort(vals[:, j])
        cdf = np.cumsum(w[idx])
        cdf /= cdf[-1]
        out[:, j] = np.interp(qs, cdf, vals[idx, j])
    return out


def _contour_2d(ax, x, y, w, xlim, ylim, color, ls="-", lw=1.7, label=None, fill_alpha=0.0):
    nx, ny = 42, 42
    H, xe, ye = np.histogram2d(x, y, bins=[np.linspace(*xlim, nx + 1), np.linspace(*ylim, ny + 1)], weights=w)
    H = gaussian_filter(H.T, 1.5)
    flat = np.sort(H.ravel())[::-1]
    cdf = np.cumsum(flat) / np.sum(flat)
    lvl95 = flat[np.searchsorted(cdf, 0.95)]
    lvl68 = flat[np.searchsorted(cdf, 0.68)]
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    if fill_alpha > 0:
        ax.contourf(xc, yc, H, levels=[lvl95, lvl68, H.max() * 1.01], colors=[color, color], alpha=[fill_alpha * 0.45, fill_alpha])
    ax.contour(xc, yc, H, levels=[lvl95, lvl68], colors=[color], linewidths=[lw * 0.65, lw], linestyles=[ls, ls])
    if label:
        ax.plot([], [], color=color, ls=ls, lw=lw, label=label)


def _gauss_enc_3d(r: np.ndarray, m_tot: np.ndarray, sig: np.ndarray) -> np.ndarray:
    u = r[None, :] / (np.sqrt(2.0) * sig[:, None])
    return m_tot @ gammainc(1.5, u ** 2)


def make_4panel():
    mge = json.load(open(os.path.join(AUDIT_DIR, "mge_mass_model.json")))
    M_j = np.asarray(mge["sbh_M"], float)
    sig_d = np.asarray(mge["sbh_sig_arcsec"], float)
    L_i = np.asarray(mge["stars_L"], float)
    sig_s = np.asarray(mge["stars_sig_arcsec"], float)
    r_grid = np.geomspace(1.0, 1500.0, 120)
    L_enc = _gauss_enc_3d(r_grid, L_i, sig_s)

    scens = [
        ("kin_only_T2000",              "Kinematics only ($T=2000$)",                   "#b22222", "--", 0.0),
        ("goold26_nw_soft_tidal_T2000", r"+ Goold+26 soft tidal (NW, $r_t=2800''$)",    "#1b3a6b", "-",  0.14),
        ("goold26_avdm10_soft_tidal",   r"+ Goold+26 soft tidal (AvdM10)",              "#1e7a5c", "-.", 0.0),
    ]
    data = {k: _load_npz(k) for k, *_ in scens}
    d_t1 = _load_npz("goold26_nw_soft_tidal_T1000")
    d_t4 = _load_npz("goold26_nw_soft_tidal_T4000")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), constrained_layout=True)

    # (a) Log10 M_BH (full prior 3.5..5.0)
    ax = axes[0, 0]
    g_log = np.linspace(3.5, 5.0, 300)
    ax.axvspan(np.log10(15000.0), np.log10(20600.0), color="0.82", alpha=0.65, zorder=0)
    ax.axvline(np.log10(16600.0), color="0.35", ls=":", lw=1.3, label=r"Goold+26 $M_{\bullet,\min}=1.66^{+0.40}_{-0.16}\times10^4\,M_\odot$")
    for key, lbl, col, ls, fa in scens:
        s = data[key]["samples"][:, 0]
        w = data[key]["weights"]
        q16, q50, q84 = _wquant(10.0 ** s, w)
        y = _silverman_kde_1d(s, w, g_log)
        ax.plot(g_log, y, color=col, ls=ls, lw=2.0, label=f"{lbl}: {q50/1e3:.1f}k [{q16/1e3:.1f}--{q84/1e3:.1f}k]")
        if fa > 0:
            ax.fill_between(g_log, 0, y, color=col, alpha=fa)
    ax.set_xlim(3.5, 5.0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"$\log_{10}(M_{\rm BH}/M_\odot)$")
    ax.set_ylabel("Posterior density")
    ax.set_title(r"(a) IMBH Posterior (Log, $N=184$)")
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)

    # (b) Linear M_BH (0..100k M_sun) + T=1000/4000 sensitivity
    ax = axes[0, 1]
    g_lin = np.linspace(0.0, 100.0, 350)
    ax.axvspan(15.0, 20.6, color="0.82", alpha=0.65, zorder=0)
    ax.axvline(16.6, color="0.35", ls=":", lw=1.3, label=r"Goold+26 $M_{\bullet,\min}$")
    for key, lbl, col, ls, fa in scens:
        s_k = (10.0 ** data[key]["samples"][:, 0]) / 1e3
        w = data[key]["weights"]
        y = _silverman_kde_1d(s_k, w, g_lin, bw_mult=1.05)
        ax.plot(g_lin, y, color=col, ls=ls, lw=2.0, label=lbl)
        if fa > 0:
            ax.fill_between(g_lin, 0, y, color=col, alpha=fa)
    # T=1000 and T=4000 thin curves
    for dt, tlbl, tls in [(d_t1, r"NW tidal ($T=1000$)", ":"), (d_t4, r"NW tidal ($T=4000$)", (0, (3, 1, 1, 1)))]:
        y_t = _silverman_kde_1d((10.0 ** dt["samples"][:, 0]) / 1e3, dt["weights"], g_lin, bw_mult=1.05)
        ax.plot(g_lin, y_t, color="#4a7ab5", ls=tls, lw=1.25, alpha=0.85, label=tlbl)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"$M_{\rm BH}\;[10^3\,M_\odot]$")
    ax.set_ylabel(r"Posterior density $[(10^3\,M_\odot)^{-1}]$")
    ax.set_title(r"(b) Linear $M_{\rm BH}$ \& $T$ Sensitivity")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)

    # (c) IMBH vs sBH mass scale (full prior 3.5..5.0)
    ax = axes[1, 0]
    ax.axvline(np.log10(16600.0), color="0.35", ls=":", lw=1.2)
    ax.axhline(2.0, color="0.6", ls="--", lw=1.0)
    for key, lbl, col, ls, fa in scens:
        s = data[key]["samples"]
        w = data[key]["weights"]
        _contour_2d(ax, s[:, 0], 10.0 ** s[:, 1], w, (3.5, 5.0), (0.5, 2.02), col, ls=ls, label=lbl, fill_alpha=fa)
    ax.set_xlim(3.5, 5.0)
    ax.set_ylim(0.5, 2.02)
    ax.set_xlabel(r"$\log_{10}(M_{\rm BH}/M_\odot)$")
    ax.set_ylabel(r"$f_{M,{\rm sBH}}$ (sBH mass scale)")
    ax.set_title(r"(c) IMBH vs sBH Trade-Off (68\% \& 95\%)")
    ax.legend(fontsize=8.2, loc="lower left", frameon=True)

    # (d) Cumulative 3D Enclosed Dark Mass M_dark(<r)
    ax = axes[1, 1]
    ax.plot(r_grid, 2.885 * L_enc, color="0.35", ls=":", lw=1.5, label=r"Stars ($\Upsilon_r = 2.89$)")
    for key, lbl, col, ls, _ in scens:
        s = data[key]["samples"]
        w = data[key]["weights"]
        # Subsample 800 draws weighted for fast exact M_dark(<r)
        rng = np.random.default_rng(7)
        idx = rng.choice(len(w), size=800, replace=True, p=w / np.sum(w))
        mbh = 10.0 ** s[idx, 0]
        fm = 10.0 ** s[idx, 1]
        fr = 10.0 ** s[idx, 2]
        m_enc = np.empty((len(idx), len(r_grid)), dtype=float)
        for i in range(len(idx)):
            m_enc[i] = mbh[i] + fm[i] * _gauss_enc_3d(r_grid, M_j, sig_d * fr[i])
        q16, q50, q84 = np.percentile(m_enc, [16, 50, 84], axis=0)
        ax.plot(r_grid, q50, color=col, ls=ls, lw=2.0, label=lbl)
        ax.fill_between(r_grid, q16, q84, color=col, alpha=0.14)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0, 1500.0)
    ax.set_ylim(3e3, 5e6)
    ax.set_xlabel(r"3D Radius $r\;[\mathrm{arcsec}]$")
    ax.set_ylabel(r"$M_{\rm dark}(<r)\;[M_\odot]$")
    ax.set_title(r"(d) Cumulative 3D Enclosed Dark Mass (16--84\%)")
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)

    out_path = os.path.join(OUT_DIR, "audited_N184_posterior_4panel.png")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print("Saved:", out_path)


def make_corner_7d():
    d_fid = _load_npz("goold26_nw_soft_tidal_T2000")
    d_kin = _load_npz("kin_only_T2000")
    tbl = Table.read(os.path.join(N184_DIR, "all_models.ecsv"))
    done = tbl[tbl["all_done"] == True]
    dy_all = np.asarray(done["kinchi2"], float) - float(np.min(done["kinchi2"]))
    ver_mask = np.asarray(done["which_iter"], int) >= 15

    labels = [
        r"$\log_{10}(M_{\rm BH}/M_\odot)$",
        r"$\log_{10} f_{M,{\rm sBH}}$",
        r"$\log_{10} f_{r,{\rm sBH}}$",
        r"$q$",
        r"$p$",
        r"$u$",
        r"$\Upsilon_r$",
    ]
    cols_tbl = ["m-bh", "mscale-sbh", "rscale-sbh", "q-stars", "p-stars", "u-stars", "ml"]
    is_log = [True, True, True, False, False, False, False]
    bounds = [
        (3.5, 5.0),
        (-0.301, 0.301),
        (-0.301, 0.301),
        (0.20, 0.72),
        (0.915, 0.999),
        (0.960, 1.000),
        (2.68, 3.12),
    ]

    s_fid, w_fid = d_fid["samples"], d_fid["weights"]
    c_fid, cw_fid = d_fid["cloud_theta"], d_fid["cloud_w_marg"]
    s_kin, w_kin = d_kin["samples"], d_kin["weights"]

    X_eval = np.column_stack([
        np.log10(np.asarray(done[c], float)) if lg else np.asarray(done[c], float)
        for c, lg in zip(cols_tbl, is_log)
    ])
    in_b = dy_all < 30_000.0

    nd = 7
    fig, axes = plt.subplots(nd, nd, figsize=(13.5, 13.5))
    fig.subplots_adjust(wspace=0.08, hspace=0.14, left=0.07, right=0.98, bottom=0.06, top=0.94)

    for i in range(nd):
        for j in range(nd):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                g = np.linspace(*bounds[i], 200)
                y_f = _silverman_kde_1d(s_fid[:, i], w_fid, g)
                y_m = _silverman_kde_1d(c_fid[:, i], cw_fid, g)
                y_k = _silverman_kde_1d(s_kin[:, i], w_kin, g)
                ax.plot(g, y_k, color="#b22222", ls="--", lw=1.2, alpha=0.8)
                ax.plot(g, y_f, color="#1b3a6b", lw=1.7)
                ax.fill_between(g, 0, y_f, color="#1b3a6b", alpha=0.14)
                ax.plot(g, y_m, color="#d95f02", ls=":", lw=1.5)
                q16, q50, q84 = _wquant(c_fid[:, i], cw_fid)
                ax.axvline(q50, color="#1b3a6b", lw=0.9, alpha=0.7)
                ax.set_xlim(*bounds[i])
                ax.set_ylim(bottom=0)
                ax.set_yticks([])
                ax.set_title(f"{q50:.3f}$^{{+{q84-q50:.3f}}}_{{-{q50-q16:.3f}}}$", fontsize=8.5, pad=6)
            else:
                # Scatter evaluated basin points & Phase-4 verified triangles
                ax.scatter(X_eval[in_b & ~ver_mask, j], X_eval[in_b & ~ver_mask, i], s=6, color="0.62", alpha=0.55, zorder=1)
                ax.scatter(X_eval[ver_mask, j], X_eval[ver_mask, i], s=14, marker="^", facecolors="none", edgecolors="#c0392b", lw=0.75, zorder=2)
                _contour_2d(ax, s_kin[:, j], s_kin[:, i], w_kin, bounds[j], bounds[i], "#b22222", ls="--", lw=1.0)
                _contour_2d(ax, s_fid[:, j], s_fid[:, i], w_fid, bounds[j], bounds[i], "#1b3a6b", ls="-", lw=1.4, fill_alpha=0.18)
                ax.set_xlim(*bounds[j])
                ax.set_ylim(*bounds[i])
            if i < nd - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j], fontsize=9.5)
                ax.tick_params(axis="x", labelsize=7.5)
            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(labels[i], fontsize=9.5)
                ax.tick_params(axis="y", labelsize=7.5)

    # Legend in upper-right empty space
    handles = [
        plt.Line2D([], [], color="#1b3a6b", lw=1.8, label="Fiducial: Goold+26 soft tidal ($r_t=2800''$, NW)"),
        plt.Line2D([], [], color="#d95f02", ls=":", lw=1.6, label=r"GP-epistemic marginalized (128 draws, ESS=87\%)"),
        plt.Line2D([], [], color="#b22222", ls="--", lw=1.4, label="Kinematics only (no $V_{\\rm esc}$)"),
        plt.Line2D([], [], marker="o", ls="none", ms=4, color="0.55", label=r"Evaluated grid ($\Delta\chi^2<3\times10^4$, $N=184$)"),
        plt.Line2D([], [], marker="^", ls="none", ms=5, mfc="none", mec="#c0392b", label="Phase-4 out-of-sample verified ($n=24$)"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.96, 0.93), fontsize=9.2, frameon=True)
    fig.suptitle(r"Audited 7D Posterior ($N=184$, $C^1$ linlog GP, $T=2000$, Full $\log_{10}M_{\rm BH}\in[3.5,5.0]$)", fontsize=12.5, y=0.985)

    out_path = os.path.join(OUT_DIR, "audited_N184_corner_7d.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    make_4panel()
    make_corner_7d()
