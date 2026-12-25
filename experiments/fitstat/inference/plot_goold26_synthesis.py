#!/usr/bin/env python3
"""Publication-grade Goold et al. (2026, arXiv:2612.17784) synthesis plots.

Strictly respects the user's global ~/.matplotlib/matplotlibrc (never overrides rcParams).

Produces:
  1. goold26_posterior_3way.png:
     3-way posterior comparison on the N=69 GP (T=2000) using exact 1D-quadrature
     escape.log_p_bound over all 12 fast stars (Goold+26 A-E, H-L + Haeberle+24 F-G):
       - Kinematics only (no V_esc)
       - Kinematics + Goold+26 12-star V_esc (NW offset [-0.372, +0.408]")
       - Kinematics + Goold+26 12-star V_esc (AvdM10 center [0, 0])
  2. central_dispersion_with_goold26.png:
     Inner radial dispersion profile (R = 0.7" - 300") overlaying Goold+26's
     JWST/NIRSpec + HST PM 3D core dispersion at <R> = 1.39" directly alongside
     our HST PM, MUSE, and audited Schwarzschild models.
"""
from __future__ import annotations

import json
import os
import numpy as np
from scipy.special import gammainc
from scipy.ndimage import gaussian_filter1d, gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INF_DIR = "/Users/pesmith/research/veldist/experiments/fitstat/inference"
POST_DIR = os.path.join(INF_DIR, "goold26_posterior_N69")
AUDIT_DIR = os.path.join(INF_DIR, "audit_iter6")


def _gauss_enc_3d(r: np.ndarray, m_tot: np.ndarray, sig: np.ndarray) -> np.ndarray:
    u = r[None, :] / (np.sqrt(2.0) * sig[:, None])
    return m_tot @ gammainc(1.5, u ** 2)


def _wquant(vals: np.ndarray, w: np.ndarray, qs=(0.16, 0.50, 0.84)) -> np.ndarray:
    w = w / np.sum(w)
    if vals.ndim == 1:
        order = np.argsort(vals)
        cdf = np.cumsum(w[order])
        cdf /= cdf[-1]
        return np.interp(qs, cdf, vals[order])
    out = np.empty((len(qs), vals.shape[1]), dtype=float)
    for j in range(vals.shape[1]):
        order = np.argsort(vals[:, j])
        cdf = np.cumsum(w[order])
        cdf /= cdf[-1]
        out[:, j] = np.interp(qs, cdf, vals[order, j])
    return out


def _kde_1d(x: np.ndarray, w: np.ndarray, lo: float, hi: float, n: int = 240, smooth: float = 3.0):
    edges = np.linspace(lo, hi, n + 1)
    h, _ = np.histogram(x, bins=edges, weights=w, density=True)
    h = gaussian_filter1d(h, smooth)
    xc = 0.5 * (edges[:-1] + edges[1:])
    h /= np.trapezoid(h, xc)
    return xc, h


def _contour_2d(ax, x, y, w, xlim, ylim, color, ls="-", lw=1.8, label=None):
    nx, ny = 36, 36
    H, xe, ye = np.histogram2d(x, y, bins=[np.linspace(*xlim, nx + 1), np.linspace(*ylim, ny + 1)], weights=w)
    H = gaussian_filter(H.T, 1.8)
    flat = np.sort(H.ravel())[::-1]
    cdf = np.cumsum(flat) / np.sum(flat)
    lvl95 = flat[np.searchsorted(cdf, 0.95)]
    lvl68 = flat[np.searchsorted(cdf, 0.68)]
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    ax.contour(xc, yc, H, levels=[lvl95, lvl68], colors=[color], linewidths=[lw * 0.65, lw], linestyles=[ls, ls])
    if label:
        ax.plot([], [], color=color, ls=ls, lw=lw, label=label)


def plot_posterior_3way():
    mge = json.load(open(os.path.join(AUDIT_DIR, "mge_mass_model.json")))
    M_j = np.asarray(mge["sbh_M"], float)
    sig_d = np.asarray(mge["sbh_sig_arcsec"], float)
    L_i = np.asarray(mge["stars_L"], float)
    sig_s = np.asarray(mge["stars_sig_arcsec"], float)
    r_grid = np.geomspace(1.0, 1500.0, 100)
    L_enc = _gauss_enc_3d(r_grid, L_i, sig_s)

    specs = [
        ("kin_only", "Kinematics only", "#b22222", "--"),
        ("goold26_nw", r"+ Goold+26 12-star $V_{\rm esc}$ (NW offset)", "#1b3a6b", "-"),
        ("goold26_avdm10", r"+ Goold+26 12-star $V_{\rm esc}$ (AvdM10)", "#1b785f", "-."),
    ]
    loaded = {}
    for key, lab, col, ls in specs:
        d = np.load(os.path.join(POST_DIR, key, "surrogate_posterior_current.npz"), allow_pickle=True)
        th = d["samples"]
        w = d["weights"]
        w = w / np.sum(w)
        mbh = 10.0 ** th[:, 0]
        fM = 10.0 ** th[:, 1]
        fr = 10.0 ** th[:, 2]
        sig_sc = fr[:, None] * sig_d[None, :]
        u = r_grid[None, None, :] / (np.sqrt(2.0) * sig_sc[:, :, None])
        M_sbh = ((fM[:, None] * M_j[None, :])[:, :, None] * gammainc(1.5, u ** 2)).sum(axis=1)
        M_dark = mbh[:, None] + M_sbh
        M_tot = M_dark + th[:, 6][:, None] * L_enc[None, :]
        loaded[key] = {
            "label": lab, "color": col, "ls": ls,
            "th": th, "w": w, "mbh": mbh, "fM": fM,
            "M_dark": _wquant(M_dark, w),
            "M_tot": _wquant(M_tot, w),
            "logM_q": _wquant(th[:, 0], w),
            "M_q": _wquant(mbh, w),
            "fM_q": _wquant(fM, w),
            "q_q": _wquant(th[:, 3], w),
            "ml_q": _wquant(th[:, 6], w),
        }

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.6), constrained_layout=True)

    # (a) 1D M_BH posterior across full prior [3.5, 5.0]
    ax = axes[0, 0]
    g_lo, g_mid, g_hi = np.log10(1.50e4), np.log10(1.66e4), np.log10(2.06e4)
    ax.axvspan(g_lo, g_hi, color="0.82", alpha=0.6, zorder=1)
    ax.axvline(g_mid, color="0.35", ls=":", lw=1.5, zorder=2,
               label=r"Goold+26 $M_{\bullet,\min}=1.66^{+0.40}_{-0.16}\times 10^4\,M_\odot$")
    for key, _, _, _ in specs:
        it = loaded[key]
        xc, h = _kde_1d(it["th"][:, 0], it["w"], 3.5, 5.0, smooth=4.0)
        q16, q50, q84 = it["logM_q"]
        m_med = 10.0 ** q50 / 1e3
        ax.plot(xc, h, color=it["color"], ls=it["ls"], lw=2.2,
                label=f"{it['label']} ({m_med:.1f}k)")
        if key == "goold26_nw":
            ax.fill_between(xc, 0, h, color=it["color"], alpha=0.14)
    ax.set_xlim(3.5, 5.0)
    ax.set_ylim(0.0, 5.0)
    ax.set_xlabel(r"$\log_{10}(M_{\rm BH}/M_\odot)$")
    ax.set_ylabel("Posterior density")
    ax.set_title(r"(a) IMBH Mass Posterior ($N=69$, Exact $V_{\rm esc}$)")
    ax.legend(loc="upper left", fontsize=10.0, frameon=True)
    ax.grid(True, alpha=0.25)

    # (b) 2D (log10 M_BH, f_M,sBH)
    ax = axes[0, 1]
    for key, _, _, _ in specs:
        it = loaded[key]
        _contour_2d(ax, it["th"][:, 0], it["fM"], it["w"], (3.5, 5.0), (0.5, 2.02),
                    it["color"], ls=it["ls"], label=it["label"])
    ax.axvline(g_mid, color="0.35", ls=":", lw=1.3)
    ax.axhline(2.0, color="0.5", ls="--", lw=1.0)
    ax.set_xlim(3.5, 5.0)
    ax.set_ylim(0.5, 2.05)
    ax.set_xlabel(r"$\log_{10}(M_{\rm BH}/M_\odot)$")
    ax.set_ylabel(r"$f_{M,\rm sBH}$ (sBH mass scale)")
    ax.set_title(r"(b) IMBH vs sBH Trade-Off (68\% \& 95\%)")
    ax.legend(loc="lower left", fontsize=10.0, frameon=True)
    ax.grid(True, alpha=0.25)

    # (c) 2D (q_stars, ml)
    ax = axes[1, 0]
    for key, _, _, _ in specs:
        it = loaded[key]
        _contour_2d(ax, it["th"][:, 3], it["th"][:, 6], it["w"], (0.25, 0.72), (2.72, 3.08),
                    it["color"], ls=it["ls"], label=it["label"])
    ax.scatter([0.4723, 0.5547], [2.9149, 2.8650], marker="*", s=160, c="#d95f02",
               edgecolors="k", linewidths=0.7, zorder=6, label=r"Best models (\texttt{007\_001}, \texttt{007\_003})")
    ax.set_xlim(0.25, 0.72)
    ax.set_ylim(2.72, 3.08)
    ax.set_xlabel(r"$q_{\rm stars}$ (intrinsic flattening)")
    ax.set_ylabel(r"$\Upsilon_r$ [$(M/L)_r$]")
    ax.set_title(r"(c) $q_{\rm stars}$ vs $\Upsilon_r$ Basin (68\% \& 95\%)")
    ax.legend(loc="lower left", fontsize=10.0, frameon=True)
    ax.grid(True, alpha=0.25)

    # (d) Cumulative 3D enclosed dark mass M_dark(<r)
    ax = axes[1, 1]
    for key, _, _, _ in specs:
        it = loaded[key]
        q16, q50, q84 = it["M_dark"]
        ax.plot(r_grid, q50, color=it["color"], ls=it["ls"], lw=2.2, label=it["label"])
        ax.fill_between(r_grid, q16, q84, color=it["color"], alpha=0.14)
    ax.plot(r_grid, 2.915 * L_enc, color="0.35", ls=":", lw=1.6, label=r"Stars ($\Upsilon_r = 2.915$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0, 1500.0)
    ax.set_ylim(5e3, 6e6)
    ax.set_xlabel(r"3D Radius $r$ [arcsec]")
    ax.set_ylabel(r"$M_{\rm dark}(<r)$ [$M_\odot$]")
    ax.set_title(r"(d) Cumulative 3D Enclosed Dark Mass")
    ax.legend(loc="upper left", fontsize=10.0, frameon=True)
    ax.grid(True, which="both", alpha=0.2)

    out_png = os.path.join(POST_DIR, "goold26_posterior_3way.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved {out_png}")

    # Print clean summary numbers
    print("\n=== N=69 3-WAY GOOLD+26 POSTERIOR SUMMARY (T=2000, EXACT log_p_bound) ===")
    for key, _, _, _ in specs:
        it = loaded[key]
        lq = it["logM_q"]
        mq = it["M_q"]
        fq = it["fM_q"]
        qq = it["q_q"]
        mlq = it["ml_q"]
        # M_dark at 10", 30", 100"
        m10 = np.interp(10.0, r_grid, it["M_dark"][1])
        m30 = np.interp(30.0, r_grid, it["M_dark"][1])
        print(
            f"{key:16s} | log10(M_BH)={lq[1]:.3f} (+{lq[2]-lq[1]:.3f}/-{lq[1]-lq[0]:.3f}) "
            f"[{mq[1]/1e3:.1f}k +{ (mq[2]-mq[1])/1e3:.1f}k/-{(mq[1]-mq[0])/1e3:.1f}k] | "
            f"fM={fq[1]:.2f} | q={qq[1]:.3f} | ml={mlq[1]:.3f} | M_dark(<10\")={m10/1e3:.1f}k, (<30\")={m30/1e3:.1f}k"
        )


def plot_central_dispersion_with_goold26():
    d = json.load(open(os.path.join(AUDIT_DIR, "part2_deep_audit.json")))
    dp = d["profiles_data"]
    models = d["profiles_mod"]

    def _log_med(r, y, edges):
        r = np.asarray(r, float)
        y = np.asarray(y, float)
        rx, ym = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            mk = (r >= a) & (r < b) & np.isfinite(y)
            if np.sum(mk) >= 1:
                rx.append(np.median(r[mk]))
                ym.append(np.median(y[mk]))
        return np.array(rx), np.array(ym)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.6), constrained_layout=True)

    # Panel A: HST PM 1D equivalent dispersion + Goold+26 core PM point
    ax = axes[0]
    r_hst = np.asarray(dp["hst_pm"]["r"], float)
    s_hst = np.asarray(dp["hst_pm"]["s2d_d"], float)
    ax.scatter(r_hst, s_hst, s=7, color="0.75", alpha=0.55, rasterized=True, label="HST PM Voronoi bins")
    edges_hst = np.array([3.0, 6.0, 10.0, 16.0, 26.0, 42.0, 65.0, 100.0, 150.0, 210.0, 310.0])
    rx, ym = _log_med(r_hst, s_hst, edges_hst)
    ax.plot(rx, ym, "o-", color="k", lw=1.8, ms=4.5, label="HST PM radial median", zorder=5)

    # Goold+26 core PM point at <R>=1.39" (0.2" - 2.39"):
    # sigma_RA = 24.04 +1.82/-1.62, sigma_Dec = 24.29 +1.84/-1.65 at 5.43 kpc
    # Combined 1D isotropic PM dispersion at 5.494 kpc (x 5.494/5.43 = 1.0118):
    scale_d = 5.494 / 5.43
    sig_pm_g = np.sqrt(0.5 * (24.04 ** 2 + 24.29 ** 2)) * scale_d
    err_pm_p = (1.83 / np.sqrt(2.0)) * scale_d
    err_pm_m = (1.64 / np.sqrt(2.0)) * scale_d
    ax.errorbar(
        [1.39], [sig_pm_g],
        yerr=[[err_pm_m], [err_pm_p]],
        xerr=[[1.39 - 0.2], [2.39 - 1.39]],
        fmt="*", color="#c0392b", ms=12, elinewidth=1.4, capsize=3, zorder=8,
        label=r"Goold+26 core PM ($N=102$, $\langle R\rangle=1.39''$)",
    )

    m_styles = [
        ("Turbo#1 006_007", r"Turbo \#1 ($33.9{\rm k}$, $r_s=1.08$)", "#1f77b4", "-"),
        ("Turbo#2 006_008", r"Turbo \#2 ($11.6{\rm k}$, $r_s=1.90$)", "#d62728", "-"),
        ("Legacy#1 005_004", r"Legacy \#1 ($5.5{\rm k}$, $r_s=0.50$, $f_M=2$)", "k", "--"),
    ]
    for mkey, mlab, mcol, mls in m_styles:
        if mkey in models:
            mp = models[mkey]["hst_pm"]
            rxm, ymm = _log_med(mp["r"], mp["s2d_m"], edges_hst)
            ax.plot(rxm, ymm, color=mcol, ls=mls, lw=1.7, label=mlab, zorder=6)

    ax.set_xscale("log")
    ax.set_xlim(0.7, 320.0)
    ax.set_ylim(13.5, 27.5)
    ax.set_xlabel(r"Projected Radius $R$ [arcsec]")
    ax.set_ylabel(r"Plane-of-sky $\sigma_{\rm PM}$ [km s$^{-1}$]")
    ax.set_title(r"(a) Proper Motion Dispersion")
    ax.legend(loc="lower left", fontsize=10.0, frameon=True)
    ax.grid(True, which="both", alpha=0.2)

    # Panel B: MUSE LOS + Goold+26 core NIRSpec LOS point
    ax = axes[1]
    r_m = np.asarray(dp["veldist"]["r"], float)
    s_m = np.asarray(dp["veldist"]["sig_d"], float)
    ax.scatter(r_m, s_m, s=12, color="0.72", alpha=0.65, label="MUSE LOSVD bins")
    edges_m = np.array([10.0, 18.0, 26.0, 36.0, 50.0, 70.0, 100.0, 145.0, 210.0, 320.0])
    rx, ym = _log_med(r_m, s_m, edges_m)
    ax.plot(rx, ym, "o-", color="k", lw=1.8, ms=4.5, label="MUSE radial median", zorder=5)

    ax.errorbar(
        [1.39], [22.70],
        yerr=[[1.67], [1.88]],
        xerr=[[1.39 - 0.2], [2.39 - 1.39]],
        fmt="*", color="#c0392b", ms=12, elinewidth=1.4, capsize=3, zorder=8,
        label=r"Goold+26 NIRSpec LOS ($N=102$, $\langle R\rangle=1.39''$)",
    )

    for mkey, mlab, mcol, mls in m_styles:
        if mkey in models:
            mp = models[mkey]["veldist"]
            rxm, ymm = _log_med(mp["r"], mp["sig_m"], edges_m)
            ax.plot(rxm, ymm, color=mcol, ls=mls, lw=1.7, label=mlab, zorder=6)

    ax.set_xscale("log")
    ax.set_xlim(0.7, 320.0)
    ax.set_ylim(12.0, 27.5)
    ax.set_xlabel(r"Projected Radius $R$ [arcsec]")
    ax.set_ylabel(r"Line-of-sight $\sigma_{\rm LOS}$ [km s$^{-1}$]")
    ax.set_title(r"(b) Line-of-Sight Dispersion")
    ax.legend(loc="lower left", fontsize=10.0, frameon=True)
    ax.grid(True, which="both", alpha=0.2)

    out_png = os.path.join(POST_DIR, "central_dispersion_with_goold26.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved {out_png}")


def plot_mbh_linear():
    specs = [
        ("kin_only", "Kinematics only", "#b22222", "--"),
        ("goold26_nw", r"+ Goold+26 12-star $V_{\rm esc}$ (NW offset)", "#1b3a6b", "-"),
        ("goold26_avdm10", r"+ Goold+26 12-star $V_{\rm esc}$ (AvdM10)", "#1b785f", "-."),
    ]
    loaded = {}
    for key, lab, col, ls in specs:
        d = np.load(os.path.join(POST_DIR, key, "surrogate_posterior_current.npz"), allow_pickle=True)
        th = d["samples"]
        w = d["weights"]
        w = w / np.sum(w)
        mbh4 = (10.0 ** th[:, 0]) / 1e4  # units of 10^4 Msun
        fM = 10.0 ** th[:, 1]
        q = _wquant(mbh4, w, qs=(0.05, 0.16, 0.50, 0.84, 0.95))
        loaded[key] = {"label": lab, "color": col, "ls": ls, "mbh4": mbh4, "fM": fM, "w": w, "q": q}

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), constrained_layout=True)

    # Panel (a): Linear M_BH 1D posterior
    ax = axes[0]
    ax.axvspan(1.50, 2.06, color="0.84", alpha=0.65, zorder=1)
    ax.axvline(1.66, color="0.30", ls=":", lw=1.6, zorder=2,
               label=r"Goold+26 $M_{\bullet,\min} = 1.66^{+0.40}_{-0.16}\times 10^4\,M_\odot$")
    ax.axvline(0.82, color="0.55", ls="--", lw=1.1, zorder=2,
               label=r"H\"aberle+24 $M_{\bullet,\min} = 0.82\times 10^4\,M_\odot$")
    ax.axvline(0.3162, color="0.65", ls="-.", lw=1.0, zorder=1)

    for key, _, _, _ in specs:
        it = loaded[key]
        xc, h = _kde_1d(it["mbh4"], it["w"], 0.3162, 10.0, n=320, smooth=3.5)
        q05, q16, q50, q84, q95 = it["q"]
        lbl = f"{it['label']}: ${q50:.2f}^{{+{q84-q50:.2f}}}_{{-{q50-q16:.2f}}}$"
        ax.plot(xc, h, color=it["color"], ls=it["ls"], lw=2.2, label=lbl, zorder=4)
        if key == "goold26_nw":
            ax.fill_between(xc, 0, h, color=it["color"], alpha=0.14, zorder=3)
            # Mark 16/50/84 percentiles on curve
            for qv, ms in ((q16, 5), (q50, 7), (q84, 5)):
                ax.plot([qv], [np.interp(qv, xc, h)], "o", color=it["color"], ms=ms, zorder=5)

    ax.text(0.36, 0.96, "Prior floor", transform=ax.get_xaxis_transform(),
            rotation=90, va="top", ha="left", fontsize=9.0, color="0.45")
    ax.set_xlim(0.0, 8.5)
    ax.set_ylim(0.0, 1.35)
    ax.set_xlabel(r"$M_{\rm BH}$ [$10^4\,M_\odot$]")
    ax.set_ylabel(r"Posterior density [$(10^4\,M_\odot)^{-1}$]")
    ax.set_title(r"(a) Linear $M_{\rm BH}$ Posterior ($N=69$, Exact $V_{\rm esc}$)")
    ax.legend(loc="upper right", fontsize=9.2, frameon=True)
    ax.grid(True, alpha=0.25)

    # Panel (b): Linear M_BH vs f_M,sBH (68% & 95%)
    ax = axes[1]
    ax.axvspan(1.50, 2.06, color="0.88", alpha=0.55, zorder=0)
    ax.axvline(1.66, color="0.35", ls=":", lw=1.3, zorder=1)
    ax.axhline(2.0, color="0.5", ls="--", lw=1.0)
    for key, _, _, _ in specs:
        it = loaded[key]
        _contour_2d(ax, it["mbh4"], it["fM"], it["w"], (0.3, 8.5), (0.5, 2.02),
                    it["color"], ls=it["ls"], label=it["label"])
    # Mark top 3 evaluated models
    ax.scatter([1.2287, 1.9339, 3.3883], [1.961, 1.917, 1.743], marker="*", s=165,
               c="#d95f02", edgecolors="k", linewidths=0.7, zorder=6,
               label=r"Top models (\texttt{007\_001}, \texttt{007\_003}, \texttt{006\_007})")
    ax.set_xlim(0.0, 8.5)
    ax.set_ylim(0.5, 2.05)
    ax.set_xlabel(r"$M_{\rm BH}$ [$10^4\,M_\odot$]")
    ax.set_ylabel(r"$f_{M,\rm sBH}$ (sBH mass scale)")
    ax.set_title(r"(b) Linear $M_{\rm BH}$ vs sBH Mass (68\% \& 95\%)")
    ax.legend(loc="lower right", fontsize=9.2, frameon=True)
    ax.grid(True, alpha=0.25)

    out_png = os.path.join(POST_DIR, "goold26_mbh_linear.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved {out_png}")
    print("\n=== LINEAR M_BH QUANTILES [10^4 Msun] (5%, 16%, 50%, 84%, 95%) ===")
    for key, _, _, _ in specs:
        q = loaded[key]["q"]
        print(f"{key:16s} | p05={q[0]:.2f}  p16={q[1]:.2f}  med={q[2]:.2f}  p84={q[3]:.2f}  p95={q[4]:.2f}")


if __name__ == "__main__":
    plot_posterior_3way()
    plot_mbh_linear()
    plot_central_dispersion_with_goold26()
