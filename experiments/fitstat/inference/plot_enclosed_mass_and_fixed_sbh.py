#!/usr/bin/env python3
"""Compute and plot:
  1. Posterior 3D Enclosed Mass Profiles M_tot(<r), M_dark(<r)=M_BH+M_sBH(<r),
     M_stars(<r), fractional uncertainty, and (M/L)_dyn(<r) for BOTH
     Kinematics + V_esc and Kinematics Only (N=64).
  2. Conditional Kinematics-Only M_BH posterior when fixing the sBH profile
     (f_M,sBH = 0.6, 1.0 [fiducial], 1.5, 2.0; plus fixed f_r=1.0).
"""
from __future__ import annotations

import json
import os
import numpy as np
from scipy.special import erf
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_N64 = "/Users/pesmith/research/veldist/experiments/fitstat/inference/dr4grid_posterior_N64"
AUDIT_DIR = "/Users/pesmith/research/veldist/experiments/fitstat/inference/audit_iter6"


def _gauss_enclosed_3d(r: np.ndarray, m_tot: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Spherical 3D enclosed mass inside radius r for Gaussian components (m_tot, sig).
    r: (Nr,), m_tot, sig: (..., Nc) -> returns (..., Nr).
    """
    # u = r / (sqrt(2) * sig)
    u = r[None, :] / (np.sqrt(2.0) * sig[:, None])  # (Nc, Nr)
    frac = erf(u) - (2.0 / np.sqrt(np.pi)) * u * np.exp(-(u ** 2))
    return m_tot @ frac  # (Nr,)


def _weighted_quantiles_2d(vals: np.ndarray, w: np.ndarray, qs=(0.16, 0.50, 0.84)) -> np.ndarray:
    """vals: (Nsamp, Nr), w: (Nsamp,) -> (len(qs), Nr)."""
    w = w / np.sum(w)
    out = np.empty((len(qs), vals.shape[1]), dtype=float)
    for j in range(vals.shape[1]):
        v = vals[:, j]
        order = np.argsort(v)
        cdf = np.cumsum(w[order])
        cdf /= cdf[-1]
        out[:, j] = np.interp(qs, cdf, v[order])
    return out


def compute_profiles(npz_path: str, mge: dict, r_grid: np.ndarray):
    d = np.load(npz_path, allow_pickle=True)
    th = d["samples"]          # (Ns, 7): log10_mbh, log10_fM, log10_fr, q, p, u, ml
    w = d["weights"]
    w = w / np.sum(w)

    L_i = np.asarray(mge["stars_L"], float)
    sig_s = np.asarray(mge["stars_sig_arcsec"], float)
    M_j = np.asarray(mge["sbh_M"], float)
    sig_d = np.asarray(mge["sbh_sig_arcsec"], float)

    # Light profile L(<r) is fixed (independent of theta)
    L_enc = _gauss_enclosed_3d(r_grid, L_i, sig_s)  # (Nr,)

    mbh = 10.0 ** th[:, 0]       # (Ns,)
    fM = 10.0 ** th[:, 1]        # (Ns,)
    fr = 10.0 ** th[:, 2]        # (Ns,)
    ml = th[:, 6]                # (Ns,)

    # Vectorized sBH enclosed mass: u = r / (sqrt(2) * sig_d * fr)
    # shape (Ns, Nc, Nr) -> sum over Nc -> (Ns, Nr)
    sig_scaled = fr[:, None] * sig_d[None, :]                 # (Ns, Nc)
    u = r_grid[None, None, :] / (np.sqrt(2.0) * sig_scaled[:, :, None])
    frac = erf(u) - (2.0 / np.sqrt(np.pi)) * u * np.exp(-(u ** 2))
    M_sbh = (fM[:, None] * M_j[None, :])[:, :, None] * frac   # (Ns, Nc, Nr)
    M_sbh = M_sbh.sum(axis=1)                                 # (Ns, Nr)

    M_bh_arr = np.broadcast_to(mbh[:, None], M_sbh.shape)
    M_stars = ml[:, None] * L_enc[None, :]
    M_dark = M_bh_arr + M_sbh
    M_tot = M_dark + M_stars
    ML_dyn = M_tot / np.maximum(L_enc[None, :], 1e-30)

    return {
        "th": th, "w": w, "L_enc": L_enc,
        "M_tot": _weighted_quantiles_2d(M_tot, w),
        "M_dark": _weighted_quantiles_2d(M_dark, w),
        "M_sbh": _weighted_quantiles_2d(M_sbh, w),
        "M_stars": _weighted_quantiles_2d(M_stars, w),
        "ML_dyn": _weighted_quantiles_2d(ML_dyn, w),
        "M_bh_q": _weighted_quantiles_2d(mbh[:, None], w)[:, 0],
    }


def main():
    mge = json.load(open(os.path.join(AUDIT_DIR, "mge_mass_model.json")))
    r_grid = np.geomspace(1.0, 2000.0, 120)

    # Sanity-check our analytic enclosed mass against dynamite_analysis.profiles on m0!
    m0p = mge["m0_parset"]
    if "m0_check" in mge and "r" in mge["m0_check"]:
        r_chk = np.asarray(mge["m0_check"]["r"], float)
        L_chk = _gauss_enclosed_3d(r_chk, np.asarray(mge["stars_L"]), np.asarray(mge["stars_sig_arcsec"]))
        M_s_chk = L_chk * m0p["ml"]
        if "stars" in mge["m0_check"]:
            ref_s = np.asarray(mge["m0_check"]["stars"], float)
            rel_s = np.max(np.abs(M_s_chk - ref_s) / np.maximum(ref_s, 1.0))
            print(f"[Cross-check vs dynamite_analysis.profiles] stars max rel diff = {rel_s:.3e}")
        M_d_chk = _gauss_enclosed_3d(r_chk, np.asarray(mge["sbh_M"]) * m0p["mscale-sbh"], np.asarray(mge["sbh_sig_arcsec"]) * m0p["rscale-sbh"])
        if "sbh" in mge["m0_check"]:
            ref_d = np.asarray(mge["m0_check"]["sbh"], float)
            rel_d = np.max(np.abs(M_d_chk - ref_d) / np.maximum(ref_d, 1.0))
            print(f"[Cross-check vs dynamite_analysis.profiles] sbh   max rel diff = {rel_d:.3e}")

    p_on = compute_profiles(os.path.join(BASE_N64, "vesc_on_T2000/surrogate_posterior_current.npz"), mge, r_grid)
    p_off = compute_profiles(os.path.join(BASE_N64, "vesc_off_T2000/surrogate_posterior_current.npz"), mge, r_grid)

    print("\n=== ENCLOSED MASS POSTERIOR TABLE (N=64, T=2000) ===")
    print(f"{'r [arcsec]':>10s} | {'M_tot (+Vesc)':>22s} | {'M_tot (Kin only)':>22s} | {'M_dark (+Vesc)':>22s} | {'M_dark (Kin only)':>22s}")
    for r_t in (5.0, 10.0, 20.0, 50.0, 100.0, 250.0, 500.0, 1000.0):
        idx = int(np.argmin(np.abs(r_grid - r_t)))
        def _fmt(arr):
            q16, q50, q84 = arr[:, idx]
            half = 0.5 * (q84 - q16)
            return f"{q50/1e5:6.3f} ± {half/1e5:5.3f} (x1e5)" if q50 < 1e6 else f"{q50/1e6:6.3f} ± {half/1e6:5.3f} (x1e6)"
        print(f"{r_t:10.1f} | {_fmt(p_on['M_tot']):>22s} | {_fmt(p_off['M_tot']):>22s} | {_fmt(p_on['M_dark']):>22s} | {_fmt(p_off['M_dark']):>22s}")

    # Conditional slices of Kinematics-Only M_BH at fixed f_M,sBH (Gaussian kernel bw=0.06 dex)
    th_off, w_off = p_off["th"], p_off["w"]
    th_on, w_on = p_on["th"], p_on["w"]
    bins_mbh = np.linspace(3.5, 5.0, 42)
    c_mbh = 0.5 * (bins_mbh[:-1] + bins_mbh[1:])

    print("\n=== KINEMATICS-ONLY CONDITIONAL M_BH AT FIXED sBH MASS SCALE (N=64, T=2000) ===")
    cond_curves = []
    for fM_fix, col, lbl in [
        (0.65, "#2ca02c", r"Kin only | $f_{M,\rm sBH}=0.65$"),
        (1.00, "#ff7f0e", r"Kin only | $f_{M,\rm sBH}=1.00$ (fiducial)"),
        (1.50, "#9467bd", r"Kin only | $f_{M,\rm sBH}=1.50$"),
        (1.90, "#8c564b", r"Kin only | $f_{M,\rm sBH}=1.90$"),
    ]:
        lfm = np.log10(fM_fix)
        # Soft conditional weight around fixed fM (and also check with fr=1.0)
        kw = w_off * np.exp(-0.5 * ((th_off[:, 1] - lfm) / 0.06) ** 2)
        kw /= np.sum(kw)
        order = np.argsort(th_off[:, 0])
        cdf = np.cumsum(kw[order]); cdf /= cdf[-1]
        q16, q50, q84 = np.interp([0.16, 0.50, 0.84], cdf, th_off[order, 0])
        h, _ = np.histogram(th_off[:, 0], bins=bins_mbh, weights=kw, density=True)
        h_s = gaussian_filter1d(h, 2.0)
        cond_curves.append((lbl, col, h_s, q16, q50, q84))
        print(f"  fM={fM_fix:.2f}: log10(M_BH) = {q50:.3f} (+{q84-q50:.3f}/-{q50-q16:.3f}) -> M_BH = {10**q50/1e3:.1f}k [{10**q16/1e3:.1f}k, {10**q84/1e3:.1f}k] Msun")

    # Also check fixed (fM=1.0, fr=1.0) jointly
    kw_fid = w_off * np.exp(-0.5 * (((th_off[:, 1] - 0.0) / 0.07) ** 2 + ((th_off[:, 2] - 0.0) / 0.09) ** 2))
    kw_fid /= np.sum(kw_fid)
    order = np.argsort(th_off[:, 0])
    cdf = np.cumsum(kw_fid[order]); cdf /= cdf[-1]
    q16f, q50f, q84f = np.interp([0.16, 0.50, 0.84], cdf, th_off[order, 0])
    print(f"  fM=1.00, fr=1.00 (exact fiducial sBH): log10(M_BH) = {q50f:.3f} (+{q84f-q50f:.3f}/-{q50f-q16f:.3f}) -> M_BH = {10**q50f/1e3:.1f}k [{10**q16f/1e3:.1f}k, {10**q84f/1e3:.1f}k] Msun")

    # ------------------------------------------------------------------
    # 4-panel Publication Figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5), dpi=150)

    # (a) Enclosed Mass Profile M_tot, M_stars, M_dark (+Vesc vs Kin-only)
    ax = axes[0, 0]
    for p, col, ls, tag in [(p_on, "#1b3a6b", "-", "+$V_{\\rm esc}$"), (p_off, "#c0392b", "--", "Kin only")]:
        ax.fill_between(r_grid, p["M_tot"][0], p["M_tot"][2], color=col, alpha=0.18)
        ax.plot(r_grid, p["M_tot"][1], color=col, ls=ls, label=f"$M_{{\\rm tot}}(<r)$ ({tag})")
        ax.fill_between(r_grid, p["M_dark"][0], p["M_dark"][2], color=col, alpha=0.14)
        ax.plot(r_grid, p["M_dark"][1], color=col, ls=ls, alpha=0.80, label=f"$M_{{\\rm dark}}=M_{{\\rm BH}}+M_{{\\rm sBH}}$ ({tag})")
    ax.plot(r_grid, p_on["M_stars"][1], color="#16837c", ls=":", label=r"$M_\star(<r)$ (stars)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1.5, 2000); ax.set_ylim(5e3, 6e6)
    ax.set_xlabel("3D Radius $r$ [arcsec]")
    ax.set_ylabel(r"Enclosed Mass $M(<r)\ [M_\odot]$")
    ax.set_title("(a) Posterior Enclosed Mass (68\\% bands)")
    ax.legend(fontsize=10, loc="lower right", frameon=True)
    ax.grid(alpha=0.25, which="both")

    # (b) Fractional 1-sigma uncertainty vs radius
    ax = axes[0, 1]
    for p, col, ls, tag in [(p_on, "#1b3a6b", "-", "+$V_{\\rm esc}$"), (p_off, "#c0392b", "--", "Kin only")]:
        f_tot = 0.5 * (p["M_tot"][2] - p["M_tot"][0]) / p["M_tot"][1] * 100
        f_drk = 0.5 * (p["M_dark"][2] - p["M_dark"][0]) / p["M_dark"][1] * 100
        ax.plot(r_grid, f_tot, color=col, ls=ls, label=f"$M_{{\\rm tot}}(<r)$ ({tag})")
        ax.plot(r_grid, f_drk, color=col, ls=ls, alpha=0.60, label=f"$M_{{\\rm dark}}(<r)$ ({tag})")
    ax.axhline(5.0, color="gray", ls=":", lw=1.2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1.5, 2000); ax.set_ylim(1.0, 120.0)
    ax.set_xlabel("3D Radius $r$ [arcsec]")
    ax.set_ylabel(r"Half-width 68\% Uncertainty $\sigma_M / M$ [\%]")
    ax.set_title("(b) Enclosed Mass Precision vs Radius")
    ax.legend(fontsize=10, loc="upper right", frameon=True)
    ax.grid(alpha=0.25, which="both")

    # (c) Dynamical (M/L)_dyn(<r)
    ax = axes[1, 0]
    for p, col, ls, tag in [(p_on, "#1b3a6b", "-", "+$V_{\\rm esc}$"), (p_off, "#c0392b", "--", "Kin only")]:
        ax.fill_between(r_grid, p["ML_dyn"][0], p["ML_dyn"][2], color=col, alpha=0.18)
        ax.plot(r_grid, p["ML_dyn"][1], color=col, ls=ls, label=f"$(M/L)_{{\\rm dyn}}(<r)$ ({tag})")
    ax.axhline(2.91, color="#16837c", ls=":", label=r"Stellar $\Upsilon_r \approx 2.91$")
    ax.set_xscale("log")
    ax.set_xlim(2.0, 2000); ax.set_ylim(2.6, 8.5)
    ax.set_xlabel("3D Radius $r$ [arcsec]")
    ax.set_ylabel(r"Cumulative $(M/L_r)_{\rm dyn}(<r)\ [M_\odot/L_\odot]$")
    ax.set_title(r"(c) Cumulative 3D Dynamical $M/L(<r)$")
    ax.legend(fontsize=10, loc="upper right", frameon=True)
    ax.grid(alpha=0.25, which="both")

    # (d) Conditional Kinematics-Only M_BH posterior at fixed f_M,sBH
    ax = axes[1, 1]
    h_on, _ = np.histogram(th_on[:, 0], bins=bins_mbh, weights=w_on, density=True)
    h_off, _ = np.histogram(th_off[:, 0], bins=bins_mbh, weights=w_off, density=True)
    ax.fill_between(c_mbh, 0, gaussian_filter1d(h_on, 1.5), color="#1b3a6b", alpha=0.18)
    ax.plot(c_mbh, gaussian_filter1d(h_on, 1.5), color="#1b3a6b", label=r"Marginal +$V_{\rm esc}$ (sBH free)")
    ax.plot(c_mbh, gaussian_filter1d(h_off, 1.5), color="#c0392b", ls="--", label="Marginal Kin only (sBH free)")
    for lbl, col, h_s, q16, q50, q84 in cond_curves:
        ax.plot(c_mbh, h_s, color=col, label=f"{lbl} ({q50:.2f})")
    ax.set_xlim(3.5, 5.0)
    ax.set_xlabel(r"$\log_{10}(M_{\rm BH}/M_\odot)$")
    ax.set_ylabel("Posterior density")
    ax.set_title(r"(d) Kinematics-Only $M_{\rm BH}$ at Fixed $f_{M,\rm sBH}$")
    ax.legend(fontsize=9.5, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    fig.suptitle(r"$\omega$ Cen (Gaia DR4, $N=64$, $T=2000$): Enclosed Mass \& Fixed-sBH $M_{\rm BH}$ Slices", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_p = os.path.join(BASE_N64, "enclosed_mass_and_fixed_sbh.png")
    fig.savefig(out_p, dpi=150)
    plt.close(fig)
    print("\nSaved:", out_p)


if __name__ == "__main__":
    main()
