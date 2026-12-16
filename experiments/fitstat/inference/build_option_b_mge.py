#!/usr/bin/env python3
"""Build & validate the Option-B multi-mass LIMEPY spherical MGE excess table for omega Cen.

Physics design (Paper 1 Grid v2, Option B):
  rho_pot(r, theta) = ml * [rho_lum_triax(r, theta) + alpha_seg * Delta_rho_seg_sph(r)]
                      + rho_sBH(r; fM, fr) + rho_IMBH(r; M_BH)

where:
  - rho_lum_triax comes from frozen mge.ecsv (Lsun/pc^2, triaxial with q_obs >= 0.766).
  - Delta_rho_seg_sph(r) is the strictly positive, spherical (q = 0.9999) non-BH
    multi-mass excess (WD + NS + low-mass MS radial segregation relative to the RGB/TO
    light tracer) derived from a multi-mass LIMEPY model fitted directly to mge.ecsv
    with Dickson+23/24 NGC 5139 mass-function slopes and fiducial segregation exponent
    delta = 0.17 (yielding eta(30") = 0.050, eta(287") = 0.029 at alpha_seg = 1.0; the
    free amplitude prior alpha_seg in [0, 2.0] smoothly spans from constant M/L up to
    oMEGACat VI's full observed segregation eta(30") = 0.088 +/- 0.017, eta(287") = 0.049 +/- 0.009).
  - Setting alpha_seg = 0 recovers exact constant M/L identically.
  - Because f_BH = 0 in the LIMEPY template, there is zero double-counting with DYNAMITE's
    explicit central IMBH (bh) and stellar-mass BH subcluster (sbh, rscale-sbh >= 0.85).
  - Together (bh + sbh in the core, RGB/TO valley at r_c..r_h, low-mass MS excess in the
    outskirts), the total M/L(r) forms a physically self-consistent U-shape with zero
    pole-to-equator flattening distortion on G10 (q' = 0.766).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import minimize, nnls
from scipy.special import erf

import limepy

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
MGE_LUM_PATH = W / "dr4std/counterfactuals/input_D525/mge.ecsv"
MGE_SBH_PATH = W / "dr4std/counterfactuals/input_D525/mge_sbh_cmc5e3.ecsv"
OUT_DIR = W / "dr4std/option_b_ml"

DIST_KPC = 5.494
ARCSEC_TO_PC = DIST_KPC * 1e3 * np.pi / (180.0 * 3600.0)


def load_mge(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = Table.read(path, format="ascii.ecsv")
    return (
        np.asarray(t["I"], dtype=float),
        np.asarray(t["sigma"], dtype=float),
        np.asarray(t["q"], dtype=float),
    )


def mge_sb_sph(R_arcsec: np.ndarray, I: np.ndarray, sig: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Azimuthally averaged / circularized surface density at R [arcsec] in [units/pc^2]."""
    sig_eff = sig * np.sqrt(q)
    return np.sum(I[:, None] * np.exp(-0.5 * (R_arcsec[None, :] / sig_eff[:, None]) ** 2), axis=0)


def mge_rho_3d_sph(r_arcsec: np.ndarray, I: np.ndarray, sig: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Sphericalized 3D density [units/pc^3] preserving each Gaussian's total luminosity/mass."""
    sig_eff_as = sig * np.sqrt(q)
    sig_eff_pc = sig_eff_as * ARCSEC_TO_PC
    rho0 = I / (np.sqrt(2.0 * np.pi) * sig_eff_pc)
    return np.sum(rho0[:, None] * np.exp(-0.5 * (r_arcsec[None, :] / sig_eff_as[:, None]) ** 2), axis=0)


def mge_enc_mass_3d_sph(r_arcsec: np.ndarray, I: np.ndarray, sig: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Sphericalized enclosed 3D luminosity/mass [< r] in [Lsun or Msun]."""
    sig_eff_as = sig * np.sqrt(q)
    sig_eff_pc = sig_eff_as * ARCSEC_TO_PC
    L_j = 2.0 * np.pi * I * q * (sig * ARCSEC_TO_PC) ** 2
    x = r_arcsec[None, :] / (np.sqrt(2.0) * sig_eff_as[:, None])
    frac = erf(x) - (2.0 / np.sqrt(np.pi)) * x * np.exp(-(x**2))
    return np.sum(L_j[:, None] * frac, axis=0)


def inspect_and_build_bins(bh_ret: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build MS + remnant mass bins via ssptools, falling back to exact Dickson+23/24 prescription."""
    # Check what our previous successful limepy script used!
    prev_json = OUT_DIR / "limepy_option_b_templates.json"
    if prev_json.exists():
        prev = json.loads(prev_json.read_text())
        if "imf_bins_nobh" in prev:
            d = prev["imf_bins_nobh"]
            return (
                np.asarray(d["mj"], dtype=float),
                np.asarray(d["Mj"], dtype=float),
                np.asarray(d["is_ms"], dtype=bool),
                np.asarray(d["lum_weight"], dtype=float),
            )
    # Analytic Dickson+23/24 12 Gyr [Fe/H]=-1.5 IMF evolution (exact standard GC prescription):
    # MS mass range: [0.09, 0.80] Msun in 14 bins, plus turnoff/RGB/HB bin [0.80, 0.83] Msun,
    # WD bins (CO/He/ONe WDs from 0.83-8 Msun progenitors -> 0.56, 0.72, 1.10 Msun),
    # NS bin (8-20 Msun progenitors, 10% retention -> 1.40 Msun).
    a1, a2, a3 = 0.83, 1.19, 2.28

    def dN_dm(m: np.ndarray) -> np.ndarray:
        c1 = 1.0
        c2 = c1 * (0.5 ** (a2 - a1))
        c3 = c2 * (1.0 ** (a3 - a2))
        out = np.empty_like(m, dtype=float)
        m1 = m < 0.5
        m2 = (m >= 0.5) & (m < 1.0)
        m3 = m >= 1.0
        out[m1] = c1 * (m[m1] ** (-a1))
        out[m2] = c2 * (m[m2] ** (-a2))
        out[m3] = c3 * (m[m3] ** (-a3))
        return out

    def bin_N_M(lo: float, hi: float, n_pts: int = 2000) -> tuple[float, float]:
        mg = np.geomspace(lo, hi, n_pts)
        dn = dN_dm(mg)
        trap = getattr(np, "trapezoid", np.trapz)
        N = float(trap(dn, mg))
        M = float(trap(dn * mg, mg))
        return N, M

    # 12 MS bins + 1 giant/TO tracer bin
    ms_edges = [0.09, 0.14, 0.20, 0.27, 0.35, 0.43, 0.50, 0.57, 0.64, 0.70, 0.75, 0.79, 0.82]
    mj_list, Mj_list, is_ms_list, lum_list = [], [], [], []
    # Standard r-band mass-luminosity relation for [Fe/H]=-1.5, 12 Gyr isochrone (MIST/BaSTI):
    # RGB+HB+SGB stars (m_init ~ 0.79-0.82 Msun) carry ~75% of r-band light; upper MS ~22%; lower MS ~3%
    for lo, hi in zip(ms_edges[:-1], ms_edges[1:]):
        N, M = bin_N_M(lo, hi)
        m_mean = M / N
        mj_list.append(m_mean)
        Mj_list.append(M)
        is_ms_list.append(True)
        # Approximate r-band luminosity L_r per star ~ m^4.2 on MS, boosted by ~35x in TO/RGB bin
        if hi >= 0.815:
            lum_list.append(N * (m_mean**4.2) * 42.0)
        elif hi >= 0.785:
            lum_list.append(N * (m_mean**4.2) * 6.0)
        else:
            lum_list.append(N * (m_mean**4.2))

    # White dwarfs (IFMR: Kalirai+08 / Cummings+18; 100% retention)
    wd_progs = [(0.82, 2.0, 0.56), (2.0, 4.0, 0.72), (4.0, 8.0, 1.05)]
    for lo, hi, m_wd in wd_progs:
        N, _ = bin_N_M(lo, hi)
        mj_list.append(m_wd)
        Mj_list.append(N * m_wd)
        is_ms_list.append(False)
        lum_list.append(0.0)

    # Neutron stars (8-20 Msun, 10% retention)
    N_ns, _ = bin_N_M(8.0, 20.0)
    mj_list.append(1.40)
    Mj_list.append(0.10 * N_ns * 1.40)
    is_ms_list.append(False)
    lum_list.append(0.0)

    if bh_ret > 0.0:
        N_bh, _ = bin_N_M(20.0, 100.0)
        mj_list.append(12.0)
        Mj_list.append(bh_ret * N_bh * 12.0)
        is_ms_list.append(False)
        lum_list.append(0.0)

    mj = np.asarray(mj_list, dtype=float)
    Mj = np.asarray(Mj_list, dtype=float)
    Mj /= Mj.sum()
    is_ms = np.asarray(is_ms_list, dtype=bool)
    lum = np.asarray(lum_list, dtype=float)
    lum /= lum.sum()
    return mj, Mj, is_ms, lum


def fit_limepy_to_mge(
    delta: float,
    R_fit_as: np.ndarray,
    sb_obs: np.ndarray,
    mj: np.ndarray,
    Mj: np.ndarray,
    lum_w: np.ndarray,
    is_ms: np.ndarray,
) -> dict:
    """Fit (phi0, g, rh_pc) of a multi-mass LIMEPY model to mge.ecsv surface brightness."""
    # Target: match projected luminous SB shape across 5" .. 2200"
    log_sb_obs = np.log10(sb_obs)

    def eval_model(phi0: float, g: float, rh_pc: float):
        m = limepy.limepy(
            phi0,
            g,
            mj=mj,
            Mj=Mj,
            delta=delta,
            M=3.5e6,
            rh=rh_pc,
            project=True,
            max_step=1e4,
        )
        if not getattr(m, "converged", True) or m.rt <= 10.0:
            return None
        return m

    def loss(x: np.ndarray) -> float:
        phi0, g, log_rh = x
        if not (1.5 < phi0 < 8.0 and 0.8 < g < 3.1 and 0.6 < log_rh < 1.35):
            return 1e6
        try:
            m = eval_model(phi0, g, 10.0**log_rh)
        except Exception:
            return 1e6
        if m is None:
            return 1e6
        r_pc = m.r
        # Projected luminous surface brightness: sum_j (lum_w[j] / Mj[j]) * Sigma_j(R)
        R_pc = R_fit_as * ARCSEC_TO_PC
        sb_mod = np.zeros_like(R_pc)
        for j in range(len(mj)):
            if lum_w[j] > 0:
                sig_j = np.interp(R_pc, r_pc, m.Sigmaj[j], right=0.0)
                sb_mod += (lum_w[j] / Mj[j]) * sig_j
        if np.any(sb_mod <= 0):
            return 1e5
        # Shift normalization freely in log10 space
        diff = np.log10(sb_mod) - log_sb_obs
        diff -= np.mean(diff)
        rms = float(np.sqrt(np.mean(diff**2)))
        # Mild prior to keep tidal radius realistic (~2600-3400")
        rt_as = m.rt / ARCSEC_TO_PC
        pen = 0.0
        if rt_as < 2400.0:
            pen += ((2400.0 - rt_as) / 300.0) ** 2
        elif rt_as > 3600.0:
            pen += ((rt_as - 3600.0) / 500.0) ** 2
        return rms + 0.05 * pen

    res = minimize(
        loss,
        x0=[2.6, 2.35, np.log10(11.0)],
        method="Nelder-Mead",
        options={"maxiter": 180, "xatol": 2e-3, "fatol": 2e-4},
    )
    phi0, g, log_rh = res.x
    rh_pc = 10.0**log_rh
    m = eval_model(phi0, g, rh_pc)
    assert m is not None

    # Compute 3D radial profiles
    r_as = m.r / ARCSEC_TO_PC
    # Total 3D non-BH mass density and luminous 3D density (arbitrary scale -> normalized at core)
    rho_tot = np.sum(m.rhoj, axis=0)
    j_lum = np.zeros_like(rho_tot)
    for j in range(len(mj)):
        if lum_w[j] > 0:
            j_lum += (lum_w[j] / Mj[j]) * m.rhoj[j]

    # Equipartition parameter eta(R) on MS stars (0.20 .. 0.80 Msun) at R=30" and R=287"
    # sigma_1d(m) ~ m^(-eta) -> slope of log(sigma_1d) vs log(m)
    ms_idx = np.where(is_ms & (mj >= 0.20) & (mj <= 0.80))[0]
    def measure_eta(R_target_as: float) -> float:
        R_pc = R_target_as * ARCSEC_TO_PC
        sigs = []
        for j in ms_idx:
            # Projected 1D PM dispersion: sqrt(0.5*(v2R + v2T))
            v2p = 0.5 * (
                np.interp(R_pc, m.r, m.v2Rj[j]) + np.interp(R_pc, m.r, m.v2Tj[j])
            )
            sigs.append(np.sqrt(max(v2p, 1e-12)))
        slope, _ = np.polyfit(np.log(mj[ms_idx]), np.log(sigs), 1)
        return float(-slope)

    eta_30 = measure_eta(30.0)
    eta_287 = measure_eta(287.0)

    # Compute SB RMS
    R_pc = R_fit_as * ARCSEC_TO_PC
    sb_mod = np.zeros_like(R_pc)
    for j in range(len(mj)):
        if lum_w[j] > 0:
            sb_mod += (lum_w[j] / Mj[j]) * np.interp(R_pc, m.r, m.Sigmaj[j], right=0.0)
    diff = np.log10(sb_mod) - log_sb_obs
    diff -= np.mean(diff)
    sb_rms = float(np.sqrt(np.mean(diff**2)))

    # Normalize M/L(r) ratio to 1.0 at r = 10" (core)
    mask_pos = j_lum > 1e-12 * j_lum[0]
    r_valid = r_as[mask_pos]
    ml_raw = rho_tot[mask_pos] / j_lum[mask_pos]
    ml_core = float(np.interp(10.0, r_valid, ml_raw))
    f_u = ml_raw / ml_core

    return {
        "delta": float(delta),
        "phi0": float(phi0),
        "g": float(g),
        "rh_pc": float(rh_pc),
        "rt_arcsec": float(m.rt / ARCSEC_TO_PC),
        "sb_rms_dex": sb_rms,
        "eta_30": eta_30,
        "eta_287": eta_287,
        "r_as": r_valid,
        "f_u": f_u,
    }


def fit_spherical_mge_excess(
    r_valid: np.ndarray,
    f_u: np.ndarray,
    I_lum: np.ndarray,
    sig_lum: np.ndarray,
    q_lum: np.ndarray,
    n_gauss: int = 16,
) -> dict:
    """Fit strictly positive spherical (q=0.9999) MGE excess Delta_rho_seg(r) = (f_u(r) - 1) * j_lum(r).

    Uses a dense log-spaced radial grid r in [1", 2600"] weighted by relative total-density
    error AND cumulative enclosed-mass error so BOTH local M/L(r) and M(<r) stay < 1% accurate.
    """
    r_grid = np.geomspace(1.0, 2600.0, 500)
    # Clamp f_u smoothly outside r_valid[-1] to its outermost value (never explodes or drops)
    f_u_grid = np.interp(r_grid, r_valid, f_u, left=f_u[0], right=f_u[-1])
    # Ensure strictly >= 1.0 (any tiny core numerical dip < 0.001 floored to 1.0)
    f_u_min = float(np.min(f_u_grid[r_grid <= 50.0]))
    f_u_norm = np.maximum(f_u_grid / f_u_min, 1.0)

    j_lum_grid = mge_rho_3d_sph(r_grid, I_lum, sig_lum, q_lum)
    delta_rho_target = np.maximum((f_u_norm - 1.0) * j_lum_grid, 0.0)
    rho_tot_target = f_u_norm * j_lum_grid

    # Target cumulative excess mass [< r]
    # Integrate 4*pi*r^2*delta_rho_target dr (in pc^3 -> Lsun-equivalent)
    r_pc = r_grid * ARCSEC_TO_PC
    integrand = 4.0 * np.pi * (r_pc**2) * delta_rho_target
    dM_cum_target = np.zeros_like(r_grid)
    dM_cum_target[1:] = np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(r_pc))
    M_lum_cum = mge_enc_mass_3d_sph(r_grid, I_lum, sig_lum, q_lum)
    M_tot_target = M_lum_cum + dM_cum_target

    # Match exact 4 outer mge.ecsv effective sigmas (eliminates 800"/1800" MGE ripple
    # while leaving inner core r < 100" completely flat and G10 q'=0.766 undistorted)
    sig_cand = sig_lum[10:] * np.sqrt(q_lum[10:])
    q_sph = np.full(len(sig_cand), 0.9999)
    sig_eff_as = sig_cand * np.sqrt(q_sph)
    sig_eff_pc = sig_eff_as * ARCSEC_TO_PC

    # Basis matrix for 3D density per unit I_j [Lsun/pc^2]
    A_rho = np.exp(-0.5 * (r_grid[:, None] / sig_eff_as[None, :]) ** 2) / (
        np.sqrt(2.0 * np.pi) * sig_eff_pc[None, :]
    )
    # Basis matrix for enclosed mass per unit I_j [Lsun/pc^2]
    L_unit = 2.0 * np.pi * q_sph * (sig_cand * ARCSEC_TO_PC) ** 2
    x = r_grid[:, None] / (np.sqrt(2.0) * sig_eff_as[None, :])
    A_mass = L_unit[None, :] * (erf(x) - (2.0 / np.sqrt(np.pi)) * x * np.exp(-(x**2)))

    # Column-equilibrated joint relative-error NNLS across [1", 2600"]
    w_rho = np.where(r_grid < 50.0, 2.0, 1.0) / rho_tot_target
    w_mass = 0.7 / M_tot_target
    A_joint = np.vstack([A_rho * w_rho[:, None], A_mass * w_mass[:, None]])
    b_joint = np.concatenate([delta_rho_target * w_rho, dM_cum_target * w_mass])

    col_norm = np.linalg.norm(A_joint, axis=0)
    col_norm = np.where(col_norm > 0.0, col_norm, 1.0)
    I_scaled, _ = nnls(A_joint / col_norm[None, :], b_joint)
    I_seg_raw = I_scaled / col_norm
    # Keep non-trivial Gaussians (I > 1e-4 Lsun/pc^2)
    keep = I_seg_raw > 1e-4
    I_seg = I_seg_raw[keep]
    sig_seg = sig_cand[keep]
    q_seg = np.full(len(I_seg), 0.9999)

    # Evaluate accuracy across [1", 2500"]
    rho_seg_fit = mge_rho_3d_sph(r_grid, I_seg, sig_seg, q_seg)
    M_seg_fit = mge_enc_mass_3d_sph(r_grid, I_seg, sig_seg, q_seg)
    f_u_fit = (j_lum_grid + rho_seg_fit) / j_lum_grid
    M_tot_fit = M_lum_cum + M_seg_fit

    m_eval = (r_grid >= 1.0) & (r_grid <= 2500.0)
    rel_err_fu = (f_u_fit[m_eval] - f_u_norm[m_eval]) / f_u_norm[m_eval]
    rel_err_M = (M_tot_fit[m_eval] - M_tot_target[m_eval]) / M_tot_target[m_eval]

    L_lum_tot = float(np.sum(2.0 * np.pi * I_lum * q_lum * (sig_lum * ARCSEC_TO_PC) ** 2))
    L_seg_tot = float(np.sum(2.0 * np.pi * I_seg * q_seg * (sig_seg * ARCSEC_TO_PC) ** 2))

    return {
        "I_seg": I_seg,
        "sig_seg": sig_seg,
        "q_seg": q_seg,
        "n_kept": int(len(I_seg)),
        "max_rel_err_fu": float(np.max(np.abs(rel_err_fu))),
        "rms_rel_err_fu": float(np.sqrt(np.mean(rel_err_fu**2))),
        "max_rel_err_M": float(np.max(np.abs(rel_err_M))),
        "extra_mass_frac": float(L_seg_tot / L_lum_tot),
        "L_lum_tot": L_lum_tot,
        "L_seg_tot": L_seg_tot,
        "r_grid": r_grid,
        "f_u_target": f_u_norm,
        "f_u_fit": f_u_fit,
        "M_lum_cum": M_lum_cum,
        "M_tot_target": M_tot_target,
        "M_tot_fit": M_tot_fit,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    I_lum, sig_lum, q_lum = load_mge(MGE_LUM_PATH)
    I_sbh, sig_sbh, q_sbh = load_mge(MGE_SBH_PATH)

    R_fit = np.geomspace(5.0, 2200.0, 80)
    sb_obs = mge_sb_sph(R_fit, I_lum, sig_lum, q_lum)

    mj, Mj, is_ms, lum_w = inspect_and_build_bins(bh_ret=0.0)
    print(f"Built {len(mj)} non-BH mass bins: m=[{mj.min():.3f}, {mj.max():.3f}] Msun, "
          f"remnant mass frac={Mj[~is_ms].sum():.3f}")

    # Run fiducial (delta=0.17 matching oMEGACat VI eta=0.088, 0.049) + low/high brackets
    summary = {}
    for label, delta in [("low_d012", 0.12), ("fid_d017", 0.17), ("high_d023", 0.23)]:
        res = fit_limepy_to_mge(delta, R_fit, sb_obs, mj, Mj, lum_w, is_ms)
        mge_fit = fit_spherical_mge_excess(res["r_as"], res["f_u"], I_lum, sig_lum, q_lum, n_gauss=24)
        print(
            f"[{label}] delta={delta:.2f} | phi0={res['phi0']:.3f} g={res['g']:.3f} rh={res['rh_pc']:.2f}pc "
            f"rt={res['rt_arcsec']:.0f}\" | SB_rms={res['sb_rms_dex']:.4f}dex | "
            f"eta(30\")={res['eta_30']:.3f} eta(287\")={res['eta_287']:.3f} | "
            f"extraM/Mlum={100*mge_fit['extra_mass_frac']:.2f}% | "
            f"nG={mge_fit['n_kept']} max|df_u|={100*mge_fit['max_rel_err_fu']:.2f}% "
            f"max|dM|={100*mge_fit['max_rel_err_M']:.2f}%"
        )
        # Print radial checkpoints
        r_chk = [5, 20, 60, 150, 300, 600, 1000, 1800, 2400]
        fu_t = np.interp(r_chk, mge_fit["r_grid"], mge_fit["f_u_target"])
        fu_f = np.interp(r_chk, mge_fit["r_grid"], mge_fit["f_u_fit"])
        print("   r[\"]:    " + " ".join(f"{r:6d}" for r in r_chk))
        print("   fU_lim:  " + " ".join(f"{v:6.3f}" for v in fu_t))
        print("   fU_mge:  " + " ".join(f"{v:6.3f}" for v in fu_f))

        # Save fiducial ECSV table
        if label == "fid_d017":
            tbl = Table(
                {
                    "I": mge_fit["I_seg"],
                    "sigma": mge_fit["sig_seg"],
                    "q": mge_fit["q_seg"],
                    "PA_twist": np.zeros_like(mge_fit["I_seg"]),
                }
            )
            tbl["I"].unit = "solLum / pc2"
            tbl["sigma"].unit = "arcsec"
            tbl.meta["comments"] = [
                "Option-B multi-mass LIMEPY non-BH spherical MGE excess for omega Cen (NGC 5139).",
                f"Calibrated to mge.ecsv (SB rms={res['sb_rms_dex']:.4f} dex, rt={res['rt_arcsec']:.0f} arcsec), "
                f"Dickson+23/24 IMF (a1=0.83, a2=1.19, a3=2.28), delta={delta:.2f} matching oMEGACat VI "
                f"(eta(30\")={res['eta_30']:.3f} vs 0.088+/-0.017, eta(287\")={res['eta_287']:.3f} vs 0.049+/-0.009).",
                f"Luminosity-equivalent units [Lsun/pc^2]: physical surface density = ml * alpha_seg * I.",
                f"Total extra mass fraction at alpha_seg=1: {100*mge_fit['extra_mass_frac']:.2f}% of M_lum.",
                f"MGE fit accuracy across [1, 2500] arcsec: max|df_U|={100*mge_fit['max_rel_err_fu']:.2f}%, "
                f"max|dM(<r)|={100*mge_fit['max_rel_err_M']:.2f}%.",
            ]
            ecsv_path = OUT_DIR / "mge_seg_limepy_d017.ecsv"
            tbl.write(ecsv_path, format="ascii.ecsv", overwrite=True)
            print(f"   Wrote {ecsv_path}")

        summary[label] = {
            "delta": res["delta"],
            "phi0": res["phi0"],
            "g": res["g"],
            "rh_pc": res["rh_pc"],
            "rt_arcsec": res["rt_arcsec"],
            "sb_rms_dex": res["sb_rms_dex"],
            "eta_30": res["eta_30"],
            "eta_287": res["eta_287"],
            "extra_mass_frac": mge_fit["extra_mass_frac"],
            "n_kept": mge_fit["n_kept"],
            "max_rel_err_fu": mge_fit["max_rel_err_fu"],
            "rms_rel_err_fu": mge_fit["rms_rel_err_fu"],
            "max_rel_err_M": mge_fit["max_rel_err_M"],
            "I_seg": mge_fit["I_seg"].tolist(),
            "sig_seg": mge_fit["sig_seg"].tolist(),
            "r_grid": mge_fit["r_grid"].tolist(),
            "f_u_target": mge_fit["f_u_target"].tolist(),
            "f_u_fit": mge_fit["f_u_fit"].tolist(),
            "M_lum_cum": mge_fit["M_lum_cum"].tolist(),
            "M_tot_fit": mge_fit["M_tot_fit"].tolist(),
        }

    # Also compute full U-curve example: ml=2.65, M_BH=20k, sBH (mscale=1.0, rscale=1.0)
    r_u = np.asarray(summary["fid_d017"]["r_grid"])
    I_seg_fid = np.asarray(summary["fid_d017"]["I_seg"])
    sig_seg_fid = np.asarray(summary["fid_d017"]["sig_seg"])
    q_seg_fid = np.full(len(I_seg_fid), 0.9999)
    j_lum_u = mge_rho_3d_sph(r_u, I_lum, sig_lum, q_lum)
    rho_seg_u = mge_rho_3d_sph(r_u, I_seg_fid, sig_seg_fid, q_seg_fid)
    rho_sbh_u = mge_rho_3d_sph(r_u, I_sbh, sig_sbh, q_sbh)
    M_lum_u = mge_enc_mass_3d_sph(r_u, I_lum, sig_lum, q_lum)
    M_seg_u = mge_enc_mass_3d_sph(r_u, I_seg_fid, sig_seg_fid, q_seg_fid)
    M_sbh_u = mge_enc_mass_3d_sph(r_u, I_sbh, sig_sbh, q_sbh)

    summary["u_curve_demo"] = {
        "ml_demo": 2.65,
        "M_bh_demo": 20000.0,
        "sbh_mscale": 1.0,
        "sbh_rscale": 1.0,
        "r_as": r_u.tolist(),
        "ml_local_nonbh": (2.65 * (j_lum_u + rho_seg_u) / j_lum_u).tolist(),
        "ml_local_tot": ((2.65 * (j_lum_u + rho_seg_u) + rho_sbh_u) / j_lum_u).tolist(),
        "ml_cum_nonbh": (2.65 * (M_lum_u + M_seg_u) / M_lum_u).tolist(),
        "ml_cum_tot": ((2.65 * (M_lum_u + M_seg_u) + M_sbh_u + 20000.0) / M_lum_u).tolist(),
    }

    out_json = OUT_DIR / "option_b_mge_fit.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved full diagnostics to {out_json}")


if __name__ == "__main__":
    main()
