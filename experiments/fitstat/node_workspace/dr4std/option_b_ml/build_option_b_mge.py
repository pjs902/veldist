#!/usr/bin/env python3
"""Canonical builder for the Option-B multi-mass LIMEPY spherical MGE excess (omega Cen).

Single-provenance script: writes ``mge_seg_limepy_d017.ecsv`` and ``option_b_mge_fit.json``
in one pass with matching script SHA-256, input MGE MD5, header text, and diagnostics, and
re-reads the ECSV to assert exact numerical agreement.

Model definition:
  rho_pot(r, theta) = ml * [rho_lum_triax(r, theta) + alpha_seg * Delta_rho_seg_sph(r)]
                      + rho_sBH(r; fM, fr) + rho_IMBH(r; M_BH)

Physical conventions:
  - alpha_seg = 0 recovers exact constant M/L byte-for-byte.
  - alpha_seg = 1 is the delta = 0.17 SB-calibrated, BH-free (f_BH = 0) LIMEPY excess.
    At delta = 0.17 the model yields eta(30") ~ 0.05 and eta(287") ~ 0.03; the observed
    oMEGACat VI equipartition level (eta(30") = 0.088 +/- 0.017, eta(287") = 0.049 +/- 0.009)
    lies at alpha_seg ~ 1.2-1.9 (model-dependent; retained BHs push it lower).
    Recommended prior bound: alpha_seg in [0.0, 1.5].
  - Strictly positive spherical Gaussians (I_k > 0, q = 0.9999) are monotonically decreasing
    in 3D density, so any positive MGE matching the hollow shell peak of Delta_rho(r) around
    r ~ 175" has an irreducible core lower bound rho_seg(0)/j_lum(0) >= max_r Delta_rho / j_lum(0)
    (~1.3% per unit alpha, absorbed by ml). A 16-knot log-spaced basis [250", 2200"] with
    column-equilibrated NNLS hits that theoretical floor while removing the 800-2000" shoulder
    artifact of a 4-Gaussian basis.
  - LIMEPY is fitted to the circularised mge.ecsv SB over the equilibrium region [5", rmax_fit]
    (default 2000", enclosing 99.0% of light) with a soft tidal-radius prior in [2600", 3100"]
    (consistent with Harris 2010 r_t = 48.4' = 2904" and the 2800" escape tidal zero-point).

Run on node (ENV_mkl has limepy):
  $W/launch.sh optb_regen_n12 "/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u \
      $W/dr4std/option_b_ml/build_option_b_mge.py"
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import minimize, nnls
from scipy.special import erf

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
DEFAULT_MGE_LUM = W / "dr4std/grid/input/NGC5139_dr4grid_xeast/mge.ecsv"
DEFAULT_MGE_SBH = W / "dr4std/grid/input/NGC5139_dr4grid_xeast/mge_sbh_cmc5e3.ecsv"
DEFAULT_OUT_DIR = W / "dr4std/option_b_ml"

DIST_KPC = 5.494
ARCSEC_TO_PC = DIST_KPC * 1e3 * np.pi / (180.0 * 3600.0)


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_mge(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = Table.read(path, format="ascii.ecsv")
    return (
        np.asarray(t["I"], dtype=float),
        np.asarray(t["sigma"], dtype=float),
        np.asarray(t["q"], dtype=float),
    )


def mge_sb_sph(r_as: np.ndarray, surf_i: np.ndarray, sig: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Circularised surface density at R [arcsec] in [units/pc^2]."""
    sig_eff = sig * np.sqrt(q)
    return np.sum(surf_i[:, None] * np.exp(-0.5 * (r_as[None, :] / sig_eff[:, None]) ** 2), axis=0)


def mge_rho_3d_sph(r_as: np.ndarray, surf_i: np.ndarray, sig: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Sphericalised 3D density [units/pc^3] preserving each Gaussian's total luminosity/mass."""
    sig_eff_as = sig * np.sqrt(q)
    rho0 = surf_i / (np.sqrt(2.0 * np.pi) * sig_eff_as * ARCSEC_TO_PC)
    return np.sum(rho0[:, None] * np.exp(-0.5 * (r_as[None, :] / sig_eff_as[:, None]) ** 2), axis=0)


def mge_enc_mass_3d_sph(r_as: np.ndarray, surf_i: np.ndarray, sig: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Sphericalised enclosed 3D luminosity/mass [< r] in [Lsun or Msun]."""
    sig_eff_as = sig * np.sqrt(q)
    L_j = 2.0 * np.pi * surf_i * q * (sig * ARCSEC_TO_PC) ** 2
    x = r_as[None, :] / (np.sqrt(2.0) * sig_eff_as[:, None])
    return np.sum(L_j[:, None] * (erf(x) - (2.0 / np.sqrt(np.pi)) * x * np.exp(-(x**2))), axis=0)


def _imf_dndm(m: np.ndarray) -> np.ndarray:
    """Broken power-law IMF (a1=0.83, a2=1.19, a3=2.28; breaks at 0.5 and 1.0 Msun)."""
    a1, a2, a3 = 0.83, 1.19, 2.28
    c2 = 0.5 ** (a2 - a1)
    c3 = c2 * (1.0 ** (a3 - a2))
    out = np.empty_like(m, dtype=float)
    m1 = m < 0.5
    m2 = (m >= 0.5) & (m < 1.0)
    m3 = m >= 1.0
    out[m1] = m[m1] ** (-a1)
    out[m2] = c2 * (m[m2] ** (-a2))
    out[m3] = c3 * (m[m3] ** (-a3))
    return out


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def _bin_number_mass(lo: float, hi: float, n_pts: int = 2000) -> tuple[float, float]:
    mg = np.geomspace(lo, hi, n_pts)
    dn = _imf_dndm(mg)
    return _trapz(dn, mg), _trapz(dn * mg, mg)


def build_mass_bins() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Self-contained non-BH MS + WD + NS mass bins (f_BH = 0, no external JSON dependency)."""
    ms_edges = [0.09, 0.14, 0.20, 0.27, 0.35, 0.43, 0.50, 0.57, 0.64, 0.70, 0.75, 0.79, 0.82]
    mj_l: list[float] = []
    Mj_l: list[float] = []
    ms_l: list[bool] = []
    lum_l: list[float] = []
    for lo, hi in zip(ms_edges[:-1], ms_edges[1:], strict=True):
        n_star, m_tot = _bin_number_mass(lo, hi)
        m_mean = m_tot / n_star
        mj_l.append(m_mean)
        Mj_l.append(m_tot)
        ms_l.append(True)
        # Approximate r-band light weights: MS L ~ m^4.2, empirical boosts for SGB/TO (x6) and RGB/HB (x42)
        boost = 42.0 if hi >= 0.815 else (6.0 if hi >= 0.785 else 1.0)
        lum_l.append(n_star * (m_mean**4.2) * boost)

    for lo, hi, m_wd in [(0.82, 2.0, 0.56), (2.0, 4.0, 0.72), (4.0, 8.0, 1.05)]:
        n_wd, _ = _bin_number_mass(lo, hi)
        mj_l.append(m_wd)
        Mj_l.append(n_wd * m_wd)
        ms_l.append(False)
        lum_l.append(0.0)

    n_ns, _ = _bin_number_mass(8.0, 20.0)
    mj_l.append(1.40)
    Mj_l.append(0.10 * n_ns * 1.40)
    ms_l.append(False)
    lum_l.append(0.0)

    mj = np.asarray(mj_l, dtype=float)
    Mj = np.asarray(Mj_l, dtype=float)
    Mj /= Mj.sum()
    is_ms = np.asarray(ms_l, dtype=bool)
    lum = np.asarray(lum_l, dtype=float)
    lum /= lum.sum()
    return mj, Mj, is_ms, lum


def _eval_limepy(
    phi0: float,
    g: float,
    rh_pc: float,
    delta: float,
    mj: np.ndarray,
    Mj: np.ndarray,
) -> object | None:
    import limepy  # noqa: PLC0415

    m = limepy.limepy(phi0, g, mj=mj, Mj=Mj, delta=delta, M=3.5e6, rh=rh_pc, project=True, max_step=1e4)
    if not getattr(m, "converged", True) or m.rt <= 10.0:
        return None
    return m


def _projected_sb(m: object, r_pc: np.ndarray, Mj: np.ndarray, lum_w: np.ndarray) -> np.ndarray:
    sb = np.zeros_like(r_pc)
    for j, lw in enumerate(lum_w):
        if lw > 0.0:
            sb += (lw / Mj[j]) * np.interp(r_pc, m.r, m.Sigmaj[j], right=0.0)
    return sb


def _measure_eta(m: object, r_as: float, mj: np.ndarray, is_ms: np.ndarray) -> float:
    ms_idx = np.where(is_ms & (mj >= 0.20) & (mj <= 0.80))[0]
    r_pc = r_as * ARCSEC_TO_PC
    sigs = [
        np.sqrt(max(0.5 * (np.interp(r_pc, m.r, m.v2Rj[j]) + np.interp(r_pc, m.r, m.v2Tj[j])), 1e-12))
        for j in ms_idx
    ]
    slope, _ = np.polyfit(np.log(mj[ms_idx]), np.log(sigs), 1)
    return float(-slope)


def fit_limepy_to_mge(
    delta: float,
    r_fit_as: np.ndarray,
    sb_obs: np.ndarray,
    bins: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    rt_window: tuple[float, float] = (2600.0, 3100.0),
) -> dict:
    """Fit (phi0, g, rh_pc) of a multi-mass LIMEPY model to mge.ecsv SB with a tidal-radius prior."""
    mj, Mj, is_ms, lum_w = bins
    log_sb_obs = np.log10(sb_obs)
    r_pc = r_fit_as * ARCSEC_TO_PC
    rt_lo, rt_hi = rt_window

    def loss(x: np.ndarray) -> float:
        phi0, g, log_rh = float(x[0]), float(x[1]), float(x[2])
        if not (1.5 < phi0 < 8.0 and 0.8 < g < 3.1 and 0.6 < log_rh < 1.35):
            return 1e6
        try:
            m = _eval_limepy(phi0, g, 10.0**log_rh, delta, mj, Mj)
        except Exception:  # noqa: BLE001
            return 1e6
        if m is None:
            return 1e6
        sb_mod = _projected_sb(m, r_pc, Mj, lum_w)
        if np.any(sb_mod <= 0.0):
            return 1e5
        diff = np.log10(sb_mod) - log_sb_obs
        diff -= np.mean(diff)
        rms = float(np.sqrt(np.mean(diff**2)))
        rt_as = float(m.rt / ARCSEC_TO_PC)
        pen = 0.0
        if rt_as < rt_lo:
            pen = ((rt_lo - rt_as) / 250.0) ** 2
        elif rt_as > rt_hi:
            pen = ((rt_as - rt_hi) / 250.0) ** 2
        return rms + 0.05 * pen

    res = minimize(
        loss,
        x0=[2.6, 2.35, np.log10(11.0)],
        method="Nelder-Mead",
        options={"maxiter": 220, "xatol": 2e-3, "fatol": 2e-4},
    )
    phi0, g, log_rh = float(res.x[0]), float(res.x[1]), float(res.x[2])
    rh_pc = float(10.0**log_rh)
    m = _eval_limepy(phi0, g, rh_pc, delta, mj, Mj)
    assert m is not None, f"LIMEPY failed at converged optimum for delta={delta}"

    sb_mod = _projected_sb(m, r_pc, Mj, lum_w)
    diff = np.log10(sb_mod) - log_sb_obs
    diff -= np.mean(diff)
    sb_rms = float(np.sqrt(np.mean(diff**2)))

    r_as = m.r / ARCSEC_TO_PC
    rho_tot = np.sum(m.rhoj, axis=0)
    j_lum = np.sum([(lw / Mj[j]) * m.rhoj[j] for j, lw in enumerate(lum_w) if lw > 0.0], axis=0)
    mask_pos = j_lum > 1e-12 * j_lum[0]
    r_valid = r_as[mask_pos]
    ml_raw = rho_tot[mask_pos] / j_lum[mask_pos]
    f_u = ml_raw / float(np.interp(10.0, r_valid, ml_raw))

    return {
        "delta": float(delta),
        "phi0": phi0,
        "g": g,
        "rh_pc": rh_pc,
        "rt_arcsec": float(m.rt / ARCSEC_TO_PC),
        "rt_pc": float(m.rt),
        "sb_rms_dex": sb_rms,
        "eta_30": _measure_eta(m, 30.0, mj, is_ms),
        "eta_287": _measure_eta(m, 287.0, mj, is_ms),
        "r_as": r_valid,
        "f_u": f_u,
    }


def fit_spherical_mge_excess(
    r_valid: np.ndarray,
    f_u: np.ndarray,
    lum_mge: tuple[np.ndarray, np.ndarray, np.ndarray],
    sig_cand: np.ndarray,
) -> dict:
    """Fit positive spherical (q=0.9999) MGE excess Delta_rho_seg = (f_u - 1) * j_lum via column-equilibrated NNLS."""
    I_lum, sig_lum, q_lum = lum_mge
    r_grid = np.geomspace(1.0, 2600.0, 500)
    f_u_grid = np.interp(r_grid, r_valid, f_u, left=f_u[0], right=f_u[-1])
    f_u_min = float(np.min(f_u_grid[r_grid <= 50.0]))
    f_u_norm = np.maximum(f_u_grid / f_u_min, 1.0)

    j_lum_grid = mge_rho_3d_sph(r_grid, I_lum, sig_lum, q_lum)
    delta_rho_t = np.maximum((f_u_norm - 1.0) * j_lum_grid, 0.0)
    rho_tot_t = f_u_norm * j_lum_grid

    r_pc = r_grid * ARCSEC_TO_PC
    integ = 4.0 * np.pi * (r_pc**2) * delta_rho_t
    dM_t = np.zeros_like(r_grid)
    dM_t[1:] = np.cumsum(0.5 * (integ[1:] + integ[:-1]) * np.diff(r_pc))
    M_lum_cum = mge_enc_mass_3d_sph(r_grid, I_lum, sig_lum, q_lum)
    M_tot_t = M_lum_cum + dM_t

    q_sph = np.full(len(sig_cand), 0.9999)
    sig_eff_as = sig_cand * np.sqrt(q_sph)
    sig_eff_pc = sig_eff_as * ARCSEC_TO_PC
    A_rho = np.exp(-0.5 * (r_grid[:, None] / sig_eff_as[None, :]) ** 2) / (np.sqrt(2.0 * np.pi) * sig_eff_pc[None, :])
    L_unit = 2.0 * np.pi * q_sph * (sig_cand * ARCSEC_TO_PC) ** 2
    x = r_grid[:, None] / (np.sqrt(2.0) * sig_eff_as[None, :])
    A_mass = L_unit[None, :] * (erf(x) - (2.0 / np.sqrt(np.pi)) * x * np.exp(-(x**2)))

    w_rho = np.where(r_grid <= 30.0, 2.0, 1.0) / rho_tot_t
    w_mass = 0.7 / M_tot_t
    A_joint = np.vstack([A_rho * w_rho[:, None], A_mass * w_mass[:, None]])
    b_joint = np.concatenate([delta_rho_t * w_rho, dM_t * w_mass])
    col_norm = np.where(np.linalg.norm(A_joint, axis=0) > 0.0, np.linalg.norm(A_joint, axis=0), 1.0)
    I_scaled, _ = nnls(A_joint / col_norm[None, :], b_joint)
    I_raw = I_scaled / col_norm

    keep = I_raw > 1e-4
    I_seg, sig_seg, q_seg = I_raw[keep], sig_cand[keep], q_sph[keep]
    rho_seg_fit = mge_rho_3d_sph(r_grid, I_seg, sig_seg, q_seg)
    M_seg_fit = mge_enc_mass_3d_sph(r_grid, I_seg, sig_seg, q_seg)
    f_u_fit = (j_lum_grid + rho_seg_fit) / j_lum_grid
    M_tot_fit = M_lum_cum + M_seg_fit

    m_eval = (r_grid >= 1.0) & (r_grid <= 2500.0)
    err_fu = (f_u_fit[m_eval] - f_u_norm[m_eval]) / f_u_norm[m_eval]
    err_M = (M_tot_fit[m_eval] - M_tot_t[m_eval]) / M_tot_t[m_eval]
    L_lum_tot = float(np.sum(2.0 * np.pi * I_lum * q_lum * (sig_lum * ARCSEC_TO_PC) ** 2))
    L_seg_tot = float(np.sum(2.0 * np.pi * I_seg * q_seg * (sig_seg * ARCSEC_TO_PC) ** 2))

    j0 = float(mge_rho_3d_sph(np.array([0.0]), I_lum, sig_lum, q_lum)[0])
    core_lb = float(np.max(delta_rho_t) / j0)
    core10 = float(np.interp(10.0, r_grid, rho_seg_fit / j_lum_grid))
    core30 = float(np.interp(30.0, r_grid, rho_seg_fit / j_lum_grid))

    return {
        "I_seg": I_seg,
        "sig_seg": sig_seg,
        "q_seg": q_seg,
        "n_kept": int(len(I_seg)),
        "max_rel_err_fu": float(np.max(np.abs(err_fu))),
        "rms_rel_err_fu": float(np.sqrt(np.mean(err_fu**2))),
        "max_rel_err_M": float(np.max(np.abs(err_M))),
        "extra_mass_frac": float(L_seg_tot / L_lum_tot),
        "core_lower_bound_frac": core_lb,
        "core10_frac": core10,
        "core30_frac": core30,
        "L_lum_tot": L_lum_tot,
        "L_seg_tot": L_seg_tot,
        "r_grid": r_grid,
        "f_u_target": f_u_norm,
        "f_u_fit": f_u_fit,
        "M_lum_cum": M_lum_cum,
        "M_tot_target": M_tot_t,
        "M_tot_fit": M_tot_fit,
    }


def write_and_verify_ecsv(
    ecsv_path: Path,
    res: dict,
    mge_fit: dict,
    provenance: dict,
    lum_mge: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> str:
    """Write fiducial ECSV with honest metadata, re-read it, and assert exact consistency."""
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
        "alpha_seg = 1 is the delta = 0.17 SB-calibrated BH-free (f_BH = 0) LIMEPY excess "
        f"(SB rms={res['sb_rms_dex']:.4f} dex over [5, {provenance['rmax_fit_arcsec']:.0f}] arcsec, "
        f"rt={res['rt_arcsec']:.0f} arcsec = {res['rt_pc']:.1f} pc; "
        f"eta(30\")={res['eta_30']:.3f}, eta(287\")={res['eta_287']:.3f}).",
        "Observed oMEGACat VI equipartition (eta(30\")=0.088+/-0.017, eta(287\")=0.049+/-0.009) "
        "corresponds to alpha_seg ~ 1.2-1.9 (model-dependent; retained BHs reduce segregation). "
        "Recommended prior: alpha_seg in [0, 1.5].",
        "Luminosity-equivalent units [Lsun/pc^2]: physical surface density = ml * alpha_seg * I.",
        f"Total extra mass fraction at alpha_seg=1: {100 * mge_fit['extra_mass_frac']:.2f}% of M_lum "
        f"({mge_fit['n_kept']} spherical q=0.9999 Gaussians).",
        f"MGE fit accuracy across [1, 2500] arcsec: rms(df_U)={100 * mge_fit['rms_rel_err_fu']:.2f}%, "
        f"max|df_U|={100 * mge_fit['max_rel_err_fu']:.2f}%, max|dM(<r)|={100 * mge_fit['max_rel_err_M']:.2f}%.",
        f"Core 3D floor (per unit alpha): rho_seg/j_lum = {100 * mge_fit['core10_frac']:.2f}% at 10\", "
        f"{100 * mge_fit['core30_frac']:.2f}% at 30\" (irreducible positive-MGE bound "
        f">= {100 * mge_fit['core_lower_bound_frac']:.2f}% at r=0; absorbed by ml).",
        f"Provenance: build_option_b_mge.py sha256={provenance['script_sha256']} "
        f"mge_lum_md5={provenance['mge_lum_md5']}.",
    ]
    tbl.write(ecsv_path, format="ascii.ecsv", overwrite=True)

    # Atomic self-verification: re-read ECSV and confirm exact agreement
    back = Table.read(ecsv_path, format="ascii.ecsv")
    I_b = np.asarray(back["I"], dtype=float)
    s_b = np.asarray(back["sigma"], dtype=float)
    q_b = np.asarray(back["q"], dtype=float)
    assert np.allclose(I_b, mge_fit["I_seg"], rtol=1e-12, atol=0.0)
    assert np.allclose(s_b, mge_fit["sig_seg"], rtol=1e-12, atol=0.0)
    assert np.allclose(q_b, mge_fit["q_seg"], rtol=1e-12, atol=0.0)
    I_lum, sig_lum, q_lum = lum_mge
    L_lum = float(np.sum(2.0 * np.pi * I_lum * q_lum * (sig_lum * ARCSEC_TO_PC) ** 2))
    L_seg = float(np.sum(2.0 * np.pi * I_b * q_b * (s_b * ARCSEC_TO_PC) ** 2))
    assert abs(L_seg / L_lum - mge_fit["extra_mass_frac"]) < 1e-12
    assert provenance["script_sha256"] in " ".join(back.meta["comments"])
    return file_md5(ecsv_path)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build Option-B LIMEPY MGE excess and diagnostics from one script.")
    ap.add_argument("--mge-lum", type=Path, default=DEFAULT_MGE_LUM)
    ap.add_argument("--mge-sbh", type=Path, default=DEFAULT_MGE_SBH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--rmax-fit", type=float, default=2000.0, help="Outer SB fit radius [arcsec] (equilibrium region).")
    ap.add_argument("--rt-lo", type=float, default=2600.0, help="Soft lower tidal-radius prior [arcsec].")
    ap.add_argument("--rt-hi", type=float, default=3100.0, help="Soft upper tidal-radius prior [arcsec].")
    ap.add_argument("--sigma-min", type=float, default=250.0, help="Minimum spherical MGE knot [arcsec].")
    ap.add_argument("--sigma-max", type=float, default=2200.0, help="Maximum spherical MGE knot [arcsec].")
    ap.add_argument("--n-basis", type=int, default=16, help="Number of log-spaced Gaussian basis knots.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lum_mge = load_mge(args.mge_lum)
    sbh_mge = load_mge(args.mge_sbh)
    I_lum, sig_lum, q_lum = lum_mge
    I_sbh, sig_sbh, q_sbh = sbh_mge

    provenance = {
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "mge_lum_path": str(args.mge_lum),
        "mge_lum_md5": file_md5(args.mge_lum),
        "mge_sbh_md5": file_md5(args.mge_sbh),
        "dist_kpc": DIST_KPC,
        "rmax_fit_arcsec": float(args.rmax_fit),
        "rt_window_arcsec": [float(args.rt_lo), float(args.rt_hi)],
        "basis": {
            "type": "geomspace",
            "sigma_min_arcsec": float(args.sigma_min),
            "sigma_max_arcsec": float(args.sigma_max),
            "n_basis": int(args.n_basis),
        },
        "recommended_alpha_bounds": [0.0, 1.5],
    }

    r_fit = np.geomspace(5.0, float(args.rmax_fit), 80)
    sb_obs = mge_sb_sph(r_fit, I_lum, sig_lum, q_lum)
    sig_cand = np.geomspace(float(args.sigma_min), float(args.sigma_max), int(args.n_basis))
    bins = build_mass_bins()
    mj, Mj, is_ms, _ = bins
    print(f"Built {len(mj)} non-BH bins: m=[{mj.min():.3f}, {mj.max():.3f}] Msun, remnant frac={Mj[~is_ms].sum():.3f}")

    summary: dict = {"provenance": provenance}
    ecsv_path = args.out_dir / "mge_seg_limepy_d017.ecsv"
    for label, delta in [("low_d012", 0.12), ("fid_d017", 0.17), ("high_d023", 0.23)]:
        res = fit_limepy_to_mge(delta, r_fit, sb_obs, bins, rt_window=(args.rt_lo, args.rt_hi))
        mge_fit = fit_spherical_mge_excess(res["r_as"], res["f_u"], lum_mge, sig_cand)
        print(
            f"[{label}] delta={delta:.2f} | phi0={res['phi0']:.3f} g={res['g']:.3f} rh={res['rh_pc']:.2f}pc "
            f"rt={res['rt_arcsec']:.0f}\" ({res['rt_pc']:.1f}pc) | SB_rms={res['sb_rms_dex']:.4f}dex | "
            f"eta(30\")={res['eta_30']:.3f} eta(287\")={res['eta_287']:.3f} | "
            f"extraM={100 * mge_fit['extra_mass_frac']:.2f}% nG={mge_fit['n_kept']} "
            f"core10={100 * mge_fit['core10_frac']:.2f}% (lb={100 * mge_fit['core_lower_bound_frac']:.2f}%) | "
            f"max|df_u|={100 * mge_fit['max_rel_err_fu']:.2f}% rms={100 * mge_fit['rms_rel_err_fu']:.2f}% "
            f"max|dM|={100 * mge_fit['max_rel_err_M']:.2f}%"
        )
        if label == "fid_d017":
            provenance["ecsv_path"] = str(ecsv_path)
            provenance["ecsv_md5"] = write_and_verify_ecsv(ecsv_path, res, mge_fit, provenance, lum_mge)
            print(f"   Verified & wrote {ecsv_path} (md5={provenance['ecsv_md5']})")

        summary[label] = {
            "delta": res["delta"],
            "phi0": res["phi0"],
            "g": res["g"],
            "rh_pc": res["rh_pc"],
            "rt_arcsec": res["rt_arcsec"],
            "rt_pc": res["rt_pc"],
            "sb_rms_dex": res["sb_rms_dex"],
            "eta_30": res["eta_30"],
            "eta_287": res["eta_287"],
            "extra_mass_frac": mge_fit["extra_mass_frac"],
            "n_kept": mge_fit["n_kept"],
            "core_lower_bound_frac": mge_fit["core_lower_bound_frac"],
            "core10_frac": mge_fit["core10_frac"],
            "core30_frac": mge_fit["core30_frac"],
            "max_rel_err_fu": mge_fit["max_rel_err_fu"],
            "rms_rel_err_fu": mge_fit["rms_rel_err_fu"],
            "max_rel_err_M": mge_fit["max_rel_err_M"],
            "I_seg": mge_fit["I_seg"].tolist(),
            "sig_seg": mge_fit["sig_seg"].tolist(),
            "q_seg": mge_fit["q_seg"].tolist(),
            "r_grid": mge_fit["r_grid"].tolist(),
            "f_u_target": mge_fit["f_u_target"].tolist(),
            "f_u_fit": mge_fit["f_u_fit"].tolist(),
            "M_lum_cum": mge_fit["M_lum_cum"].tolist(),
            "M_tot_fit": mge_fit["M_tot_fit"].tolist(),
        }

    r_u = np.asarray(summary["fid_d017"]["r_grid"])
    I_sf = np.asarray(summary["fid_d017"]["I_seg"])
    s_sf = np.asarray(summary["fid_d017"]["sig_seg"])
    q_sf = np.asarray(summary["fid_d017"]["q_seg"])
    j_u = mge_rho_3d_sph(r_u, I_lum, sig_lum, q_lum)
    rs_u = mge_rho_3d_sph(r_u, I_sf, s_sf, q_sf)
    rb_u = mge_rho_3d_sph(r_u, I_sbh, sig_sbh, q_sbh)
    Ml_u = mge_enc_mass_3d_sph(r_u, I_lum, sig_lum, q_lum)
    Ms_u = mge_enc_mass_3d_sph(r_u, I_sf, s_sf, q_sf)
    Mb_u = mge_enc_mass_3d_sph(r_u, I_sbh, sig_sbh, q_sbh)
    summary["u_curve_demo"] = {
        "ml_demo": 2.65,
        "M_bh_demo": 20000.0,
        "sbh_mscale": 1.0,
        "sbh_rscale": 1.0,
        "r_as": r_u.tolist(),
        "ml_local_nonbh": (2.65 * (j_u + rs_u) / j_u).tolist(),
        "ml_local_tot": ((2.65 * (j_u + rs_u) + rb_u) / j_u).tolist(),
        "ml_cum_nonbh": (2.65 * (Ml_u + Ms_u) / Ml_u).tolist(),
        "ml_cum_tot": ((2.65 * (Ml_u + Ms_u) + Mb_u + 20000.0) / Ml_u).tolist(),
    }

    out_json = args.out_dir / "option_b_mge_fit.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved consistent diagnostics to {out_json}")


if __name__ == "__main__":
    main()
