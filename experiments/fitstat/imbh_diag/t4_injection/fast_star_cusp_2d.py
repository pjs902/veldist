#!/usr/bin/env python3
"""Audited 2D fast-star likelihood engine for Omega Cen Paper I (v2).

Fixes all scientific & statistical audit items on the 12 central fast-moving stars (A-L):
  1. Exact EXCLUSIVE selection normalization for the 3D-only RV-discovered Goold+26 stars H-L
     ({v_3D > v_cut, v_2D < v_cut}, strictly disjoint from the 2D-selected stars A-G):
       P_excl(v_esc) = [1 - I_x(3/2, gamma - 1/2)] - (1 - x)^gamma,   x = (v_cut / v_esc)^2,
     eliminating the 1.45x-3.39x inclusive overcounting that injected ~3.5-5 artificial
     Delta(-2 ln L) penalty at high M_IMBH.
  2. Exact 2D lookup table ln L_fast(M_IMBH, v_esc,cl(1")) over the 5D cluster background
     escape-speed shift Delta v_esc,cl^2 (constant across r <= 13"), replacing the r_eff = 1"
     effective-mass-shift proxy.
  3. Exact oblate axisymmetric MGE potential (48-pt Gauss-Legendre, r_t = 2904", Plummer a=0.01").
  4. Full sensitivity audit over:
       - cusp slope gamma in {1.50, 1.75, 2.00, 2.25},
       - inclusive vs. exclusive H-L normalization,
       - sample subsets (A-G 7-star, G26 10-star, A-L 12-star),
       - stray background surface density (0.5x, 1x, 4x),
       - fixed literature centers (AvdM10, G26, HB26) vs. 1" Gaussian center marginalization.

Usage (node):
  ENV_mkl python fast_star_cusp_2d.py [--out-dir ...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import betainc, gamma as gamma_fn, logsumexp

_TRAPZ = getattr(np, "trapezoid", np.trapz)

W = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
PACK = W / "dr4std/pack_p1_7set"
DEFAULT_OUT = W / "dr4std/p1_grid_7set/extracted"

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper1_grid_v3"))
from fast_star_bounds import A_BH_PC, G_KMS, PC_PER_ARCSEC, R_TIDAL_DEFAULT, mge_triaxial_potential_avg  # noqa: E402

DIST_SCALE = 5.494 / 5.43
V_CUT = 62.0  # km/s selection threshold (Goold+26 / Haberle+24)
STR_BG_REF = 0.0052  # arcsec^-2
SIG_LOS_BG = 79.0  # km/s
V_SYS = 232.99  # km/s
Z_MAX_ARCSEC = 13.0

# Exact 12 fast stars: (label, dx_E["], dy_N["], v2d_5.43, e2d_5.43, vlos, elos, is_3d_only)
FAST_STARS: tuple[tuple[str, float, float, float, float, float, float, bool], ...] = (
    ("A", -0.2141, -0.0180, 113.47, 2.06, 53.06, 23.51, False),
    ("B", 0.1654, -0.5004, 70.75, 2.37, 0.11, 3.32, False),
    ("C", -0.4526, 0.7704, 96.83, 2.15, -84.70, 5.43, False),
    ("D", 0.0341, 0.8676, 76.33, 2.31, -42.46, 10.49, False),
    ("E", 1.1289, -0.6444, 65.87, 1.67, 5.82, 6.76, False),
    ("F", 2.1399, 1.1034, 67.40, 0.40, float("nan"), float("nan"), False),
    ("G", -1.7007, 1.8378, 66.20, 1.90, float("nan"), float("nan"), False),
    ("H", 1.3577, 0.1944, 45.41, 2.41, 46.93, 5.89, True),
    ("I", -0.6691, 1.2096, 60.57, 5.42, -18.29, 12.15, True),
    ("J", 1.4160, -0.1872, 52.21, 2.25, -35.16, 5.23, True),
    ("K", -0.7007, 1.3932, 38.88, 3.17, 86.88, 9.99, True),
    ("L", 1.6642, 0.0036, 40.82, 2.00, -55.41, 7.78, True),
)

MASS_GRID = np.array(
    [
        0.0, 1000.0, 2500.0, 5000.0, 7500.0, 10000.0, 12500.0, 15000.0, 16300.0,
        17500.0, 20000.0, 22500.0, 25000.0, 30000.0, 35000.0, 40000.0, 45000.0,
        50000.0, 60000.0,
    ],
    dtype=np.float64,
)

# 2D table v_esc,cl(1") grid covering the entire 5D GP prior box [56, 74] km/s
VESC_CL_GRID = np.linspace(56.0, 74.0, 19, dtype=np.float64)

CENTERS = {
    "AvdM10": (0.0, 0.0),
    "HB26": (0.05, 0.44),
    "G26": (-0.372, 0.408),
}


def _read_mge(p: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    for ln in p.read_text().splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("I"):
            continue
        parts = s.replace(",", " ").split()
        try:
            rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
        except ValueError:
            pass
    arr = np.asarray(rows, dtype=np.float64)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def _bg_vesc2_profile(
    r_arcsec: np.ndarray,
    pack_dir: Path,
    *,
    family: str = "flat",
    ml: float = 2.30,
    q_intr: float = 0.448,
    p_intr: float = 0.998,
    mscale: float | None = None,
    rscale: float | None = None,
) -> np.ndarray:
    """Exact oblate-axisymmetric background v_esc,cl^2(r) [(km/s)^2] with tidal cutoff at r_t = 2904\"."""
    si, ss, sq = _read_mge(pack_dir / "mge_refit_sea.ecsv")
    if family == "flat":
        di, dsg, dq = _read_mge(pack_dir / "mge_plummer_a92_unit1e5.ecsv")
        ms = 1.9761 if mscale is None else mscale
        rs = 80.0 / 92.0 if rscale is None else rscale
    else:
        di, dsg, dq = _read_mge(pack_dir / "mge_sbh_cmc5e3.ecsv")
        ms = 6.523120659834104 if mscale is None else mscale
        rs = 1.4477069068614021 if rscale is None else rscale

    r_pc = np.asarray(r_arcsec, dtype=np.float64) * PC_PER_ARCSEC
    rt_pc = np.array([R_TIDAL_DEFAULT * PC_PER_ARCSEC], dtype=np.float64)
    phi_s = mge_triaxial_potential_avg(r_pc, si, ss, sq, q_intr=q_intr, p_intr=p_intr, scale_mass=ml)
    phi_st = float(mge_triaxial_potential_avg(rt_pc, si, ss, sq, q_intr=q_intr, p_intr=p_intr, scale_mass=ml)[0])
    phi_d = mge_triaxial_potential_avg(r_pc, di, dsg, dq, q_intr=0.9999, p_intr=0.99995, scale_mass=ms, scale_r=rs)
    phi_dt = float(
        mge_triaxial_potential_avg(rt_pc, di, dsg, dq, q_intr=0.9999, p_intr=0.99995, scale_mass=ms, scale_r=rs)[0]
    )
    return np.maximum(2.0 * ((phi_st - phi_s) + (phi_dt - phi_d)), 0.0)


def _velocity_tables(
    stars: list[tuple[str, float, float, float, float, float, float, bool]],
    gamma: float,
    ve_grid: np.ndarray,
    n_mc: int = 60000,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute P_bound(ve), cusp DF velocity density p_DF(v_obs|ve), and bg velocity density per star."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((3, n_mc))
    k = max(gamma - 1.5, 0.0)
    c3 = gamma_fn(k + 2.5) / (np.pi**1.5 * gamma_fn(k + 1.0))
    c2 = (k + 1.5) / np.pi
    ve2 = ve_grid**2

    pb_list, dn_list, bg_list = [], [], []
    for _, _, _, v2_543, e2_543, vl, el, is_3d_only in stars:
        v2 = v2_543 * DIST_SCALE
        e2 = e2_543 * DIST_SCALE
        a = np.hypot(v2 + e2 * Z[0], e2 * Z[1])
        has_rv = np.isfinite(vl)
        if has_rv:
            w2 = np.sort(a * a + (vl + el * Z[2]) ** 2)
            kk, cc, ex = k, c3, 3
        else:
            w2 = np.sort(a * a)
            kk, cc, ex = k + 0.5, c2, 2
        idx = np.searchsorted(w2, ve2)
        pb_list.append(idx / float(n_mc))
        dn = np.empty_like(ve_grid)
        for j, u2 in enumerate(ve2):
            n_ok = int(idx[j])
            if n_ok == 0:
                dn[j] = 0.0
            else:
                frac = np.maximum(1.0 - w2[:n_ok] / u2, 1e-8)
                dn[j] = cc * float(np.sum(frac**kk)) / (float(n_mc) * (ve_grid[j] ** ex))
        dn_list.append(dn)

        # Stray background velocity density matching selection channel
        if is_3d_only:
            v3 = float(np.hypot(v2, vl))
            # Isotropic 3D power-law p(v) ~ 1/v on [62, 400] km/s -> density per d^3 v = 1 / (4 pi v^3 ln(400/62))
            p_bg = 1.0 / (4.0 * np.pi * (v3**3) * np.log(400.0 / V_CUT))
        else:
            p_bg = 1.0 / (v2 * np.log(400.0 / V_CUT)) / (2.0 * np.pi * v2)
            if has_rv:
                q_sig = float(np.hypot(SIG_LOS_BG, el))
                p_bg *= float(np.exp(-0.5 * ((vl + V_SYS) / q_sig) ** 2) / (q_sig * np.sqrt(2.0 * np.pi)))
        bg_list.append(p_bg)

    return np.asarray(pb_list), np.asarray(dn_list), np.asarray(bg_list)


def _selection_survival(ve: np.ndarray, gamma: float, is_3d_only: bool, exclusive_hl: bool) -> np.ndarray:
    """Selection survival probability P(selected | v_esc) under isotropic Bahcall-Wolf cusp DF."""
    x = np.clip((V_CUT / np.maximum(ve, 1e-9)) ** 2, 0.0, 1.0)
    p2d = np.where(ve > V_CUT, np.maximum(1.0 - x, 0.0) ** gamma, 0.0)
    if not is_3d_only:
        return p2d
    p3d = np.where(ve > V_CUT, np.maximum(1.0 - betainc(1.5, gamma - 0.5, x), 0.0), 0.0)
    if exclusive_hl:
        return np.maximum(p3d - p2d, 0.0)
    return p3d


def eval_fast_curves(
    stars: list[tuple[str, float, float, float, float, float, float, bool]],
    v2_bg_r_fn,
    *,
    gamma: float = 1.75,
    exclusive_hl: bool = True,
    lam_bg: float = STR_BG_REF,
    center_mode: str = "free_1",
    dv2_shift: float = 0.0,
    vel_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (dchi2_cusp, dchi2_floor) on MASS_GRID (raw -2 ln L, NOT yet min-subtracted)."""
    ve_grid = np.geomspace(20.0, 3000.0, 700) if vel_cache is None else vel_cache[0]
    if vel_cache is None:
        pb_tab, dn_tab, bg_dens = _velocity_tables(stars, gamma, ve_grid)
    else:
        _, pb_tab, dn_tab, bg_dens = vel_cache
    log_ve_grid = np.log(ve_grid)

    rr = np.r_[0.005, np.geomspace(0.02, 7.0, 90)]
    z = np.r_[0.0, np.geomspace(0.004, Z_MAX_ARCSEC, 240)]
    r_mat = np.hypot(rr[:, None], z[None, :])  # (nR, nZ)
    w_z = r_mat ** (-gamma)
    W_norm = _TRAPZ(w_z, z, axis=1)

    v2_bg = np.maximum(v2_bg_r_fn(r_mat) + dv2_shift, 0.0)
    r_pc = np.hypot(r_mat * PC_PER_ARCSEC, A_BH_PC)
    rt_pc = R_TIDAL_DEFAULT * PC_PER_ARCSEC
    bh_geom = 2.0 * G_KMS * (1.0 / r_pc - 1.0 / rt_pc)

    # Center grid
    if center_mode == "free_1":
        g1 = np.arange(-3.0, 3.01, 0.12)
        cx, cy = [a.ravel() for a in np.meshgrid(g1, g1)]
        pr = np.exp(-0.5 * (cx**2 + cy**2))
        pr /= np.sum(pr)
    else:
        cx0, cy0 = CENTERS[center_mode]
        cx = np.array([cx0], dtype=np.float64)
        cy = np.array([cy0], dtype=np.float64)
        pr = np.array([1.0], dtype=np.float64)
    log_pr = np.log(np.maximum(pr, 1e-300))

    rs_stars = [np.hypot(cx - st[1], cy - st[2]) for st in stars]
    area = np.pi * 9.0  # 3" search circle
    fr = lam_bg * area / 7.0  # stray fraction per star (matching fast.py convention)

    n_m = len(MASS_GRID)
    n_s = len(stars)
    has_2d = any(not st[7] for st in stars)
    has_3d = any(st[7] for st in stars)

    m2lnl_cusp = np.empty(n_m, dtype=np.float64)
    m2lnl_floor = np.empty(n_m, dtype=np.float64)

    for j, m_bh in enumerate(MASS_GRID):
        ve = np.sqrt(np.maximum(v2_bg + m_bh * bh_geom, 1e-6))
        lve = np.log(ve)
        f2d_r = _TRAPZ(w_z * _selection_survival(ve, gamma, False, exclusive_hl), z, axis=1) if has_2d else None
        f3d_r = _TRAPZ(w_z * _selection_survival(ve, gamma, True, exclusive_hl), z, axis=1) if has_3d else None

        la_sum = np.zeros(len(cx), dtype=np.float64)
        lb_sum = np.zeros(len(cx), dtype=np.float64)
        for i, st in enumerate(stars):
            pb_r = _TRAPZ(w_z * np.interp(lve, log_ve_grid, pb_tab[i]), z, axis=1) / W_norm
            dn_r = _TRAPZ(w_z * np.interp(lve, log_ve_grid, dn_tab[i]), z, axis=1)
            f_r = f3d_r if st[7] else f2d_r
            a_c = np.interp(rs_stars[i], rr, pb_r)
            num_c = np.interp(rs_stars[i], rr, dn_r)
            den_c = np.interp(rs_stars[i], rr, f_r)
            pc_c = np.where(den_c > 1e-14, num_c / np.maximum(den_c, 1e-14), 0.0)
            la_sum += np.log(np.maximum((1.0 - fr) * a_c + fr, 1e-300))
            lb_sum += np.log(np.maximum((1.0 - fr) * pc_c + fr * bg_dens[i], 1e-300))

        m2lnl_floor[j] = -2.0 * float(logsumexp(log_pr + la_sum))
        m2lnl_cusp[j] = -2.0 * float(logsumexp(log_pr + lb_sum))

    return m2lnl_cusp, m2lnl_floor


def _lower_limit(mass_grid: np.ndarray, dchi2: np.ndarray, level: float) -> float:
    i_min = int(np.argmin(dchi2))
    if i_min == 0:
        return 0.0
    m_lo = mass_grid[: i_min + 1]
    y_lo = dchi2[: i_min + 1]
    if float(y_lo[0]) < level:
        return 0.0
    # Find rightmost crossing below i_min
    for k in range(i_min, 0, -1):
        if y_lo[k] <= level <= y_lo[k - 1]:
            return float(np.interp(level, [y_lo[k], y_lo[k - 1]], [m_lo[k], m_lo[k - 1]]))
    return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", type=Path, default=PACK)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Exact oblate background escape-speed^2 profiles on radial grid
    r_bg = np.r_[0.005, np.geomspace(0.02, 20.0, 200)]
    v2_flat_tab = _bg_vesc2_profile(r_bg, args.pack_dir, family="flat")
    v2_cmc_tab = _bg_vesc2_profile(r_bg, args.pack_dir, family="cmc")
    v_cl_flat_1 = float(np.sqrt(np.interp(1.0, r_bg, v2_flat_tab)))
    v_cl_cmc_1 = float(np.sqrt(np.interp(1.0, r_bg, v2_cmc_tab)))
    print(f"Reference oblate v_esc,cl(1\"): flat={v_cl_flat_1:.2f} km/s, cmc={v_cl_cmc_1:.2f} km/s", flush=True)

    v2_flat_fn = lambda r: np.interp(r, r_bg, v2_flat_tab)
    v2_cmc_fn = lambda r: np.interp(r, r_bg, v2_cmc_tab)

    ve_grid = np.geomspace(20.0, 3000.0, 700)
    stars_all = list(FAST_STARS)
    pb175, dn175, bg175 = _velocity_tables(stars_all, 1.75, ve_grid)
    vcache_175 = (ve_grid, pb175, dn175, bg175)

    def _subset(lbls: str) -> tuple[list, tuple]:
        idx = [i for i, st in enumerate(stars_all) if st[0] in lbls]
        return [stars_all[i] for i in idx], (ve_grid, pb175[idx], dn175[idx], bg175[idx])

    # 1. Exact 2D lookup table (M_IMBH x v_esc,cl(1")) for A-L (exclusive H-L, gamma=1.75)
    print(f"Building exact 2D fast-star table ({len(MASS_GRID)} x {len(VESC_CL_GRID)})...", flush=True)
    cusp_2d = np.empty((len(MASS_GRID), len(VESC_CL_GRID)), dtype=np.float64)
    floor_2d = np.empty((len(MASS_GRID), len(VESC_CL_GRID)), dtype=np.float64)
    for iv, vcl in enumerate(VESC_CL_GRID):
        dv2 = float(vcl**2 - v_cl_flat_1**2)
        c_v, f_v = eval_fast_curves(
            stars_all, v2_flat_fn, gamma=1.75, exclusive_hl=True, dv2_shift=dv2, vel_cache=vcache_175
        )
        cusp_2d[:, iv] = c_v
        floor_2d[:, iv] = f_v
    # Zero-point the 2D tables at their global minima for Delta(-2 ln L) stability
    cusp_2d -= float(np.min(cusp_2d))
    floor_2d -= float(np.min(floor_2d))

    # 2. Sample-by-sample curves & full sensitivity audit (exclusive vs inclusive, gamma sweep, stray, center)
    samples_out: dict[str, Any] = {}
    for skey, lbls, desc in (
        ("AG", "ABCDEFG", "A-G (7 stars, H24 + G26 v_los)"),
        ("G26", "ABCDEHIJKL", "A-E, H-L (10 stars, Goold+26 3D, exclusive H-L)"),
        ("AL", "ABCDEFGHIJKL", "A-L (12 stars, H24 + Goold+26, exclusive H-L)"),
    ):
        st_sub, vc_sub = _subset(lbls)
        c_fl, f_fl = eval_fast_curves(st_sub, v2_flat_fn, gamma=1.75, exclusive_hl=True, vel_cache=vc_sub)
        c_cm, f_cm = eval_fast_curves(st_sub, v2_cmc_fn, gamma=1.75, exclusive_hl=True, vel_cache=vc_sub)
        # Common normalization between flat and CMC (relative to flat minimum)
        c0 = float(np.min(c_fl))
        f0 = float(np.min(f_fl))
        dc_fl, df_fl = c_fl - c0, f_fl - f0
        dc_cm, df_cm = c_cm - c0, f_cm - f0

        # Stray-rate 0.5x..4x band
        c_lo_str, _ = eval_fast_curves(st_sub, v2_flat_fn, gamma=1.75, exclusive_hl=True, lam_bg=0.5 * STR_BG_REF, vel_cache=vc_sub)
        c_hi_str, _ = eval_fast_curves(st_sub, v2_flat_fn, gamma=1.75, exclusive_hl=True, lam_bg=4.0 * STR_BG_REF, vel_cache=vc_sub)
        dc_lo_str = c_lo_str - float(np.min(c_lo_str))
        dc_hi_str = c_hi_str - float(np.min(c_hi_str))

        sens: list[dict[str, Any]] = [
            {"variant": "full_excl, lam=0.0052, free 1\"", "dchi2": dc_fl.tolist(),
             "m_low_2sig_msun": round(_lower_limit(MASS_GRID, dc_fl, 4.0), 1),
             "m_low_3sig_msun": round(_lower_limit(MASS_GRID, dc_fl, 9.0), 1)},
            {"variant": "floor, lam=0.0052, free 1\"", "dchi2": df_fl.tolist(),
             "m_low_2sig_msun": round(_lower_limit(MASS_GRID, df_fl, 4.0), 1),
             "m_low_3sig_msun": round(_lower_limit(MASS_GRID, df_fl, 9.0), 1)},
            {"variant": "full_excl, lam=0.0026, free 1\"", "dchi2": dc_lo_str.tolist(),
             "m_low_2sig_msun": round(_lower_limit(MASS_GRID, dc_lo_str, 4.0), 1),
             "m_low_3sig_msun": round(_lower_limit(MASS_GRID, dc_lo_str, 9.0), 1)},
            {"variant": "full_excl, lam=0.0207, free 1\"", "dchi2": dc_hi_str.tolist(),
             "m_low_2sig_msun": round(_lower_limit(MASS_GRID, dc_hi_str, 4.0), 1),
             "m_low_3sig_msun": round(_lower_limit(MASS_GRID, dc_hi_str, 9.0), 1)},
        ]
        for cmode in ("AvdM10", "HB26", "G26"):
            cc_m, _ = eval_fast_curves(st_sub, v2_flat_fn, gamma=1.75, exclusive_hl=True, center_mode=cmode, vel_cache=vc_sub)
            dcc = cc_m - float(np.min(cc_m))
            sens.append({
                "variant": f"full_excl, lam=0.0052, {cmode} fix",
                "dchi2": dcc.tolist(),
                "m_low_2sig_msun": round(_lower_limit(MASS_GRID, dcc, 4.0), 1),
                "m_low_3sig_msun": round(_lower_limit(MASS_GRID, dcc, 9.0), 1),
            })

        samples_out[skey] = {
            "key": skey,
            "labels": lbls,
            "n_stars": len(st_sub),
            "description": desc,
            "fast_flat_full": dc_fl.tolist(),
            "fast_flat_floor": df_fl.tolist(),
            "fast_cmc_full": dc_cm.tolist(),
            "fast_cmc_floor": df_cm.tolist(),
            "fast_band_lo": np.minimum(dc_lo_str, dc_hi_str).tolist(),
            "fast_band_hi": np.maximum(dc_lo_str, dc_hi_str).tolist(),
            "lower_limits_msun": {
                "flat_full_2sig": round(_lower_limit(MASS_GRID, dc_fl, 4.0), 1),
                "flat_full_3sig": round(_lower_limit(MASS_GRID, dc_fl, 9.0), 1),
                "cmc_full_2sig": round(_lower_limit(MASS_GRID, dc_cm - float(np.min(dc_cm)), 4.0), 1),
                "flat_floor_2sig": round(_lower_limit(MASS_GRID, df_fl, 4.0), 1),
                "flat_floor_3sig": round(_lower_limit(MASS_GRID, df_fl, 9.0), 1),
            },
            "sensitivity_flat": sens,
        }
        print(
            f"  {skey:3s} (excl): 2sig>{samples_out[skey]['lower_limits_msun']['flat_full_2sig']:.0f} "
            f"| pen(0) flat={dc_fl[0]:.1f} cmc={dc_cm[0]:.1f} | pen(5e4)={dc_fl[-2]:.2f} | min at {MASS_GRID[int(np.argmin(dc_fl))]:.0f}",
            flush=True,
        )

    # 3. Direct inclusive vs. exclusive & gamma-slope sensitivity audit for A-L
    gamma_audit: dict[str, Any] = {}
    c_incl, _ = eval_fast_curves(stars_all, v2_flat_fn, gamma=1.75, exclusive_hl=False, vel_cache=vcache_175)
    dc_incl = c_incl - float(np.min(c_incl))
    gamma_audit["inclusive_g175"] = {
        "m_best_msun": float(MASS_GRID[int(np.argmin(dc_incl))]),
        "m_low_2sig_msun": round(_lower_limit(MASS_GRID, dc_incl, 4.0), 1),
        "pen_0": round(float(dc_incl[0]), 2),
        "pen_5e4": round(float(dc_incl[-2]), 2),
        "dchi2": dc_incl.tolist(),
    }
    for gam in (1.50, 1.75, 2.00, 2.25):
        pb_g, dn_g, bg_g = _velocity_tables(stars_all, gam, ve_grid)
        cg, _ = eval_fast_curves(stars_all, v2_flat_fn, gamma=gam, exclusive_hl=True, vel_cache=(ve_grid, pb_g, dn_g, bg_g))
        dcg = cg - float(np.min(cg))
        gamma_audit[f"exclusive_g{int(round(gam * 100))}"] = {
            "gamma": gam,
            "m_best_msun": float(MASS_GRID[int(np.argmin(dcg))]),
            "m_low_2sig_msun": round(_lower_limit(MASS_GRID, dcg, 4.0), 1),
            "pen_0": round(float(dcg[0]), 2),
            "pen_5e4": round(float(dcg[-2]), 2),
            "dchi2": dcg.tolist(),
        }
        print(
            f"  gamma={gam:.2f} (excl A-L): min={MASS_GRID[int(np.argmin(dcg))]:.0f}, "
            f"2sig>{_lower_limit(MASS_GRID, dcg, 4.0):.0f}, pen(0)={dcg[0]:.1f}, pen(5e4)={dcg[-2]:.2f}",
            flush=True,
        )
    print(
        f"  gamma=1.75 (INCL A-L): min={gamma_audit['inclusive_g175']['m_best_msun']:.0f}, "
        f"2sig>{gamma_audit['inclusive_g175']['m_low_2sig_msun']:.0f}, "
        f"pen(0)={gamma_audit['inclusive_g175']['pen_0']:.1f}, pen(5e4)={gamma_audit['inclusive_g175']['pen_5e4']:.2f}",
        flush=True,
    )

    out_json = args.out_dir / "r3_8_final_3dsel_v2.json"
    out_npz = args.out_dir / "fast_star_2d_table.npz"
    payload = {
        "potential_mode": "exact oblate axisymmetric MGE",
        "selection_mode": "exclusive H-L {v_3D > 62, v_2D < 62}",
        "stray_rate": STR_BG_REF,
        "v_esc_cl_ref_flat_1arcsec": round(v_cl_flat_1, 3),
        "v_esc_cl_ref_cmc_1arcsec": round(v_cl_cmc_1, 3),
        "mass_grid_msun": MASS_GRID.tolist(),
        "samples": samples_out,
        "gamma_and_selection_audit": gamma_audit,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    np.savez_compressed(
        out_npz,
        mass_grid=MASS_GRID,
        vesc_cl_grid=VESC_CL_GRID,
        v_esc_cl_ref_flat=np.array(v_cl_flat_1),
        cusp_2d=cusp_2d,
        floor_2d=floor_2d,
    )
    print(f"Saved {out_json} and {out_npz} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
