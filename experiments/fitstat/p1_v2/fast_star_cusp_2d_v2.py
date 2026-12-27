#!/usr/bin/env python3
"""Exact oblate 2D fast-star likelihood table and MSP acceleration audit for p1_7set_v2.

Runs on the core-rounded 2D MGE (mge_pot_2d_v2.ecsv, q_min = 0.80301, q_ref = 0.560001 -> i = 46.0 deg)
in pack_p1_7set_v2, outputting:
  - extracted/fast_star_2d_table_v2.npz
  - extracted/r3_8_p1_v2.json
  - extracted/msp_headroom_v2.json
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

W = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
PACK_V2 = W / "dr4std/p1_v2/pack_p1_7set_v2"
OUT_V2 = W / "dr4std/p1_v2/extracted"

# Five timed Omega Cen millisecond pulsars (Banares-Hernandez et al. 2025, Table 1)
# (name, R_arcsec, PA_deg_E_of_N, a_los_obs_m_s2)
MSPS: tuple[tuple[str, float, float, float], ...] = (
    ("J1326-4728A", 65.7, 309.5, -1.73e-9),
    ("J1326-4728B", 45.1, 200.3, -3.483e-9),
    ("J1326-4728C", 104.2, 234.0, -1.91e-9),
    ("J1326-4728D", 147.4, 134.8, -2.775e-9),
    ("J1326-4728E", 111.5, 42.1, -1.32e-9),
)
PA_KIN_DEG = 104.3


def _setup_paths() -> None:
    for p in (
        W / "veldist/experiments/fitstat/imbh_diag/t4_injection",
        W / "veldist/experiments/fitstat/paper1_grid_v3",
    ):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def _bg_vesc2_profile_v2(
    r_arcsec: np.ndarray,
    pack_dir: Path,
    *,
    family: str = "flat",
    ml: float = 2.30,
    q_intr: float = 0.560001,
    p_intr: float = 0.998,
    mscale: float | None = None,
    rscale: float | None = None,
) -> np.ndarray:
    import fast_star_cusp_2d as fs
    from fast_star_bounds import PC_PER_ARCSEC, R_TIDAL_DEFAULT, mge_triaxial_potential_avg

    si, ss, sq = fs._read_mge(pack_dir / "mge_pot_2d_v2.ecsv")
    if family == "flat":
        di, dsg, dq = fs._read_mge(pack_dir / "mge_plummer_a92_unit1e5.ecsv")
        ms = 1.9761 if mscale is None else mscale
        rs = 80.0 / 92.0 if rscale is None else rscale
    else:
        di, dsg, dq = fs._read_mge(pack_dir / "mge_sbh_cmc5e3.ecsv")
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


def _oblate_mge_accel_los(
    x_p_pc: float,
    y_p_pc: float,
    z_p_pc: np.ndarray,
    inc_rad: float,
    si: np.ndarray,
    ss_arcsec: np.ndarray,
    sq: np.ndarray,
    q_intr_min: float,
    ml: float,
    di: np.ndarray,
    dsg_arcsec: np.ndarray,
    dq: np.ndarray,
    mscale: float,
    rscale: float,
    m_bh: float,
) -> np.ndarray:
    """Exact 3D oblate MGE + Plummer sBH + IMBH line-of-sight acceleration a_los(z') [m/s^2]."""
    from fast_star_bounds import A_BH_PC, G_KMS, PC_PER_ARCSEC

    # Rotate sky (x', y', z') to intrinsic oblate (X, Y, Z) with Z symmetry axis tilted by inclination i
    sin_i, cos_i = np.sin(inc_rad), np.cos(inc_rad)
    X = np.full_like(z_p_pc, x_p_pc, dtype=np.float64)
    Y = y_p_pc * cos_i - z_p_pc * sin_i
    Z = y_p_pc * sin_i + z_p_pc * cos_i
    R2 = X * X + Y * Y
    Z2 = Z * Z

    # 32-pt Gauss-Legendre on t in [0, 1] for exact oblate MGE potential gradient (Cappellari 2002)
    t_gl, w_gl = np.polynomial.legendre.leggauss(32)
    t = 0.5 * (t_gl + 1.0)
    wt = 0.5 * w_gl
    t2 = t * t

    def _mge_grad_cyl(I0: np.ndarray, sig_a: np.ndarray, qp: np.ndarray, mfac: float, rfac: float, *, flat_oblate: bool) -> tuple[np.ndarray, np.ndarray]:
        sig_pc = sig_a * rfac * PC_PER_ARCSEC
        if flat_oblate:
            q_i = np.sqrt(np.clip((qp**2 - cos_i**2) / (sin_i**2), 1e-4, 1.0))
        else:
            q_i = np.ones_like(qp)
        M_j = mfac * 2.0 * np.pi * I0 * qp * (sig_pc**2)
        e2 = np.maximum(1.0 - q_i**2, 0.0)
        gR = np.zeros_like(z_p_pc, dtype=np.float64)
        gZ = np.zeros_like(z_p_pc, dtype=np.float64)
        for j in range(len(M_j)):
            s2 = sig_pc[j] ** 2
            denom = 1.0 - e2[j] * t2  # (n_t,)
            pref = -np.sqrt(2.0 / np.pi) * G_KMS * M_j[j] / (sig_pc[j] ** 3)
            # Vectorized over (n_z, n_t)
            arg = -0.5 * t2[None, :] / s2 * (R2[:, None] + Z2[:, None] / denom[None, :])
            kern = np.exp(arg) * (t2[None, :] * wt[None, :]) / np.sqrt(denom[None, :])
            gR += pref * np.sum(kern, axis=1)
            gZ += pref * np.sum(kern / denom[None, :], axis=1)
        return gR, gZ

    gRs, gZs = _mge_grad_cyl(si, ss_arcsec, sq, ml, 1.0, flat_oblate=True)
    gRd, gZd = _mge_grad_cyl(di, dsg_arcsec, dq, mscale, rscale, flat_oblate=False)
    aX = (gRs + gRd) * X
    aY = (gRs + gRd) * Y
    aZ = (gZs + gZd) * Z

    # Analytic Plummer IMBH acceleration
    r3_bh = (R2 + Z2 + A_BH_PC**2) ** 1.5
    f_bh = -G_KMS * m_bh / r3_bh
    aX += f_bh * X
    aY += f_bh * Y
    aZ += f_bh * Z

    # Project onto LOS (+z' toward observer -> a_los = -a_{z'} = +aY*sin_i - aZ*cos_i; note sign symmetry +/-z')
    a_zp = -aY * sin_i + aZ * cos_i
    # Convert (km/s)^2 / pc to m/s^2: 1e6 / 3.0856775814913673e16
    conv = 1.0e6 / 3.0856775814913673e16
    return (-a_zp) * conv


def compute_msp_headroom(pack_dir: Path) -> dict[str, Any]:
    import fast_star_cusp_2d as fs
    from fast_star_bounds import PC_PER_ARCSEC

    si, ss, sq = fs._read_mge(pack_dir / "mge_pot_2d_v2.ecsv")
    di, dsg, dq = fs._read_mge(pack_dir / "mge_plummer_a92_unit1e5.ecsv")
    q_min = float(np.min(sq))

    configs = {
        "ref_v2_3e4": {"ml": 2.30, "mscale": 1.9761, "rscale": 80.0 / 92.0, "q": 0.560001, "m_bh": 3.0e4},
        "wide_v2_2p5e4": {"ml": 2.23, "mscale": 2.94, "rscale": 111.0 / 92.0, "q": 0.560001, "m_bh": 2.5e4},
    }
    z_grid = np.linspace(-300.0, 300.0, 1201) * PC_PER_ARCSEC
    out: dict[str, Any] = {}
    for cname, cfg in configs.items():
        cos2_i = (q_min**2 - cfg["q"] ** 2) / (1.0 - cfg["q"] ** 2)
        inc_rad = float(np.arccos(np.sqrt(np.clip(cos2_i, 0.0, 1.0))))
        rows = {}
        for name, r_as, pa_deg, a_obs in MSPS:
            dpa = np.radians(pa_deg - PA_KIN_DEG)
            xp = float(r_as * np.cos(dpa) * PC_PER_ARCSEC)
            yp = float(r_as * np.sin(dpa) * PC_PER_ARCSEC)
            a_los = _oblate_mge_accel_los(
                xp, yp, z_grid, inc_rad, si, ss, sq, q_min, cfg["ml"], di, dsg, dq, cfg["mscale"], cfg["rscale"], cfg["m_bh"]
            )
            amin, amax = float(np.min(a_los)), float(np.max(a_los))
            headroom_pct = float(100.0 * (abs(amin) / abs(a_obs) - 1.0)) if a_obs < 0 else float(100.0 * (amax / a_obs - 1.0))
            rows[name] = {
                "R_arcsec": r_as,
                "a_obs_1e9": round(a_obs * 1e9, 4),
                "a_min_1e9": round(amin * 1e9, 4),
                "a_max_1e9": round(amax * 1e9, 4),
                "headroom_pct": round(headroom_pct, 1),
            }
        out[cname] = {"inc_deg": round(float(np.degrees(inc_rad)), 2), "msps": rows}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", type=Path, default=PACK_V2)
    ap.add_argument("--out-dir", type=Path, default=OUT_V2)
    args = ap.parse_args()
    _setup_paths()
    import fast_star_cusp_2d as fs

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    r_bg = np.r_[0.005, np.geomspace(0.02, 20.0, 200)]
    v2_flat_tab = _bg_vesc2_profile_v2(r_bg, args.pack_dir, family="flat")
    v2_cmc_tab = _bg_vesc2_profile_v2(r_bg, args.pack_dir, family="cmc")
    v_cl_flat_1 = float(np.sqrt(np.interp(1.0, r_bg, v2_flat_tab)))
    v_cl_cmc_1 = float(np.sqrt(np.interp(1.0, r_bg, v2_cmc_tab)))
    print(f"[v2] Exact oblate v_esc,cl(1\"): flat={v_cl_flat_1:.2f} km/s, cmc={v_cl_cmc_1:.2f} km/s", flush=True)

    def v2_flat_fn(r: np.ndarray) -> np.ndarray:
        return np.interp(r, r_bg, v2_flat_tab)

    def v2_cmc_fn(r: np.ndarray) -> np.ndarray:
        return np.interp(r, r_bg, v2_cmc_tab)

    ve_grid = np.geomspace(20.0, 3000.0, 700)
    stars_all = list(fs.FAST_STARS)
    pb175, dn175, bg175 = fs._velocity_tables(stars_all, 1.75, ve_grid)
    vcache_175 = (ve_grid, pb175, dn175, bg175)

    def _subset(lbls: str) -> tuple[list[Any], tuple[Any, ...]]:
        idx = [i for i, st in enumerate(stars_all) if st[0] in lbls]
        return [stars_all[i] for i in idx], (ve_grid, pb175[idx], dn175[idx], bg175[idx])

    cusp_2d = np.empty((len(fs.MASS_GRID), len(fs.VESC_CL_GRID)), dtype=np.float64)
    floor_2d = np.empty((len(fs.MASS_GRID), len(fs.VESC_CL_GRID)), dtype=np.float64)
    for iv, vcl in enumerate(fs.VESC_CL_GRID):
        dv2 = float(vcl**2 - v_cl_flat_1**2)
        c_v, f_v = fs.eval_fast_curves(
            stars_all, v2_flat_fn, gamma=1.75, exclusive_hl=True, dv2_shift=dv2, vel_cache=vcache_175
        )
        cusp_2d[:, iv] = c_v
        floor_2d[:, iv] = f_v
    cusp_2d -= float(np.min(cusp_2d))
    floor_2d -= float(np.min(floor_2d))

    samples_out: dict[str, Any] = {}
    for skey, lbls, desc in (
        ("AG", "ABCDEFG", "A-G (7 stars, H24 + G26 v_los)"),
        ("G26", "ABCDEHIJKL", "A-E, H-L (10 stars, Goold+26 3D, exclusive H-L)"),
        ("AL", "ABCDEFGHIJKL", "A-L (12 stars, H24 + Goold+26, exclusive H-L)"),
    ):
        st_sub, vc_sub = _subset(lbls)
        c_fl, f_fl = fs.eval_fast_curves(st_sub, v2_flat_fn, gamma=1.75, exclusive_hl=True, vel_cache=vc_sub)
        c_cm, f_cm = fs.eval_fast_curves(st_sub, v2_cmc_fn, gamma=1.75, exclusive_hl=True, vel_cache=vc_sub)
        c0, f0 = float(np.min(c_fl)), float(np.min(f_fl))
        dc_fl, df_fl = c_fl - c0, f_fl - f0
        dc_cm, df_cm = c_cm - c0, f_cm - f0

        c_lo_str, _ = fs.eval_fast_curves(st_sub, v2_flat_fn, gamma=1.75, exclusive_hl=True, lam_bg=0.5 * fs.STR_BG_REF, vel_cache=vc_sub)
        c_hi_str, _ = fs.eval_fast_curves(st_sub, v2_flat_fn, gamma=1.75, exclusive_hl=True, lam_bg=4.0 * fs.STR_BG_REF, vel_cache=vc_sub)
        dc_lo_str = c_lo_str - float(np.min(c_lo_str))
        dc_hi_str = c_hi_str - float(np.min(c_hi_str))

        sens: list[dict[str, Any]] = [
            {"variant": "full_excl, lam=0.0052, free 1\"", "dchi2": dc_fl.tolist(),
             "m_low_2sig_msun": round(fs._lower_limit(fs.MASS_GRID, dc_fl, 4.0), 1),
             "m_low_3sig_msun": round(fs._lower_limit(fs.MASS_GRID, dc_fl, 9.0), 1)},
            {"variant": "floor, lam=0.0052, free 1\"", "dchi2": df_fl.tolist(),
             "m_low_2sig_msun": round(fs._lower_limit(fs.MASS_GRID, df_fl, 4.0), 1),
             "m_low_3sig_msun": round(fs._lower_limit(fs.MASS_GRID, df_fl, 9.0), 1)},
            {"variant": "full_excl, lam=0.0026, free 1\"", "dchi2": dc_lo_str.tolist(),
             "m_low_2sig_msun": round(fs._lower_limit(fs.MASS_GRID, dc_lo_str, 4.0), 1),
             "m_low_3sig_msun": round(fs._lower_limit(fs.MASS_GRID, dc_lo_str, 9.0), 1)},
            {"variant": "full_excl, lam=0.0207, free 1\"", "dchi2": dc_hi_str.tolist(),
             "m_low_2sig_msun": round(fs._lower_limit(fs.MASS_GRID, dc_hi_str, 4.0), 1),
             "m_low_3sig_msun": round(fs._lower_limit(fs.MASS_GRID, dc_hi_str, 9.0), 1)},
        ]
        for cmode in ("AvdM10", "HB26", "G26"):
            cc_m, _ = fs.eval_fast_curves(st_sub, v2_flat_fn, gamma=1.75, exclusive_hl=True, center_mode=cmode, vel_cache=vc_sub)
            dcc = cc_m - float(np.min(cc_m))
            sens.append({
                "variant": f"full_excl, lam=0.0052, {cmode} fix",
                "dchi2": dcc.tolist(),
                "m_low_2sig_msun": round(fs._lower_limit(fs.MASS_GRID, dcc, 4.0), 1),
                "m_low_3sig_msun": round(fs._lower_limit(fs.MASS_GRID, dcc, 9.0), 1),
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
                "flat_full_2sig": round(fs._lower_limit(fs.MASS_GRID, dc_fl, 4.0), 1),
                "flat_full_3sig": round(fs._lower_limit(fs.MASS_GRID, dc_fl, 9.0), 1),
                "cmc_full_2sig": round(fs._lower_limit(fs.MASS_GRID, dc_cm - float(np.min(dc_cm)), 4.0), 1),
                "flat_floor_2sig": round(fs._lower_limit(fs.MASS_GRID, df_fl, 4.0), 1),
                "flat_floor_3sig": round(fs._lower_limit(fs.MASS_GRID, df_fl, 9.0), 1),
            },
            "sensitivity_flat": sens,
        }
        print(
            f"  [v2] {skey:3s}: 2sig>{samples_out[skey]['lower_limits_msun']['flat_full_2sig']:.0f} "
            f"| pen(0) flat={dc_fl[0]:.1f} cmc={dc_cm[0]:.1f} | pen(5e4)={dc_fl[-2]:.2f}",
            flush=True,
        )

    gamma_audit: dict[str, Any] = {}
    for gam in (1.50, 1.75, 2.00, 2.25):
        pb_g, dn_g, bg_g = fs._velocity_tables(stars_all, gam, ve_grid)
        cg, _ = fs.eval_fast_curves(stars_all, v2_flat_fn, gamma=gam, exclusive_hl=True, vel_cache=(ve_grid, pb_g, dn_g, bg_g))
        dcg = cg - float(np.min(cg))
        gamma_audit[f"exclusive_g{int(round(gam * 100))}"] = {
            "gamma": gam,
            "m_best_msun": float(fs.MASS_GRID[int(np.argmin(dcg))]),
            "m_low_2sig_msun": round(fs._lower_limit(fs.MASS_GRID, dcg, 4.0), 1),
            "pen_0": round(float(dcg[0]), 2),
            "pen_5e4": round(float(dcg[-2]), 2),
            "dchi2": dcg.tolist(),
        }

    out_json = args.out_dir / "r3_8_p1_v2.json"
    out_npz = args.out_dir / "fast_star_2d_table_v2.npz"
    payload = {
        "potential_mode": "exact oblate axisymmetric MGE (mge_pot_2d_v2.ecsv)",
        "selection_mode": "exclusive H-L {v_3D > 62, v_2D < 62}",
        "stray_rate": fs.STR_BG_REF,
        "v_esc_cl_ref_flat_1arcsec": round(v_cl_flat_1, 3),
        "v_esc_cl_ref_cmc_1arcsec": round(v_cl_cmc_1, 3),
        "mass_grid_msun": fs.MASS_GRID.tolist(),
        "samples": samples_out,
        "gamma_and_selection_audit": gamma_audit,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    np.savez_compressed(
        out_npz,
        mass_grid=fs.MASS_GRID,
        vesc_cl_grid=fs.VESC_CL_GRID,
        v_esc_cl_ref_flat=np.array(v_cl_flat_1),
        cusp_2d=cusp_2d,
        floor_2d=floor_2d,
    )

    msp_out = compute_msp_headroom(args.pack_dir)
    (args.out_dir / "msp_headroom_v2.json").write_text(json.dumps(msp_out, indent=2) + "\n")
    print("MSP headroom v2:", json.dumps(msp_out, indent=2), flush=True)
    print(f"Done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
