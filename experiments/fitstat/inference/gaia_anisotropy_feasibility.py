#!/usr/bin/env python3
"""Gaia DR4 outer-anisotropy feasibility & 007_001 vs 006_007 diagnostic.

Strictly READ-ONLY against live $W/dr4std/grid/NGC5139_output/.
Stages decompressed copies into isolated $W/dr4std/diag_gaia_aniso/stage/
and cleans up large uncompressed .dat files automatically on exit.

Tests:
  1. Per-dataset chi2 & kinematics comparison: 006_007 vs new best 007_001
     (did q=0.472 / p=0.961 fix the LVM v_LOS vs HST/Gaia mu_T rotation split?).
  2. Raw orbit-library basis audit on 007_001 at outer Gaia radii (R > 900"):
     do outer tangential orbits (sigma_T/sigma_R > 1.05, > 1.2) exist in the
     integrated orbit library, and by family (tube+, tube-, box)?
  3. Exact DYNAMITE NNLS re-weighting sweep on 007_001's orbit library:
     - w_gaia = 1.0 (baseline, existing weights)
     - gaia_only    (ONLY gaia_pm + MGE mass constraints: ultimate feasibility ceiling)
     - w_gaia = 10.0 (all 5 datasets + MGE, Gaia upweighted 10x)
     - w_gaia = 50.0 (all 5 datasets + MGE, Gaia upweighted 50x)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import numpy as np
import yaml
from astropy.table import Table

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
sys.path.insert(0, f"{W}/dynamite-turbo")

GRID = f"{W}/dr4std/grid"
OUT = f"{GRID}/NGC5139_output"
WORK = f"{W}/dr4std/diag_gaia_aniso"
STAGE = f"{WORK}/stage"


def _read_aperture_angle_deg(kins) -> float:
    """Read DYNAMITE aperturefile angle_deg (CCW from major axis to data +x)."""
    ap_path = os.path.join(kins.input_directory, kins.aperturefile)
    with open(ap_path) as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    # Format: line0=#header, line1=min_x min_y, line2=x_rng y_rng, line3=angle_deg
    return float(lines[3].split()[0])


def _rotate_xy_to_kin_frame(xbin: np.ndarray, ybin: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate unrotated sky (xbin, ybin) into galaxy major/minor frame matching (vx, vy)."""
    phi = np.deg2rad(float(angle_deg))
    c_p, s_p = float(np.cos(phi)), float(np.sin(phi))
    return xbin * c_p - ybin * s_p, xbin * s_p + ybin * c_p


def _pm_polar_metrics(
    vx_c: np.ndarray,
    vy_c: np.ndarray,
    hist2d: np.ndarray,
    xbin: np.ndarray,
    ybin: np.ndarray,
    angle_deg: float = 0.0,
):
    """Compute per-bin (vR, vT, sigR, sigT, sigT/sigR, cov_xy, moors_muT) in galaxy frame."""
    n_ap = hist2d.shape[0]
    xg, yg = _rotate_xy_to_kin_frame(xbin, ybin, angle_deg)
    r = np.hypot(xg, yg)
    c = np.where(r > 0, xg / r, 1.0)
    s = np.where(r > 0, yg / r, 0.0)
    VX, VY = np.meshgrid(vx_c, vy_c, indexing="ij")  # (nvx, nvy)

    vR_mean = np.empty(n_ap)
    vT_mean = np.empty(n_ap)
    sigR = np.empty(n_ap)
    sigT = np.empty(n_ap)
    cov_xy = np.empty(n_ap)
    moors_T = np.empty(n_ap)

    oct_p = np.array([0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875])
    moors_gauss = 1.233095115  # (E7-E5 + E3-E1)/(E6-E2) for N(0,1)

    for i in range(n_ap):
        h = np.clip(hist2d[i], 0.0, None)
        tot = float(h.sum())
        if tot <= 0.0:
            vR_mean[i] = vT_mean[i] = sigR[i] = sigT[i] = cov_xy[i] = moors_T[i] = np.nan
            continue
        p = h / tot
        VR = VX * c[i] + VY * s[i]
        VT = -VX * s[i] + VY * c[i]
        mR = float(np.sum(p * VR))
        mT = float(np.sum(p * VT))
        mx = float(np.sum(p * VX))
        my = float(np.sum(p * VY))
        vR_mean[i] = mR
        vT_mean[i] = mT
        sigR[i] = float(np.sqrt(max(np.sum(p * (VR - mR) ** 2), 0.0)))
        sigT[i] = float(np.sqrt(max(np.sum(p * (VT - mT) ** 2), 0.0)))
        cov_xy[i] = float(np.sum(p * (VX - mx) * (VY - my)))

        # Weighted octiles along VT
        vt_flat = VT.ravel()
        p_flat = p.ravel()
        ord_idx = np.argsort(vt_flat)
        vt_s = vt_flat[ord_idx]
        cdf = np.cumsum(p_flat[ord_idx])
        cdf = (cdf - 0.5 * p_flat[ord_idx]) / cdf[-1]
        E = np.interp(oct_p, cdf, vt_s)
        iqr = E[5] - E[1]
        moors_T[i] = float(((E[6] - E[4]) + (E[2] - E[0])) / iqr - moors_gauss) if iqr > 1e-9 else np.nan

    ratio = sigT / np.where(sigR > 0, sigR, np.nan)
    return {
        "r": r,
        "vR": vR_mean,
        "vT": vT_mean,
        "sigR": sigR,
        "sigT": sigT,
        "ratio": ratio,
        "cov_xy": cov_xy,
        "moors_T": moors_T,
    }


def _ring_summary(metrics: dict, rings: list[tuple[float, float]]) -> list[dict]:
    r = metrics["r"]
    out = []
    for r0, r1 in rings:
        mk = (r >= r0) & (r < r1) & np.isfinite(metrics["ratio"])
        if not np.any(mk):
            out.append({"r0": r0, "r1": r1, "n": 0})
            continue
        out.append({
            "r0": r0,
            "r1": r1,
            "n": int(np.sum(mk)),
            "med_ratio": float(np.median(metrics["ratio"][mk])),
            "med_sigR": float(np.median(metrics["sigR"][mk])),
            "med_sigT": float(np.median(metrics["sigT"][mk])),
            "med_abs_vT": float(np.median(np.abs(metrics["vT"][mk]))),
            "med_vT": float(np.median(metrics["vT"][mk])),
            "med_moors_T": float(np.nanmedian(metrics["moors_T"][mk])),
            "rms_cov_xy": float(np.sqrt(np.mean(metrics["cov_xy"][mk] ** 2))),
        })
    return out


def _stage_model(rel_dir: str, tag: str) -> tuple[str, str]:
    orb_name, ml_name = rel_dir.strip("/").split("/")
    src_orb = os.path.join(OUT, "models", orb_name)
    src_dat = os.path.join(src_orb, "datfil")

    stage_root = os.path.join(STAGE, tag)
    if os.path.exists(stage_root):
        shutil.rmtree(stage_root)
    dst_out = os.path.join(stage_root, "NGC5139_output")
    dst_orb = os.path.join(dst_out, "models", orb_name)
    dst_dat = os.path.join(dst_orb, "datfil")
    os.makedirs(dst_dat, exist_ok=True)
    os.makedirs(os.path.join(dst_orb, ml_name), exist_ok=True)

    shutil.copy2(os.path.join(OUT, "all_models.ecsv"), os.path.join(dst_out, "all_models.ecsv"))
    if os.path.exists(os.path.join(src_orb, "infil")):
        os.symlink(os.path.join(src_orb, "infil"), os.path.join(dst_orb, "infil"))
    for fn in os.listdir(src_dat):
        if fn.endswith(".dat") or fn.endswith(".dat.bz2"):
            continue
        os.symlink(os.path.join(src_dat, fn), os.path.join(dst_dat, fn))
    shutil.copy2(
        os.path.join(src_orb, ml_name, "orbit_weights.ecsv"),
        os.path.join(dst_orb, ml_name, "orbit_weights.ecsv"),
    )

    targets = [
        "orblib_qgrid.dat", "orblib_losvd_hist.dat", "orblib_pm_hist.dat",
        "orblibbox_qgrid.dat", "orblibbox_losvd_hist.dat", "orblibbox_pm_hist.dat",
    ]

    def _prep(fname: str):
        raw_p = os.path.join(src_dat, fname)
        bz_p = raw_p + ".bz2"
        dst_p = os.path.join(dst_dat, fname)
        if os.path.exists(raw_p):
            os.symlink(raw_p, dst_p)
        elif os.path.exists(bz_p):
            with open(dst_p, "wb") as fout:
                subprocess.run(["bzip2", "-dc", bz_p], stdout=fout, check=True)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_prep, targets))
    print(f"  [{tag}] Staged {rel_dir} in {time.perf_counter() - t0:.1f}s", flush=True)
    return stage_root, dst_out


def _write_cfg(dst_out: str, cfg_path: str, w_gaia: float = 1.0):
    cfg = yaml.safe_load(open(f"{GRID}/config_turbo_v3.yaml"))
    cfg["io_settings"]["output_directory"] = dst_out + "/"
    cfg["system_components"]["stars"]["kinematics"]["gaia_pm"]["weight"] = float(w_gaia)
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def _eval_weights_unweighted(cfg_unweighted_path: str, row_idx: int, w: np.ndarray, audit_basis: bool = False) -> dict:
    """Evaluate ANY weight vector w on the unweighted production config (exact chi2 + all PM/LOS metrics)."""
    import dynamite as dyn
    from dynamite import weight_solvers as ws_mod

    c = dyn.config_reader.Configuration(cfg_unweighted_path, reset_logging=False, reset_existing_output=False)
    stars = c.system.get_unique_triaxial_visible_component()
    m = c.all_models.get_model_from_row(row_idx)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=m.directory_noml, parset=m.parset)
    ws = ws_mod.NNLS(config=c, model=m)

    w_f64 = np.asarray(w, dtype=np.float64)
    w_f32 = w_f64.astype(np.float32)
    captured_mod = {}
    captured_vgrid = {}
    basis_report = {}

    orig_prep = ws._prepare_kinematic_block

    def _wrapped_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=0):
        obs_k, err_k, orb_k = orig_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=ap0)
        kname = kins.name
        if type(kins).__name__ == "ProperMotions":
            y_grp = np.asarray(orb_veldist.y, dtype=np.float32)
            n_o, n_vx, n_vy, n_ap_g = y_grp.shape
            mod_flat = w_f32 @ y_grp.reshape(n_o, -1)
            mod_grp = np.moveaxis(mod_flat.reshape(n_vx, n_vy, n_ap_g), 2, 0).astype(np.float64)
            captured_mod.setdefault(kname, []).append((ap0, mod_grp))
            if kname not in captured_vgrid:
                vx = np.asarray(orb_veldist.x[0], dtype=float) if isinstance(orb_veldist.x, (list, tuple)) else np.asarray(orb_veldist.vx, dtype=float)
                vy = np.asarray(orb_veldist.x[1], dtype=float) if isinstance(orb_veldist.x, (list, tuple)) else np.asarray(orb_veldist.vy, dtype=float)
                captured_vgrid[kname] = (vx, vy)
            if audit_basis and kname == "gaia_pm":
                # Inspect raw orbit basis in outer Gaia bins (R > 900") in rotated galaxy frame
                ang_deg = _read_aperture_angle_deg(kins)
                xb_raw = np.asarray(kins.data["xbin"], dtype=float)[ap0 : ap0 + n_ap_g]
                yb_raw = np.asarray(kins.data["ybin"], dtype=float)[ap0 : ap0 + n_ap_g]
                xb, yb = _rotate_xy_to_kin_frame(xb_raw, yb_raw, ang_deg)
                rb = np.hypot(xb, yb)
                outer_idx = np.flatnonzero(rb >= 900.0)
                if len(outer_idx) > 0:
                    vx, vy = captured_vgrid[kname]
                    VX, VY = np.meshgrid(vx, vy, indexing="ij")
                    # Sum light-weighted varR and varT over outer bins per orbit
                    y_out = np.clip(y_grp[:, :, :, outer_idx], 0.0, None)  # (n_o, nvx, nvy, n_out)
                    mass_o = y_out.sum(axis=(1, 2, 3), dtype=np.float64)
                    # Vectorized per-bin polar projection
                    sum_vR = np.zeros(n_o, dtype=np.float64)
                    sum_vR2 = np.zeros(n_o, dtype=np.float64)
                    sum_vT = np.zeros(n_o, dtype=np.float64)
                    sum_vT2 = np.zeros(n_o, dtype=np.float64)
                    for jj, bi in enumerate(outer_idx):
                        ci = xb[bi] / rb[bi]
                        si = yb[bi] / rb[bi]
                        VR = (VX * ci + VY * si).ravel()
                        VT = (-VX * si + VY * ci).ravel()
                        y_b = y_out[:, :, :, jj].reshape(n_o, -1).astype(np.float64)
                        sum_vR += y_b @ VR
                        sum_vR2 += y_b @ (VR ** 2)
                        sum_vT += y_b @ VT
                        sum_vT2 += y_b @ (VT ** 2)
                    basis_report.setdefault("mass_o", np.zeros(n_o))
                    basis_report.setdefault("sum_vR", np.zeros(n_o))
                    basis_report.setdefault("sum_vR2", np.zeros(n_o))
                    basis_report.setdefault("sum_vT", np.zeros(n_o))
                    basis_report.setdefault("sum_vT2", np.zeros(n_o))
                    basis_report["mass_o"] += mass_o
                    basis_report["sum_vR"] += sum_vR
                    basis_report["sum_vR2"] += sum_vR2
                    basis_report["sum_vT"] += sum_vT
                    basis_report["sum_vT2"] += sum_vT2
        else:
            y_all = np.asarray(orb_veldist.y, dtype=np.float64)
            n_o, n_v, n_ap_g = y_all.shape
            mod_1d = (w_f64 @ y_all.reshape(n_o, -1)).reshape(n_v, n_ap_g).T
            captured_mod[kname] = mod_1d
            captured_vgrid[kname] = np.asarray(orb_veldist.x, dtype=float)
        return obs_k, err_k, orb_k

    ws._prepare_kinematic_block = _wrapped_prep
    gp = ws.construct_gram_and_rhs_blockwise(orblib, rhs_only=True, chi2_w=w_f64)

    chi2_by_tag = {str(k): float(v) for k, v in (gp.chi2_by_tag or {}).items()}
    chi2_by_tag["total_mass_row0"] = float((float(gp.row0_vec @ w_f64) - float(gp.b0)) ** 2)

    # Separate projected-mass chi2 out of set0/..set4/ so kinchi2 matches all_models.ecsv exactly
    n_int = int(np.asarray(ws.intrinsic_masses).size)
    pm_chi2 = float(np.sum((gp.A_mass[n_int:] @ w_f64 - gp.b_mass[n_int:]) ** 2))
    mass_keys = [k for k in chi2_by_tag if any(s in k.lower() for s in ("int", "prj", "proj", "mass"))]
    kin_keys = [k for k in chi2_by_tag if k not in mass_keys]
    kinchi2_incl_pm = float(sum(chi2_by_tag[k] for k in kin_keys))
    kinchi2 = kinchi2_incl_pm - pm_chi2
    mass_chi2 = float(sum(chi2_by_tag[k] for k in mass_keys)) + pm_chi2

    gaia_rings = [(350.0, 700.0), (700.0, 1100.0), (1100.0, 1500.0), (1500.0, 2100.0)]
    hst_rings = [(0.0, 50.0), (50.0, 150.0), (150.0, 320.0)]

    out = {
        "kinchi2": kinchi2,
        "mass_chi2": mass_chi2,
        "pm_chi2": pm_chi2,
        "chi2_total": kinchi2 + mass_chi2,
        "chi2_by_tag": chi2_by_tag,
        "w_nonzero": int(np.sum(w_f64 > 1e-12)),
    }

    for k in stars.kinematic_data:
        kn = k.name
        if kn in ("gaia_pm", "hst_pm"):
            chunks = sorted(captured_mod[kn], key=lambda z: z[0])
            mod_2d = np.concatenate([z[1] for z in chunks], axis=0)
            vx_c, vy_c = captured_vgrid[kn]
            xb = np.asarray(k.data["xbin"], dtype=float)
            yb = np.asarray(k.data["ybin"], dtype=float)
            ang_deg = _read_aperture_angle_deg(k)
            m_met = _pm_polar_metrics(vx_c, vy_c, mod_2d, xb, yb, angle_deg=ang_deg)

            obs_2d = np.asarray(k.data["PM_2dhist"], dtype=np.float64)
            if obs_2d.shape[0] != len(xb):
                obs_2d = np.moveaxis(obs_2d, -1, 0)
            vxr = float(np.asarray(k.data["vxrange"]).ravel()[0])
            vyr = float(np.asarray(k.data["vyrange"]).ravel()[0])
            vx_e = np.linspace(-vxr, vxr, obs_2d.shape[1] + 1)
            vy_e = np.linspace(-vyr, vyr, obs_2d.shape[2] + 1)
            d_met = _pm_polar_metrics(
                0.5 * (vx_e[:-1] + vx_e[1:]),
                0.5 * (vy_e[:-1] + vy_e[1:]),
                obs_2d,
                xb,
                yb,
                angle_deg=ang_deg,
            )

            rings = gaia_rings if kn == "gaia_pm" else hst_rings
            out[f"{kn}_mod_rings"] = _ring_summary(m_met, rings)
            out[f"{kn}_data_rings"] = _ring_summary(d_met, rings)
            # Also store signed data - model median vT for rotation check
            out[f"{kn}_dvT_med"] = float(np.median(d_met["vT"] - m_met["vT"]))
            out[f"{kn}_vT_mod_med"] = float(np.median(m_met["vT"]))
            out[f"{kn}_vT_data_med"] = float(np.median(d_met["vT"]))
        elif kn == "lvm":
            vc = captured_vgrid[kn]
            h = np.clip(captured_mod[kn], 0.0, None)
            p = h / np.maximum(h.sum(axis=1, keepdims=True), 1e-30)
            v_m = np.sum(p * vc[None, :], axis=1)
            s_m = np.sqrt(np.maximum(np.sum(p * (vc[None, :] - v_m[:, None]) ** 2, axis=1), 0.0))
            v_d = np.asarray(k.data["v"], dtype=float)
            s_d = np.asarray(k.data["sigma"], dtype=float)
            out["lvm_med_abs_v_data"] = float(np.median(np.abs(v_d)))
            out["lvm_med_abs_v_mod"] = float(np.median(np.abs(v_m)))
            out["lvm_rms_dv"] = float(np.sqrt(np.mean((v_m - v_d) ** 2)))
            out["lvm_med_dsig"] = float(np.median(s_m - s_d))

    if audit_basis and "mass_o" in basis_report:
        mo = basis_report["mass_o"]
        n_o = len(mo)
        n3 = n_o // 3
        active = mo > 1e-6 * float(mo.max())
        sR = np.sqrt(np.maximum(basis_report["sum_vR2"] / np.maximum(mo, 1e-30) - (basis_report["sum_vR"] / np.maximum(mo, 1e-30)) ** 2, 0.0))
        sT = np.sqrt(np.maximum(basis_report["sum_vT2"] / np.maximum(mo, 1e-30) - (basis_report["sum_vT"] / np.maximum(mo, 1e-30)) ** 2, 0.0))
        rat = sT / np.maximum(sR, 1e-6)

        def _fam_stats(slc):
            mk = active[slc]
            rr = rat[slc][mk]
            ww = w_f64[slc][mk]
            mm = mo[slc][mk]
            if len(rr) == 0:
                return {"n_active": 0}
            return {
                "n_active": int(len(rr)),
                "frac_gt_1p0": float(np.mean(rr > 1.0)),
                "frac_gt_1p1": float(np.mean(rr > 1.1)),
                "frac_gt_1p3": float(np.mean(rr > 1.3)),
                "frac_gt_1p5": float(np.mean(rr > 1.5)),
                "p10_p50_p90_ratio": [float(np.percentile(rr, q)) for q in (10, 50, 90)],
                "p95_p99_ratio": [float(np.percentile(rr, q)) for q in (95, 99)],
                "baseline_weighted_light_frac_gt_1p0": float(np.sum((ww * mm)[rr > 1.0]) / max(np.sum(ww * mm), 1e-30)),
                "baseline_weighted_ratio_mean": float(np.sum(ww * mm * rr) / max(np.sum(ww * mm), 1e-30)),
            }

        # DYNAMITE combine_and_mirror_orblibs interlaces +L/-L tubes (even/odd indices)
        out["outer_gaia_orbit_basis"] = {
            "all": _fam_stats(slice(0, n_o)),
            "tube_pos": _fam_stats(slice(0, 2 * n3, 2)),
            "tube_neg": _fam_stats(slice(1, 2 * n3, 2)),
            "box": _fam_stats(slice(2 * n3, n_o)),
        }

    del orblib, ws, c
    gc.collect()
    return out


def _solve_reweighted(dst_out: str, row_idx: int, label: str, w_gaia: float, gaia_only: bool) -> np.ndarray:
    import dynamite as dyn
    from dynamite import weight_solvers as ws_mod

    cfg_p = os.path.join(os.path.dirname(dst_out), f"cfg_{label}.yaml")
    _write_cfg(dst_out, cfg_p, w_gaia=w_gaia)
    c = dyn.config_reader.Configuration(cfg_p, reset_logging=False, reset_existing_output=False)
    m = c.all_models.get_model_from_row(row_idx)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=m.directory_noml, parset=m.parset)
    ws = ws_mod.NNLS(config=c, model=m)
    if gaia_only or w_gaia != 1.0:
        # Note: config_reader.py strips deprecated YAML `weight`, so apply exact
        # weighting directly in _prepare_kinematic_block (dividing err_k by sqrt(w_gaia)
        # multiplies Gaia PM's contribution to G = A^T A and rhs by w_gaia identically).
        orig_prep = ws._prepare_kinematic_block
        inv_sqrt_w = 1.0 / np.sqrt(float(w_gaia))

        def _weighted_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=0):
            obs_k, err_k, orb_k = orig_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=ap0)
            if gaia_only and kins.name != "gaia_pm":
                obs_k = np.zeros_like(obs_k)
                orb_k = np.zeros_like(orb_k)
            elif kins.name == "gaia_pm" and w_gaia != 1.0:
                err_k = err_k * inv_sqrt_w
            return obs_k, err_k, orb_k

        ws._prepare_kinematic_block = _weighted_prep
    t0 = time.perf_counter()
    w, chi2, kinchi2, *_ = ws.solve(orblib, ignore_existing_weights=True)
    print(f"  [SOLVE {label}] done in {time.perf_counter() - t0:.1f}s | solver chi2={chi2:.1f}, kinchi2={kinchi2:.1f}", flush=True)
    w_arr = np.asarray(w, dtype=np.float64)
    del orblib, ws, c
    gc.collect()
    return w_arr


def main():
    logging.disable(logging.WARNING)
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(STAGE, exist_ok=True)

    tbl = Table.read(f"{OUT}/all_models.ecsv")
    dir_to_row = {str(r["directory"]).strip(): i for i, r in enumerate(tbl)}

    results = {}

    # 1. Baseline 006_007 (read-only)
    rel_607 = "orblib_006_007/ml02.95/"
    print("=== PART 1: Baseline 006_007 ===", flush=True)
    st_607, out_607 = _stage_model(rel_607, "m607")
    try:
        cfg_607 = os.path.join(st_607, "cfg_unw.yaml")
        _write_cfg(out_607, cfg_607, w_gaia=1.0)
        w_607 = np.asarray(Table.read(os.path.join(OUT, "models", rel_607, "orbit_weights.ecsv"))["weights"], dtype=np.float64)
        results["006_007_baseline"] = _eval_weights_unweighted(cfg_607, dir_to_row[rel_607], w_607, audit_basis=False)
    finally:
        shutil.rmtree(st_607, ignore_errors=True)

    # 2. New all-time best 007_001: baseline + basis audit + reweighting sweep
    rel_701 = "orblib_007_001/ml02.91/"
    print("=== PART 2 & 3: 007_001 baseline, basis audit, and Gaia re-weighting sweep ===", flush=True)
    st_701, out_701 = _stage_model(rel_701, "m701")
    try:
        cfg_701_unw = os.path.join(st_701, "cfg_unw.yaml")
        _write_cfg(out_701, cfg_701_unw, w_gaia=1.0)
        idx_701 = dir_to_row[rel_701]
        w_701 = np.asarray(Table.read(os.path.join(OUT, "models", rel_701, "orbit_weights.ecsv"))["weights"], dtype=np.float64)
        results["007_001_baseline"] = _eval_weights_unweighted(cfg_701_unw, idx_701, w_701, audit_basis=True)

        # Save intermediate results early so progress is visible
        with open(f"{WORK}/gaia_aniso_results.json", "w") as f:
            json.dump(results, f, indent=2)

        for label, wg, go in [
            ("007_001_gaia_only", 1.0, True),
            ("007_001_wgaia_10", 10.0, False),
            ("007_001_wgaia_50", 50.0, False),
        ]:
            w_new = _solve_reweighted(out_701, idx_701, label, w_gaia=wg, gaia_only=go)
            results[label] = _eval_weights_unweighted(cfg_701_unw, idx_701, w_new, audit_basis=False)
            with open(f"{WORK}/gaia_aniso_results.json", "w") as f:
                json.dump(results, f, indent=2)
    finally:
        shutil.rmtree(st_701, ignore_errors=True)

    # Print clean summary table
    print("\n=== SUMMARY: GAIA OUTER ANISOTROPY FEASIBILITY ===", flush=True)
    for k, v in results.items():
        gr = v["gaia_pm_mod_rings"]
        hr = v["hst_pm_mod_rings"]
        print(
            f"{k:22s} | kin={v['kinchi2']:9.1f} mass={v['mass_chi2']:8.1f} | "
            f"gaia sigT/sigR={[round(x['med_ratio'], 3) for x in gr]} | "
            f"moorsT_outer={gr[2]['med_moors_T']:+.3f} | "
            f"hst_outer_ratio={hr[2]['med_ratio']:.3f} | "
            f"lvm|v|={v['lvm_med_abs_v_mod']:.2f}(d={v['lvm_med_abs_v_data']:.2f}) | "
            f"hst_dvT={v['hst_pm_dvT_med']:+.2f}",
            flush=True,
        )
    print(f"DATA gaia sigT/sigR={[round(x['med_ratio'], 3) for x in results['007_001_baseline']['gaia_pm_data_rings']]}", flush=True)
    print("DONE.", flush=True)


if __name__ == "__main__":
    main()
