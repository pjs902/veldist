#!/usr/bin/env python3
"""Fast C-accelerated, unbiased 5-pillar A/B scorecard for omega Cen DYNAMITE models.

Streams through all 5 kinematic datasets + 3D qgrid + 2D projected masses ONCE using
dynamite-v2's C-accelerated reader (libfast_orblib.so), evaluating ANY list of candidate
weight vectors W = (n_orbs, n_variants) simultaneously in ~45 seconds.

Reports for every weight vector:
  1. Exact per-star likelihood (-2 log L_exact) on hst_pm (total, <30", 30-100", 100-320"),
     gaia_pm (total, 350-700", 700-2100"), and veldist/MUSE — invariant to diagonal weighting!
  2. Unweighted diagonal chi2 per dataset, PLUS floored-cell (e <= 1.01*min_e) and
     border-ring cell shares of HST & Gaia chi2, PLUS LVM shot-noise-calibrated chi2/107.
  3. PA-corrected (+14.3 deg) outer Gaia sigma_R, sigma_T, sigma_T/sigma_R & inner HST sigma_2D.
  4. Exact 3D 40-shell, 3D polar-cap (theta=0-11 deg), and per-dataset 2D projected SB errors.
  5. DF smoothness: global & radial-shell nnz and N_eff = 1 / sum(w^2).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

W_ROOT = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
if str(W_ROOT / "dynamite-v2") not in sys.path:
    sys.path.insert(0, str(W_ROOT / "dynamite-v2"))

import dynamite as dyn  # noqa: E402
from dynamite import _fast_orblib as fo  # noqa: E402

PA_DEG = 14.3
LVM_SHOT_SIG1 = 5.4  # km/s per single fiber (Auditor 1 empirical calibration)


def _exact_star_nll_csr(
    indptr: np.ndarray,
    cell: np.ndarray,
    mass: np.ndarray,
    ap_ptr: np.ndarray,
    h_mod_flat: np.ndarray,  # (n_ap, n_cells, n_var) normalized PMF per aperture
    mass_ratio: np.ndarray,  # (n_ap, n_var) model_prj_mass / obs_prj_mass
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-star -2 log L (shape-only and extended-Poisson) per aperture & variant.

    Returns (nll_shape, nll_ext) each of shape (n_ap, n_var).
    """
    n_ap, _, n_var = h_mod_flat.shape
    nll_shape = np.zeros((n_ap, n_var), dtype=np.float64)
    nll_ext = np.zeros((n_ap, n_var), dtype=np.float64)
    for a in range(n_ap):
        s0, s1 = int(ap_ptr[a]), int(ap_ptr[a + 1])
        if s1 <= s0:
            continue
        i0, i1 = int(indptr[s0]), int(indptr[s1])
        sub_ptr = indptr[s0 : s1 + 1] - i0
        sub_cell = cell[i0:i1]
        sub_mass = mass[i0:i1].astype(np.float64)[:, None]  # (nnz, 1)
        starts = sub_ptr[:-1]
        # h_mod_flat[a, sub_cell, :] -> (nnz, n_var)
        p = np.add.reduceat(sub_mass * h_mod_flat[a, sub_cell, :], starts, axis=0)  # (n_s, n_var)
        p_clip = np.maximum(p, 1e-30)
        n_s = float(s1 - s0)
        # Shape-only (-2 log L on unit-sum histogram)
        nll_shape[a] = -2.0 * np.sum(np.log(p_clip), axis=0)
        # Extended Poisson with mass_ratio r: p_ext = r * p, expected count = n_s * r
        r = np.maximum(mass_ratio[a], 1e-12)
        nll_ext[a] = -2.0 * np.sum(np.log(p_clip * r[None, :]), axis=0) + 2.0 * n_s * (r - 1.0)
    return nll_shape, nll_ext


def _pm_moments_rt(
    h_2d: np.ndarray,  # (n_ap, kx, ky) nonnegative PMF (need not sum to 1)
    vxr: float,
    vyr: float,
    xbin: np.ndarray,
    ybin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute PA-corrected (+14.3 deg CCW) radial & tangential (sigma_R, sigma_T, sigma_2D, v_R)."""
    n_ap, kx, ky = h_2d.shape
    cx = np.linspace(-vxr, vxr, kx + 1)
    cx = 0.5 * (cx[:-1] + cx[1:])
    cy = np.linspace(-vyr, vyr, ky + 1)
    cy = 0.5 * (cy[:-1] + cy[1:])
    dvx = 2.0 * vxr / kx
    dvy = 2.0 * vyr / ky

    w = np.maximum(h_2d, 0.0)
    w_sum = np.maximum(w.sum(axis=(1, 2)), 1e-30)
    w = w / w_sum[:, None, None]

    wx = w.sum(axis=2)  # (n_ap, kx)
    wy = w.sum(axis=1)  # (n_ap, ky)
    mux = wx @ cx
    muy = wy @ cy
    vx2 = np.maximum(np.sum(wx * (cx[None, :] - mux[:, None]) ** 2, axis=1) - dvx**2 / 12.0, 1e-6)
    vy2 = np.maximum(np.sum(wy * (cy[None, :] - muy[:, None]) ** 2, axis=1) - dvy**2 / 12.0, 1e-6)
    # Cross covariance cov_xy
    dx = cx[None, :, None] - mux[:, None, None]
    dy = cy[None, None, :] - muy[:, None, None]
    cxy = np.sum(w * dx * dy, axis=(1, 2))

    # Rotate (xbin, ybin) by +PA_DEG CCW to match rotated (vx, vy) frame
    ang = np.deg2rad(PA_DEG)
    ca, sa = np.cos(ang), np.sin(ang)
    xr = xbin * ca - ybin * sa
    yr = xbin * sa + ybin * ca
    rr = np.maximum(np.hypot(xr, yr), 1e-12)
    cphi = xr / rr
    sphi = yr / rr

    vr = mux * cphi + muy * sphi
    var_r = np.maximum(cphi**2 * vx2 + sphi**2 * vy2 + 2.0 * cphi * sphi * cxy, 1e-6)
    var_t = np.maximum(sphi**2 * vx2 + cphi**2 * vy2 - 2.0 * cphi * sphi * cxy, 1e-6)
    sig_r = np.sqrt(var_r)
    sig_t = np.sqrt(var_t)
    sig_2d = np.sqrt(0.5 * (var_r + var_t))
    return sig_r, sig_t, sig_2d, vr


def score_weight_vectors(
    config_path: Path,
    model_dir: Path,
    weights_dict: dict[str, np.ndarray],
    input_dir: Path | None = None,
    cfg=None,
) -> dict:
    """Evaluate a dict of {variant_name: w_1d} against all 5 datasets & mass grids in ONE pass."""
    t0 = time.perf_counter()
    if cfg is None:
        cfg = dyn.config_reader.Configuration(
            str(config_path), reset_logging=False, reset_existing_output=False
        )
    if input_dir is None:
        input_dir = Path(cfg.settings.io_settings["input_directory"])

    # Locate model matching model_dir (orblib_XXX_YYY / mlZZ.ZZ)
    model_dir = Path(model_dir).resolve()
    ml_dir_name = model_dir.name
    orblib_dir_name = model_dir.parent.name
    rel_dir = f"{orblib_dir_name}/{ml_dir_name}/"

    am = cfg.all_models.table
    match_idx = None
    for idx in range(len(am)):
        d_str = str(am["directory"][idx]).strip()
        if d_str.rstrip("/") == rel_dir.rstrip("/"):
            match_idx = idx
            break
    if match_idx is None:
        raise RuntimeError(f"Could not find {rel_dir} in all_models.ecsv")
    model = cfg.all_models.get_model_from_row(match_idx)
    orblib = model.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=cfg, model=model)
    # Ensure unweighted diagnostic pass (we score raw unweighted chi2 + exact likelihood!)
    ws.settings["dataset_weights"] = None
    ws.dataset_weights = {}

    stars = cfg.system.get_unique_triaxial_visible_component()
    names = list(weights_dict.keys())
    n_var = len(names)
    W = np.column_stack([np.asarray(weights_dict[k], dtype=np.float64) for k in names])  # (n_orbs, n_var)
    n_orbs = W.shape[0]
    print(f"[scorecard] model={rel_dir}, n_orbs={n_orbs}, n_variants={n_var}, fast_orblib={fo.available()}")

    # --- 1. 3D INTRINSIC MASS & DF SMOOTHNESS ---
    orblib.read_vel_histograms(kin_sets=[0], skip_density=False, dtype=np.float32)
    # 3D density shape: (n_orbs, n_r, n_th, n_ph) or flattened
    dens = np.asarray(orblib.intrinsic_masses, dtype=np.float64)
    # Intrinsic MGE targets
    mge_intr = np.asarray(ws.intrinsic_masses, dtype=np.float64)
    # Reshape dens to (n_orbs, n_r, n_th, n_ph)
    n_r = int(cfg.settings.orblib_settings["quad_nr"])
    n_th = int(cfg.settings.orblib_settings["quad_nth"])
    n_ph = int(cfg.settings.orblib_settings["quad_nph"])
    dens_4d = dens.reshape(n_orbs, n_r, n_th, n_ph)
    mge_3d = mge_intr.reshape(n_r, n_th, n_ph)
    # Model 3D density per variant: (n_r, n_th, n_ph, n_var)
    mod_3d = np.tensordot(dens_4d, W, axes=([0], [0]))
    # 40-shell radial totals
    obs_sh = mge_3d.sum(axis=(1, 2))  # (n_r,)
    mod_sh = mod_3d.sum(axis=(1, 2))  # (n_r, n_var)
    sh_rel = (mod_sh - obs_sh[:, None]) / np.maximum(obs_sh[:, None], 1e-30)

    # 40-shell outer radii (log-spaced from logrmin to logrmax)
    sh_r_hi = np.geomspace(
        10.0 ** float(cfg.settings.orblib_settings["logrmin"]),
        10.0 ** float(cfg.settings.orblib_settings["logrmax"]),
        n_r,
    )
    # Core vs outer split at ~17 arcsec (k0 ~ 17)
    k0 = int(np.searchsorted(sh_r_hi, 17.0))
    if k0 < 5 or k0 > 30:
        k0 = 17
    obs_pol = mge_3d[k0:, 0, :].sum(axis=1)  # theta=0 polar cap (0-11 deg)
    mod_pol = mod_3d[k0:, 0, :, :].sum(axis=1)
    pol_rel = (mod_pol - obs_pol[:, None]) / np.maximum(obs_pol[:, None], 1e-30)

    # Energy-shell DF smoothness (using orbit shell assignment from nE)
    nE = int(cfg.settings.orblib_settings["nE"])
    # Each orbit bundle belongs to one of nE energy shells (2 tube + 1 box family)
    # Compute mean radius <r> of each orbit from dens_4d shell weights
    orb_sh_mass = dens_4d.sum(axis=(2, 3))  # (n_orbs, n_r)
    orb_r_mean = (orb_sh_mass @ sh_r_hi) / np.maximum(orb_sh_mass.sum(axis=1), 1e-30)

    # --- 2. STREAM ALL 5 KINEMATIC SETS ONCE ---
    # Load observed data & CSR star matrices where present
    obs_values = []
    for k in stars.kinematic_data:
        obs_values.append(k.get_observed_values_and_uncertainties(ws.settings))

    # Preload star CSR files
    star_meta = {}
    for kname, npz_name, prefix in [
        ("hst_pm", "hst_veldist_pm_2dhist.npz", "PM_star_"),
        ("gaia_pm", "gaia_veldist_pm_2dhist.npz", "PM_star_"),
        ("veldist", "veldist_kinematics_stars.npz", "LOS_star_"),
    ]:
        zp = input_dir / npz_name
        if zp.exists():
            z = np.load(zp)
            if f"{prefix}indptr" in z.files:
                ap_id = np.asarray(z[f"{prefix}aperture"], dtype=np.int64)
                n_ap_s = int(ap_id.max()) + 1
                cnt = np.bincount(ap_id, minlength=n_ap_s)
                ap_ptr = np.zeros(n_ap_s + 1, dtype=np.int64)
                np.cumsum(cnt, out=ap_ptr[1:])
                star_meta[kname] = {
                    "indptr": np.asarray(z[f"{prefix}indptr"], dtype=np.int64),
                    "cell": np.asarray(z[f"{prefix}cell"], dtype=np.int64),
                    "mass": np.asarray(z[f"{prefix}mass"], dtype=np.float32),
                    "ap_ptr": ap_ptr,
                    "n_stars": cnt,
                }
            if kname in ("hst_pm", "gaia_pm"):
                star_meta[kname]["vxrange"] = float(np.asarray(z["vxrange"]).ravel()[0])
                star_meta[kname]["vyrange"] = float(np.asarray(z["vyrange"]).ravel()[0])
                star_meta[kname]["xbin"] = np.asarray(z["xbin"], dtype=np.float64)
                star_meta[kname]["ybin"] = np.asarray(z["ybin"], dtype=np.float64)
                star_meta[kname]["PM_2dhist"] = np.asarray(z["PM_2dhist"], dtype=np.float64)
                star_meta[kname]["PM_2dhist_sigma"] = np.asarray(z["PM_2dhist_sigma"], dtype=np.float64)

    lvm_tbl = Table.read(input_dir / "lvm_kins.ecsv")
    lvm_nstars = np.asarray(lvm_tbl["Nstars"], dtype=np.float64)
    lvm_dv_raw = np.asarray(lvm_tbl["dv"], dtype=np.float64)
    lvm_dv_cal = np.sqrt(lvm_dv_raw**2 + (LVM_SHOT_SIG1**2) / np.maximum(lvm_nstars, 1.0))

    per_ds = {k.name: {} for k in stars.kinematic_data}
    idx_ap_start = 0
    gap = int(cfg.settings.weight_solver_settings.get("gram_aperture_group", 128))

    for si, kins in enumerate(stars.kinematic_data):
        kname = kins.name
        n_ap = kins.n_spatial_bins
        prj_obs = np.asarray(ws.projected_masses[idx_ap_start : idx_ap_start + n_ap], dtype=np.float64)
        idx_ap_start += n_ap

        obs_full, err_full = obs_values[si]
        n_cons_ap = obs_full.shape[1]
        is_pm2d = isinstance(kins, dyn.kinematics.ProperMotions)

        mod_prj = np.zeros((n_ap, n_var), dtype=np.float64)
        mod_obs = np.zeros((n_ap, n_cons_ap, n_var), dtype=np.float64)
        # For 2D PMs, also store raw velocity histograms (n_ap, kx, ky, n_var) for moments & exact NLL
        if is_pm2d:
            kx, ky = int(kins.hist_bins[0]), int(kins.hist_bins[1])
            mod_h2d = np.zeros((n_ap, kx, ky, n_var), dtype=np.float64)
        else:
            mod_h2d = None

        if is_pm2d and n_ap > gap:
            with getattr(orblib, "hold_decompressed", contextlib.nullcontext)():
                for g0 in range(0, n_ap, gap):
                    g1 = min(g0 + gap, n_ap)
                    orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                    ghist = orblib.vel_histograms[si]
                    # ghist.y shape: (n_orbs, kx, ky, g1-g0)
                    prj_blk = np.asarray(np.sum(ghist.y, axis=(1, 2)), dtype=np.float64).T  # (g1-g0, n_orbs)
                    mod_prj[g0:g1] = prj_blk @ W
                    _, _, orb_kins = ws._prepare_kinematic_block(
                        kins, ghist, (obs_full[g0:g1], err_full[g0:g1]), prj_obs[g0:g1], ap0=g0
                    )
                    # orb_kins shape: (n_orbs, g1-g0, kx, ky) or (n_orbs, g1-g0, n_cons_ap)
                    ok_flat = orb_kins.reshape(n_orbs, g1 - g0, n_cons_ap)
                    pred = np.tensordot(ok_flat, W, axes=([0], [0]))  # (g1-g0, n_cons_ap, n_var)
                    mod_obs[g0:g1] = pred
                    mod_h2d[g0:g1] = pred.reshape(g1 - g0, kx, ky, n_var)
                    orblib.vel_histograms[si] = None
                    del orb_kins, ok_flat, ghist, prj_blk
        else:
            if si > 0:
                orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32)
            ghist = orblib.vel_histograms[si]
            prj_blk = np.asarray(orblib.projected_masses[si], dtype=np.float64).T  # (n_ap, n_orbs)
            mod_prj[:] = prj_blk @ W
            _, _, orb_kins = ws._prepare_kinematic_block(kins, ghist, (obs_full, err_full), prj_obs, ap0=0)
            ok_flat = orb_kins.reshape(n_orbs, n_ap, n_cons_ap)
            pred = np.tensordot(ok_flat, W, axes=([0], [0]))  # (n_ap, n_cons_ap, n_var)
            mod_obs[:] = pred
            if is_pm2d:
                mod_h2d[:] = pred.reshape(n_ap, kx, ky, n_var)
            if si > 0:
                orblib.vel_histograms[si] = None
            del orb_kins, ok_flat

        # Compute unweighted diagonal chi2 (exact DYNAMITE convention: obs & err scaled by prj_obs)
        obs_scaled = (obs_full.T * prj_obs).T[:, :, None]  # (n_ap, n_cons_ap, 1)
        err_scaled = (err_full.T * prj_obs).T[:, :, None]
        res = np.zeros_like(mod_obs)
        np.divide(mod_obs - obs_scaled, err_scaled, out=res, where=err_scaled != 0)
        chi2_cell = res**2  # (n_ap, n_cons_ap, n_var)
        chi2_ap = chi2_cell.sum(axis=1)  # (n_ap, n_var)
        chi2_tot = chi2_ap.sum(axis=0)  # (n_var,)

        # True 2D projected SB errors (FIXED slicing!)
        sb_rel = (mod_prj - prj_obs[:, None]) / np.maximum(prj_obs[:, None], 1e-30)

        ds_out = {
            "n_ap": n_ap,
            "chi2_unw": chi2_tot.tolist(),
            "sb_rms_pct": (100.0 * np.sqrt(np.mean(sb_rel**2, axis=0))).tolist(),
            "sb_max_abs_pct": (100.0 * np.max(np.abs(sb_rel), axis=0)).tolist(),
        }

        # Detailed breakdowns for 2D PMs (floored cells, border cells, exact NLL, radial rings, moments)
        if is_pm2d and kname in star_meta:
            sm = star_meta[kname]
            rbin = np.hypot(sm["xbin"], sm["ybin"])
            # Floored mask & border mask
            emin_ap = np.min(np.where(err_full > 0, err_full, np.inf), axis=1, keepdims=True)
            floor_mask = (err_full > 0) & (err_full <= 1.01 * emin_ap)  # (n_ap, kx*ky)
            b2d = np.zeros((kx, ky), dtype=bool)
            b2d[0, :] = b2d[-1, :] = b2d[:, 0] = b2d[:, -1] = True
            border_mask = np.broadcast_to(b2d.ravel()[None, :], (n_ap, kx * ky))

            c_floor = (chi2_cell * floor_mask[:, :, None]).sum(axis=(0, 1))
            c_border = (chi2_cell * border_mask[:, :, None]).sum(axis=(0, 1))
            c_core = chi2_tot - c_floor
            ds_out["chi2_core"] = c_core.tolist()
            ds_out["chi2_floor"] = c_floor.tolist()
            ds_out["chi2_floor_frac"] = (c_floor / np.maximum(chi2_tot, 1e-12)).tolist()
            ds_out["chi2_border"] = c_border.tolist()
            ds_out["chi2_border_frac"] = (c_border / np.maximum(chi2_tot, 1e-12)).tolist()

            # Exact per-star -2 log L
            h_norm = np.maximum(mod_obs, 0.0)
            h_sum = np.maximum(h_norm.sum(axis=1, keepdims=True), 1e-30)
            h_norm = h_norm / h_sum
            m_ratio = mod_prj / np.maximum(prj_obs[:, None], 1e-30)
            nll_sh, nll_ex = _exact_star_nll_csr(
                sm["indptr"], sm["cell"], sm["mass"], sm["ap_ptr"], h_norm, m_ratio
            )
            ds_out["nll_exact_shape"] = nll_sh.sum(axis=0).tolist()
            ds_out["nll_exact_ext"] = nll_ex.sum(axis=0).tolist()

            # Radial ring breakdowns & kinematics
            if kname == "hst_pm":
                rings = [(0, 15), (15, 30), (30, 50), (50, 100), (100, 200), (200, 320)]
            else:
                rings = [(350, 700), (700, 1100), (1100, 1500), (1500, 2100)]

            # Data moments
            d_sr, d_st, d_s2d, d_vr = _pm_moments_rt(
                sm["PM_2dhist"], sm["vxrange"], sm["vyrange"], sm["xbin"], sm["ybin"]
            )
            ring_out = []
            for r0, r1 in rings:
                rm = (rbin >= r0) & (rbin < r1)
                if not np.any(rm):
                    continue
                row = {
                    "r": [r0, r1],
                    "n_ap": int(rm.sum()),
                    "chi2_unw": chi2_ap[rm].sum(axis=0).tolist(),
                    "nll_shape": nll_sh[rm].sum(axis=0).tolist(),
                    "nll_ext": nll_ex[rm].sum(axis=0).tolist(),
                    "data_sigR": float(np.median(d_sr[rm])),
                    "data_sigT": float(np.median(d_st[rm])),
                    "data_sig2D": float(np.median(d_s2d[rm])),
                    "data_aniso": float(np.median(d_st[rm]) / np.median(d_sr[rm])),
                    "mod_sigR": [],
                    "mod_sigT": [],
                    "mod_sig2D": [],
                    "mod_aniso": [],
                    "mod_med_vR": [],
                }
                for vi in range(n_var):
                    m_sr, m_st, m_s2d, m_vr = _pm_moments_rt(
                        mod_h2d[rm, :, :, vi], sm["vxrange"], sm["vyrange"], sm["xbin"][rm], sm["ybin"][rm]
                    )
                    row["mod_sigR"].append(float(np.median(m_sr)))
                    row["mod_sigT"].append(float(np.median(m_st)))
                    row["mod_sig2D"].append(float(np.median(m_s2d)))
                    row["mod_aniso"].append(float(np.median(m_st) / np.median(m_sr)))
                    row["mod_med_vR"].append(float(np.median(m_vr)))
                ring_out.append(row)
            ds_out["rings"] = ring_out

        # 1D MUSE exact NLL
        if kname == "veldist" and "veldist" in star_meta:
            sm = star_meta["veldist"]
            h_norm = np.maximum(mod_obs, 0.0)
            h_norm = h_norm / np.maximum(h_norm.sum(axis=1, keepdims=True), 1e-30)
            m_ratio = mod_prj / np.maximum(prj_obs[:, None], 1e-30)
            nll_sh, nll_ex = _exact_star_nll_csr(
                sm["indptr"], sm["cell"], sm["mass"], sm["ap_ptr"], h_norm, m_ratio
            )
            ds_out["nll_exact_shape"] = nll_sh.sum(axis=0).tolist()
            ds_out["nll_exact_ext"] = nll_ex.sum(axis=0).tolist()

        # LVM calibrated chi2 stratified by Nstars (column 0 of obs_full is v; col 1 is sigma w/ dsig=100)
        if kname == "lvm":
            # In GaussHermite, obs_scaled[:, 0] is prj_obs * v_obs; err_scaled[:, 0] is prj_obs * dv_raw
            # Re-scale residuals for col 0 (v) using lvm_dv_cal
            scale_ratio = (lvm_dv_raw / lvm_dv_cal)[:, None]  # (n_ap, 1)
            chi2_v_raw = chi2_cell[:, 0, :]  # (n_ap, n_var)
            chi2_v_cal = chi2_v_raw * (scale_ratio**2)
            ds_out["chi2_v_raw_per_pt"] = (chi2_v_raw.sum(axis=0) / n_ap).tolist()
            ds_out["chi2_v_cal_tot"] = chi2_v_cal.sum(axis=0).tolist()
            ds_out["chi2_v_cal_per_pt"] = (chi2_v_cal.sum(axis=0) / n_ap).tolist()
            strata = []
            for lo, hi in [(1, 2), (2, 5), (5, 15), (15, 50), (50, 1000)]:
                sm_l = (lvm_nstars >= lo) & (lvm_nstars < hi)
                if np.any(sm_l):
                    strata.append({
                        "nstars": [lo, hi],
                        "n_ap": int(sm_l.sum()),
                        "raw_per_pt": (chi2_v_raw[sm_l].mean(axis=0)).tolist(),
                        "cal_per_pt": (chi2_v_cal[sm_l].mean(axis=0)).tolist(),
                    })
            ds_out["nstars_strata"] = strata

        per_ds[kname] = ds_out

    # --- 3. SUMMARIZE MASS & DF PER VARIANT ---
    df_out = []
    for vi, vname in enumerate(names):
        w = W[:, vi]
        nz = w > 1e-12
        neff_all = float(w.sum() ** 2 / max(float(np.sum(w**2)), 1e-30))
        rad_df = {}
        for lab, r0, r1 in [("lt20", 0, 20), ("20_60", 20, 60), ("60_300", 60, 300), ("gt300", 300, 1e9)]:
            rm = (orb_r_mean >= r0) & (orb_r_mean < r1)
            ws_sub = w[rm]
            s_w = float(ws_sub.sum())
            rad_df[lab] = {
                "n_orbs": int(rm.sum()),
                "nnz": int((ws_sub > 1e-12).sum()),
                "weight_sum": s_w,
                "neff": float(s_w**2 / max(float(np.sum(ws_sub**2)), 1e-30)) if s_w > 0 else 0.0,
            }
        df_out.append({
            "variant": vname,
            "nnz": int(nz.sum()),
            "nnz_pct": float(100.0 * nz.mean()),
            "neff": neff_all,
            "sum_w2": float(np.sum(w**2)),
            "radial": rad_df,
            "sh40_core_max_pct": float(100.0 * np.max(np.abs(sh_rel[:k0, vi]))),
            "sh40_outer_max_pct": float(100.0 * np.max(np.abs(sh_rel[k0:, vi]))),
            "sh40_rms_pct": float(100.0 * np.sqrt(np.mean(sh_rel[:, vi] ** 2))),
            "polar_cap_max_pct": float(100.0 * np.max(np.abs(pol_rel[:, vi]))),
            "polar_cap_rms_pct": float(100.0 * np.sqrt(np.mean(pol_rel[:, vi] ** 2))),
        })

    elapsed = time.perf_counter() - t0
    return {
        "model": rel_dir,
        "n_orbs": n_orbs,
        "variants": names,
        "elapsed_s": round(elapsed, 2),
        "datasets": per_ds,
        "mass_and_df": df_out,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--model-dirs", type=Path, nargs="+", required=True)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    cfg = dyn.config_reader.Configuration(
        str(args.config), reset_logging=False, reset_existing_output=False
    )
    all_res = {}
    for mdir in args.model_dirs:
        wfile = mdir / "orbit_weights.ecsv"
        if not wfile.exists():
            # Fallback to nnls_weights
            cands = list(mdir.glob("*weights*.ecsv"))
            if not cands:
                raise FileNotFoundError(f"No weights ecsv in {mdir}")
            wfile = cands[0]
        wt = Table.read(wfile)
        w = np.asarray(wt["weights"], dtype=np.float64)
        key = mdir.parent.name
        all_res[key] = score_weight_vectors(args.config, mdir, {"saved": w}, cfg=cfg)

    # Print crisp baseline comparison if 2 models present
    print("\n=== STAGE 0 BASELINE SCORECARD SUMMARY ===")
    for k, r in all_res.items():
        m = r["mass_and_df"][0]
        ds = r["datasets"]
        print(
            f"\n[{k}] elapsed={r['elapsed_s']}s | nnz={m['nnz']}/{r['n_orbs']} ({m['nnz_pct']:.1f}%), N_eff={m['neff']:.0f}"
        )
        print(
            f"  3D mass: sh40 core_max={m['sh40_core_max_pct']:.2f}%, outer_max={m['sh40_outer_max_pct']:.2f}%, "
            f"polar_cap_max={m['polar_cap_max_pct']:.2f}%"
        )
        for dname in ["hst_pm", "gaia_pm", "veldist", "lvm", "rvs"]:
            d = ds[dname]
            extra = ""
            if "chi2_floor_frac" in d:
                extra += f" | floor={100*d['chi2_floor_frac'][0]:.1f}%, border={100*d['chi2_border_frac'][0]:.1f}%"
            if "nll_exact_shape" in d:
                extra += f" | NLL_sh={d['nll_exact_shape'][0]:.1f}, NLL_ext={d['nll_exact_ext'][0]:.1f}"
            if "chi2_v_cal_per_pt" in d:
                extra += f" | LVM raw/pt={d['chi2_v_raw_per_pt'][0]:.2f}, cal/pt={d['chi2_v_cal_per_pt'][0]:.2f}"
            print(
                f"  {dname:8s}: chi2_unw={d['chi2_unw'][0]:10.1f} | SB rms={d['sb_rms_pct'][0]:.2f}% (max {d['sb_max_abs_pct'][0]:.2f}%){extra}"
            )

    if len(all_res) == 2:
        k0, k1 = list(all_res.keys())
        d0, d1 = all_res[k0]["datasets"], all_res[k1]["datasets"]
        print(f"\n=== IMBH SIGNAL: {k0} (M_BH=100) minus {k1} (M_BH=20k) ===")
        for dname in ["hst_pm", "gaia_pm", "veldist", "lvm", "rvs"]:
            dc = d0[dname]["chi2_unw"][0] - d1[dname]["chi2_unw"][0]
            line = f"  {dname:8s}: Delta chi2_unw = {dc:+10.1f}"
            if "nll_exact_shape" in d0[dname]:
                dn_sh = d0[dname]["nll_exact_shape"][0] - d1[dname]["nll_exact_shape"][0]
                dn_ex = d0[dname]["nll_exact_ext"][0] - d1[dname]["nll_exact_ext"][0]
                line += f" | Delta NLL_exact(shape) = {dn_sh:+8.1f} | Delta NLL_exact(ext) = {dn_ex:+8.1f}"
                if abs(dn_sh) > 1e-3:
                    line += f" | ratio(diag/exact_sh) = {dc / dn_sh:6.1f}x"
            print(line)
        # HST rings
        print("  HST PM radial rings (bench_00 - bench_01):")
        for r0, r1 in zip(d0["hst_pm"]["rings"], d1["hst_pm"]["rings"]):
            dc = r0["chi2_unw"][0] - r1["chi2_unw"][0]
            dn = r0["nll_shape"][0] - r1["nll_shape"][0]
            print(f"    R={r0['r']} (n={r0['n_ap']:3d}): Delta chi2_unw={dc:+9.1f} | Delta NLL_sh={dn:+7.1f} | ratio={dc/dn if abs(dn)>1e-3 else np.nan:5.1f}x")

    args.out_json.write_text(json.dumps(all_res, indent=2))
    print(f"\nWrote {args.out_json}")


if __name__ == "__main__":
    main()
