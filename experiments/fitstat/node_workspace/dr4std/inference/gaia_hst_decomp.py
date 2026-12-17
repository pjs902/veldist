#!/usr/bin/env python3
"""Decompose the Gaia PM (and HST PM) diagonal-chi2 vs exact per-star -2lnL anomaly across the 6 kappa models.

Purpose (Task 3, report 21):
  Diagnose why Gaia PM diagonal chi2 spans 49.3k-61.9k across the 6 production kappa models while
  exact per-star -2lnL ('nll_exact_shape') spans only 529 with the opposite trend, and run the same
  decomposition on HST PM (89% of chi2). Checks:
    1. Indexing / transpose / normalisation sanity check between CSR PM_star_* and PM_2dhist.
    2. SB-mismatch leak: raw chi2_unw (unnormalised mod_obs) vs shape-only chi2_diag_norm (mod_obs
       rescaled to match prj_obs in each aperture) vs exact nll_shape and nll_ext.
    3. Error-model check: compare veldist PM_2dhist_sigma against multinomial/Poisson variance
       h_obs*(1-h_obs)/N_a; compute chi2_poisson using Poisson cell variance.
    4. Cell-class breakdown: core (h>=1e-3), mid/wing (1e-4<=h<1e-3), tail (h<1e-4), floored cells
       (e<=1.01*e_min), border ring, zero-star cells (CSR star mass == 0) vs star-populated cells.
    5. Radial profile: R < 350", 350-700", 700-1000", 1000-1500", 1500-2000", >2000" (and per-aperture
       table for all 69 Gaia bins) plus top-10 apertures and top-15 cells driving the +12.6k
       (004_004 - 016_010) and +9.9k (007_001 - 016_010) Gaia differences.

Inputs : grid config_turbo_v3.yaml and the 6 saved production models (orbit_weights.ecsv).
Outputs: --out-json (full structured decomposition + per-aperture Gaia arrays).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

W_ROOT = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
if str(W_ROOT / "dynamite-v2") not in sys.path:
    sys.path.insert(0, str(W_ROOT / "dynamite-v2"))
if str(W_ROOT / "dr4std/ab_proto") not in sys.path:
    sys.path.insert(0, str(W_ROOT / "dr4std/ab_proto"))

import ab_scorecard as sc  # noqa: E402
import dynamite as dyn  # noqa: E402

DEFAULT_MODELS = [
    "orblib_012_002/ml02.91",
    "orblib_007_001/ml02.91",
    "orblib_013_010/ml02.88",
    "orblib_016_010/ml02.86",
    "orblib_005_004/ml02.82",
    "orblib_004_004/ml02.91",
]


def load_star_meta(npz_path: Path) -> dict[str, Any]:
    z = np.load(npz_path)
    ap_id = np.asarray(z["PM_star_aperture"], dtype=np.int64)
    xbin = np.asarray(z["xbin"], dtype=np.float64)
    ybin = np.asarray(z["ybin"], dtype=np.float64)
    n_ap = len(xbin)
    cnt = np.bincount(ap_id, minlength=n_ap)
    ap_ptr = np.zeros(n_ap + 1, dtype=np.int64)
    np.cumsum(cnt, out=ap_ptr[1:])
    h_raw = np.asarray(z["PM_2dhist"], dtype=np.float64)
    s_raw = np.asarray(z["PM_2dhist_sigma"], dtype=np.float64)
    kx, ky = h_raw.shape[1], h_raw.shape[2]
    indptr = np.asarray(z["PM_star_indptr"], dtype=np.int64)
    cell = np.asarray(z["PM_star_cell"], dtype=np.int64)
    mass = np.asarray(z["PM_star_mass"], dtype=np.float64)

    # Empirical star-mass histogram per aperture from CSR to check indexing & zero-star cells
    star_mass_cell = np.zeros((n_ap, kx * ky), dtype=np.float64)
    for a in range(n_ap):
        s0, s1 = int(ap_ptr[a]), int(ap_ptr[a + 1])
        if s1 > s0:
            i0, i1 = int(indptr[s0]), int(indptr[s1])
            np.add.at(star_mass_cell[a], cell[i0:i1], mass[i0:i1])

    # Sanity check: correlate empirical CSR cell mass against PM_2dhist (C-order vs transposed)
    h_flat = h_raw.reshape(n_ap, kx * ky)
    h_flat_T = np.transpose(h_raw, (0, 2, 1)).reshape(n_ap, kx * ky)
    emp_norm = star_mass_cell / np.maximum(star_mass_cell.sum(axis=1, keepdims=True), 1e-30)
    h_norm = h_flat / np.maximum(h_flat.sum(axis=1, keepdims=True), 1e-30)
    h_norm_T = h_flat_T / np.maximum(h_flat_T.sum(axis=1, keepdims=True), 1e-30)
    corr_c = float(np.corrcoef(emp_norm.ravel(), h_norm.ravel())[0, 1])
    corr_t = float(np.corrcoef(emp_norm.ravel(), h_norm_T.ravel())[0, 1])

    h_lap = np.asarray(z["PM_lap_h0"], dtype=np.float64).reshape(n_ap, kx * ky) if "PM_lap_h0" in z.files else None
    corr_lap = float(np.corrcoef(emp_norm.ravel(), h_lap.ravel())[0, 1]) if h_lap is not None else np.nan

    return {
        "n_ap": n_ap,
        "kx": kx,
        "ky": ky,
        "rbin": np.hypot(xbin, ybin),
        "xbin": xbin,
        "ybin": ybin,
        "vxrange": float(np.asarray(z["vxrange"]).ravel()[0]),
        "vyrange": float(np.asarray(z["vyrange"]).ravel()[0]),
        "n_stars": cnt,
        "nstarbin": np.asarray(z["nstarbin"], dtype=np.float64),
        "indptr": indptr,
        "cell": cell,
        "mass": mass.astype(np.float32),
        "ap_ptr": ap_ptr,
        "star_mass_cell": star_mass_cell,
        "h_raw": h_raw,
        "s_raw": s_raw,
        "corr_csr_vs_hist_C": corr_c,
        "corr_csr_vs_hist_T": corr_t,
        "corr_csr_vs_lap_h0": corr_lap,
        "h_lap": h_lap,
    }


def eval_pm_model(cfg, model_dir: Path, sm_map: dict[str, dict[str, Any]], datasets: list[str]) -> dict[str, Any]:
    """Compute full per-aperture and per-cell arrays for one saved model on requested PM datasets."""
    mdir = model_dir.resolve()
    rel = f"{mdir.parent.name}/{mdir.name}/"
    am = cfg.all_models.table
    idx = [i for i in range(len(am)) if str(am["directory"][i]).strip().rstrip("/") == rel.rstrip("/")][0]
    model = cfg.all_models.get_model_from_row(idx)
    orblib = model.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=cfg, model=model)
    ws.settings["dataset_weights"] = None
    ws.dataset_weights = {}

    w = np.asarray(Table.read(mdir / "orbit_weights.ecsv")["weights"], dtype=np.float64)
    n_orbs = w.size
    # Initialize orblib metadata (n_orbs, etc.) before skip_density=True streaming reads
    orblib.read_vel_histograms(kin_sets=[0], skip_density=False, dtype=np.float32)
    orblib.vel_histograms[0] = None
    stars = cfg.system.get_unique_triaxial_visible_component()
    obs_values = [k.get_observed_values_and_uncertainties(ws.settings) for k in stars.kinematic_data]
    gap = int(cfg.settings.weight_solver_settings.get("gram_aperture_group", 128))

    out = {}
    idx_ap = 0
    for si, kins in enumerate(stars.kinematic_data):
        kname = kins.name
        n_ap = kins.n_spatial_bins
        prj_obs = np.asarray(ws.projected_masses[idx_ap : idx_ap + n_ap], dtype=np.float64)
        idx_ap += n_ap
        if kname not in datasets:
            continue

        obs_full, err_full = obs_values[si]  # normalised PM_2dhist and PM_2dhist_sigma, shape (n_ap, kx*ky)
        sm = sm_map[kname]
        kx, ky = sm["kx"], sm["ky"]
        n_cells = kx * ky
        mod_prj = np.zeros(n_ap, dtype=np.float64)
        mod_obs = np.zeros((n_ap, n_cells), dtype=np.float64)

        if n_ap > gap:
            with getattr(orblib, "hold_decompressed", contextlib.nullcontext)():
                for g0 in range(0, n_ap, gap):
                    g1 = min(g0 + gap, n_ap)
                    orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                    ghist = orblib.vel_histograms[si]
                    prj_blk = np.asarray(np.sum(ghist.y, axis=(1, 2)), dtype=np.float64).T
                    mod_prj[g0:g1] = prj_blk @ w
                    _, _, orb_kins = ws._prepare_kinematic_block(
                        kins, ghist, (obs_full[g0:g1], err_full[g0:g1]), prj_obs[g0:g1], ap0=g0
                    )
                    mod_obs[g0:g1] = np.tensordot(orb_kins.reshape(n_orbs, g1 - g0, n_cells), w, axes=([0], [0]))
                    orblib.vel_histograms[si] = None
                    del orb_kins, ghist, prj_blk
        else:
            orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32)
            ghist = orblib.vel_histograms[si]
            prj_blk = np.asarray(orblib.projected_masses[si], dtype=np.float64).T
            mod_prj[:] = prj_blk @ w
            _, _, orb_kins = ws._prepare_kinematic_block(kins, ghist, (obs_full, err_full), prj_obs, ap0=0)
            mod_obs[:] = np.tensordot(orb_kins.reshape(n_orbs, n_ap, n_cells), w, axes=([0], [0]))
            orblib.vel_histograms[si] = None
            del orb_kins, ghist

        # 1. Exact DYNAMITE chi2_unw (unnormalised mod_obs vs prj_obs * obs_full)
        obs_sc = obs_full * prj_obs[:, None]
        err_sc = err_full * prj_obs[:, None]
        res_raw = np.divide(mod_obs - obs_sc, err_sc, out=np.zeros_like(mod_obs), where=err_sc != 0)
        chi2_cell = res_raw**2

        # 2. Shape-only diagonal chi2 (mod_obs normalised per aperture to sum = 1, removing SB mismatch)
        h_mod = np.maximum(mod_obs, 0.0)
        h_mod_sum = np.maximum(h_mod.sum(axis=1, keepdims=True), 1e-30)
        h_mod_norm = h_mod / h_mod_sum
        res_norm = np.divide(h_mod_norm - obs_full, err_full, out=np.zeros_like(obs_full), where=err_full != 0)
        chi2_norm_cell = res_norm**2

        # 3. Multinomial/Poisson-error diagonal chi2 (sigma_P = sqrt(max(h_obs, 1/N)/N), testing error model)
        n_s = np.maximum(sm["n_stars"].astype(np.float64), 1.0)[:, None]
        err_pois = np.sqrt(np.maximum(obs_full, 1.0 / n_s) / n_s)
        chi2_pois_cell = ((h_mod_norm - obs_full) / err_pois) ** 2
        # Also Pearson chi2 with model variance (exact 2nd-order match to multinomial NLL: N * sum (h_mod - h_obs)^2 / h_mod)
        chi2_pearson_cell = n_s * ((h_mod_norm - obs_full) ** 2) / np.maximum(h_mod_norm, 1.0 / n_s)

        # 4. Exact per-star -2 ln L (shape and extended)
        m_ratio = mod_prj / np.maximum(prj_obs, 1e-30)
        nll_sh, nll_ex = sc._exact_star_nll_csr(
            sm["indptr"], sm["cell"], sm["mass"], sm["ap_ptr"],
            h_mod_norm[:, :, None], m_ratio[:, None],
        )
        nll_sh = nll_sh[:, 0]
        nll_ex = nll_ex[:, 0]

        # Cell masks
        emin_ap = np.min(np.where(err_full > 0, err_full, np.inf), axis=1, keepdims=True)
        floor_mask = (err_full > 0) & (err_full <= 1.01 * emin_ap)
        zero_star = sm["star_mass_cell"] == 0.0
        b2d = np.zeros((kx, ky), dtype=bool)
        b2d[0, :] = b2d[-1, :] = b2d[:, 0] = b2d[:, -1] = True
        border_mask = np.broadcast_to(b2d.ravel()[None, :], (n_ap, n_cells))
        peak_mask = obs_full >= 5e-3
        core_mask = (obs_full >= 1e-3) & (obs_full < 5e-3)
        wing_mask = (obs_full >= 1e-4) & (obs_full < 1e-3)
        tail_mask = obs_full < 1e-4

        # Over-weighting ratio per cell: (sigma_pois / err_full)^2 = (h_obs / N) / err_full^2
        # Wait: exact inverse-variance ratio relative to multinomial variance (h_obs / N)
        out[kname] = {
            "chi2_cell": chi2_cell,
            "chi2_norm_cell": chi2_norm_cell,
            "chi2_pois_cell": chi2_pois_cell,
            "chi2_pearson_cell": chi2_pearson_cell,
            "res_raw": res_raw,
            "h_mod_norm": h_mod_norm,
            "obs_full": obs_full,
            "err_full": err_full,
            "mod_prj": mod_prj,
            "prj_obs": prj_obs,
            "sb_rel": (mod_prj - prj_obs) / np.maximum(prj_obs, 1e-30),
            "nll_sh": nll_sh,
            "nll_ex": nll_ex,
            "masks": {
                "floor": floor_mask,
                "nonfloor": ~floor_mask,
                "zero_star": zero_star,
                "has_star": ~zero_star,
                "border": border_mask,
                "peak_ge5e3": peak_mask,
                "core_1e3_5e3": core_mask,
                "wing_1e4_1e3": wing_mask,
                "tail_lt1e4": tail_mask,
            },
        }
    return out


def summarize_dataset(kname: str, per_model: dict[str, dict[str, Any]], sm: dict[str, Any]) -> dict[str, Any]:
    rbin = sm["rbin"]
    models = list(per_model.keys())
    if kname == "gaia_pm":
        rad_bins = [(0, 350), (350, 700), (700, 1000), (1000, 1500), (1500, 2000), (2000, 4000)]
    else:
        rad_bins = [(0, 30), (30, 100), (100, 200), (200, 400)]

    summary: dict[str, Any] = {
        "sanity": {
            "n_ap": sm["n_ap"],
            "grid": [sm["kx"], sm["ky"]],
            "r_min_arcsec": float(rbin.min()),
            "r_max_arcsec": float(rbin.max()),
            "n_stars_total": int(sm["n_stars"].sum()),
            "corr_csr_vs_hist_C": sm["corr_csr_vs_hist_C"],
            "corr_csr_vs_hist_T": sm["corr_csr_vs_hist_T"],
            "corr_csr_vs_lap_h0": sm["corr_csr_vs_lap_h0"],
        },
        "models": {},
        "radial": {},
        "pairwise_diffs": {},
    }

    for m in models:
        d = per_model[m][kname]
        c_tot = float(d["chi2_cell"].sum())
        cn_tot = float(d["chi2_norm_cell"].sum())
        cp_tot = float(d["chi2_pois_cell"].sum())
        cpr_tot = float(d["chi2_pearson_cell"].sum())
        nll_sh = float(d["nll_sh"].sum())
        nll_ex = float(d["nll_ex"].sum())
        by_mask = {mk: float((d["chi2_cell"] * mv).sum()) for mk, mv in d["masks"].items()}
        by_mask_norm = {mk: float((d["chi2_norm_cell"] * mv).sum()) for mk, mv in d["masks"].items()}
        # Variance inflation factor in each class: med(N*err^2/h)
        n_s = np.maximum(sm["n_stars"].astype(np.float64), 1.0)[:, None]
        vrat = (n_s * (d["err_full"] ** 2)) / np.maximum(d["obs_full"], 1e-30)
        summary["models"][m] = {
            "chi2_unw": c_tot,
            "chi2_diag_norm": cn_tot,
            "chi2_sb_leak": c_tot - cn_tot,
            "chi2_pois": cp_tot,
            "chi2_pearson": cpr_tot,
            "nll_exact_shape": nll_sh,
            "nll_exact_ext": nll_ex,
            "sb_rms_pct": float(100.0 * np.sqrt(np.mean(d["sb_rel"] ** 2))),
            "sb_max_abs_pct": float(100.0 * np.max(np.abs(d["sb_rel"]))),
            "by_mask": by_mask,
            "by_mask_norm": by_mask_norm,
            "med_N_err2_over_h": {
                mk: float(np.median(vrat[mv])) if np.any(mv) else None for mk, mv in d["masks"].items()
            },
        }

        rad_rows = []
        for r0, r1 in rad_bins:
            rm = (rbin >= r0) & (rbin < r1)
            if not np.any(rm):
                continue
            rad_rows.append({
                "r": [r0, r1],
                "n_ap": int(rm.sum()),
                "n_stars": int(sm["n_stars"][rm].sum()),
                "chi2_unw": float(d["chi2_cell"][rm].sum()),
                "chi2_diag_norm": float(d["chi2_norm_cell"][rm].sum()),
                "chi2_pois": float(d["chi2_pois_cell"][rm].sum()),
                "chi2_pearson": float(d["chi2_pearson_cell"][rm].sum()),
                "nll_shape": float(d["nll_sh"][rm].sum()),
                "nll_ext": float(d["nll_ex"][rm].sum()),
                "sb_rms_pct": float(100.0 * np.sqrt(np.mean(d["sb_rel"][rm] ** 2))),
                "chi2_wing": float((d["chi2_cell"][rm] * d["masks"]["wing_1e4_1e3"][rm]).sum()),
                "chi2_core_peak": float((d["chi2_cell"][rm] * (d["masks"]["peak_ge5e3"][rm] | d["masks"]["core_1e3_5e3"][rm])).sum()),
                "chi2_tail": float((d["chi2_cell"][rm] * d["masks"]["tail_lt1e4"][rm]).sum()),
                "chi2_floor": float((d["chi2_cell"][rm] * d["masks"]["floor"][rm]).sum()),
                "chi2_zero_star": float((d["chi2_cell"][rm] * d["masks"]["zero_star"][rm]).sum()),
            })
        summary["radial"][m] = rad_rows

    # Key pairwise contrasts
    pairs = [("orblib_004_004", "orblib_016_010"), ("orblib_007_001", "orblib_016_010"), ("orblib_012_002", "orblib_016_010")]
    for ma, mb in pairs:
        if ma not in per_model or mb not in per_model:
            continue
        da, db = per_model[ma][kname], per_model[mb][kname]
        dc_cell = da["chi2_cell"] - db["chi2_cell"]
        dcn_cell = da["chi2_norm_cell"] - db["chi2_norm_cell"]
        dc_ap = dc_cell.sum(axis=1)
        dcn_ap = dcn_cell.sum(axis=1)
        dn_ap = da["nll_sh"] - db["nll_sh"]
        dp_ap = (da["chi2_pois_cell"] - db["chi2_pois_cell"]).sum(axis=1)
        dpr_ap = (da["chi2_pearson_cell"] - db["chi2_pearson_cell"]).sum(axis=1)

        # Top-10 apertures by |Delta chi2_unw|
        top_ap_idx = np.argsort(np.abs(dc_ap))[::-1][:10]
        top_aps = []
        for a in top_ap_idx:
            top_aps.append({
                "ap": int(a),
                "r_arcsec": round(float(rbin[a]), 1),
                "n_stars": int(sm["n_stars"][a]),
                "d_chi2_unw": round(float(dc_ap[a]), 1),
                "d_chi2_norm": round(float(dcn_ap[a]), 1),
                "d_chi2_pois": round(float(dp_ap[a]), 1),
                "d_chi2_pearson": round(float(dpr_ap[a]), 1),
                "d_nll_shape": round(float(dn_ap[a]), 2),
                "sb_rel_a_pct": round(float(100 * da["sb_rel"][a]), 2),
                "sb_rel_b_pct": round(float(100 * db["sb_rel"][a]), 2),
                "chi2_a": round(float(da["chi2_cell"][a].sum()), 1),
                "chi2_b": round(float(db["chi2_cell"][a].sum()), 1),
            })

        # Top-15 individual cells by |Delta chi2_unw|
        flat_idx = np.argsort(np.abs(dc_cell.ravel()))[::-1][:15]
        kx, ky = sm["kx"], sm["ky"]
        vx_c = np.linspace(-sm["vxrange"], sm["vxrange"], kx + 1)
        vx_c = 0.5 * (vx_c[:-1] + vx_c[1:])
        vy_c = np.linspace(-sm["vyrange"], sm["vyrange"], ky + 1)
        vy_c = 0.5 * (vy_c[:-1] + vy_c[1:])
        top_cells = []
        for fi in flat_idx:
            a, c = divmod(int(fi), kx * ky)
            ix, iy = divmod(c, ky)
            top_cells.append({
                "ap": a,
                "r_arcsec": round(float(rbin[a]), 1),
                "n_stars": int(sm["n_stars"][a]),
                "ix": ix, "iy": iy,
                "vx": round(float(vx_c[ix]), 1), "vy": round(float(vy_c[iy]), 1),
                "h_obs": float(da["obs_full"][a, c]),
                "err": float(da["err_full"][a, c]),
                "h_mod_a": float(da["h_mod_norm"][a, c]),
                "h_mod_b": float(db["h_mod_norm"][a, c]),
                "star_mass": float(sm["star_mass_cell"][a, c]),
                "is_floor": bool(da["masks"]["floor"][a, c]),
                "d_chi2_unw": round(float(dc_cell[a, c]), 1),
                "d_chi2_norm": round(float(dcn_cell[a, c]), 1),
                "chi2_a": round(float(da["chi2_cell"][a, c]), 1),
                "chi2_b": round(float(db["chi2_cell"][a, c]), 1),
                "N_err2_over_h": round(float(sm["n_stars"][a] * (da["err_full"][a, c] ** 2) / max(da["obs_full"][a, c], 1e-30)), 5),
            })

        # Radial diff summary
        rad_diff = []
        for r0, r1 in rad_bins:
            rm = (rbin >= r0) & (rbin < r1)
            if not np.any(rm):
                continue
            rad_diff.append({
                "r": [r0, r1],
                "n_ap": int(rm.sum()),
                "d_chi2_unw": round(float(dc_ap[rm].sum()), 1),
                "d_chi2_norm": round(float(dcn_ap[rm].sum()), 1),
                "d_chi2_pois": round(float(dp_ap[rm].sum()), 1),
                "d_chi2_pearson": round(float(dpr_ap[rm].sum()), 1),
                "d_nll_shape": round(float(dn_ap[rm].sum()), 1),
            })

        by_mask_diff = {mk: round(float((dc_cell * mv).sum()), 1) for mk, mv in da["masks"].items()}
        by_mask_norm_diff = {mk: round(float((dcn_cell * mv).sum()), 1) for mk, mv in da["masks"].items()}
        summary["pairwise_diffs"][f"{ma}_minus_{mb}"] = {
            "d_chi2_unw": round(float(dc_ap.sum()), 1),
            "d_chi2_norm": round(float(dcn_ap.sum()), 1),
            "d_chi2_sb_leak": round(float(dc_ap.sum() - dcn_ap.sum()), 1),
            "d_chi2_pois": round(float(dp_ap.sum()), 1),
            "d_chi2_pearson": round(float(dpr_ap.sum()), 1),
            "d_nll_shape": round(float(dn_ap.sum()), 1),
            "d_nll_ext": round(float((da["nll_ex"] - db["nll_ex"]).sum()), 1),
            "by_mask_diff": by_mask_diff,
            "by_mask_norm_diff": by_mask_norm_diff,
            "radial_diff": rad_diff,
            "top_apertures": top_aps,
            "top_cells": top_cells,
        }

    # For Gaia (only 69 apertures), also save full per-aperture table across all 6 models
    if kname == "gaia_pm":
        ap_table = []
        for a in range(sm["n_ap"]):
            row = {"ap": a, "r_arcsec": round(float(rbin[a]), 1), "n_stars": int(sm["n_stars"][a])}
            for m in models:
                d = per_model[m][kname]
                row[m] = {
                    "chi2": round(float(d["chi2_cell"][a].sum()), 1),
                    "chi2_norm": round(float(d["chi2_norm_cell"][a].sum()), 1),
                    "chi2_pois": round(float(d["chi2_pois_cell"][a].sum()), 1),
                    "nll_sh": round(float(d["nll_sh"][a]), 1),
                    "sb_rel_pct": round(float(100 * d["sb_rel"][a]), 2),
                }
            ap_table.append(row)
        summary["per_aperture"] = ap_table

    # Pairwise slope (kappa) across all 15 model pairs: diag_unw, diag_norm, pois, pearson vs nll_shape
    for metric in ("chi2_unw", "chi2_diag_norm", "chi2_pois", "chi2_pearson"):
        xs, ys = [], []
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                ma, mb = models[i], models[j]
                xs.append(summary["models"][ma]["nll_exact_shape"] - summary["models"][mb]["nll_exact_shape"])
                ys.append(summary["models"][ma][metric] - summary["models"][mb][metric])
        xs_a, ys_a = np.array(xs), np.array(ys)
        slope = float((xs_a @ ys_a) / max(float(xs_a @ xs_a), 1e-30))
        corr = float(np.corrcoef(xs_a, ys_a)[0, 1]) if np.std(xs_a) > 0 and np.std(ys_a) > 0 else np.nan
        summary.setdefault("kappa_slopes_vs_nll_shape", {})[metric] = {"slope": round(slope, 3), "corr": round(corr, 4)}

    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=W_ROOT / "dr4std/grid/config_turbo_v3.yaml")
    ap.add_argument("--models-root", type=Path, default=W_ROOT / "dr4std/grid/NGC5139_output/models")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--datasets", nargs="+", default=["gaia_pm", "hst_pm"])
    ap.add_argument("--out-json", type=Path, default=W_ROOT / "dr4std/inference/gaia_hst_decomp.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cfg = dyn.config_reader.Configuration(str(args.config), reset_logging=False, reset_existing_output=False)
    input_dir = Path(cfg.settings.io_settings["input_directory"])
    sm_map = {}
    for kname, fn in [("gaia_pm", "gaia_veldist_pm_2dhist.npz"), ("hst_pm", "hst_veldist_pm_2dhist.npz")]:
        if kname in args.datasets:
            sm_map[kname] = load_star_meta(input_dir / fn)
            print(
                f"[sanity {kname}] r=[{sm_map[kname]['rbin'].min():.1f}, {sm_map[kname]['rbin'].max():.1f}] "
                f"corr(CSR,hist_C)={sm_map[kname]['corr_csr_vs_hist_C']:.5f} "
                f"corr(CSR,hist_T)={sm_map[kname]['corr_csr_vs_hist_T']:.5f} "
                f"corr(CSR,lap_h0)={sm_map[kname]['corr_csr_vs_lap_h0']:.5f}",
                flush=True,
            )

    per_model = {}
    for mrel in args.models:
        mdir = args.models_root / mrel
        key = mdir.parent.name
        t1 = time.perf_counter()
        per_model[key] = eval_pm_model(cfg, mdir, sm_map, args.datasets)
        print(f"[eval] {key} done in {time.perf_counter()-t1:.1f}s", flush=True)

    result = {"elapsed_s": round(time.perf_counter() - t0, 1), "datasets": {}}
    for kname in args.datasets:
        result["datasets"][kname] = summarize_dataset(kname, per_model, sm_map[kname])
        s = result["datasets"][kname]
        print(f"\n=== {kname} KAPPA SLOPES vs nll_exact_shape (15 pairs) ===", flush=True)
        for met, vals in s["kappa_slopes_vs_nll_shape"].items():
            print(f"  {met:16s}: slope={vals['slope']:+8.3f}  corr={vals['corr']:+.4f}", flush=True)
        for pk, pv in s["pairwise_diffs"].items():
            print(f"\n--- {kname} {pk} ---", flush=True)
            print(
                f"  d_unw={pv['d_chi2_unw']:+.1f} | d_norm={pv['d_chi2_norm']:+.1f} (sb_leak={pv['d_chi2_sb_leak']:+.1f}) | "
                f"d_pois={pv['d_chi2_pois']:+.1f} | d_pearson={pv['d_chi2_pearson']:+.1f} | "
                f"d_nll_sh={pv['d_nll_shape']:+.1f} | d_nll_ex={pv['d_nll_ext']:+.1f}",
                flush=True,
            )
            print(f"  by_mask: {pv['by_mask_diff']}", flush=True)
            print(f"  radial:  {pv['radial_diff']}", flush=True)

    args.out_json.write_text(json.dumps(result, indent=1))
    print(f"\nWrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
