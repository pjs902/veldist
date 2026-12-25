#!/usr/bin/env python3
"""Causal proof test for principled Grid-v2 Fix 1A + Fix 1B (+ Fix 1C ADMM & Fix 3b Pareto).

Strictly READ-ONLY against existing compressed libraries ($W/dr4std/grid/ and
$W/dr4std/counterfactuals/batch_d5494/). Zero edits to $W/dynamite-turbo.

Implements the Adversarial Auditor's exact decoupled two-part fix:
  - Fix 1A (True Vasiliev 2013 Eq. 7 uniform-in-w ridge):
      P_jj += min(mu / col_norm_j^2, 10.0), minimizing ||A w - b||^2 + mu * sum(w_j^2)
      with ZERO G_jj / IMBH / HST-vs-Gaia bias!
  - Fix 1B (Exact 40-shell conservation + spherical-core collapse + shell-relative polar floor):
      * 40 explicit radial-shell sum rows: sigma_shell = 0.01 * M_shell (0.02 if M_shell < 1e-6)
      * Drop 6,800 noisy (theta, phi) needle cells for shells 0..16 (r < 16.7", where MGE q=0.9999)
      * Keep 9,200 3D angular cells for shells 17..39 (r >= 16.7") with shell-relative polar floor:
            sigma_i = sqrt((0.01 * m_i)^2 + (0.02 * M_shell / N_ang)^2)
  - Fix 1C (Explicit ADMM convergence verification & rho tuning):
      * Never suppresses ADMM convergence warnings; logs status, iters, r_pri, r_dual, rho, elapsed.
  - Self-consistency verification on EVERY solve:
      * Exact 40-shell mass ratio M_mod(r_k)/M_obs(r_k) across all radii (blocks fake core cusps!).
      * Exact unweighted kinchi2, per-dataset chi2, HST (<100" vs >100"), pm_chi2, and Gaia rings.
"""
from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import sys
import time
import numpy as np
from scipy.linalg import blas

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
sys.path.insert(0, f"{W}/dynamite-turbo")
sys.path.insert(0, f"{W}/dr4std/diagnostics")

import dynamite as dyn  # noqa: E402
from dynamite.weight_solvers import AdmmNonNegSolver  # noqa: E402
import test_v2_eim_and_weights as tv  # noqa: E402

WORK = f"{W}/dr4std/diag_fix1ab"
STAGE = f"{WORK}/stage"

MODELS = [
    ("cf01_mbh_100", tv.CF_OUT,   "orblib_000_000/ml02.91/", 100.0),
    ("007_001",      tv.GRID_OUT, "orblib_007_001/ml02.91/", 12287.17),
]

PARETO_WEIGHTS = {"veldist": 8.0, "hst_pm": 1.0, "lvm": 8.0, "gaia_pm": 4.0, "rvs": 8.0}


def _dsyrk_gram(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact float64 (A^T A, A^T b, ||b||^2) for A of shape (m, n)."""
    A = np.ascontiguousarray(A, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    # dsyrk with trans=1 computes A^T A in upper triangle
    G = blas.dsyrk(1.0, A, trans=1, lower=0)
    # symmetrize
    i_lo = np.tril_indices(G.shape[0], -1)
    G[i_lo] = G.T[i_lo]
    v = A.T @ b
    b_sq = float(np.dot(b, b))
    return G, v, b_sq


def _build_fix1b_intr_block(im_orb: np.ndarray, im_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build Fix-1B scaled (A_intr, b_intr) with:
      - 40 exact radial-shell sum rows (1% err, 2% where M_shell < 1e-6)
      - 9,200 angular cells for shells 17..39 (r >= 16.7") with shell-relative polar floor
    """
    n_orbs, n_r, n_th, n_ph = im_orb.shape
    assert im_obs.shape == (n_r, n_th, n_ph), f"shape mismatch {im_obs.shape} vs {im_orb.shape}"
    n_ang = n_th * n_ph

    # 1. 40 radial-shell sum rows (exact radial density conservation everywhere!)
    shell_obs = im_obs.sum(axis=(1, 2))  # (n_r,)
    shell_orb = im_orb.sum(axis=(2, 3)).T  # (n_r, n_orbs)
    rel_sh = np.where(shell_obs < 1.0e-6, 0.02, 0.01)
    sig_sh = np.maximum(rel_sh * shell_obs, 1.0e-16)
    A_sh = shell_orb / sig_sh[:, None]
    b_sh = shell_obs / sig_sh

    # 2. Outer 3D angular cells (shells 17..39, r >= 16.7") with shell-relative polar floor
    k0 = 17
    obs_out = im_obs[k0:].reshape(-1)  # (23 * 400,)
    orb_out = im_orb[:, k0:, :, :].reshape(n_orbs, -1).T  # (9200, n_orbs)
    sh_floor = np.repeat(0.02 * shell_obs[k0:] / n_ang, n_ang)
    sig_out = np.sqrt((0.01 * obs_out) ** 2 + sh_floor ** 2)
    sig_out = np.maximum(sig_out, 1.0e-16)
    A_out = orb_out / sig_out[:, None]
    b_out = obs_out / sig_out

    A_1b = np.vstack([A_sh, A_out]).astype(np.float64, copy=False)
    b_1b = np.concatenate([b_sh, b_out]).astype(np.float64, copy=False)
    return A_1b, b_1b


def _build_baseline_intr_block(im_orb: np.ndarray, im_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact baseline 1% intrinsic-mass block (16,000 rows)."""
    n_orbs = im_orb.shape[0]
    obs_f = np.ravel(im_obs).astype(np.float64)
    orb_f = im_orb.reshape(n_orbs, -1).T.astype(np.float64)
    sig = np.abs(0.01 * obs_f)
    sig = np.where(sig > 0.0, sig, 1.0e-16)
    return orb_f / sig[:, None], obs_f / sig


def _accumulate_kin_and_proj(dst_out: str, row_idx: int, ds_weights: dict[str, float], build_base_intr: bool = True) -> dict:
    """Run construct_gram_and_rhs_blockwise once with intrinsic_masses zeroed to get exact (G_kp, v_kp) + raw im_orb/im_obs."""
    cfg_p = os.path.join(os.path.dirname(dst_out), "cfg_kp.yaml")
    tv._write_cfg(dst_out, cfg_p, rel_err=0.01)
    c = dyn.config_reader.Configuration(cfg_p, reset_logging=False, reset_existing_output=False)
    m = c.all_models.get_model_from_row(row_idx)
    orblib = m.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=c, model=m)
    tv._patch_eim_floor_and_weights(ws, abs_floor=0.0, ds_weights=ds_weights)

    # First load set0 + intrinsic_masses so we capture exact raw arrays.
    # NOTE: mges.py:436 reshapes Fortran-flattened (n_ph, n_th, n_r) into (n_ph, n_th, n_r)
    # C-order even though the flat memory order is C-order (n_r, n_th, n_ph) matching
    # orblib.intrinsic_masses (n_orbs, n_r, n_th, n_ph). Always ravel -> reshape(n_r, n_th, n_ph)!
    orblib.read_vel_histograms(kin_sets=[0], skip_density=False, dtype=ws.nnls_dtype)
    im_orb = np.asarray(orblib.intrinsic_masses, dtype=np.float64).copy()
    n_r, n_th, n_ph = im_orb.shape[1:]
    im_obs = np.asarray(ws.intrinsic_masses, dtype=np.float64).ravel().reshape(n_r, n_th, n_ph).copy()
    assert im_obs.sum(axis=(1, 2))[0] < 1.0e-7, f"Inner shell 0 mass unexpected: {im_obs.sum(axis=(1,2))[0]}"
    assert im_obs.sum(axis=(0, 1)).std() / im_obs.sum(axis=(0, 1)).mean() < 0.1, "Phi axis ordering check failed"
    total_mass = float(ws.total_mass)

    # Zero out intrinsic-mass contribution cleanly via huge error (1e30) so G_kp is
    # EXACT (G_kin + G_proj) with ZERO float64 cancellation from 1e28 inner polar cells!
    ws.intrinsic_mass_error = 1.0e30
    t0 = time.perf_counter()
    gp = ws.construct_gram_and_rhs_blockwise(orblib=orblib, in_place=True)
    print(f"    [accum kin+proj] done in {time.perf_counter() - t0:.1f}s (b_max={gp.b_max:.3e})", flush=True)

    # Recover exact unnormalized (G_kp, v_kp) from normalized (P, q, col_norm, b_max)
    cn = np.asarray(gp.col_norm, dtype=np.float64)
    bmax = float(gp.b_max)
    G_kp = gp.P
    G_kp *= cn[:, None]
    G_kp *= cn[None, :]
    v_kp = -bmax * cn * gp.q

    # Build exact baseline G_intr_base separately (only when needed for fix1a_only)
    if build_base_intr:
        A_base, b_base = _build_baseline_intr_block(im_orb, im_obs)
        G_intr_base, v_intr_base, _ = _dsyrk_gram(A_base, b_base)
    else:
        G_intr_base = v_intr_base = None
    del gp, orblib, ws, m, c
    gc.collect()
    return {
        "G_kp": G_kp,
        "v_kp": v_kp,
        "G_intr_base": G_intr_base,
        "v_intr_base": v_intr_base,
        "im_orb": im_orb,
        "im_obs": im_obs,
        "total_mass": total_mass,
    }


def _solve_from_gram(
    G_kp: np.ndarray,
    v_kp: np.ndarray,
    G_intr: np.ndarray,
    v_intr: np.ndarray,
    total_mass: float,
    mu_uniform: float,
    admm_rho: float | None,
    label: str,
) -> tuple[np.ndarray, dict]:
    """Column-normalize (G_kp + G_intr, v_kp + v_intr), add Fix-1A uniform-in-w ridge, solve ADMM."""
    t0 = time.perf_counter()
    G = G_kp + G_intr
    v = v_kp + v_intr
    n_orbs = G.shape[0]

    diag_G = np.diag(G).copy()
    col_norm = np.sqrt(np.maximum(diag_G, 0.0))
    col_norm[col_norm == 0.0] = 1.0
    # Match DYNAMITE's b_max scaling (exact scale invariance)
    b_max = max(float(np.max(np.abs(v / col_norm))), 1.0)

    # P = D^-1 G D^-1 (in place on G copy)
    inv_cn = 1.0 / col_norm
    G *= inv_cn[:, None]
    G *= inv_cn[None, :]
    q = -(v * inv_cn) / b_max

    # Fix 1A: True Vasiliev Eq. 7 uniform-in-w ridge: mu * sum(w_j^2) -> P_jj += min(mu / c_j^2, 10.0)
    if mu_uniform > 0.0:
        ridge_diag = np.minimum(float(mu_uniform) / (col_norm ** 2), 10.0)
        G[np.diag_indices(n_orbs)] += ridge_diag
        med_add = float(np.median(ridge_diag))
        max_add = float(np.max(ridge_diag))
    else:
        med_add = max_add = 0.0

    # Dedicated logger that NEVER hides ADMM warnings
    log = logging.getLogger(f"admm_{label}")
    log.setLevel(logging.INFO)

    solver = AdmmNonNegSolver(
        G,
        q,
        eq_coeff=b_max / col_norm,
        eq_rhs=total_mass,
        rho=admm_rho,
        alpha=1.6,
        max_iters=6000,
        tol=1.0e-8,
        logger=log,
        factor_in_place=True,
        precision="float64",
    )
    w = np.asarray(solver.beta * b_max / col_norm, dtype=np.float64)
    ridge_val = float(mu_uniform * np.sum(w ** 2))
    meta = {
        "status": str(solver.status),
        "success": bool(solver.success),
        "iterations": int(solver.iterations),
        "rho": float(solver.rho),
        "r_pri": float(solver.r_pri),
        "r_dual": float(solver.r_dual),
        "elapsed_s": float(solver.elapsed),
        "total_s": float(time.perf_counter() - t0),
        "sum_w": float(np.sum(w)),
        "nnz": int(np.sum(w > 1e-12)),
        "mu_uniform": float(mu_uniform),
        "ridge_val_mu_sum_w2": ridge_val,
        "med_P_diag_add": med_add,
        "max_P_diag_add": max_add,
        "med_G_tot": float(np.median(diag_G)),
        "p90_G_tot": float(np.percentile(diag_G, 90)),
        "max_G_tot": float(np.max(diag_G)),
    }
    print(
        f"    [ADMM {label:18s}] status={meta['status']} iters={meta['iterations']:4d} rho={meta['rho']:.3f} "
        f"r_pri={meta['r_pri']:.2e} r_dual={meta['r_dual']:.2e} nnz={meta['nnz']:5d} "
        f"R={ridge_val:5.1f} medG={meta['med_G_tot']:.2e} ({meta['elapsed_s']:.1f}s)",
        flush=True,
    )
    del G, solver
    gc.collect()
    return w, meta


def _shell_mass_audit(im_orb: np.ndarray, im_obs: np.ndarray, w: np.ndarray) -> dict:
    """Exact 40-shell 3D luminous self-consistency audit (proves zero core-cusp cheating)."""
    edges = np.concatenate([[0.0], np.logspace(-0.5, 3.7, im_obs.shape[0])])
    sh_obs = im_obs.sum(axis=(1, 2))
    sh_mod = (im_orb.sum(axis=(2, 3)).T) @ w
    ratio = sh_mod / np.maximum(sh_obs, 1e-30)
    cum_ratio = np.cumsum(sh_mod) / np.maximum(np.cumsum(sh_obs), 1e-30)
    # Angular chi2 on outer 23 shells (r >= 16.7") under shell-relative polar floor
    k0 = 17
    n_ang = im_obs.shape[1] * im_obs.shape[2]
    obs_out = im_obs[k0:].reshape(-1)
    mod_out = (im_orb[:, k0:, :, :].reshape(im_orb.shape[0], -1).T) @ w
    sh_floor = np.repeat(0.02 * sh_obs[k0:] / n_ang, n_ang)
    sig_out = np.sqrt((0.01 * obs_out) ** 2 + sh_floor ** 2)
    chi2_ang_out = float(np.sum(((mod_out - obs_out) / sig_out) ** 2))
    rel_sh = np.where(sh_obs < 1.0e-6, 0.02, 0.01)
    chi2_sh40 = float(np.sum(((sh_mod - sh_obs) / (rel_sh * sh_obs)) ** 2))

    bands = [
        ("r_0_5",      0, 12),
        ("r_5_16p7",  12, 17),
        ("r_16p7_55", 17, 22),
        ("r_55_300",  22, 29),
        ("r_300_3000",29, 38),
    ]
    band_max_err = {}
    for bname, i0, i1 in bands:
        band_max_err[bname] = float(np.max(np.abs(ratio[i0:i1] - 1.0)))
    return {
        "chi2_shells40": chi2_sh40,
        "chi2_ang_outer": chi2_ang_out,
        "max_abs_rel_err_by_band": band_max_err,
        "cum_ratio_r4p8": float(cum_ratio[11]),
        "cum_ratio_r16p7": float(cum_ratio[16]),
        "shell_ratios": [round(float(x), 4) for x in ratio],
        "shell_edges_arcsec": [round(float(x), 3) for x in edges],
    }


def main() -> None:
    t_all = time.perf_counter()
    # Keep WARNING enabled for ADMM, only silence noisy dynamite config diff spam
    logging.getLogger("dynamite.model.Model").setLevel(logging.ERROR)
    logging.getLogger("dynamite.config_reader.Configuration").setLevel(logging.ERROR)
    logging.getLogger("dynamite.kinematics.Kinematics").setLevel(logging.ERROR)

    os.makedirs(WORK, exist_ok=True)
    os.makedirs(STAGE, exist_ok=True)
    # Redirect tv.STAGE so we don't collide
    tv.STAGE = STAGE

    results = {}
    for m_tag, src_out, rel_dir, m_bh in MODELS:
        print(f"\n==================== {m_tag} (M_BH={m_bh:.0f} M_sun) ====================", flush=True)
        st, dst_out, row_idx = tv._stage_any(src_out, rel_dir, m_tag)
        results[m_tag] = {"m_bh": m_bh, "rel_dir": rel_dir, "regimes": {}}
        try:
            # 1. Unit-weight Gram accumulation (done ONCE, reused for fix1a_only, fix1ab_mu1e5, fix1ab_rho01!)
            unit_w = {"veldist": 1.0, "hst_pm": 1.0, "lvm": 1.0, "gaia_pm": 1.0, "rvs": 1.0}
            kp = _accumulate_kin_and_proj(dst_out, row_idx, unit_w)
            A_1b, b_1b = _build_fix1b_intr_block(kp["im_orb"], kp["im_obs"])
            G_intr_1b, v_intr_1b, _ = _dsyrk_gram(A_1b, b_1b)
            del A_1b, b_1b

            for r_tag, G_i, v_i, mu, rho in [
                ("fix1a_only_mu1e5",  kp["G_intr_base"], kp["v_intr_base"], 1.0e5, None),
                ("fix1ab_mu1e5",      G_intr_1b,         v_intr_1b,         1.0e5, None),
                ("fix1ab_mu1e5_rho01",G_intr_1b,         v_intr_1b,         1.0e5, 0.1),
            ]:
                w, admm_meta = _solve_from_gram(kp["G_kp"], kp["v_kp"], G_i, v_i, kp["total_mass"], mu, rho, r_tag)
                np.save(os.path.join(WORK, f"w_{m_tag}_{r_tag}.npy"), w)
                ev = tv._eval_unweighted_detailed(dst_out, row_idx, w)
                sh = _shell_mass_audit(kp["im_orb"], kp["im_obs"], w)
                ev["admm"] = admm_meta
                ev["shell_audit"] = sh
                results[m_tag]["regimes"][r_tag] = ev
                h = ev["hst_ring_chi2"]
                in100 = sum(h.get(k, 0.0) for k in ("hst_0_15", "hst_15_30", "hst_30_50", "hst_50_100"))
                out_h = h.get("hst_100_320", 0.0) + h.get("hst_320_400", 0.0)
                b = sh["max_abs_rel_err_by_band"]
                print(
                    f"    [eval {r_tag:18s}] kin={ev['kinchi2_unweighted']:9.1f} | "
                    f"HST<100={in100:8.1f} HST>100={out_h:9.1f} Gaia={ev['per_ds_kin'].get('gaia_pm',0):7.1f} "
                    f"MUSE={ev['per_ds_kin'].get('veldist',0):6.1f} LVM={ev['per_ds_kin'].get('lvm',0):6.1f} RVS={ev['per_ds_kin'].get('rvs',0):6.1f} | "
                    f"pm={ev['pm_chi2']:6.1f} sh40={sh['chi2_shells40']:5.1f} angOut={sh['chi2_ang_outer']:6.1f} | "
                    f"max|dM/M|(<5\"={100*b['r_0_5']:.1f}%, 5-17\"={100*b['r_5_16p7']:.1f}%, 17-300\"={100*max(b['r_16p7_55'],b['r_55_300']):.1f}%)",
                    flush=True,
                )

            # Free unit-weight G_kp before Pareto accumulation
            im_orb, im_obs, tot_m = kp["im_orb"], kp["im_obs"], kp["total_mass"]
            del kp
            gc.collect()

            # 2. Gentle Pareto dataset weighting (w_gaia=4, w_muse=8, w_lvm=8, w_rvs=8) + Fix 1A + Fix 1B
            kp_p = _accumulate_kin_and_proj(dst_out, row_idx, PARETO_WEIGHTS, build_base_intr=False)
            w_p, admm_p = _solve_from_gram(kp_p["G_kp"], kp_p["v_kp"], G_intr_1b, v_intr_1b, tot_m, 1.0e5, 0.1, "fix1ab_pareto")
            np.save(os.path.join(WORK, f"w_{m_tag}_fix1ab_pareto.npy"), w_p)
            ev_p = tv._eval_unweighted_detailed(dst_out, row_idx, w_p)
            sh_p = _shell_mass_audit(im_orb, im_obs, w_p)
            ev_p["admm"] = admm_p
            ev_p["shell_audit"] = sh_p
            results[m_tag]["regimes"]["fix1ab_pareto"] = ev_p
            h = ev_p["hst_ring_chi2"]
            in100 = sum(h.get(k, 0.0) for k in ("hst_0_15", "hst_15_30", "hst_30_50", "hst_50_100"))
            out_h = h.get("hst_100_320", 0.0) + h.get("hst_320_400", 0.0)
            b = sh_p["max_abs_rel_err_by_band"]
            print(
                f"    [eval {'fix1ab_pareto':18s}] kin={ev_p['kinchi2_unweighted']:9.1f} | "
                f"HST<100={in100:8.1f} HST>100={out_h:9.1f} Gaia={ev_p['per_ds_kin'].get('gaia_pm',0):7.1f} "
                f"MUSE={ev_p['per_ds_kin'].get('veldist',0):6.1f} LVM={ev_p['per_ds_kin'].get('lvm',0):6.1f} RVS={ev_p['per_ds_kin'].get('rvs',0):6.1f} | "
                f"pm={ev_p['pm_chi2']:6.1f} sh40={sh_p['chi2_shells40']:5.1f} angOut={sh_p['chi2_ang_outer']:6.1f} | "
                f"max|dM/M|(<5\"={100*b['r_0_5']:.1f}%, 5-17\"={100*b['r_5_16p7']:.1f}%, 17-300\"={100*max(b['r_16p7_55'],b['r_55_300']):.1f}%)",
                flush=True,
            )
            del kp_p, G_intr_1b, v_intr_1b, im_orb, im_obs
            gc.collect()
        finally:
            shutil.rmtree(st, ignore_errors=True)

        with open(f"{W}/dr4std/diagnostics/v2_fix1ab_proof.json", "w") as f:
            json.dump(results, f, indent=2)

    print("\n================ FIX 1A+1B SUMMARY: DELTA(cf01_100 - 007_001_12.3k) ================", flush=True)
    for r_tag in ("fix1a_only_mu1e5", "fix1ab_mu1e5", "fix1ab_mu1e5_rho01", "fix1ab_pareto"):
        e100 = results["cf01_mbh_100"]["regimes"][r_tag]
        e12k = results["007_001"]["regimes"][r_tag]
        d_kin = e100["kinchi2_unweighted"] - e12k["kinchi2_unweighted"]
        h100_in = sum(e100["hst_ring_chi2"].get(k, 0.0) for k in ("hst_0_15", "hst_15_30", "hst_30_50", "hst_50_100"))
        h12k_in = sum(e12k["hst_ring_chi2"].get(k, 0.0) for k in ("hst_0_15", "hst_15_30", "hst_30_50", "hst_50_100"))
        h100_out = e100["hst_ring_chi2"].get("hst_100_320", 0.0) + e100["hst_ring_chi2"].get("hst_320_400", 0.0)
        h12k_out = e12k["hst_ring_chi2"].get("hst_100_320", 0.0) + e12k["hst_ring_chi2"].get("hst_320_400", 0.0)
        d_gaia = e100["per_ds_kin"].get("gaia_pm", 0) - e12k["per_ds_kin"].get("gaia_pm", 0)
        print(
            f"  {r_tag:18s} | d_kin(100-12k)={d_kin:+8.1f} | HST<100={h100_in-h12k_in:+7.1f} | "
            f"HST>100={h100_out-h12k_out:+8.1f} | Gaia={d_gaia:+7.1f} | "
            f"ADMM_ok=({e100['admm']['success']},{e12k['admm']['success']}) iters=({e100['admm']['iterations']},{e12k['admm']['iterations']})",
            flush=True,
        )
    print(f"\nDONE in {(time.perf_counter()-t_all)/60.0:.1f} min -> {W}/dr4std/diagnostics/v2_fix1ab_proof.json", flush=True)


if __name__ == "__main__":
    main()
