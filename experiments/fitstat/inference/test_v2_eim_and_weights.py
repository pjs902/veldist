#!/usr/bin/env python3
"""Controlled NNLS-only proof test for Paper-1 v2 Grid Fixes 1 (eim floor) & 3b (dataset weighting).

Strictly READ-ONLY against all existing orbit libraries ($W/dr4std/grid/ and
$W/dr4std/counterfactuals/batch_d5494/). Zero new orbit integrations!

Tests 3 already-integrated M_BH counterfactual libraries at identical triaxial
geometry (007_001: q=0.472, p=0.961, fM=1.96, fr=0.72, ml=2.915):
  - cf01_mbh_100   (M_BH =    100 M_sun)
  - 007_001        (M_BH = 12,287 M_sun)
  - cf04_mbh_30000 (M_BH = 30,000 M_sun)

Under 4 weight-solving regimes per library:
  1. baseline             : rel=0.01, abs_floor=0, unit dataset weights
  2. eim_floor_1e6        : rel=0.01, sigma_intr = sqrt((0.01*m)^2 + (1e-6)^2), unit weights
  3. eim_floor_5e6_rel02  : rel=0.02, sigma_intr = sqrt((0.02*m)^2 + (5e-6)^2), unit weights
  4. eim_1e6_balanced     : eim_floor_1e6 + balanced weights (MUSE=15, HST=1, LVM=15, Gaia=10, RVS=15)

Measures on EVERY solve (using unweighted kinematics + fixed +14.3 deg PA):
  - Global kinchi2, mass_chi2 (both original 1% and floored), per-dataset chi2
  - HST PM radial ring chi2: [0-15", 15-30", 30-50", 50-100", 100-320"]
  - Gaia DR4 outer (sigR, sigT, sigT/sigR) across 4 rings [350-2100"]
  - Proves causally whether flooring tiny inner 3D mass cells cures the triaxial
    box-orbit chaos bias against M_IMBH, or how much is direct outer kinematic dilution!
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
sys.path.insert(0, f"{W}/dr4std/diagnostics")

import dynamite as dyn  # noqa: E402
from gaia_anisotropy_feasibility import (  # noqa: E402
    _pm_polar_metrics,
    _read_aperture_angle_deg,
    _ring_summary,
    _rotate_xy_to_kin_frame,
)

GRID_CFG = f"{W}/dr4std/grid/config_turbo_v3.yaml"
GRID_OUT = f"{W}/dr4std/grid/NGC5139_output"
CF_OUT = f"{W}/dr4std/counterfactuals/batch_d5494/NGC5139_output"
WORK = f"{W}/dr4std/diag_v2_fixes"
STAGE = f"{WORK}/stage"

MODELS = [
    ("cf01_mbh_100",   CF_OUT,   "orblib_000_000/ml02.91/", 100.0),
    ("007_001",        GRID_OUT, "orblib_007_001/ml02.91/", 12287.17),
    ("cf04_mbh_30000", CF_OUT,   "orblib_000_003/ml02.91/", 30000.0),
]

REGIMES = [
    ("baseline",            0.01, 0.0,   {"veldist": 1.0,  "hst_pm": 1.0, "lvm": 1.0,  "gaia_pm": 1.0,  "rvs": 1.0}),
    ("eim_floor_1e6",       0.01, 1.0e-6, {"veldist": 1.0,  "hst_pm": 1.0, "lvm": 1.0,  "gaia_pm": 1.0,  "rvs": 1.0}),
    ("eim_floor_5e6_rel02", 0.02, 5.0e-6, {"veldist": 1.0,  "hst_pm": 1.0, "lvm": 1.0,  "gaia_pm": 1.0,  "rvs": 1.0}),
    ("eim_1e6_balanced",    0.01, 1.0e-6, {"veldist": 15.0, "hst_pm": 1.0, "lvm": 15.0, "gaia_pm": 10.0, "rvs": 15.0}),
]


def _stage_any(src_out: str, rel_dir: str, tag: str) -> tuple[str, str, int]:
    """Read-only stage of one compressed model directory into isolated WORK/stage."""
    tbl = Table.read(f"{src_out}/all_models.ecsv")
    matches = [i for i, r in enumerate(tbl) if str(r["directory"]).strip() == rel_dir]
    if not matches:
        raise ValueError(f"{rel_dir} not found in {src_out}/all_models.ecsv")
    row_idx = matches[0]

    st = os.path.join(STAGE, tag)
    if os.path.exists(st):
        shutil.rmtree(st)
    dst_out = os.path.join(st, "NGC5139_output")
    os.makedirs(dst_out, exist_ok=True)
    shutil.copy2(f"{src_out}/all_models.ecsv", f"{dst_out}/all_models.ecsv")

    orb_sub = rel_dir.strip("/").split("/")[0]
    src_dat = f"{src_out}/models/{orb_sub}/datfil"
    dst_dat = f"{dst_out}/models/{orb_sub}/datfil"
    os.makedirs(dst_dat, exist_ok=True)
    os.makedirs(f"{dst_out}/models/{rel_dir}", exist_ok=True)
    for fn in ("orbit_weights.ecsv", "config.yaml", "config_turbo_v3.yaml"):
        sp = f"{src_out}/models/{rel_dir}/{fn}"
        if os.path.exists(sp):
            shutil.copy2(sp, f"{dst_out}/models/{rel_dir}/{fn}")

    t0 = time.perf_counter()
    bz2_files = [fn for fn in sorted(os.listdir(src_dat)) if fn.endswith(".dat.bz2")]
    other_files = [fn for fn in sorted(os.listdir(src_dat)) if not fn.endswith(".dat.bz2")]
    for fn in other_files:
        sp = os.path.join(src_dat, fn)
        dp = os.path.join(dst_dat, fn)
        if os.path.isfile(sp) and not os.path.exists(dp):
            os.symlink(sp, dp)

    def _decomp(fn: str):
        sp = os.path.join(src_dat, fn)
        dp = os.path.join(dst_dat, fn[:-4])
        with open(dp, "wb") as fout:
            subprocess.run(["bzip2", "-dc", sp], stdout=fout, check=True)

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_decomp, bz2_files))
    print(f"  [{tag}] Staged {rel_dir} in {time.perf_counter() - t0:.1f}s", flush=True)
    return st, dst_out, row_idx


def _write_cfg(dst_out: str, cfg_path: str, rel_err: float) -> None:
    cfg = yaml.safe_load(open(GRID_CFG))
    cfg["io_settings"]["output_directory"] = dst_out.rstrip("/") + "/"
    cfg["weight_solver_settings"]["lum_intr_rel_err"] = float(rel_err)
    cfg["multiprocessing_settings"]["ncpus"] = 1
    cfg["multiprocessing_settings"]["ncpus_weights"] = 1
    # Widen bounds to allow counterfactual M_BH = 100 (log10=2.0) and fM = 3.0 (log10=0.48)
    cfg["system_components"]["bh"]["parameters"]["m"]["par_generator_settings"]["lo"] = 1.5
    cfg["system_components"]["sbh"]["parameters"]["mscale"]["par_generator_settings"]["hi"] = 1.0
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def _patch_eim_floor_and_weights(ws, abs_floor: float, ds_weights: dict[str, float]):
    """Monkeypatch NNLS instance for abs_floor on intrinsic mass & dataset weights."""
    orig_prep = ws._prepare_kinematic_block

    # Line 2284 of weight_solvers.py:
    #   error = np.abs(np.ravel(self.intrinsic_masses * self.intrinsic_mass_error))
    # Setting self.intrinsic_mass_error to an ndarray of the same shape as intrinsic_masses
    # implements exact per-cell sigma_intr = sqrt((rel * m)^2 + abs_floor^2) with ZERO library edits!
    if abs_floor > 0.0:
        im = np.asarray(ws.intrinsic_masses, dtype=np.float64)
        rel = float(ws.settings["lum_intr_rel_err"])
        sigma_target = np.sqrt((rel * im) ** 2 + float(abs_floor) ** 2)
        safe_im = np.where(np.abs(im) > 0.0, np.abs(im), 1.0)
        ws.intrinsic_mass_error = np.where(np.abs(im) > 0.0, sigma_target / safe_im, 0.0)

    def _weighted_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=0):
        obs_k, err_k, orb_k = orig_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=ap0)
        w_ds = float(ds_weights.get(kins.name, 1.0))
        if w_ds != 1.0:
            err_k = err_k * (1.0 / np.sqrt(w_ds))
        return obs_k, err_k, orb_k

    ws._prepare_kinematic_block = _weighted_prep


def _solve_one(dst_out: str, row_idx: int, rel_err: float, abs_floor: float, ds_weights: dict[str, float], tag: str) -> np.ndarray:
    cfg_p = os.path.join(os.path.dirname(dst_out), f"cfg_{tag}.yaml")
    _write_cfg(dst_out, cfg_p, rel_err=rel_err)
    c = dyn.config_reader.Configuration(cfg_p, reset_logging=False, reset_existing_output=False)
    m = c.all_models.get_model_from_row(row_idx)
    orblib = m.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=c, model=m)
    _patch_eim_floor_and_weights(ws, abs_floor=abs_floor, ds_weights=ds_weights)
    t0 = time.perf_counter()
    w, chi2_tot, chi2_kin, *_ = ws.solve(orblib, ignore_existing_weights=True)
    dt = time.perf_counter() - t0
    print(f"    [solve {tag:20s}] weighted chi2_tot={chi2_tot:10.1f} kin={chi2_kin:10.1f} nnz={int(np.sum(w > 1e-12))} ({dt:.1f}s)", flush=True)
    del orblib, ws, m, c
    gc.collect()
    return np.asarray(w, dtype=np.float64)


def _eval_unweighted_detailed(dst_out: str, row_idx: int, w: np.ndarray) -> dict:
    """Exact unweighted evaluation of kinchi2, mass_chi2 (1% & floored), HST radial rings, and Gaia outer rings."""
    cfg_p = os.path.join(os.path.dirname(dst_out), "cfg_eval_unw.yaml")
    _write_cfg(dst_out, cfg_p, rel_err=0.01)
    c = dyn.config_reader.Configuration(cfg_p, reset_logging=False, reset_existing_output=False)
    m = c.all_models.get_model_from_row(row_idx)
    orblib = m.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=c, model=m)

    w_f64 = np.asarray(w, dtype=np.float64)
    w_f32 = w_f64.astype(np.float32)
    hst_ring_chi2 = {}
    per_ds_kin = {}
    captured_gaia = []
    gaia_vgrid = None

    orig_prep = ws._prepare_kinematic_block

    def _capture_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=0):
        nonlocal gaia_vgrid
        obs_k, err_k, orb_k = orig_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=ap0)
        n_o = orb_k.shape[0]
        mod_vec = w_f64 @ orb_k.reshape(n_o, -1)
        obs_flat = np.ravel(obs_k)
        err_flat = np.ravel(err_k)
        safe_e = np.where(err_flat != 0.0, err_flat, 1.0)
        res_sq = np.where(err_flat != 0.0, ((mod_vec - obs_flat) / safe_e) ** 2, 0.0)
        per_ds_kin[kins.name] = per_ds_kin.get(kins.name, 0.0) + float(np.sum(res_sq))

        if kins.name == "hst_pm":
            y_grp = np.asarray(orb_veldist.y, dtype=np.float32)
            _, n_vx, n_vy, n_ap_g = y_grp.shape
            n_cells = n_vx * n_vy
            if res_sq.size == n_ap_g * n_cells:
                per_ap = np.sum(res_sq.reshape(n_ap_g, n_cells), axis=1)
                x_all = np.asarray(kins.data["xbin"], dtype=float)[ap0 : ap0 + n_ap_g]
                y_all = np.asarray(kins.data["ybin"], dtype=float)[ap0 : ap0 + n_ap_g]
                R = np.hypot(x_all, y_all)
                for r0, r1 in [(0, 15), (15, 30), (30, 50), (50, 100), (100, 320), (320, 400)]:
                    k = f"hst_{r0}_{r1}"
                    msk = (R >= r0) & (R < r1)
                    hst_ring_chi2[k] = hst_ring_chi2.get(k, 0.0) + float(np.sum(per_ap[msk]))
        elif kins.name == "gaia_pm":
            y_grp = np.asarray(orb_veldist.y, dtype=np.float32)
            n_o_g, n_vx, n_vy, n_ap_g = y_grp.shape
            mod_flat = w_f32 @ y_grp.reshape(n_o_g, -1)
            mod_grp = np.moveaxis(mod_flat.reshape(n_vx, n_vy, n_ap_g), 2, 0).astype(np.float64)
            captured_gaia.append((ap0, mod_grp))
            if gaia_vgrid is None:
                vx = np.asarray(orb_veldist.x[0], dtype=float) if isinstance(orb_veldist.x, (list, tuple)) else np.asarray(orb_veldist.vx, dtype=float)
                vy = np.asarray(orb_veldist.x[1], dtype=float) if isinstance(orb_veldist.x, (list, tuple)) else np.asarray(orb_veldist.vy, dtype=float)
                gaia_vgrid = (vx, vy)
        return obs_k, err_k, orb_k

    ws._prepare_kinematic_block = _capture_prep
    gp = ws.construct_gram_and_rhs_blockwise(orblib=orblib, rhs_only=True, chi2_w=w_f64)
    cbt = {k: float(v) for k, v in gp.chi2_by_tag.items()}
    n_int = int(np.asarray(ws.intrinsic_masses).size)
    mass_intr_1pct = cbt.get("intrinsic/", 0.0)
    pm_chi2 = float(np.sum((gp.A_mass[n_int:] @ w_f64 - gp.b_mass[n_int:]) ** 2))
    mass_tot = float(np.sum((gp.A_mass @ w_f64 - gp.b_mass) ** 2))
    kin_tot = float(sum(per_ds_kin.values()))

    # Compute floored intrinsic mass chi2 at 1e-6 for reference
    im_obs = np.ravel(ws.intrinsic_masses)
    im_mod_raw = gp.A_mass[:n_int] @ w_f64
    eim_1pct = np.abs(im_obs * 0.01)
    eim_1pct = np.where(eim_1pct > 0.0, eim_1pct, 1.0e-16)
    im_mod = im_mod_raw * eim_1pct
    sig_f = np.sqrt((0.01 * im_obs) ** 2 + (1.0e-6) ** 2)
    mass_intr_floor1e6 = float(np.sum(((im_mod - im_obs) / sig_f) ** 2))

    # PA-fixed Gaia DR4 outer polar rings
    stars = c.system.get_unique_triaxial_visible_component()
    gaia_mod_rings, gaia_dat_rings = [], []
    for k in stars.kinematic_data:
        if k.name == "gaia_pm" and captured_gaia and gaia_vgrid is not None:
            chunks = sorted(captured_gaia, key=lambda z: z[0])
            mod_2d = np.concatenate([z[1] for z in chunks], axis=0)
            vx_c, vy_c = gaia_vgrid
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
            d_met = _pm_polar_metrics(0.5 * (vx_e[:-1] + vx_e[1:]), 0.5 * (vy_e[:-1] + vy_e[1:]), obs_2d, xb, yb, angle_deg=ang_deg)
            rings = [(350.0, 700.0), (700.0, 1100.0), (1100.0, 1500.0), (1500.0, 2100.0)]
            gaia_mod_rings = _ring_summary(m_met, rings)
            gaia_dat_rings = _ring_summary(d_met, rings)

    del gp, orblib, ws, m, c
    gc.collect()
    return {
        "kinchi2_unweighted": kin_tot,
        "mass_chi2_1pct": mass_tot,
        "mass_intr_1pct": mass_intr_1pct,
        "mass_intr_floor1e6": mass_intr_floor1e6,
        "pm_chi2": pm_chi2,
        "chi2_by_tag": cbt,
        "per_ds_kin": per_ds_kin,
        "hst_ring_chi2": hst_ring_chi2,
        "gaia_mod_rings": gaia_mod_rings,
        "gaia_dat_rings": gaia_dat_rings,
        "w_nonzero": int(np.sum(w_f64 > 1e-12)),
    }


def main() -> None:
    t_all = time.perf_counter()
    logging.disable(logging.WARNING)
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(STAGE, exist_ok=True)

    results = {}
    for m_tag, src_out, rel_dir, m_bh in MODELS:
        print(f"\n==================== {m_tag} (M_BH={m_bh:.0f} M_sun) ====================", flush=True)
        st, dst_out, row_idx = _stage_any(src_out, rel_dir, m_tag)
        results[m_tag] = {"m_bh": m_bh, "rel_dir": rel_dir, "regimes": {}}
        try:
            for r_tag, rel_err, abs_floor, ds_w in REGIMES:
                w = _solve_one(dst_out, row_idx, rel_err=rel_err, abs_floor=abs_floor, ds_weights=ds_w, tag=r_tag)
                ev = _eval_unweighted_detailed(dst_out, row_idx, w)
                results[m_tag]["regimes"][r_tag] = ev
                h = ev["hst_ring_chi2"]
                inner100 = sum(h.get(k, 0.0) for k in ("hst_0_15", "hst_15_30", "hst_30_50", "hst_50_100"))
                outer_hst = h.get("hst_100_320", 0.0) + h.get("hst_320_400", 0.0)
                print(
                    f"    [eval  {r_tag:20s}] kin={ev['kinchi2_unweighted']:9.1f} | "
                    f"HST(<100\")={inner100:8.1f} HST(>100\")={outer_hst:9.1f} | "
                    f"Gaia={ev['per_ds_kin'].get('gaia_pm', 0):8.1f} MUSE={ev['per_ds_kin'].get('veldist', 0):6.1f} "
                    f"LVM={ev['per_ds_kin'].get('lvm', 0):6.1f} RVS={ev['per_ds_kin'].get('rvs', 0):6.1f} | "
                    f"mass1%={ev['mass_intr_1pct']:7.1f} massF={ev['mass_intr_floor1e6']:6.1f}",
                    flush=True,
                )
        finally:
            shutil.rmtree(st, ignore_errors=True)

        # Save incrementally after every model
        with open(f"{W}/dr4std/diagnostics/v2_eim_weights_sweep.json", "w") as f:
            json.dump(results, f, indent=2)

    print("\n================ SUMMARY: DELTA(cf01_100 - 007_001_12.3k) BY REGIME ================", flush=True)
    for r_tag, _, _, _ in REGIMES:
        e100 = results["cf01_mbh_100"]["regimes"][r_tag]
        e12k = results["007_001"]["regimes"][r_tag]
        e30k = results["cf04_mbh_30000"]["regimes"][r_tag]
        d_kin = e100["kinchi2_unweighted"] - e12k["kinchi2_unweighted"]
        d_30k = e30k["kinchi2_unweighted"] - e12k["kinchi2_unweighted"]
        h100_in = sum(e100["hst_ring_chi2"].get(k, 0.0) for k in ("hst_0_15", "hst_15_30", "hst_30_50", "hst_50_100"))
        h12k_in = sum(e12k["hst_ring_chi2"].get(k, 0.0) for k in ("hst_0_15", "hst_15_30", "hst_30_50", "hst_50_100"))
        h100_out = e100["hst_ring_chi2"].get("hst_100_320", 0.0) + e100["hst_ring_chi2"].get("hst_320_400", 0.0)
        h12k_out = e12k["hst_ring_chi2"].get("hst_100_320", 0.0) + e12k["hst_ring_chi2"].get("hst_320_400", 0.0)
        d_gaia = e100["per_ds_kin"].get("gaia_pm", 0) - e12k["per_ds_kin"].get("gaia_pm", 0)
        print(
            f"  {r_tag:20s} | d_kin(100-12k)={d_kin:+8.1f} (POSITIVE => 12.3k IMBH WINS!) | "
            f"HST(<100\")={h100_in - h12k_in:+7.1f} | HST(>100\")={h100_out - h12k_out:+8.1f} | "
            f"Gaia={d_gaia:+7.1f} | d_kin(30k-12k)={d_30k:+8.1f}",
            flush=True,
        )
    print(f"\nDONE in {(time.perf_counter() - t_all) / 60.0:.1f} min -> {W}/dr4std/diagnostics/v2_eim_weights_sweep.json", flush=True)


if __name__ == "__main__":
    main()
