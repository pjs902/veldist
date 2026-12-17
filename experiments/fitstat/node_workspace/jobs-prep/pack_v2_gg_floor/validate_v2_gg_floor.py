#!/usr/bin/env python3
"""Fast (~10-14 min) end-to-end validation of Data Pack v2 (v2_gg_floor) on dynamite-prod-v2.

Runs re-solve-only (zero orbit re-integration) using dynamite-prod-v2 (mf_wseqp, fix1b =
shell_plus_outer_polar, pearson_kl_mrad):
  Block A — Native 4-set Pack v2 (012_002, reusing pack_v2_full_rescore_012/orblib_000_000):
    1. pack_v2 baseline (gaussian_core, raw sigma, kl_lambda=10.0)
    2. pack_v2_gg_floor (gg_core + uniform multinomial floor) at kl_lambda=0.35 and 0.50
  Block B — 3-model ranking & zero-HST-regression check (012_002, cf01, 007_001):
    Reuses existing 5-set Grid v1 / cf01 orbit libraries via an isolated 5-set validation view
    with NEW gg_core+floor HST PM (elliptical DR4), Gaia DR4 PM, MUSE LOSVD, floored 18-bin RVS,
    and zero-weighted dummy LVM (dv=1e6, dsigma=1e6 -> chi2_lvm < 1e-8), solving all 3 models
    at kl_lambda=0.50 (plus raw baseline on 012_002/cf01/007_001 via pack_v2 5-set view or
    saved resolves_fix1b).

Reports for every solve:
  - Exact per-star -2 ln L_shape and -2 ln L_ext on HST PM, Gaia DR4 PM, MUSE 1D (and RVS 1D)
  - chi2, chi2/cell, chi2/N_star, SB rms % across all 4 surviving datasets
  - Radial ring diagnostics for HST PM and Gaia DR4 PM
  - Support size nnz, N_eff, and recommended scaled KL lambda = 10 * kinchi2_gg_floor / kinchi2_raw

Outputs: --out-dir/<job_id>/result.json + --out-dir/validation_summary.json
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
CODE_DIR = W / "dynamite-prod-v2"
GRID_CFG = W / "dr4std/grid/config_turbo_v3.yaml"
GRID_OUT = W / "dr4std/grid/NGC5139_output"
CF_CFG = W / "dr4std/counterfactuals/batch_d5494/config_cf.yaml"
CF_OUT = W / "dr4std/counterfactuals/batch_d5494/NGC5139_output"
PACK_V2_ORBLIB_OUT = W / "dr4std/pack_v2_full_rescore_012/NGC5139_output"
PACK_V2_CFG = W / "dr4std/pack_v2_full_rescore_012/config_pack_v2.yaml"
PROD_PACK = W / "dr4std/grid/input/NGC5139_dr4grid_xeast"
PACK_V2_RAW = W / "dr4std/pack_v2"
PACK_V2_GG = W / "dr4std/pack_v2_gg_floor"
GG_WORK = W / "dr4std/pack_v2_gg_work"
V2_WORK = W / "dr4std/pack_v2_work"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(W / "dr4std/multinomial_ab"))

import dynamite as dyn  # noqa: E402
from ab_score_6models import contract_pm_group, exact_star_nll, weighted_orb_sum  # noqa: E402
from make_mfloor_input import apply_floor  # noqa: E402


def load_star_meta(pack_dir: Path, work_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load exact per-star CSR matrices and bin metadata for HST, Gaia, MUSE, RVS."""
    meta: dict[str, dict[str, Any]] = {}
    for kname, fn in [("hst_pm", "hst_veldist_pm_2dhist.npz"), ("gaia_pm", "gaia_veldist_pm_2dhist.npz")]:
        z = np.load(pack_dir / fn)
        ap_id = np.asarray(z["PM_star_aperture"], dtype=np.int64)
        assert np.all(np.diff(ap_id) >= 0), f"{fn}: PM_star_aperture not sorted"
        xbin, ybin = np.asarray(z["xbin"], float), np.asarray(z["ybin"], float)
        n_ap = len(xbin)
        cnt = np.bincount(ap_id, minlength=n_ap)
        ap_ptr = np.zeros(n_ap + 1, dtype=np.int64)
        np.cumsum(cnt, out=ap_ptr[1:])
        meta[kname] = {
            "rbin": np.hypot(xbin, ybin),
            "n_stars": np.asarray(z["nstarbin"], dtype=np.float64),
            "indptr": np.asarray(z["PM_star_indptr"], dtype=np.int64),
            "cell": np.asarray(z["PM_star_cell"], dtype=np.int64),
            "mass": np.asarray(z["PM_star_mass"], dtype=np.float32),
            "ap_ptr": ap_ptr,
        }

    for kname, ecsv, star_fn, work_sub in [
        ("veldist", "veldist_kinematics.ecsv", "veldist_kinematics_stars.npz", "muse_xeast"),
        ("rvs", "rvs_veldist_kinematics.ecsv", "rvs_veldist_kinematics_stars.npz", "rvs_xeast"),
    ]:
        tbl = Table.read(pack_dir / ecsv)
        d: dict[str, Any] = {
            "rbin": np.hypot(np.asarray(tbl["xbin"], float), np.asarray(tbl["ybin"], float)),
            "n_stars": np.asarray(tbl["bin_flux"], dtype=np.float64),
        }
        candidates = [pack_dir / star_fn]
        if work_dir is not None:
            candidates.append(work_dir / work_sub / star_fn)
        star_path = next((p for p in candidates if p.is_file()), None)
        if star_path is not None:
            z = np.load(star_path)
            ap_id = np.asarray(z["LOS_star_aperture"], dtype=np.int64)
            if len(np.unique(ap_id)) <= len(tbl) and np.all(np.diff(ap_id) >= 0) and int(ap_id.max()) < len(tbl):
                cnt = np.bincount(ap_id, minlength=len(tbl))
                ap_ptr = np.zeros(len(tbl) + 1, dtype=np.int64)
                np.cumsum(cnt, out=ap_ptr[1:])
                d.update(
                    indptr=np.asarray(z["LOS_star_indptr"], dtype=np.int64),
                    cell=np.asarray(z["LOS_star_cell"], dtype=np.int64),
                    mass=np.asarray(z["LOS_star_mass"], dtype=np.float32),
                    ap_ptr=ap_ptr,
                )
        meta[kname] = d
    return meta


def build_5set_validation_view(src_v2: Path, dst_view: Path, *, floor_rvs18: bool = True) -> Path:
    """Create a 5-set input directory matching Grid v1 / cf01 orblib slot layout with zero-weight LVM.

    Swaps in src_v2's hst_pm, gaia_pm, veldist (MUSE), and mge.ecsv (all byte-identical
    aperture/bin geometry to Grid v1), uses Grid v1's 18-bin RVS (optionally multinomial-floored),
    and sets LVM dv=1e6, dsigma=1e6 so LVM contributes < 1e-8 to chi2.
    """
    if dst_view.exists():
        shutil.rmtree(dst_view)
    dst_view.mkdir(parents=True)

    # Link matching 4-set files from src_v2
    from_v2 = [
        "hst_veldist_pm_2dhist.npz",
        "hst_veldist_aperture.dat",
        "hst_veldist_bins.dat",
        "gaia_veldist_pm_2dhist.npz",
        "gaia_veldist_aperture.dat",
        "gaia_veldist_bins.dat",
        "veldist_kinematics.ecsv",
        "veldist_aperture.dat",
        "veldist_bins.dat",
        "mge.ecsv",
        "mge_sbh_cmc5e3.ecsv",
    ]
    for fn in from_v2:
        os.symlink((src_v2 / fn).resolve(), dst_view / fn)

    # Link 18-bin RVS geometry from PROD_PACK (required to match 5-set Grid v1 orblibs)
    for fn in ("rvs_veldist_aperture.dat", "rvs_veldist_bins.dat", "lvm_aperture.dat", "lvm_bins.dat"):
        os.symlink((PROD_PACK / fn).resolve(), dst_view / fn)

    # Write 18-bin RVS kinematics (with uniform multinomial floor if requested)
    rvs_tbl = Table.read(PROD_PACK / "rvs_veldist_kinematics.ecsv")
    if floor_rvs18:
        lcols = [c for c in rvs_tbl.colnames if c.startswith("losvd_")]
        dcols = [c for c in rvs_tbl.colnames if c.startswith("dlosvd_")]
        h_raw = np.column_stack([np.asarray(rvs_tbl[c], dtype=np.float64) for c in lcols])
        s_raw = np.column_stack([np.asarray(rvs_tbl[c], dtype=np.float64) for c in dcols])
        n_st = np.asarray(rvs_tbl["bin_flux"], dtype=np.float64)
        s_new, _ = apply_floor(h_raw, s_raw, n_st, mode="max")
        for j, c in enumerate(dcols):
            rvs_tbl[c] = s_new[:, j]
    rvs_tbl.write(dst_view / "rvs_veldist_kinematics.ecsv", format="ascii.ecsv", overwrite=True)

    # Write zero-weight dummy LVM (dv=1e6, dsigma=1e6 -> chi2_lvm < 1e-8)
    lvm_tbl = Table.read(PROD_PACK / "lvm_kins.ecsv")
    lvm_tbl["dv"] = np.full(len(lvm_tbl), 1.0e6, dtype=np.float64)
    if "dsigma" in lvm_tbl.colnames:
        lvm_tbl["dsigma"] = np.full(len(lvm_tbl), 1.0e6, dtype=np.float64)
    lvm_tbl.write(dst_view / "lvm_kins.ecsv", format="ascii.ecsv", overwrite=True)
    return dst_view


def score_weights_full(
    cfg_obj,
    model_obj,
    w: np.ndarray,
    star_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score one weight vector on all kinematic sets in cfg_obj + exact per-star -2 ln L."""
    orblib = model_obj.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=cfg_obj, model=model_obj)
    n_orbs = w.size
    orblib.read_vel_histograms(kin_sets=[0], skip_density=False, dtype=np.float32)

    stars = cfg_obj.system.get_unique_triaxial_visible_component()
    obs_values = [k.get_observed_values_and_uncertainties(ws.settings) for k in stars.kinematic_data]
    gap = int(cfg_obj.settings.weight_solver_settings.get("gram_aperture_group", 128))

    per_ds: dict[str, Any] = {}
    idx_ap = 0
    with getattr(orblib, "hold_decompressed", contextlib.nullcontext)():
        for si, kins in enumerate(stars.kinematic_data):
            kname = kins.name
            n_ap = kins.n_spatial_bins
            prj_obs = np.asarray(ws.projected_masses[idx_ap : idx_ap + n_ap], dtype=np.float64)
            idx_ap += n_ap
            obs_full, err_full = obs_values[si]
            n_cells = obs_full.shape[1]
            is_pm2d = isinstance(kins, dyn.kinematics.ProperMotions)
            mod_prj = np.zeros(n_ap, dtype=np.float64)
            mod_obs = np.zeros((n_ap, n_cells), dtype=np.float64)

            if is_pm2d and n_ap > gap:
                for g0 in range(0, n_ap, gap):
                    g1 = min(g0 + gap, n_ap)
                    orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                    ghist = orblib.vel_histograms[si]
                    mod_prj[g0:g1], mod_obs[g0:g1] = contract_pm_group(kins, ghist, w)
                    orblib.vel_histograms[si] = None
                    del ghist
            elif is_pm2d:
                orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32)
                ghist = orblib.vel_histograms[si]
                mod_prj[:], mod_obs[:] = contract_pm_group(kins, ghist, w)
                orblib.vel_histograms[si] = None
                del ghist
            else:
                if si > 0:
                    orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32)
                ghist = orblib.vel_histograms[si]
                mod_prj[:] = np.asarray(orblib.projected_masses[si], dtype=np.float64).T @ w
                _, _, orb_kins = ws._prepare_kinematic_block(kins, ghist, (obs_full, err_full), prj_obs, ap0=0)
                mod_obs[:] = weighted_orb_sum(orb_kins.reshape(n_orbs, n_ap, n_cells), w)
                if si > 0:
                    orblib.vel_histograms[si] = None
                del orb_kins

            obs_sc = obs_full * prj_obs[:, None]
            err_sc = err_full * prj_obs[:, None]
            c_mat = np.divide(mod_obs - obs_sc, err_sc, out=np.zeros_like(mod_obs), where=err_sc != 0) ** 2
            sb_rel = (mod_prj - prj_obs) / np.maximum(prj_obs, 1e-30)
            n_pts = int(np.sum(err_sc != 0))
            chi2_val = float(c_mat.sum())

            d_out: dict[str, Any] = {
                "n_ap": n_ap,
                "n_pts": n_pts,
                "chi2": chi2_val,
                "chi2_per_cell": round(chi2_val / max(n_pts, 1), 5),
                "sb_rms_pct": round(float(100.0 * np.sqrt(np.mean(sb_rel**2))), 3),
                "sb_max_abs_pct": round(float(100.0 * np.max(np.abs(sb_rel))), 3),
            }

            if kname in star_meta:
                mm = star_meta[kname]
                n_st_tot = float(mm["n_stars"].sum())
                d_out["n_stars_total"] = int(round(n_st_tot))
                d_out["chi2_per_star"] = round(chi2_val / max(n_st_tot, 1.0), 5)
                if "indptr" in mm and len(mm["n_stars"]) == n_ap:
                    h_pos = np.maximum(mod_obs, 0.0)
                    h_nrm = h_pos / np.maximum(h_pos.sum(axis=1, keepdims=True), 1e-30)
                    m_ratio = mod_prj / np.maximum(prj_obs, 1e-30)
                    nll_sh, nll_ex = exact_star_nll(mm["indptr"], mm["cell"], mm["mass"], mm["ap_ptr"], h_nrm, m_ratio)
                    d_out["nll_exact_shape"] = float(nll_sh.sum())
                    d_out["nll_exact_ext"] = float(nll_ex.sum())
                    if kname in ("gaia_pm", "hst_pm"):
                        rbin = mm["rbin"]
                        rad_bins = (
                            [(300, 600), (600, 1000), (1000, 1500), (1500, 2000)]
                            if kname == "gaia_pm"
                            else [(0, 30), (30, 100), (100, 200), (200, 400)]
                        )
                        d_out["rings"] = [
                            {
                                "r": [r0, r1],
                                "n_ap": int(((rbin >= r0) & (rbin < r1)).sum()),
                                "chi2": float(c_mat[(rbin >= r0) & (rbin < r1)].sum()),
                                "nll_shape": float(nll_sh[(rbin >= r0) & (rbin < r1)].sum()),
                            }
                            for r0, r1 in rad_bins
                            if np.any((rbin >= r0) & (rbin < r1))
                        ]
            per_ds[kname] = d_out
    return per_ds


def solve_and_score_one(
    job: dict[str, Any],
    out_root: Path,
    star_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    run_dir = out_root / job["id"]
    res_file = run_dir / "result.json"
    if res_file.exists():
        print(f"[{job['id']}] already done, loading {res_file}", flush=True)
        return json.loads(res_file.read_text())

    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    src_out = Path(job["src_out"])
    rel = job["rel"].rstrip("/")
    orb_dir, ml_dir = rel.split("/")

    t_all = Table.read(src_out / "all_models.ecsv")
    row_i = [i for i, r in enumerate(t_all) if str(r["directory"]).strip().rstrip("/") == rel][0]
    out_dyn = run_dir / "NGC5139_output"
    mod_dir = out_dyn / "models" / orb_dir
    (mod_dir / "datfil").mkdir(parents=True)
    (mod_dir / ml_dir).mkdir(parents=True)

    src_mod = src_out / "models" / orb_dir
    for p in os.listdir(src_mod):
        if p not in ("datfil", ml_dir):
            os.symlink(src_mod / p, mod_dir / p)
    for p in os.listdir(src_mod / "datfil"):
        if not p.endswith(".npz"):
            os.symlink(src_mod / "datfil" / p, mod_dir / "datfil" / p)
    shutil.copy2(src_out / "mass_aper.ecsv", out_dyn / "mass_aper.ecsv")

    t1 = t_all[[row_i]]
    for k in ("weights_done", "all_done"):
        if k in t1.colnames:
            t1[k] = False
    for k in ("chi2", "kinchi2", "kinmapchi2"):
        if k in t1.colnames:
            t1[k] = np.nan
    t1.write(out_dyn / "all_models.ecsv", format="ascii.ecsv", overwrite=True)

    cfg = yaml.safe_load(Path(job["cfg"]).read_text())
    cfg["io_settings"]["input_directory"] = str(Path(job["input_dir"]).resolve()) + "/"
    cfg["io_settings"]["output_directory"] = str(out_dyn.resolve()) + "/"
    cfg.get("parameter_space_settings", {}).get("generator_settings", {}).pop("escape_feasibility", None)
    if job.get("veldist_hist_bins") is not None:
        vcfg = cfg["system_components"]["stars"]["kinematics"]["veldist"]
        vcfg["hist_bins"] = int(job["veldist_hist_bins"])
        vcfg["hist_width"] = float(job["veldist_hist_width"])
    wss = cfg["weight_solver_settings"]
    wss.pop("ridge_lambda", None)
    wss["nnls_solver"] = "mf_wseqp"
    wss["ridge_mode"] = "pearson_kl_mrad"
    wss["ridge_kl_lambda"] = float(job["kl_lambda"])
    wss["mf_wseqp_tol"] = 1e-10
    wss["mf_wseqp_precision"] = "mixed"
    wss["mf_wseqp_max_rounds"] = 60
    wss["intrinsic_mass_mode"] = "shell_plus_outer_polar"  # fix1b

    cfg_path = run_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    c = dyn.config_reader.Configuration(
        str(cfg_path), reset_logging=True, user_logfile=str(run_dir / "dynamite"), reset_existing_output=False
    )
    model = c.all_models.get_model_from_row(0)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    t0 = time.perf_counter()
    model.get_weights(orblib=orblib)
    solve_s = time.perf_counter() - t0

    wt = Table.read(Path(model.directory) / "orbit_weights.ecsv")
    w = np.asarray(wt["weights"], dtype=np.float64)
    np.save(run_dir / "weights.npy", w)
    logtxt = "".join(Path(f).read_text() for f in glob.glob(str(run_dir / "dynamite*")))
    solver_lines = re.findall(r"(?:ADMM (?:QP: status|done)|MF-WSEQP|WSEQP).*", logtxt)[-3:]

    t_sc = time.perf_counter()
    ds_scores = score_weights_full(c, model, w, star_meta)
    score_s = time.perf_counter() - t_sc

    res = {
        "id": job["id"],
        "block": job["block"],
        "label": job["label"],
        "pack_tag": job["pack_tag"],
        "kl_lambda": float(job["kl_lambda"]),
        "mass_mode": "shell_plus_outer_polar",
        "solve_s": round(solve_s, 1),
        "score_s": round(score_s, 1),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
        "dyn_chi2": float(model.chi2),
        "dyn_kinchi2": float(model.kinchi2),
        "nnz": int((w > 1e-12).sum()),
        "neff": round(float(1.0 / max(float(np.sum(w**2)), 1e-30)), 1),
        "solver_lines": solver_lines,
        "datasets": ds_scores,
    }
    res_file.write_text(json.dumps(res, indent=2))
    hst_nll = ds_scores.get("hst_pm", {}).get("nll_exact_shape", float("nan"))
    gaia_nll = ds_scores.get("gaia_pm", {}).get("nll_exact_shape", float("nan"))
    muse_nll = ds_scores.get("veldist", {}).get("nll_exact_shape", float("nan"))
    print(
        f"[{job['id']}] DONE solve={solve_s:.0f}s score={score_s:.0f}s | "
        f"kinchi2={res['dyn_kinchi2']:.1f} nnz={res['nnz']} Neff={res['neff']} | "
        f"HST_nll={hst_nll:.1f} Gaia_nll={gaia_nll:.1f} MUSE_nll={muse_nll:.1f}",
        flush=True,
    )
    return res


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack-raw", type=Path, default=PACK_V2_RAW)
    ap.add_argument("--pack-gg", type=Path, default=PACK_V2_GG)
    ap.add_argument("--out-dir", type=Path, default=W / "dr4std/pack_v2_gg_floor_val")
    ap.add_argument("--block", choices=("native", "3model", "all"), default="all")
    ap.add_argument("--job-id", default=None, help="Internal: run exactly one job in this process (subprocess isolation)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    assert Path(dyn.__file__).resolve().is_relative_to(CODE_DIR.resolve()), dyn.__file__
    assert dyn.weight_solvers._fast_orblib.available(), "libfast_orblib.so missing in dynamite-prod-v2"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Unified exact star-level evaluation metadata from pack_v2_gg_floor so ALL solves
    # (raw vs gg_floor) are scored on the EXACT same per-star likelihood function!
    star_meta = load_star_meta(args.pack_gg, GG_WORK)

    jobs: list[dict[str, Any]] = []
    if args.block in ("native", "all"):
        jobs.extend(
            [
                {
                    "id": "native_012_packv2_raw_kl10",
                    "block": "native_4set",
                    "label": "012_002",
                    "pack_tag": "pack_v2_raw",
                    "kl_lambda": 10.0,
                    "cfg": PACK_V2_CFG,
                    "src_out": PACK_V2_ORBLIB_OUT,
                    "rel": "orblib_000_000/ml02.91/",
                    "input_dir": args.pack_raw,
                },
                {
                    "id": "native_012_gg_floor_kl035",
                    "block": "native_4set",
                    "label": "012_002",
                    "pack_tag": "pack_v2_gg_floor",
                    "kl_lambda": 0.35,
                    "cfg": PACK_V2_CFG,
                    "src_out": PACK_V2_ORBLIB_OUT,
                    "rel": "orblib_000_000/ml02.91/",
                    "input_dir": args.pack_gg,
                },
                {
                    "id": "native_012_gg_floor_kl050",
                    "block": "native_4set",
                    "label": "012_002",
                    "pack_tag": "pack_v2_gg_floor",
                    "kl_lambda": 0.50,
                    "cfg": PACK_V2_CFG,
                    "src_out": PACK_V2_ORBLIB_OUT,
                    "rel": "orblib_000_000/ml02.91/",
                    "input_dir": args.pack_gg,
                },
            ]
        )

    if args.block in ("3model", "all"):
        view_gg = args.out_dir / "input_5set_gg_floor"
        view_raw = args.out_dir / "input_5set_packv2_raw"
        if args.job_id is None or not view_gg.is_dir():
            build_5set_validation_view(args.pack_gg, view_gg, floor_rvs18=True)
        if args.job_id is None or not view_raw.is_dir():
            build_5set_validation_view(args.pack_raw, view_raw, floor_rvs18=False)
        for label, cfg_p, src_o, rel in [
            ("cf01", CF_CFG, CF_OUT, "orblib_000_000/ml02.91/"),
            ("007_001", GRID_CFG, GRID_OUT, "orblib_007_001/ml02.91/"),
            ("012_002", GRID_CFG, GRID_OUT, "orblib_012_002/ml02.91/"),
        ]:
            jobs.append(
                {
                    "id": f"m3v2_{label}_raw_kl10",
                    "block": "3model_5set",
                    "label": label,
                    "pack_tag": "pack_v2_raw",
                    "kl_lambda": 10.0,
                    "cfg": cfg_p,
                    "src_out": src_o,
                    "rel": rel,
                    "input_dir": view_raw,
                    "veldist_hist_bins": 23,
                    "veldist_hist_width": 168.3830257437981,
                }
            )
            jobs.append(
                {
                    "id": f"m3v2_{label}_gg_floor_kl050",
                    "block": "3model_5set",
                    "label": label,
                    "pack_tag": "pack_v2_gg_floor",
                    "kl_lambda": 0.50,
                    "cfg": cfg_p,
                    "src_out": src_o,
                    "rel": rel,
                    "input_dir": view_gg,
                    "veldist_hist_bins": 23,
                    "veldist_hist_width": 168.3830257437981,
                }
            )

    results: dict[str, Any] = {}
    if args.job_id is not None:
        matched = [j for j in jobs if j["id"] == args.job_id]
        assert len(matched) == 1, f"Unknown --job-id {args.job_id}"
        solve_and_score_one(matched[0], args.out_dir, star_meta)
        return

    for job in jobs:
        res_file = args.out_dir / job["id"] / "result.json"
        if res_file.exists():
            print(f"[{job['id']}] already done, loading {res_file}", flush=True)
            results[job["id"]] = json.loads(res_file.read_text())
            continue
        cmd = [
            sys.executable,
            "-u",
            "-W",
            "ignore",
            str(Path(__file__).resolve()),
            "--pack-raw",
            str(args.pack_raw),
            "--pack-gg",
            str(args.pack_gg),
            "--out-dir",
            str(args.out_dir),
            "--block",
            args.block,
            "--job-id",
            job["id"],
        ]
        subprocess.run(cmd, check=True)
        results[job["id"]] = json.loads(res_file.read_text())

    # Merge any sibling-block result.json files so parallel --block native / --block 3model stay race-free
    all_results = {p.parent.name: json.loads(p.read_text()) for p in sorted(args.out_dir.glob("*/result.json"))}
    all_results.update(results)

    # Compute exact scaled KL lambda recommendation and per-star -2 ln L deltas
    summary: dict[str, Any] = {"block": args.block, "results": all_results, "comparisons": {}}
    if "native_012_packv2_raw_kl10" in all_results and "native_012_gg_floor_kl050" in all_results:
        r_raw = all_results["native_012_packv2_raw_kl10"]
        r_gg50 = all_results["native_012_gg_floor_kl050"]
        ratio = r_gg50["dyn_kinchi2"] / max(r_raw["dyn_kinchi2"], 1.0)
        summary["comparisons"]["native_012_kl_scale"] = {
            "kinchi2_raw": r_raw["dyn_kinchi2"],
            "kinchi2_gg_floor_kl050": r_gg50["dyn_kinchi2"],
            "chi2_scale_ratio": round(ratio, 5),
            "recommended_kl_lambda": round(10.0 * ratio, 4),
            "delta_nll_hst_kl050": r_gg50["datasets"]["hst_pm"]["nll_exact_shape"]
            - r_raw["datasets"]["hst_pm"]["nll_exact_shape"],
            "delta_nll_gaia_kl050": r_gg50["datasets"]["gaia_pm"]["nll_exact_shape"]
            - r_raw["datasets"]["gaia_pm"]["nll_exact_shape"],
            "delta_nll_muse_kl050": r_gg50["datasets"]["veldist"].get("nll_exact_shape", float("nan"))
            - r_raw["datasets"]["veldist"].get("nll_exact_shape", float("nan")),
        }
        if "native_012_gg_floor_kl035" in all_results:
            r_gg35 = all_results["native_012_gg_floor_kl035"]
            summary["comparisons"]["native_012_kl_scale"].update(
                {
                    "kinchi2_gg_floor_kl035": r_gg35["dyn_kinchi2"],
                    "delta_nll_hst_kl035": r_gg35["datasets"]["hst_pm"]["nll_exact_shape"]
                    - r_raw["datasets"]["hst_pm"]["nll_exact_shape"],
                    "delta_nll_gaia_kl035": r_gg35["datasets"]["gaia_pm"]["nll_exact_shape"]
                    - r_raw["datasets"]["gaia_pm"]["nll_exact_shape"],
                }
            )

    for label in ("cf01", "007_001", "012_002"):
        k_r = f"m3v2_{label}_raw_kl10"
        k_g = f"m3v2_{label}_gg_floor_kl050"
        if k_r in all_results and k_g in all_results:
            rr, rg = all_results[k_r], all_results[k_g]
            summary["comparisons"][f"m3v2_{label}_gg_vs_raw"] = {
                "kinchi2_raw": rr["dyn_kinchi2"],
                "kinchi2_gg_floor": rg["dyn_kinchi2"],
                "delta_nll_hst": rg["datasets"]["hst_pm"]["nll_exact_shape"]
                - rr["datasets"]["hst_pm"]["nll_exact_shape"],
                "delta_nll_gaia": rg["datasets"]["gaia_pm"]["nll_exact_shape"]
                - rr["datasets"]["gaia_pm"]["nll_exact_shape"],
                "delta_nll_muse": rg["datasets"]["veldist"].get("nll_exact_shape", float("nan"))
                - rr["datasets"]["veldist"].get("nll_exact_shape", float("nan")),
            }

    out_block = args.out_dir / f"validation_summary_{args.block}.json"
    out_block.write_text(json.dumps(summary, indent=2))
    tmp = args.out_dir / f"validation_summary.json.tmp.{args.block}.{os.getpid()}"
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, args.out_dir / "validation_summary.json")
    print(f"\nWROTE {out_block} and {args.out_dir / 'validation_summary.json'}", flush=True)
    print(json.dumps(summary["comparisons"], indent=2), flush=True)


if __name__ == "__main__":
    main()
