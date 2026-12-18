#!/usr/bin/env python3
"""Part 2 of Multinomial-Floor A/B test: full NNLS re-solves with dynamite-prod (5728c59, KL lambda=10).

Purpose:
  End-to-end A/B test of the zero-knob multinomial sigma floor across ALL 4 veldist histogram
  datasets (hst_pm, gaia_pm, veldist/MUSE, rvs), re-solving orbit weights with dynamite-prod
  (ridge_mode=pearson_kl_mrad, ridge_kl_lambda=10, admm_rho=0.3, admm_polish_gap=1e-6):
    - Group 'pair_a' (4 solves): cf01 (100 Msun) & 007_001 (12.3k Msun), raw vs mfloor
    - Group 'kappa_rest' (5 solves): 012_002, 013_010, 016_010, 005_004, 004_004 under mfloor
      (combined with 007_001_mfloor from pair_a = all 6 kappa models re-solved under mfloor).
  Immediately scores every solved weight vector on all 5 datasets (both raw and mfloor diagonal
  chi2, chi2/cell, SB rms, exact per-star -2lnL on HST/Gaia/MUSE, Gaia & HST radial rings,
  support size nnz and N_eff), writing per-model result.json and atomic summary_combined.json.

Inputs : --group pair_a|kappa_rest|all, optional --mass-mode (e.g. shell_plus_outer_polar)
Outputs: --out-dir (default $W/dr4std/multinomial_ab/resolves)
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import re
import resource
import shutil
import sys
import time
from pathlib import Path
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
RAW_INP = W / "dr4std/grid/input/NGC5139_dr4grid_xeast"
MFLOOR_INP = W / "dr4std/multinomial_ab/input_mfloor"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(W / "dr4std/multinomial_ab"))

import dynamite as dyn  # noqa: E402
from ab_score_6models import VELHIST_DS, contract_pm_group, exact_star_nll, load_meta, weighted_orb_sum  # noqa: E402
from make_mfloor_input import apply_floor, build_pack  # noqa: E402


def build_jobs(group: str) -> list[dict[str, Any]]:
    pair_a = [
        {"id": "cf01_raw_kl10", "label": "cf01", "mode": "raw", "cfg": CF_CFG, "src_out": CF_OUT, "rel": "orblib_000_000/ml02.91/"},
        {"id": "cf01_mfloor_kl10", "label": "cf01", "mode": "mfloor", "cfg": CF_CFG, "src_out": CF_OUT, "rel": "orblib_000_000/ml02.91/"},
        {"id": "007_001_raw_kl10", "label": "007_001", "mode": "raw", "cfg": GRID_CFG, "src_out": GRID_OUT, "rel": "orblib_007_001/ml02.91/"},
        {"id": "007_001_mfloor_kl10", "label": "007_001", "mode": "mfloor", "cfg": GRID_CFG, "src_out": GRID_OUT, "rel": "orblib_007_001/ml02.91/"},
    ]
    kappa_rest = [
        {"id": "012_002_mfloor_kl10", "label": "012_002", "mode": "mfloor", "cfg": GRID_CFG, "src_out": GRID_OUT, "rel": "orblib_012_002/ml02.91/"},
        {"id": "013_010_mfloor_kl10", "label": "013_010", "mode": "mfloor", "cfg": GRID_CFG, "src_out": GRID_OUT, "rel": "orblib_013_010/ml02.88/"},
        {"id": "016_010_mfloor_kl10", "label": "016_010", "mode": "mfloor", "cfg": GRID_CFG, "src_out": GRID_OUT, "rel": "orblib_016_010/ml02.86/"},
        {"id": "005_004_mfloor_kl10", "label": "005_004", "mode": "mfloor", "cfg": GRID_CFG, "src_out": GRID_OUT, "rel": "orblib_005_004/ml02.82/"},
        {"id": "004_004_mfloor_kl10", "label": "004_004", "mode": "mfloor", "cfg": GRID_CFG, "src_out": GRID_OUT, "rel": "orblib_004_004/ml02.91/"},
    ]
    if group == "pair_a":
        return pair_a
    if group == "kappa_rest":
        return kappa_rest
    return pair_a + kappa_rest


def score_weights_full(cfg_raw, model_raw, w: np.ndarray, meta_raw: dict[str, Any]) -> dict[str, Any]:
    """Score one weight vector on all 5 datasets (both raw & mfloor chi2, chi2/cell, SB rms, exact -2lnL, rings)."""
    orblib = model_raw.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=cfg_raw, model=model_raw)
    ws.settings["dataset_weights"] = None
    ws.dataset_weights = {}
    n_orbs = w.size
    orblib.read_vel_histograms(kin_sets=[0], skip_density=False, dtype=np.float32)

    stars = cfg_raw.system.get_unique_triaxial_visible_component()
    obs_values = [k.get_observed_values_and_uncertainties(ws.settings) for k in stars.kinematic_data]
    gap = int(cfg_raw.settings.weight_solver_settings.get("gram_aperture_group", 128))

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
                    t_g = time.perf_counter()
                    orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                    t_rd = time.perf_counter() - t_g
                    ghist = orblib.vel_histograms[si]
                    t_c = time.perf_counter()
                    mod_prj[g0:g1], mod_obs[g0:g1] = contract_pm_group(kins, ghist, w)
                    t_ct = time.perf_counter() - t_c
                    print(f"    [score:{kname} g={g0}:{g1}] read={t_rd:.1f}s contract+rebin={t_ct:.1f}s", flush=True)
                    orblib.vel_histograms[si] = None
                    del ghist
            elif is_pm2d:
                t_g = time.perf_counter()
                orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32)
                t_rd = time.perf_counter() - t_g
                ghist = orblib.vel_histograms[si]
                t_c = time.perf_counter()
                mod_prj[:], mod_obs[:] = contract_pm_group(kins, ghist, w)
                t_ct = time.perf_counter() - t_c
                print(f"    [score:{kname} all] read={t_rd:.1f}s contract+rebin={t_ct:.1f}s", flush=True)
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
            c_raw = np.divide(mod_obs - obs_sc, err_sc, out=np.zeros_like(mod_obs), where=err_sc != 0) ** 2
            sb_rel = (mod_prj - prj_obs) / np.maximum(prj_obs, 1e-30)
            n_pts = int(np.sum(err_sc != 0))

            d_out: dict[str, Any] = {
                "n_ap": n_ap,
                "n_pts": n_pts,
                "chi2_raw": float(c_raw.sum()),
                "chi2_raw_per_cell": round(float(c_raw.sum()) / max(n_pts, 1), 4),
                "sb_rms_pct": round(float(100.0 * np.sqrt(np.mean(sb_rel**2))), 3),
                "sb_max_abs_pct": round(float(100.0 * np.max(np.abs(sb_rel))), 3),
            }

            if kname in VELHIST_DS:
                mm = meta_raw[kname]
                err_fl, _ = apply_floor(obs_full, err_full, mm["n_stars"], mode="max")
                e_fl_sc = err_fl * prj_obs[:, None]
                c_fl = np.divide(mod_obs - obs_sc, e_fl_sc, out=np.zeros_like(mod_obs), where=e_fl_sc != 0) ** 2
                d_out["chi2_mfloor"] = float(c_fl.sum())
                d_out["chi2_mfloor_per_cell"] = round(float(c_fl.sum()) / max(n_pts, 1), 4)

                if "indptr" in mm:
                    h_pos = np.maximum(mod_obs, 0.0)
                    h_nrm = h_pos / np.maximum(h_pos.sum(axis=1, keepdims=True), 1e-30)
                    m_ratio = mod_prj / np.maximum(prj_obs, 1e-30)
                    nll_sh, nll_ex = exact_star_nll(mm["indptr"], mm["cell"], mm["mass"], mm["ap_ptr"], h_nrm, m_ratio)
                    d_out["nll_exact_shape"] = float(nll_sh.sum())
                    d_out["nll_exact_ext"] = float(nll_ex.sum())

                if kname in ("gaia_pm", "hst_pm"):
                    rbin = mm["rbin"]
                    rad_bins = (
                        [(0, 350), (350, 700), (700, 1000), (1000, 1500), (1500, 2000)]
                        if kname == "gaia_pm"
                        else [(0, 30), (30, 100), (100, 200), (200, 400)]
                    )
                    d_out["rings"] = [
                        {
                            "r": [r0, r1],
                            "n_ap": int(((rbin >= r0) & (rbin < r1)).sum()),
                            "chi2_raw": float(c_raw[(rbin >= r0) & (rbin < r1)].sum()),
                            "chi2_mfloor": float(c_fl[(rbin >= r0) & (rbin < r1)].sum()),
                            "nll_shape": float(nll_sh[(rbin >= r0) & (rbin < r1)].sum()),
                        }
                        for r0, r1 in rad_bins if np.any((rbin >= r0) & (rbin < r1))
                    ]
            else:
                d_out["chi2_mfloor"] = d_out["chi2_raw"]
                d_out["chi2_mfloor_per_cell"] = d_out["chi2_raw_per_cell"]

            per_ds[kname] = d_out

    return per_ds


def run_one(
    job: dict[str, Any], out_root: Path, meta_raw: dict[str, Any], mass_mode: str | None, mfloor_kl_lambda: float = 10.0
) -> dict[str, Any]:
    run_dir = out_root / job["id"]
    res_file = run_dir / "result.json"
    if res_file.exists():
        print(f"[{job['id']}] already done, loading {res_file}", flush=True)
        return json.loads(res_file.read_text())

    w_file = run_dir / "weights.npy"
    out_dyn = run_dir / "NGC5139_output"
    if w_file.exists() and (out_dyn / "all_models.ecsv").exists():
        print(f"[{job['id']}] resuming from saved weights.npy (skipping ADMM solve)", flush=True)
        w = np.load(w_file)
        solve_s = 0.0
        logtxt = "".join(Path(f).read_text() for f in glob.glob(str(run_dir / "dynamite*")))
        admm_lines = re.findall(r"(?:ADMM (?:QP: status|done)|MF-WSEQP|WSEQP).*", logtxt)[-3:]
        t_saved = Table.read(out_dyn / "all_models.ecsv")
        dyn_chi2 = float(t_saved["chi2"][0]) if "chi2" in t_saved.colnames else float("nan")
        dyn_kinchi2 = float(t_saved["kinchi2"][0]) if "kinchi2" in t_saved.colnames else float("nan")
    else:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)

        src_out = Path(job["src_out"])
        rel = job["rel"].rstrip("/")
        orb_dir, ml_dir = rel.split("/")

        t_all = Table.read(src_out / "all_models.ecsv")
        row_i = [i for i, r in enumerate(t_all) if str(r["directory"]).strip().rstrip("/") == rel][0]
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
        cfg["io_settings"]["input_directory"] = str(MFLOOR_INP if job["mode"] == "mfloor" else RAW_INP) + "/"
        cfg["io_settings"]["output_directory"] = str(out_dyn) + "/"
        wss = cfg["weight_solver_settings"]
        wss.pop("ridge_lambda", None)
        wss["nnls_solver"] = "mf_wseqp"
        wss["ridge_mode"] = "pearson_kl_mrad"
        wss["ridge_kl_lambda"] = float(mfloor_kl_lambda if job["mode"] == "mfloor" else 10.0)
        wss["mf_wseqp_tol"] = 1e-10
        wss["mf_wseqp_precision"] = "mixed"
        wss["mf_wseqp_max_rounds"] = 60
        if mass_mode is not None:
            wss["intrinsic_mass_mode"] = mass_mode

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
        np.save(w_file, w)
        logtxt = "".join(Path(f).read_text() for f in glob.glob(str(run_dir / "dynamite*")))
        admm_lines = re.findall(r"(?:ADMM (?:QP: status|done)|MF-WSEQP|WSEQP).*", logtxt)[-3:]
        dyn_chi2, dyn_kinchi2 = float(model.chi2), float(model.kinchi2)

    # Score against raw-input config so both chi2_raw and chi2_mfloor + exact -2lnL are evaluated identically
    cfg_score_dict = yaml.safe_load(Path(job["cfg"]).read_text())
    cfg_score_dict["io_settings"]["input_directory"] = str(RAW_INP) + "/"
    cfg_score_dict["io_settings"]["output_directory"] = str(out_dyn) + "/"
    cfg_score_path = run_dir / "config_score_raw.yaml"
    cfg_score_path.write_text(yaml.safe_dump(cfg_score_dict, sort_keys=False))
    c_raw = dyn.config_reader.Configuration(str(cfg_score_path), reset_logging=False, reset_existing_output=False)
    m_raw = c_raw.all_models.get_model_from_row(0)

    t_sc = time.perf_counter()
    ds_scores = score_weights_full(c_raw, m_raw, w, meta_raw)
    score_s = time.perf_counter() - t_sc

    kin_raw = sum(ds_scores[k]["chi2_raw"] for k in ds_scores)
    kin_fl = sum(ds_scores[k]["chi2_mfloor"] for k in ds_scores)
    res = {
        "id": job["id"],
        "label": job["label"],
        "mode": job["mode"],
        "mass_mode": mass_mode or "prod",
        "kl_lambda": float(mfloor_kl_lambda if job["mode"] == "mfloor" else 10.0),
        "solve_s": round(solve_s, 1),
        "score_s": round(score_s, 1),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
        "dyn_chi2": dyn_chi2,
        "dyn_kinchi2": dyn_kinchi2,
        "kinchi2_raw": kin_raw,
        "kinchi2_mfloor": kin_fl,
        "nnz": int((w > 1e-12).sum()),
        "neff": round(float(1.0 / max(float(np.sum(w**2)), 1e-30)), 1),
        "admm_lines": admm_lines,
        "datasets": ds_scores,
    }
    res_file.write_text(json.dumps(res, indent=1))
    print(
        f"[{job['id']}] DONE solve={solve_s:.0f}s score={score_s:.0f}s | "
        f"kin_raw={kin_raw:.1f} kin_mfloor={kin_fl:.1f} nnz={res['nnz']} "
        f"HST_nll={ds_scores['hst_pm']['nll_exact_shape']:.1f} Gaia_nll={ds_scores['gaia_pm']['nll_exact_shape']:.1f} | "
        f"{admm_lines[-1] if admm_lines else ''}",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("pair_a", "kappa_rest", "all"), required=True)
    ap.add_argument("--out-dir", type=Path, default=W / "dr4std/multinomial_ab/resolves")
    ap.add_argument("--mass-mode", default=None)
    ap.add_argument("--mfloor-kl-lambda", type=float, default=10.0)
    args = ap.parse_args()

    assert Path(dyn.__file__).resolve().is_relative_to(CODE_DIR.resolve()), dyn.__file__
    assert dyn.weight_solvers._fast_orblib.available(), "libfast_orblib.so missing in dynamite-prod"

    MFLOOR_INP.parent.mkdir(parents=True, exist_ok=True)
    import fcntl
    with open(MFLOOR_INP.parent / ".mfloor.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not (MFLOOR_INP / "mfloor_manifest.json").exists():
            build_pack(RAW_INP, MFLOOR_INP, mode="max")

    meta_raw = load_meta(RAW_INP)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(args.group)
    for job in jobs:
        run_one(job, args.out_dir, meta_raw, args.mass_mode, args.mfloor_kl_lambda)
        all_done = {p.parent.name: json.loads(p.read_text()) for p in sorted(args.out_dir.glob("*/result.json"))}
        tmp = args.out_dir / f"summary_combined.json.tmp.{args.group}"
        tmp.write_text(json.dumps({"n_done": len(all_done), "results": all_done}, indent=1))
        os.replace(tmp, args.out_dir / "summary_combined.json")
    print(f"[ab_resolve_mfloor] group={args.group} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
