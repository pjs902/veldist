#!/usr/bin/env python3
"""End-to-end 3-model benchmark & self-consistency audit for $W/dynamite-v2 (Grid v2).

Strictly isolated in $W/dr4std/grid_v2_bench/ (zero writes to baseline $W/dr4std/grid/
or $W/dynamite-turbo). Tests:
  0. bench_00_m100_const : M_BH = 100 Msun,    alpha-seg = 0.0, ml = 2.915 (Constant-M/L null)
  1. bench_01_m20k_const : M_BH = 20,000 Msun, alpha-seg = 0.0, ml = 2.915 (Constant-M/L IMBH)
  2. bench_02_m20k_optb  : M_BH = 20,000 Msun, alpha-seg = 1.0, ml = 2.680 (Option-B U-shaped M/L)
All with physical sBH (mscale=1.0, rscale=1.0), quad_nth=8, quad_nph=8, Fix 1A (uniform_w),
Fix 1B (shell_plus_outer_polar), Fix 1C (ADMM optimal verification), and Fix 3b (Pareto weights).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
# Ensure dynamite-v2 is FIRST on sys.path (never dynamite-turbo!)
sys.path.insert(0, str(W / "dynamite-v2"))
sys.path.insert(0, str(W / "dr4std/diagnostics"))

import dynamite as dyn  # noqa: E402

BASE_CFG = W / "dr4std/grid/config_turbo_v3.yaml"
BASE_INPUT = W / "dr4std/grid/input/NGC5139_dr4grid_xeast"
SEG_MGE_SRC = W / "dr4std/option_b_ml/mge_seg_limepy_d017.ecsv"
GOOLD26_SRC = W / "dr4std/inference/fast_stars_goold26.ecsv"

BENCH_DIR = W / "dr4std/grid_v2_bench"
BENCH_INPUT = BENCH_DIR / "input"
BENCH_OUTPUT = BENCH_DIR / "NGC5139_output"

PARETO_WEIGHTS = {"veldist": 8.0, "hst_pm": 1.0, "lvm": 8.0, "gaia_pm": 4.0, "rvs": 8.0}

BENCH_MODELS = [
    {
        "tag": "bench_00_m100_const",
        "m-bh": 100.0,
        "alpha-seg": 0.0,
        "ml": 2.915,
        "mscale-sbh": 1.0,
        "rscale-sbh": 1.0,
        "q-stars": 0.4723,
        "p-stars": 0.9612,
        "u-stars": 0.9997,
    },
    {
        "tag": "bench_01_m20k_const",
        "m-bh": 20000.0,
        "alpha-seg": 0.0,
        "ml": 2.915,
        "mscale-sbh": 1.0,
        "rscale-sbh": 1.0,
        "q-stars": 0.4723,
        "p-stars": 0.9612,
        "u-stars": 0.9997,
    },
    {
        "tag": "bench_02_m20k_optb",
        "m-bh": 20000.0,
        "alpha-seg": 1.0,
        "ml": 2.680,
        "mscale-sbh": 1.0,
        "rscale-sbh": 1.0,
        "q-stars": 0.4723,
        "p-stars": 0.9612,
        "u-stars": 0.9997,
    },
]


def stage_input_dir(seg_mge_path: Path) -> None:
    BENCH_INPUT.mkdir(parents=True, exist_ok=True)
    for item in BASE_INPUT.iterdir():
        dst = BENCH_INPUT / item.name
        if not dst.exists() and not dst.is_symlink():
            os.symlink(item, dst)
    shutil.copy2(seg_mge_path, BENCH_INPUT / seg_mge_path.name)


def build_config(
    cfg_path: Path,
    seg_mge_name: str,
    total_cores: int,
    admm_rho: float | None,
    use_pareto: bool,
    ridge_mu: float,
) -> dict:
    cfg = yaml.safe_load(BASE_CFG.read_text())

    # 1. System components: widen m-bh to 100 Msun, bound rscale-sbh >= 0.85, add Option-B seg
    cfg["system_components"]["bh"]["parameters"]["m"]["par_generator_settings"]["lo"] = 2.0
    cfg["system_components"]["bh"]["parameters"]["m"]["par_generator_settings"]["hi"] = 5.0
    cfg["system_components"]["sbh"]["parameters"]["mscale"]["par_generator_settings"]["lo"] = -0.60206
    cfg["system_components"]["sbh"]["parameters"]["mscale"]["par_generator_settings"]["hi"] = 0.30103
    cfg["system_components"]["sbh"]["parameters"]["rscale"]["par_generator_settings"]["lo"] = -0.07058
    cfg["system_components"]["sbh"]["parameters"]["rscale"]["par_generator_settings"]["hi"] = 0.30103
    cfg["system_components"]["seg"] = {
        "type": "MassSegregationMGE",
        "mge_pot": seg_mge_name,
        "include": True,
        "parameters": {
            "alpha": {
                "par_generator_settings": {"lo": 0.0, "hi": 1.5, "step": 0.25, "minstep": 0.05},
                "fixed": False,
                "value": 1.0,
                "logarithmic": False,
                "LaTeX": r"$\alpha_{\mathrm{seg}}$",
            }
        },
    }
    cfg["system_parameters"]["ml"]["par_generator_settings"]["lo"] = 2.1
    cfg["system_parameters"]["ml"]["par_generator_settings"]["hi"] = 3.4

    # 2. Orbit library settings: quad_nth=8, quad_nph=8 (6.25x lower outer Poisson noise)
    cfg["orblib_settings"]["quad_nr"] = 40
    cfg["orblib_settings"]["quad_nth"] = 8
    cfg["orblib_settings"]["quad_nph"] = 8

    # 3. Weight solver settings: Fix 1A + Fix 1B + Fix 1C + Fix 3b
    ws = cfg["weight_solver_settings"]
    ws.pop("ridge_lambda", None)
    ws["ridge_mode"] = "uniform_w"
    ws["ridge_mu"] = float(ridge_mu)
    ws["ridge_mu_cap"] = 10.0
    ws["intrinsic_mass_mode"] = "shell_plus_outer_polar"
    ws["intrinsic_core_r_arcsec"] = 15.0
    ws["intrinsic_shell_rel_err"] = 0.004
    ws["intrinsic_polar_floor_rel"] = 0.02
    ws["intrinsic_small_shell_thresh"] = 1.0e-6
    ws["intrinsic_small_shell_rel_err"] = 0.02
    ws["admm_tol"] = 5.0e-8
    ws["admm_alpha"] = 1.8
    ws["admm_max_iters"] = 6000
    if admm_rho is not None:
        ws["admm_rho"] = float(admm_rho)
    else:
        ws.pop("admm_rho", None)
    if use_pareto:
        ws["dataset_weights"] = dict(PARETO_WEIGHTS)
    else:
        ws.pop("dataset_weights", None)

    # 4. Generator & EscapeFeasibility (Goold+26 12-star table)
    cfg["parameter_space_settings"]["generator_type"] = "SpecificModels"
    ef_args = cfg["parameter_space_settings"]["generator_settings"]["escape_feasibility"]["args"]
    if GOOLD26_SRC.exists():
        ef_args["fast_stars"] = str(GOOLD26_SRC)

    # 5. I/O & Multiprocessing (isolated in BENCH_DIR, using dynamite-v2 Fortran!)
    cfg["io_settings"]["input_directory"] = str(BENCH_INPUT) + "/"
    cfg["io_settings"]["output_directory"] = str(BENCH_OUTPUT) + "/"
    cfg["legacy_settings"]["directory"] = str(W / "dynamite-v2/legacy_fortran")

    mp = cfg["multiprocessing_settings"]
    mp["total_cores"] = int(total_cores)
    mp["ncpus"] = 3
    mp["orblib_workers"] = int(total_cores)
    mp["orblib_mkl_threads"] = min(16, max(4, int(total_cores) // 3))
    mp["ncpus_weights"] = 3
    mp["keep_uncompressed_orblib"] = False

    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg


def _gaia_ring_moments(
    gaia_kin,
    mod_hists: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    pa_deg: float = 14.3,
) -> list[dict]:
    """Compute PA-corrected (+14.3 deg) radial Gaia DR4 PM moments (sigma_R, sigma_T, sigma_T/sigma_R, med v_R)."""
    x0 = np.asarray(gaia_kin.data["xbin"], dtype=float)
    y0 = np.asarray(gaia_kin.data["ybin"], dtype=float)
    # Rotate unrotated sky (xbin, ybin) into kinematic major-axis frame (+14.3 deg CCW)
    ang = np.deg2rad(pa_deg)
    ca, sa = np.cos(ang), np.sin(ang)
    xr = x0 * ca - y0 * sa
    yr = x0 * sa + y0 * ca
    R = np.hypot(xr, yr)
    phi = np.arctan2(yr, xr)

    obs_hists = np.asarray(gaia_kin.data["PM_2dhist"], dtype=float)
    if obs_hists.shape[0] != len(x0):
        obs_hists = np.moveaxis(obs_hists, -1, 0)
    vxr = float(np.asarray(gaia_kin.data["vxrange"]).ravel()[0])
    vyr = float(np.asarray(gaia_kin.data["vyrange"]).ravel()[0])
    vx_e = np.linspace(-vxr, vxr, obs_hists.shape[1] + 1)
    vy_e = np.linspace(-vyr, vyr, obs_hists.shape[2] + 1)
    VX_m, VY_m = np.meshgrid(vx, vy, indexing="ij")
    VX_d, VY_d = np.meshgrid(0.5 * (vx_e[:-1] + vx_e[1:]), 0.5 * (vy_e[:-1] + vy_e[1:]), indexing="ij")

    def _moments_for(hists: np.ndarray, idx: np.ndarray, VX: np.ndarray, VY: np.ndarray) -> dict:
        sR_l, sT_l, vR_l = [], [], []
        for i in idx:
            h = np.maximum(hists[i], 0.0)
            s = h.sum()
            if s <= 0:
                continue
            p = h / s
            cp, sp = np.cos(phi[i]), np.sin(phi[i])
            vR = VX * cp + VY * sp
            vT = -VX * sp + VY * cp
            mR = float(np.sum(p * vR))
            mT = float(np.sum(p * vT))
            sR = float(np.sqrt(max(np.sum(p * (vR - mR) ** 2), 0.0)))
            sT = float(np.sqrt(max(np.sum(p * (vT - mT) ** 2), 0.0)))
            sR_l.append(sR)
            sT_l.append(sT)
            vR_l.append(mR)
        med_sR = float(np.median(sR_l)) if sR_l else float("nan")
        med_sT = float(np.median(sT_l)) if sT_l else float("nan")
        return {
            "n_ap": int(len(sR_l)),
            "med_sigR": med_sR,
            "med_sigT": med_sT,
            "sigT_over_sigR": med_sT / med_sR if med_sR > 0 else float("nan"),
            "med_vR": float(np.median(vR_l)) if vR_l else float("nan"),
        }

    rings = [(350, 700), (700, 1100), (1100, 1500), (1500, 2100)]
    out = []
    for r0, r1 in rings:
        idx = np.where((R >= r0) & (R < r1))[0]
        if len(idx) == 0:
            continue
        out.append(
            {
                "ring": f"{r0}_{r1}",
                "r0": r0,
                "r1": r1,
                "r_med": float(np.median(R[idx])),
                "data": _moments_for(obs_hists, idx, VX_d, VY_d),
                "model": _moments_for(mod_hists, idx, VX_m, VY_m),
            }
        )
    return out


def audit_model(c, row_idx: int, spec: dict) -> dict:
    """Self-contained self-consistency + unweighted per-dataset + PA-corrected Gaia audit."""
    row = c.all_models.table[row_idx]
    rel_dir = str(row["directory"])
    out_root = Path(c.settings.io_settings["output_directory"])
    w_path = out_root / "models" / rel_dir / "orbit_weights.ecsv"
    w_tbl = Table.read(w_path, format="ascii.ecsv")
    w = np.asarray(w_tbl["weights"], dtype=np.float64)
    w_f32 = w.astype(np.float32)
    meta = dict(w_tbl.meta)

    m = c.all_models.get_model_from_row(row_idx)
    orblib = m.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=c, model=m)
    # Temporarily disable dataset_weights for pure unweighted chi2 audit
    orig_dw = ws.settings.get("dataset_weights")
    orig_dw_attr = dict(getattr(ws, "dataset_weights", {}) or {})
    ws.settings["dataset_weights"] = None
    ws.dataset_weights = {}

    per_ds_kin: dict[str, float] = {}
    hst_ring_chi2: dict[str, float] = {}
    captured_gaia: list[tuple[int, np.ndarray]] = []
    gaia_vgrid = None
    hst_kin_ref = None
    gaia_kin_ref = None

    orig_prep = ws._prepare_kinematic_block

    def _capture_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=0):
        nonlocal gaia_vgrid, hst_kin_ref, gaia_kin_ref
        obs_k, err_k, orb_k = orig_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=ap0)
        n_o = orb_k.shape[0]
        mod_vec = w @ orb_k.reshape(n_o, -1)
        obs_flat = np.ravel(obs_k)
        err_flat = np.ravel(err_k)
        safe_e = np.where(err_flat != 0.0, err_flat, 1.0)
        res_sq = np.where(err_flat != 0.0, ((mod_vec - obs_flat) / safe_e) ** 2, 0.0)
        per_ds_kin[kins.name] = per_ds_kin.get(kins.name, 0.0) + float(np.sum(res_sq))

        if kins.name == "hst_pm":
            hst_kin_ref = kins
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
            gaia_kin_ref = kins
            y_grp = np.asarray(orb_veldist.y, dtype=np.float32)
            n_o_g, n_vx, n_vy, n_ap_g = y_grp.shape
            mod_flat = w_f32 @ y_grp.reshape(n_o_g, -1)
            mod_grp = np.moveaxis(mod_flat.reshape(n_vx, n_vy, n_ap_g), 2, 0).astype(np.float64)
            captured_gaia.append((ap0, mod_grp))
            if gaia_vgrid is None:
                vx = np.asarray(orb_veldist.x[0], dtype=float)
                vy = np.asarray(orb_veldist.x[1], dtype=float)
                gaia_vgrid = (vx, vy)
        return obs_k, err_k, orb_k

    ws._prepare_kinematic_block = _capture_prep
    gp = ws.construct_gram_and_rhs_blockwise(orblib=orblib, rhs_only=True, chi2_w=w)
    ws.settings["dataset_weights"] = orig_dw
    ws.dataset_weights = orig_dw_attr

    # Exact 40-shell 3D luminous mass ratio from raw orblib.intrinsic_masses
    im_orb = np.asarray(orblib.intrinsic_masses, dtype=np.float64)
    n_orbs, n_r, n_th, n_ph = im_orb.shape
    im_obs = np.asarray(ws.intrinsic_masses, dtype=np.float64).ravel().reshape(n_r, n_th, n_ph)
    sh_obs = im_obs.sum(axis=(1, 2))
    sh_mod = (im_orb.sum(axis=(2, 3)).T) @ w
    sh_ratio = sh_mod / np.maximum(sh_obs, 1e-30)

    # Exact inner HST ap=9 (R=3.54") projected SB ratio
    stars = c.system.get_unique_triaxial_visible_component()
    hst_idx = [i for i, k in enumerate(stars.kinematic_data) if k.name == "hst_pm"][0]
    pm_orb = np.asarray(orblib.projected_masses[hst_idx], dtype=np.float64)
    # ws.projected_masses is flat over all kinematic sets; slice the HST range (orblib.projected_masses is per set)
    ap_start = sum(k.n_spatial_bins for k in stars.kinematic_data[:hst_idx])
    n_ap_hst = stars.kinematic_data[hst_idx].n_spatial_bins
    pm_obs = np.asarray(ws.projected_masses[ap_start : ap_start + n_ap_hst], dtype=np.float64)
    pm_mod = pm_orb.T @ w
    pm_ratio = pm_mod / np.maximum(pm_obs, 1e-30)
    ap9_ratio = float(pm_ratio[9]) if len(pm_ratio) > 9 else float("nan")

    # Assemble PA-corrected Gaia radial moments
    gaia_rings = []
    if captured_gaia and gaia_kin_ref is not None and gaia_vgrid is not None:
        captured_gaia.sort(key=lambda t: t[0])
        mod_gaia_all = np.concatenate([g for _, g in captured_gaia], axis=0)
        gaia_rings = _gaia_ring_moments(gaia_kin_ref, mod_gaia_all, gaia_vgrid[0], gaia_vgrid[1], pa_deg=14.3)

    return {
        "tag": spec["tag"],
        "parset": spec,
        "directory": rel_dir,
        "all_models_chi2": float(row["chi2"]),
        "all_models_kinchi2": float(row["kinchi2"]),
        "admm_meta": {
            k: meta.get(k)
            for k in (
                "admm_status",
                "admm_success",
                "admm_iterations",
                "admm_rho",
                "admm_r_pri",
                "admm_r_dual",
                "admm_elapsed_s",
                "ridge_mode",
                "ridge_mu",
                "intrinsic_mass_mode",
            )
        },
        "nnz_orbits": int(np.sum(w > 1e-12)),
        "shell40_max_abs_err": float(np.max(np.abs(sh_ratio - 1.0))),
        "shell40_core_max_abs_err": float(np.max(np.abs(sh_ratio[:17] - 1.0))),
        "shell40_outer_max_abs_err": float(np.max(np.abs(sh_ratio[17:] - 1.0))),
        "shell40_ratios": [round(float(x), 4) for x in sh_ratio],
        "hst_ap9_sb_ratio": ap9_ratio,
        "hst_max_abs_sb_err": float(np.max(np.abs(pm_ratio - 1.0))),
        "unweighted_eval": {
            "kinchi2_unweighted": float(sum(per_ds_kin.values())),
            "per_ds_kin": per_ds_kin,
            "hst_ring_chi2": hst_ring_chi2,
            "chi2_by_tag": {k: float(v) for k, v in gp.chi2_by_tag.items()},
            "gaia_rings_pa_corrected": gaia_rings,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, default=48)
    ap.add_argument("--admm-rho", type=float, default=0.1)
    ap.add_argument("--ridge-mu", type=float, default=1.0e5)
    ap.add_argument("--no-pareto", action="store_true")
    ap.add_argument("--seg-mge", type=str, default=str(SEG_MGE_SRC))
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.environ["KMP_BLOCKTIME"] = "0"
    os.environ.pop("OMP_WAIT_POLICY", None)
    import dynamite._fast_orblib as _fo
    print(f"[dynamite-v2 benchmark] imported dynamite from: {dyn.__file__} | libfast_orblib={_fo.available()}", flush=True)
    assert "dynamite-v2" in dyn.__file__, f"WRONG dynamite imported: {dyn.__file__}"
    assert _fo.available(), "libfast_orblib.so is NOT loaded in dynamite-v2!"

    if args.reset and BENCH_OUTPUT.exists():
        shutil.rmtree(BENCH_OUTPUT)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    seg_path = Path(args.seg_mge)
    assert seg_path.exists(), f"Missing seg MGE: {seg_path}"
    stage_input_dir(seg_path)

    cfg_path = BENCH_DIR / "config_bench_v2.yaml"
    build_config(
        cfg_path,
        seg_mge_name=seg_path.name,
        total_cores=args.cores,
        admm_rho=args.admm_rho,
        use_pareto=not args.no_pareto,
        ridge_mu=args.ridge_mu,
    )
    print(f"[dynamite-v2 benchmark] wrote {cfg_path}", flush=True)

    c = dyn.config_reader.Configuration(
        str(cfg_path), reset_logging=True, reset_existing_output=args.reset
    )
    # Seed the 3 specific benchmark models if table is empty (exact active_gp_inference schema)
    tbl = c.all_models.table
    if len(tbl) == 0:
        for k, spec in enumerate(BENCH_MODELS):
            ps = c.parspace.get_parset()
            rd = {col: float(ps[col]) for col in ps.colnames}
            for key, val in spec.items():
                if key in rd:
                    rd[key] = float(val)
            ml_val = float(rd["ml"])
            dir_str = f"orblib_000_{k:03d}/ml{ml_val:05.2f}/"
            row_vals = []
            for colname in tbl.colnames:
                if colname in rd:
                    row_vals.append(rd[colname])
                elif colname == "which_iter":
                    row_vals.append(0)
                elif colname == "directory":
                    row_vals.append(dir_str)
                elif colname == "time_modified":
                    row_vals.append(str(np.datetime64("now", "s")))
                elif colname in ("orblib_done", "weights_done", "all_done"):
                    row_vals.append(False)
                else:
                    row_vals.append(tbl.columns[colname].dtype.type(None))
            tbl.add_row(row_vals)
        c.all_models.save()
        print(f"[dynamite-v2 benchmark] seeded {len(BENCH_MODELS)} models", flush=True)

    # Run PooledModelIterator end-to-end!
    class _NoOp:
        status = {"stop": False}

        def generate(self, current_models=None):
            return

    mi = dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOp(), do_dummy_run=False)
    mi.run_iteration()
    elapsed_run = (time.perf_counter() - t0) / 60.0
    print(f"[dynamite-v2 benchmark] PooledModelIterator finished in {elapsed_run:.1f} min", flush=True)

    # Audit every model
    c2 = dyn.config_reader.Configuration(
        str(cfg_path), reset_logging=False, reset_existing_output=False
    )
    audit = {"elapsed_min": elapsed_run, "models": []}
    for i, spec in enumerate(BENCH_MODELS):
        print(f"\n=== Auditing {spec['tag']} (row {i}) ===", flush=True)
        res = audit_model(c2, i, spec)
        audit["models"].append(res)
        am = res["admm_meta"]
        ev = res["unweighted_eval"]
        print(
            f"  {spec['tag']:20s} | ADMM={am['admm_status']} iters={am['admm_iterations']} "
            f"r_pri={am['admm_r_pri']} r_dual={am['admm_r_dual']} t={am['admm_elapsed_s']}s | "
            f"40-sh max={100*res['shell40_max_abs_err']:.2f}% ap9={res['hst_ap9_sb_ratio']:.4f} | "
            f"unw_kin={ev['kinchi2_unweighted']:.1f} Gaia={ev['per_ds_kin'].get('gaia_pm',0):.1f} "
            f"MUSE={ev['per_ds_kin'].get('veldist',0):.1f} LVM={ev['per_ds_kin'].get('lvm',0):.1f} "
            f"RVS={ev['per_ds_kin'].get('rvs',0):.1f}",
            flush=True,
        )

    out_json = BENCH_DIR / "benchmark_v2_audit.json"
    out_json.write_text(json.dumps(audit, indent=2))
    print(f"\nSaved full benchmark audit -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
