#!/usr/bin/env python3
"""Read-only evaluation of finalized D=5.25 kpc counterfactual cf07 (ml=2.78) on astro-node-11.

Symlinks ONLY finalized read-only files from batch_d5250/NGC5139_output/models/orblib_000_000/datfil/
into an isolated scratch directory (never writes into batch_d5250) and solves cf07 under:
  1. Grid-v2 Fix 1A+1B+Pareto (uniform_w, 40-shell 0.4% + spherical core + outer polar, Pareto weights)
  2. Grid-v1 Baseline (ridge_lambda=0.03, legacy 16k intrinsic mass, unweighted)
Evaluates unweighted per-dataset chi2 (MUSE, HST PM, LVM, Gaia PM, Gaia RVS), HST radial rings,
and PA-corrected (+14.3 deg) Gaia DR4 PM moments (sigma_R, sigma_T, sigma_T/sigma_R, med v_R).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
sys.path.insert(0, str(W / "dynamite-v2"))
sys.path.insert(0, str(W / "dr4std/grid_v2_bench"))

import dynamite as dyn
import dynamite._fast_orblib as fo
from run_grid_v2_benchmark import audit_model

SRC_CF_DIR = W / "dr4std/counterfactuals/batch_d5250"
SRC_DATFIL = SRC_CF_DIR / "NGC5139_output/models/orblib_000_000/datfil"
SRC_CFG = SRC_CF_DIR / "config_cf.yaml"
WORK_DIR = W / "dr4std/diagnostics/d5250_eval_work"
OUT_JSON = W / "dr4std/diagnostics/d5250_cf07_audit.json"
PARETO_WEIGHTS = {"veldist": 8.0, "hst_pm": 1.0, "lvm": 8.0, "gaia_pm": 4.0, "rvs": 8.0}


def stage_isolated_copy(sub: str) -> tuple[Path, Path]:
    base = WORK_DIR / sub
    out_dir = base / "NGC5139_output"
    mod_dir = out_dir / "models/orblib_000_000"
    datfil = mod_dir / "datfil"
    if base.exists():
        shutil.rmtree(base)
    datfil.mkdir(parents=True, exist_ok=True)
    (mod_dir / "ml02.78").mkdir(parents=True, exist_ok=True)
    # Symlink finalized read-only datfil files (skip any live *_p*.dat symlinks)
    for p in SRC_DATFIL.iterdir():
        if "_p" in p.name and p.is_symlink():
            continue
        if p.name.endswith(".walk.npz"):
            os.symlink(p, datfil / p.name)
        elif p.is_file():
            os.symlink(p, datfil / p.name)
    # Copy mass_aper.ecsv if present
    ma = SRC_CF_DIR / "NGC5139_output/mass_aper.ecsv"
    if ma.exists():
        shutil.copy2(ma, out_dir / "mass_aper.ecsv")
    # Copy all_models.ecsv keeping ONLY row 0 (cf07, ml=2.78) with orblib_done=True, weights_done=False
    from astropy.table import Table
    tbl = Table.read(SRC_CF_DIR / "NGC5139_output/all_models.ecsv")
    t0 = tbl[:1].copy()
    t0["orblib_done"] = True
    t0["weights_done"] = False
    t0["all_done"] = False
    t0.write(out_dir / "all_models.ecsv", format="ascii.ecsv", overwrite=True)
    return base, out_dir


def run_regime(name: str, mode: str) -> dict:
    t0 = time.perf_counter()
    base, out_dir = stage_isolated_copy(name)
    cfg = yaml.safe_load(SRC_CFG.read_text())
    cfg["io_settings"]["output_directory"] = str(out_dir) + "/"
    cfg["legacy_settings"]["directory"] = str(W / "dynamite-v2/legacy_fortran")
    ws = cfg["weight_solver_settings"]
    ws["admm_max_iters"] = 6000
    if mode == "v2_pareto":
        ws.pop("ridge_lambda", None)
        ws["ridge_mode"] = "uniform_w"
        ws["ridge_mu"] = 1.0e5
        ws["ridge_mu_cap"] = 10.0
        ws["intrinsic_mass_mode"] = "shell_plus_outer_polar"
        ws["intrinsic_core_r_arcsec"] = 15.0
        ws["intrinsic_shell_rel_err"] = 0.004
        ws["intrinsic_polar_floor_rel"] = 0.02
        ws["intrinsic_small_shell_thresh"] = 1.0e-6
        ws["intrinsic_small_shell_rel_err"] = 0.02
        ws["admm_tol"] = 5.0e-8
        ws["admm_alpha"] = 1.8
        ws["admm_rho"] = 0.1
        ws["dataset_weights"] = dict(PARETO_WEIGHTS)
    else:
        ws["ridge_mode"] = "column_scaled"
        ws["ridge_lambda"] = 0.03
        ws["intrinsic_mass_mode"] = "legacy"
        ws["admm_tol"] = 1.0e-8
        ws["admm_alpha"] = 1.8
        ws.pop("admm_rho", None)
        ws.pop("dataset_weights", None)

    cfg_path = base / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=False, reset_existing_output=False)
    m = c.all_models.get_model_from_row(0)
    orblib = m.get_orblib()
    m.get_weights(orblib=orblib)
    c.all_models.table["chi2"][0] = float(m.chi2)
    c.all_models.table["kinchi2"][0] = float(m.kinchi2)
    c.all_models.table["weights_done"][0] = True
    c.all_models.table["all_done"][0] = True
    c.all_models.save()

    spec = {"tag": name, "dist_kpc": 5.250, "ml": 2.78, "m-bh": 12287.2}
    res = audit_model(c, 0, spec)
    ev = res["unweighted_eval"]
    meta = res["admm_meta"]
    elapsed = time.perf_counter() - t0
    print(
        f"[{name}] done in {elapsed:.1f}s | ADMM={meta.get('admm_status')} it={meta.get('admm_iterations')} | "
        f"40-sh max={100*res['shell40_max_abs_err']:.2f}% ap9={res['hst_ap9_sb_ratio']:.4f} | "
        f"unw_kin={ev['kinchi2_unweighted']:.1f} Gaia={ev['per_ds_kin'].get('gaia_pm',0):.1f} "
        f"MUSE={ev['per_ds_kin'].get('veldist',0):.1f} LVM={ev['per_ds_kin'].get('lvm',0):.1f} RVS={ev['per_ds_kin'].get('rvs',0):.1f}",
        flush=True,
    )
    for gr in ev["gaia_rings_pa_corrected"]:
        print(
            f"   Gaia {gr['r0']:4.0f}-{gr['r1']:4.0f}: sigR mod={gr['model']['med_sigR']:.2f} dat={gr['data']['med_sigR']:.2f} | "
            f"sigT mod={gr['model']['med_sigT']:.2f} dat={gr['data']['med_sigT']:.2f} | "
            f"T/R mod={gr['model']['sigT_over_sigR']:.3f} dat={gr['data']['sigT_over_sigR']:.3f} | vR={gr['model']['med_vR']:+.2f}",
            flush=True,
        )
    shutil.rmtree(base, ignore_errors=True)
    res["elapsed_s"] = elapsed
    return res


def main() -> None:
    os.environ["OMP_PROC_BIND"] = "false"
    os.environ["KMP_BLOCKTIME"] = "0"
    os.environ.pop("KMP_AFFINITY", None)
    os.environ.pop("OMP_WAIT_POLICY", None)
    assert fo.available(), "libfast_orblib.so missing"
    fo.set_omp_threads(16)
    out = {}
    out["cf07_d5250_v2_pareto"] = run_regime("cf07_d5250_v2_pareto", "v2_pareto")
    out["cf07_d5250_v1_baseline"] = run_regime("cf07_d5250_v1_baseline", "v1_baseline")
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
