#!/usr/bin/env python3
"""Isolated 8-model scientific counterfactual batch around 007_001.

Strictly isolated in $W/dr4std/counterfactuals/ — NEVER touches live
$W/dr4std/grid/NGC5139_output/ or $W/dynamite-turbo.

Stream A (True-basin pure-kinematics IMBH test, 4 models at 007_001 geometry):
  cf01_mbh_100   : M_BH =   100 M_sun (zero-IMBH null)
  cf02_mbh_3162  : M_BH =  3162 M_sun (log10=3.5 prior floor)
  cf03_mbh_5500  : M_BH =  5500 M_sun (Legacy #1 mass)
  cf04_mbh_30000 : M_BH = 30000 M_sun (high-IMBH anchor)
  (Combined with already-computed 007_001 at 12,287 M_sun -> 5-point curve!)

Stream B (sBH ceiling & Distance D=5.25 kpc test, 4 models at 007_001 geometry):
  cf05_fM_250    : fM_sBH = 2.50 (past 2.0 prior wall)
  cf06_fM_300    : fM_sBH = 3.00
  cf07_D525_ml278: D = 5.25 kpc, ml = 2.78 (PM vxrange/vyrange rescaled by 5.25/5.494)
  cf08_D525_ml284: D = 5.25 kpc, ml = 2.84 (PM vxrange/vyrange rescaled by 5.25/5.494)

Runs two clean PooledModelIterator batches:
  Batch 1 (6 models at D=5.494 kpc): cf01..cf06
  Batch 2 (2 models at D=5.250 kpc): cf07..cf08 (using rescaled PM input copy)
Footprint: 32 integration workers, 1 weight solver (16 MKL threads), ~24 GB RAM.
"""
from __future__ import annotations

import copy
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
ORIG_INPUT = f"{GRID}/input/NGC5139_dr4grid_xeast"
CF_ROOT = f"{W}/dr4std/counterfactuals"

# Exact parameters of new all-time best model 007_001/ml02.91/ (kinchi2 = 554,663.0)
BASE_701 = {
    "m-bh": 12287.173045892288,
    "a-bh": 0.01,
    "mscale-sbh": 1.9611066256753447,
    "rscale-sbh": 0.7205930622221037,
    "c-dh": 5.0,
    "f-dh": 1.0e-6,
    "q-stars": 0.472303078765861,
    "p-stars": 0.9612205931764113,
    "u-stars": 0.9996604824513105,
    "a-vesc": 0.0,
    "ml": 2.9148829414607764,
}


def _clean_env_for_fork():
    env = os.environ.copy()
    for k in list(env):
        if k.startswith(("KMP_", "GOMP_")) or k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env.pop(k, None)
    env["PYTHONPATH"] = f"{W}/dynamite-turbo:" + env.get("PYTHONPATH", "")
    return env


def _build_rescaled_input_d525(dst_input: str):
    """Create D=5.25 kpc input dir: symlink all files, rewrite ONLY PM npz with vxrange/vyrange * (5.25/5.494)."""
    os.makedirs(dst_input, exist_ok=True)
    scale = 5.25 / 5.494
    pm_files = {"hst_veldist_pm_2dhist.npz", "gaia_veldist_pm_2dhist.npz"}
    for fn in os.listdir(ORIG_INPUT):
        src = os.path.join(ORIG_INPUT, fn)
        dst = os.path.join(dst_input, fn)
        if os.path.lexists(dst):
            if fn in pm_files:
                continue
            os.unlink(dst)
        if fn in pm_files:
            z = np.load(src)
            data = {k: z[k] for k in z.files}
            data["vxrange"] = np.asarray(data["vxrange"], dtype=np.float64) * scale
            data["vyrange"] = np.asarray(data["vyrange"], dtype=np.float64) * scale
            np.savez(dst, **data)
            print(f"  [D525] Rescaled {fn} vxrange/vyrange by {scale:.6f}", flush=True)
        else:
            os.symlink(src, dst)


def _run_batch(batch_name: str, dist_mpc: float, input_dir: str, specs: list[tuple[str, dict]]):
    bdir = os.path.join(CF_ROOT, batch_name)
    out_dir = os.path.join(bdir, "NGC5139_output")
    os.makedirs(bdir, exist_ok=True)

    cfg = yaml.safe_load(open(f"{GRID}/config_turbo_v3.yaml"))
    cfg["system_attributes"]["distMPc"] = float(dist_mpc)
    # Widen bounds so m-bh=100 and mscale-sbh=3.0 pass validation cleanly
    cfg["system_components"]["bh"]["parameters"]["m"]["par_generator_settings"]["lo"] = 1.5
    cfg["system_components"]["bh"]["parameters"]["m"]["par_generator_settings"]["hi"] = 5.5
    cfg["system_components"]["sbh"]["parameters"]["mscale"]["par_generator_settings"]["lo"] = -0.5
    cfg["system_components"]["sbh"]["parameters"]["mscale"]["par_generator_settings"]["hi"] = 0.6
    # Remove BayesOpt escape_feasibility (we populate all_models.ecsv directly)
    cfg["parameter_space_settings"]["generator_settings"].pop("escape_feasibility", None)
    cfg["io_settings"]["input_directory"] = input_dir.rstrip("/") + "/"
    cfg["io_settings"]["output_directory"] = out_dir.rstrip("/") + "/"
    # Conservative 32-core footprint for astro-node-12
    mp = cfg["multiprocessing_settings"]
    mp["total_cores"] = 32
    mp["ncpus"] = len(specs)
    mp["orblib_workers"] = 32
    mp["orblib_mkl_threads"] = 16
    mp["ncpus_weights"] = 1
    mp["ncpus_weights_maxtasksperchild"] = 4

    cfg_path = os.path.join(bdir, "config_cf.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # Pre-populate all_models.ecsv if not already created (resume-safe!)
    ecsv_path = os.path.join(out_dir, "all_models.ecsv")
    if not os.path.exists(ecsv_path):
        import dynamite as dyn
        logging.disable(logging.WARNING)
        c = dyn.config_reader.Configuration(cfg_path, reset_logging=False, reset_existing_output=False)
        for k, (tag, overrides) in enumerate(specs):
            ps = copy.deepcopy(BASE_701)
            ps.update(overrides)
            row = dict(ps)
            row["orblib_done"] = False
            row["weights_done"] = False
            row["all_done"] = False
            row["chi2"] = np.nan
            row["kinchi2"] = np.nan
            row["kinmapchi2"] = np.nan
            row["time_modified"] = ""
            row["which_iter"] = 0
            row["directory"] = f"orblib_000_{k:03d}/ml{ps['ml']:05.2f}/"
            c.all_models.table.add_row(row)
        c.all_models.save()
        with open(os.path.join(bdir, "spec_manifest.json"), "w") as f:
            json.dump([{"idx": k, "tag": tag, "overrides": ov} for k, (tag, ov) in enumerate(specs)], f, indent=2)
        print(f"=== [{batch_name}] Initialized {len(specs)} counterfactual models in {ecsv_path} ===", flush=True)
    else:
        print(f"=== [{batch_name}] Resuming existing {ecsv_path} ===", flush=True)

    # Launch PooledModelIterator in a clean child process (no KMP_INIT_AT_FORK deadlock)
    py_code = f"""
import logging, dynamite as dyn
logging.disable(logging.WARNING)
class _NoOp:
    status = {{'stop': False}}
    def generate(self, current_models=None):
        return
c = dyn.config_reader.Configuration({cfg_path!r}, reset_logging=False, reset_existing_output=False)
mi = dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOp(), do_dummy_run=False)
mi.run_iteration()
"""
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-u", "-c", py_code], env=_clean_env_for_fork(), check=True)
    print(f"=== [{batch_name}] Finished in {(time.perf_counter() - t0) / 60.0:.1f} min ===", flush=True)

    # Print results table
    tbl = Table.read(ecsv_path)
    out_rows = []
    for k, (tag, ov) in enumerate(specs):
        r = tbl[k]
        rec = {
            "tag": tag,
            "dist_mpc": dist_mpc,
            "directory": str(r["directory"]),
            "all_done": bool(r["all_done"]),
            "m_bh": float(r["m-bh"]),
            "fM_sbh": float(r["mscale-sbh"]),
            "fr_sbh": float(r["rscale-sbh"]),
            "ml": float(r["ml"]),
            "kinchi2": float(r["kinchi2"]),
            "chi2": float(r["chi2"]),
            "mass_chi2": float(r["chi2"]) - float(r["kinchi2"]),
            "delta_kin_vs_701": float(r["kinchi2"]) - 554663.0303487784,
        }
        out_rows.append(rec)
        print(
            f"  {tag:16s} | D={dist_mpc*1e3:.3f} kpc | M_BH={rec['m_bh']:7.0f} fM={rec['fM_sbh']:.2f} ml={rec['ml']:.3f} | "
            f"kinchi2={rec['kinchi2']:9.1f} (d_701={rec['delta_kin_vs_701']:+8.1f}) mass={rec['mass_chi2']:8.1f}",
            flush=True,
        )
    return out_rows


def main():
    os.makedirs(CF_ROOT, exist_ok=True)
    batch1_specs = [
        ("cf01_mbh_100", {"m-bh": 100.0}),
        ("cf02_mbh_3162", {"m-bh": 3162.2776601683795}),
        ("cf03_mbh_5500", {"m-bh": 5500.0}),
        ("cf04_mbh_30000", {"m-bh": 30000.0}),
        ("cf05_fM_250", {"mscale-sbh": 2.50}),
        ("cf06_fM_300", {"mscale-sbh": 3.00}),
    ]
    batch2_specs = [
        ("cf07_D525_ml278", {"ml": 2.78}),
        ("cf08_D525_ml284", {"ml": 2.84}),
    ]

    d525_input = os.path.join(CF_ROOT, "input_D525")
    _build_rescaled_input_d525(d525_input)

    summary = {"base_007_001": BASE_701, "base_kinchi2": 554663.0303487784, "results": []}
    summary["results"].extend(_run_batch("batch_d5494", 0.005494, ORIG_INPUT, batch1_specs))
    with open(os.path.join(CF_ROOT, "counterfactual_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    summary["results"].extend(_run_batch("batch_d5250", 0.005250, d525_input, batch2_specs))
    with open(os.path.join(CF_ROOT, "counterfactual_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nALL 8 COUNTERFACTUALS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
