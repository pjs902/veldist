#!/usr/bin/env python3
"""3-model Kamann logistic M/L(r) proof-of-concept around 007_001.

Strictly isolated in $W/dr4std/kamann_proto/ — ZERO writes to live
$W/dr4std/grid/NGC5139_output/ or $W/dynamite-turbo.

Uses DYNAMITE's native `mge_pot != mge_lum` separation (zero Fortran or library
edits) to test 3 Kamann logistic M/L(r) profiles at 007_001's exact geometry:
  - kam01_mild  : Upsilon_in=2.95 -> Upsilon_out=2.45, r0=300", k=2 (ratio=1.204)
  - kam02_strong: Upsilon_in=3.15 -> Upsilon_out=2.25, r0=250", k=2 (ratio=1.400)
  - kam03_wide  : Upsilon_in=3.05 -> Upsilon_out=2.30, r0=400", k=2 (ratio=1.326)

For each model, runs:
  1. Full orbit integration + exact production NNLS solve (w_gaia=1) via
     PooledModelIterator (32 workers, 16 MKL threads).
  2. Immediate deep audit on the decompressed orbit library BEFORE cleanup:
     - Per-dataset chi2 (MUSE, HST PM, LVM, Gaia PM, Gaia RVS) + mass_chi2
     - Gaia PM & HST PM radial (sigR, sigT, sigT/sigR, Moors kurtosis)
     - Re-weighted w_gaia=10 solve on the same library to test whether the
       Kamann logistic M/L(r) breaks open the outer Gaia sigma_R virial wall!
"""
from __future__ import annotations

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

from kamann_logistic_ml import build_logistic_mge_table
from gaia_anisotropy_feasibility import _eval_weights_unweighted, _solve_reweighted

GRID = f"{W}/dr4std/grid"
ORIG_INPUT = f"{GRID}/input/NGC5139_dr4grid_xeast"
PROTO_ROOT = f"{W}/dr4std/kamann_proto"

# Exact parameters of new all-time best 007_001/ml02.91/ (kinchi2 = 554,663.0)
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
}

KAMANN_MODELS = [
    {"tag": "kam01_mild",   "ml_in": 2.95, "ml_out": 2.45, "r_ml": 300.0, "k_ml": 2.0},
    {"tag": "kam02_strong", "ml_in": 3.15, "ml_out": 2.25, "r_ml": 250.0, "k_ml": 2.0},
    {"tag": "kam03_wide",   "ml_in": 3.05, "ml_out": 2.30, "r_ml": 400.0, "k_ml": 2.0},
]


def _clean_env_for_fork():
    env = os.environ.copy()
    for k in list(env):
        if k.startswith(("KMP_", "GOMP_")) or k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env.pop(k, None)
    env["PYTHONPATH"] = f"{W}/dynamite-turbo:" + env.get("PYTHONPATH", "")
    return env


def _prepare_input_dir(dst_input: str, ml_ratio: float, r_ml: float, k_ml: float) -> str:
    os.makedirs(dst_input, exist_ok=True)
    for fn in os.listdir(ORIG_INPUT):
        src = os.path.join(ORIG_INPUT, fn)
        dst = os.path.join(dst_input, fn)
        if not os.path.lexists(dst):
            os.symlink(src, dst)
    mge_lum = Table.read(os.path.join(ORIG_INPUT, "mge.ecsv"))
    mge_pot = build_logistic_mge_table(mge_lum, ml_ratio=ml_ratio, r_ml=r_ml, k_ml=k_ml)
    pot_name = "mge_pot_kamann.ecsv"
    mge_pot.write(os.path.join(dst_input, pot_name), format="ascii.ecsv", overwrite=True)
    return pot_name


def _run_one_kamann(spec: dict) -> dict:
    tag = spec["tag"]
    ml_in, ml_out, r_ml, k_ml = spec["ml_in"], spec["ml_out"], spec["r_ml"], spec["k_ml"]
    ml_ratio = ml_in / ml_out

    mdir = os.path.join(PROTO_ROOT, tag)
    in_dir = os.path.join(mdir, "input")
    out_dir = os.path.join(mdir, "NGC5139_output")
    os.makedirs(mdir, exist_ok=True)

    pot_name = _prepare_input_dir(in_dir, ml_ratio=ml_ratio, r_ml=r_ml, k_ml=k_ml)

    cfg = yaml.safe_load(open(f"{GRID}/config_turbo_v3.yaml"))
    cfg["system_components"]["stars"]["mge_pot"] = pot_name
    cfg["system_components"]["stars"]["mge_lum"] = "mge.ecsv"
    cfg["system_parameters"]["ml"]["par_generator_settings"]["lo"] = 1.8
    cfg["system_parameters"]["ml"]["par_generator_settings"]["hi"] = 3.6
    cfg["parameter_space_settings"]["generator_settings"].pop("escape_feasibility", None)
    cfg["io_settings"]["input_directory"] = in_dir + "/"
    cfg["io_settings"]["output_directory"] = out_dir + "/"
    # Keep uncompressed orblib during audit so we don't pay bzip2 decompress twice!
    mp = cfg["multiprocessing_settings"]
    mp["total_cores"] = 32
    mp["ncpus"] = 1
    mp["orblib_workers"] = 32
    mp["orblib_mkl_threads"] = 16
    mp["ncpus_weights"] = 1
    mp["keep_uncompressed_orblib"] = True
    mp["defer_orblib_compress"] = False

    cfg_path = os.path.join(mdir, "config_kamann.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    ecsv_path = os.path.join(out_dir, "all_models.ecsv")
    if not os.path.exists(ecsv_path):
        import dynamite as dyn
        logging.disable(logging.WARNING)
        c = dyn.config_reader.Configuration(cfg_path, reset_logging=False, reset_existing_output=False)
        ps = copy.deepcopy(BASE_701)
        ps["ml"] = float(ml_out)
        row = dict(ps)
        row.update({
            "orblib_done": False, "weights_done": False, "all_done": False,
            "chi2": np.nan, "kinchi2": np.nan, "kinmapchi2": np.nan,
            "time_modified": "", "which_iter": 0,
            "directory": f"orblib_000_000/ml{ml_out:05.2f}/",
        })
        c.all_models.table.add_row(row)
        c.all_models.save()

    print(f"\n=== [{tag}] Integrating & solving Kamann M/L(r): {ml_in}->{ml_out}, r0={r_ml}\" ===", flush=True)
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
    dt_run = time.perf_counter() - t0
    tbl = Table.read(ecsv_path)
    rel_dir = str(tbl[0]["directory"]).strip()
    print(f"  [{tag}] Production run done in {dt_run/60:.1f} min | kinchi2={float(tbl[0]['kinchi2']):.1f} (d701={float(tbl[0]['kinchi2'])-554663.03:+.1f})", flush=True)

    # Audit baseline (w_gaia=1) AND re-weighted (w_gaia=10) on the uncompressed orblib
    w_path = os.path.join(out_dir, "models", rel_dir, "orbit_weights.ecsv")
    w_w1_bak = os.path.join(out_dir, "models", rel_dir, "orbit_weights_w1.ecsv")
    w_w10_path = os.path.join(out_dir, "models", rel_dir, "orbit_weights_w10.ecsv")
    shutil.copy2(w_path, w_w1_bak)
    w_base = np.asarray(Table.read(w_path)["weights"], dtype=np.float64)
    os.environ["MKL_NUM_THREADS"] = "16"
    os.environ["OMP_NUM_THREADS"] = "16"
    eval_w1 = _eval_weights_unweighted(cfg_path, 0, w_base, audit_basis=False)

    # Temporarily re-solve w_gaia=10 (preserve baseline orbit_weights.ecsv on disk)
    import dynamite as dyn
    from dynamite import weight_solvers as ws_mod
    c = dyn.config_reader.Configuration(cfg_path, reset_logging=False, reset_existing_output=False)
    m = c.all_models.get_model_from_row(0)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=m.directory_noml, parset=m.parset)
    ws = ws_mod.NNLS(config=c, model=m)
    orig_prep = ws._prepare_kinematic_block
    inv_sqrt_w = 1.0 / np.sqrt(10.0)
    def _w10_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=0):
        obs_k, err_k, orb_k = orig_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=ap0)
        if kins.name == "gaia_pm":
            err_k = err_k * inv_sqrt_w
        return obs_k, err_k, orb_k
    ws._prepare_kinematic_block = _w10_prep
    t1 = time.perf_counter()
    w10, *_ = ws.solve(orblib, ignore_existing_weights=True)
    print(f"  [{tag}] w_gaia=10 solve done in {time.perf_counter()-t1:.1f}s", flush=True)
    w10_arr = np.asarray(w10, dtype=np.float64)
    if os.path.exists(w_path):
        shutil.copy2(w_path, w_w10_path)
    shutil.copy2(w_w1_bak, w_path)
    del orblib, ws, c
    gc.collect()
    eval_w10 = _eval_weights_unweighted(cfg_path, 0, w10_arr, audit_basis=False)

    # Remove large uncompressed .dat files after audit to save GPFS disk (~30 GB/model)
    datfil = os.path.join(out_dir, "models", "orblib_000_000", "datfil")
    for fn in os.listdir(datfil):
        if fn.endswith(".dat"):
            os.unlink(os.path.join(datfil, fn))

    return {
        "spec": spec,
        "table_kinchi2": float(tbl[0]["kinchi2"]),
        "table_chi2": float(tbl[0]["chi2"]),
        "delta_kin_vs_701": float(tbl[0]["kinchi2"]) - 554663.0303487784,
        "run_min": round(dt_run / 60.0, 2),
        "w1": eval_w1,
        "w10": eval_w10,
    }


def main():
    logging.disable(logging.WARNING)
    os.makedirs(PROTO_ROOT, exist_ok=True)
    out_json = os.path.join(PROTO_ROOT, "kamann_proto_results.json")
    results = json.load(open(out_json)) if os.path.exists(out_json) else {}

    for spec in KAMANN_MODELS:
        tag = spec["tag"]
        if tag in results:
            print(f"[{tag}] Already completed, skipping.", flush=True)
            continue
        results[tag] = _run_one_kamann(spec)
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    print("\n=== SUMMARY: KAMANN LOGISTIC M/L(r) PROOF-OF-CONCEPT (vs 007_001 kinchi2=554,663.0) ===", flush=True)
    for tag, res in results.items():
        for wkey in ("w1", "w10"):
            ev = res[wkey]
            gr = ev["gaia_pm_mod_rings"]
            t = ev["chi2_by_tag"]
            print(
                f"  {tag:13s} ({wkey:3s}) | kin={ev['kinchi2']:9.1f} (d701={ev['kinchi2']-554663.0303487784:+8.1f}) "
                f"mass={ev['mass_chi2']:7.1f} | set+pm: HST={t['set1/']:8.1f} Gaia={t['set3/']:7.1f} "
                f"MUSE={t['set0/']:6.1f} LVM={t['set2/']:6.1f} RVS={t['set4/']:6.1f} | "
                f"Gaia sigT/sigR={[round(x['med_ratio'],3) for x in gr]} | sigR={[round(x['med_sigR'],2) for x in gr]}"
            )
    print("ALL KAMANN PROTOTYPES DONE.", flush=True)


if __name__ == "__main__":
    main()
