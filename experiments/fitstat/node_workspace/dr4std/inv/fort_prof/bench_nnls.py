#!/usr/bin/env python3
"""Profile and benchmark REAL NNLS weight solving on Round-1 orblib_001_001 (read-only)."""
import json, os, shutil, sys, time
from pathlib import Path
import numpy as np
import yaml

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
GRID_DIR = W / "dr4std/grid"
GRID_OUT = GRID_DIR / "NGC5139_output"
BENCH_DIR = W / "dr4std/inv/nnls_bench"

import dynamite as dyn
from threadpoolctl import threadpool_limits

def run_one(label, admm_precision, admm_tol, mkl_threads):
    run_dir = BENCH_DIR / label
    if run_dir.exists():
        shutil.rmtree(run_dir)
    out_dir = run_dir / "NGC5139_output"
    mod_dir = out_dir / "models/orblib_001_001"
    ml_dir = mod_dir / "ml02.66"
    ml_dir.mkdir(parents=True)
    # Symlink read-only Round-1 orblib files into a REAL datfil/ so decompressed temps stay in BENCH_DIR!
    shutil.copy2(GRID_OUT / "mass_aper.ecsv", out_dir / "mass_aper.ecsv")
    src_mod = GRID_OUT / "models/orblib_001_001"
    for p in src_mod.iterdir():
        if p.name in ("ml02.66", "datfil"):
            continue
        os.symlink(p, mod_dir / p.name)
    (mod_dir / "datfil").mkdir()
    for p in (src_mod / "datfil").iterdir():
        os.symlink(p, mod_dir / "datfil" / p.name)
    # Also copy all_models.ecsv containing ONLY row orblib_001_001 (weights_done=False, orblib_done=True)
    from astropy.table import Table
    t = Table.read(GRID_OUT / "all_models.ecsv")
    t1 = t[[i for i, r in enumerate(t) if "001_001" in str(r["directory"])]]
    ref_chi2 = float(t1["chi2"][0])
    ref_kchi2 = float(t1["kinchi2"][0])
    t1["weights_done"] = False
    t1["all_done"] = False
    t1["chi2"] = np.nan
    t1["kinchi2"] = np.nan
    t1.write(out_dir / "all_models.ecsv", format="ascii.ecsv", overwrite=True)

    cfg = yaml.safe_load((GRID_DIR / "config_pooled.yaml").read_text())
    cfg["io_settings"]["output_directory"] = str(out_dir) + "/"
    cfg["weight_solver_settings"]["admm_precision"] = admm_precision
    cfg["weight_solver_settings"]["admm_tol"] = admm_tol
    cfg_path = run_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    prof_path = run_dir / "gram_profile.json"
    os.environ["DYNAMITE_GRAM_PROFILE"] = str(prof_path)
    os.environ["MKL_NUM_THREADS"] = str(mkl_threads)

    with threadpool_limits(limits=mkl_threads, user_api="blas"):
        c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True, user_logfile=False, reset_existing_output=False)
        mod = c.all_models.get_model_from_row(0)
        t0 = time.monotonic()
        orblib = mod.get_orblib()
        ws = mod.get_weights(orblib=orblib)
        dt = time.monotonic() - t0

    prof = json.loads(prof_path.read_text()) if prof_path.exists() else {}
    print(f"\n=== {label} (prec={admm_precision}, tol={admm_tol}, mkl={mkl_threads}) ===", flush=True)
    print(f"  TOTAL wall = {dt:.1f}s ({dt/60:.2f} min) | peak_rss = {prof.get('peak_rss_gib', 0):.2f} GiB", flush=True)
    print(f"  chi2    = {mod.chi2:.3f} (diff vs R1: {mod.chi2 - ref_chi2:+.4f})", flush=True)
    print(f"  kinchi2 = {mod.kinchi2:.3f} (diff vs R1: {mod.kinchi2 - ref_kchi2:+.4f})", flush=True)
    for ph in prof.get("phases", []):
        print(f"    phase {ph['name']:32s}: {ph['seconds']:7.2f}s  rss={ph.get('rss_gib', 0):5.1f} GiB  {ph.get('notes', '')}", flush=True)

def main():
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    run_one("f64_t1e10_m16", "float64", 1e-10, 16)
    run_one("f32_t1e10_m16", "float32", 1e-10, 16)
    run_one("f32_t1e8_m16",  "float32", 1e-8,  16)

if __name__ == "__main__":
    main()
