#!/usr/bin/env python3
"""Tier 3A Prototype: Multi-Fidelity Co-Kriging GP (AR1: LF dithering=1 + HF dithering=3).

Part 1: Real omega Cen DR4 correlation test
  - Runs 6 diverse models from run12_v3_clean at dithering=1 (1/27th trajectories!)
    using dynamite-turbo v3 on astro-node-12 (12 cores -> ~2 min integration!),
    computes exact NNLS kinchi2, and compares against their known dithering=3
    kinchi2 from run12_v3_summary.json (Pearson r, Spearman rho, residual std,
    and wall-clock cost ratio).

Part 2: AR(1) Co-Kriging Multi-Fidelity GP posterior benchmark
  - Tests a warped AR(1) multi-fidelity GP:
      g_LF(theta) ~ GP_1
      g_HF(theta) = rho * g_LF(theta) + delta(theta),   delta ~ GP_2
    on our 7D curved-banana Schwarzschild truth with realistic LF bias + noise
    matching Part 1's measured omega Cen dithering=1 residual!
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
import numpy as np

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
sys.path.insert(0, f"{W}/pocomc_pkgs")
sys.path.insert(0, f"{W}/dynamite-turbo")
sys.path.insert(0, f"{W}/dr4std/inference")


def _enable_full_threads(n: int = 16):
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["OMP_NUM_THREADS"] = str(n)
    try:
        ctypes.CDLL("libgomp.so.1").omp_set_num_threads(ctypes.c_int(n))
    except Exception:
        pass
    try:
        ctypes.CDLL("libmkl_rt.so").MKL_Set_Num_Threads(ctypes.c_int(n))
    except Exception:
        pass


def run_part1_real_dith1(model_indices=(0, 2, 4, 6, 8, 10)):
    """Run 6 real run12_v3_clean models at dithering=1 and compare vs dithering=3."""
    import dynamite as dyn
    from astropy.table import Table

    src_dir = f"{W}/dr4std/inv/turbo_round_test/run12_v3_clean"
    summary_path = f"{W}/dr4std/inv/turbo_round_test/run12_v3_summary.json"
    with open(summary_path) as f:
        ref_sum = json.load(f)
    ref_by_idx = {m["model_idx"]: m for m in ref_sum["models"]}

    out_root = f"{W}/turbo-v4-proto/mf_dith1"
    out_dir = f"{out_root}/NGC5139_output"
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # Build dithering=1 config on 12 cores (fast, polite on astro-node-12)
    src_cfg = sorted(Path(src_dir).glob("*.yaml"))[0].read_text()
    cfg_txt = src_cfg
    cfg_txt = re.sub(r"dithering:\s*\d+", "dithering: 1", cfg_txt)
    cfg_txt = re.sub(r"output_directory:.*", f"output_directory: {out_dir}/", cfg_txt)
    cfg_txt = re.sub(r"total_cores:\s*\d+", "total_cores: 16", cfg_txt)
    cfg_txt = re.sub(r"orblib_workers:\s*\d+", "orblib_workers: 16", cfg_txt)
    cfg_txt = re.sub(r"orblib_box_chunks:\s*\d+", "orblib_box_chunks: 4", cfg_txt)
    cfg_txt = re.sub(r"orblib_tube_chunks:\s*\d+", "orblib_tube_chunks: 4", cfg_txt)
    cfg_txt = re.sub(r"ncpus_weights:\s*\d+", "ncpus_weights: 1", cfg_txt)
    cfg_txt = re.sub(r"orblib_mkl_threads:\s*\d+", "orblib_mkl_threads: 16", cfg_txt)
    cfg_txt = re.sub(r"defer_orblib_compress:\s*\w+", "defer_orblib_compress: true", cfg_txt)
    cfg_txt = re.sub(r"keep_uncompressed_orblib:\s*\w+", "keep_uncompressed_orblib: true", cfg_txt)
    cfg_path = f"{out_root}/config_dith1.yaml"
    Path(cfg_path).write_text(cfg_txt)

    # Instantiate fresh Configuration, then add the 6 selected rows cleanly
    tbl_src = Table.read(f"{src_dir}/NGC5139_output/all_models.ecsv")
    c = dyn.config_reader.Configuration(cfg_path, reset_logging=False, reset_existing_output=True)
    tbl = c.all_models.table
    par_names = set(c.parspace.par_names)
    for idx in model_indices:
        r_src = tbl_src[idx]
        row_vals = []
        for colname in tbl.colnames:
            if colname in par_names:
                row_vals.append(float(r_src[colname]))
            elif colname == "which_iter":
                row_vals.append(0)
            elif colname == "directory":
                row_vals.append("")
            elif colname == "time_modified":
                row_vals.append(str(np.datetime64("now", "s")))
            elif colname in ("orblib_done", "weights_done", "all_done"):
                row_vals.append(False)
            else:
                row_vals.append(tbl.columns[colname].dtype.type(None))
        tbl.add_row(row_vals)
    c.all_models.save()

    class _NoOpGen:
        def __init__(self):
            self.status = {"stop": False}
        def generate(self, current_models=None):
            return

    t0 = time.perf_counter()
    mi = dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOpGen(), do_dummy_run=False)
    mi.run_iteration()
    wall_s = time.perf_counter() - t0

    tbl_done = Table.read(f"{out_dir}/all_models.ecsv")
    hf_kin = np.array([ref_by_idx[i]["kinchi2_v3"] for i in model_indices], dtype=float)
    lf_kin = np.array([float(tbl_done["kinchi2"][k]) for k in range(len(model_indices))], dtype=float)
    hf_tot = np.array([ref_by_idx[i]["chi2_v3"] for i in model_indices], dtype=float)
    lf_tot = np.array([float(tbl_done["chi2"][k]) for k in range(len(model_indices))], dtype=float)

    from scipy.stats import spearmanr, pearsonr
    r_kin, _ = pearsonr(lf_kin, hf_kin)
    rho_kin, _ = spearmanr(lf_kin, hf_kin)
    # Linear regression HF ~ a * LF + b
    slope, intercept = np.polyfit(lf_kin, hf_kin, 1)
    resid = hf_kin - (slope * lf_kin + intercept)
    diff_raw = hf_kin - lf_kin

    print(f"\n=== TIER 3A: REAL OMEGA CEN dithering=1 vs dithering=3 ({len(model_indices)} models, {wall_s/60:.2f} min on 16c) ===", flush=True)
    for k, midx in enumerate(model_indices):
        print(
            f"  m{midx:02d}: HF(dith=3)={hf_kin[k]:9.1f} | LF(dith=1)={lf_kin[k]:9.1f} | "
            f"HF-LF={diff_raw[k]:+8.1f} | lin_resid={resid[k]:+7.1f}",
            flush=True,
        )
    print(
        f"  Pearson r = {r_kin:.6f} | Spearman rho = {rho_kin:.6f} | "
        f"slope = {slope:.4f} | lin_resid RMS = {np.sqrt(np.mean(resid**2)):.1f} | "
        f"raw (HF-LF) = {np.mean(diff_raw):+.1f} +/- {np.std(diff_raw):.1f}",
        flush=True,
    )

    # Clean up heavy uncompressed .dat files right after measuring!
    shutil.rmtree(f"{out_dir}/models", ignore_errors=True)

    res = {
        "model_indices": list(model_indices),
        "wall_s_16c": float(wall_s),
        "min_per_model_16c": float(wall_s / 60.0 / len(model_indices)),
        "hf_kin": hf_kin.tolist(),
        "lf_kin": lf_kin.tolist(),
        "pearson_r": float(r_kin),
        "spearman_rho": float(rho_kin),
        "slope": float(slope),
        "intercept": float(intercept),
        "lin_resid_rms": float(np.sqrt(np.mean(resid ** 2))),
        "raw_diff_mean": float(np.mean(diff_raw)),
        "raw_diff_std": float(np.std(diff_raw)),
    }
    with open(f"{out_root}/tier3a_real_dith1_results.json", "w") as f:
        json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    run_part1_real_dith1()
