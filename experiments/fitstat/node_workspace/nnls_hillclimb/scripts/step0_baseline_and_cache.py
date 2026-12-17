#!/usr/bin/env python3
"""Step 0 NNLS Hill-Climbing Baseline & Exact Gram Cache Builder on orblib_012_002.

Purpose:
  1. Stage a clean plain-`.dat` copy of `orblib_012_002/ml02.91` (mirroring Grid v3
     deferred-compression production mode) under `$W/nnls_hillclimb/libs/012_002_plain/`.
  2. Run exact baseline profiles (`DYNAMITE_GRAM_PROFILE` + Cholesky/ADMM/polish
     breakdown) of `$W/dynamite-prod` @ `5728c59` (16 threads) on three production
     regimes:
       - `012_plain_kl10_prod`:   KL lambda=10, prod (legacy) intrinsic mass rows
       - `012_plain_kl10_fix1b`:  KL lambda=10, fix1b (shell_plus_outer_polar) mass rows
       - `012_plain_ridge003_prod`: ridge_lambda=0.03, prod mass rows
  3. Save exact un-ridged upper-triangular Gram + metadata for `012_prod` and
     `012_fix1b` into `$W/nnls_hillclimb/cache/` so Track B QP solvers can benchmark
     on the exact 45,000x45,000 matrices without rebuilding Gram.

Inputs:
  - `$W/dynamite-prod` (read-only)
  - `$W/dr4std/grid/NGC5139_output/models/orblib_012_002/` (read-only)
  - `$W/dr4std/grid/config_turbo_v3.yaml` (read-only)

Outputs:
  - `$W/nnls_hillclimb/runs/<tag>/{result.json,gram_profile.json,weights.npy}`
  - `$W/nnls_hillclimb/cache/{012_prod,012_fix1b}/{P_upper.bin,meta.npz}`
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
DYN_PROD = f"{W}/dynamite-prod"
GRID = f"{W}/dr4std/grid"
GRID_OUT = f"{GRID}/NGC5139_output"
HC = f"{W}/nnls_hillclimb"
LBZIP2 = "/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/lbzip2"


def stage_plain_library(orb_dir: str, ml_dir: str, dest_name: str, threads: int = 16) -> tuple[str, dict[str, float]]:
    """Decompress .bz2 files of orb_dir into a clean plain-.dat staging dir."""
    src = f"{GRID_OUT}/models/{orb_dir}"
    dst = f"{HC}/libs/{dest_name}"
    datfil = f"{dst}/datfil"
    os.makedirs(datfil, exist_ok=True)
    os.makedirs(f"{dst}/{ml_dir}", exist_ok=True)

    for item in os.listdir(src):
        if item in ("datfil", ml_dir):
            continue
        link = f"{dst}/{item}"
        if not os.path.lexists(link):
            os.symlink(f"{src}/{item}", link)

    decomp_times: dict[str, float] = {}
    for item in sorted(os.listdir(f"{src}/datfil")):
        if item.endswith(".npz"):
            continue
        if re.search(r"_\d+\.\d+_p\d+\.dat$", item):
            continue  # skip any active transient decompressed files
        src_p = f"{src}/datfil/{item}"
        dst_p = f"{datfil}/{item}"
        if not os.path.lexists(dst_p):
            os.symlink(src_p, dst_p)
        if item.endswith(".dat.bz2"):
            plain_p = f"{datfil}/{item[:-4]}"
            if not os.path.isfile(plain_p) or os.path.getsize(plain_p) == 0:
                tmp_p = f"{plain_p}.tmp.{os.getpid()}"
                t0 = time.perf_counter()
                cmd = f"{LBZIP2} -d -c -n {threads} {src_p} > {tmp_p}"
                res = subprocess.run(cmd, shell=True, stderr=subprocess.PIPE, check=False)
                if res.returncode != 0:
                    if os.path.exists(tmp_p):
                        os.remove(tmp_p)
                    raise RuntimeError(f"lbzip2 failed on {item}: {res.stderr.decode()}")
                os.replace(tmp_p, plain_p)
                decomp_times[item] = time.perf_counter() - t0
                print(
                    f"[stage] decompressed {item} -> {os.path.getsize(plain_p) / 1e9:.2f} GB "
                    f"in {decomp_times[item]:.2f}s",
                    flush=True,
                )
    return dst, decomp_times


def save_upper_triangle_bin(P: np.ndarray, out_path: str) -> float:
    """Save upper triangle of symmetric column-major P (j=0..p-1, i=0..j) in ~0 temp RAM."""
    t0 = time.perf_counter()
    p = P.shape[0]
    tmp_path = f"{out_path}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as f:
        for j in range(p):
            # Column j, rows 0..j (contiguous when P is F-ordered)
            col = np.ascontiguousarray(P[: j + 1, j], dtype=np.float64)
            f.write(col.tobytes())
    os.replace(tmp_path, out_path)
    return time.perf_counter() - t0


def run_single_baseline(
    tag: str,
    lib_rel: str,
    staged_mod_dir: str,
    wss_overrides: dict,
    wss_unset: list[str],
    cache_name: str | None = None,
) -> dict:
    """Run one timed baseline of $W/dynamite-prod and optionally cache exact Gram."""
    run_dir = f"{HC}/runs/{tag}"
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir)
    os.environ["DYNAMITE_GRAM_PROFILE"] = f"{run_dir}/gram_profile.json"

    if DYN_PROD not in sys.path:
        sys.path.insert(0, DYN_PROD)
    from astropy.table import Table
    import dynamite as dyn
    from dynamite import weight_solvers as ws

    assert os.path.realpath(dyn.__file__).startswith(os.path.realpath(DYN_PROD)), dyn.__file__
    assert ws._fast_orblib.available(), "libfast_orblib.so missing in dynamite-prod"

    orb_dir, ml_dir = lib_rel.rstrip("/").split("/")
    out_dir = f"{run_dir}/NGC5139_output/"
    mod_dir = f"{out_dir}models/{orb_dir}/"
    os.makedirs(f"{mod_dir}{ml_dir}", exist_ok=True)
    for item in os.listdir(staged_mod_dir):
        if item == ml_dir:
            continue
        os.symlink(f"{staged_mod_dir}/{item}", f"{mod_dir}{item}")
    shutil.copy2(f"{GRID_OUT}/mass_aper.ecsv", f"{out_dir}mass_aper.ecsv")

    t_all = Table.read(f"{GRID_OUT}/all_models.ecsv")
    row_i = [i for i, r in enumerate(t_all) if str(r["directory"]) == lib_rel][0]
    row = t_all[row_i]
    t1 = t_all[[row_i]]
    for k in ("weights_done", "all_done"):
        if k in t1.colnames:
            t1[k] = False
    for k in ("chi2", "kinchi2", "kinmapchi2"):
        if k in t1.colnames:
            t1[k] = np.nan
    t1.write(f"{out_dir}all_models.ecsv", format="ascii.ecsv", overwrite=True)

    cfg = yaml.safe_load(open(f"{GRID}/config_turbo_v3.yaml"))
    cfg["io_settings"]["output_directory"] = out_dir
    wss = cfg["weight_solver_settings"]
    for k in wss_unset:
        wss.pop(k, None)
    wss.update(wss_overrides)
    cfg_path = f"{run_dir}/config.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"), sort_keys=False)

    # Instrument Gram, Cholesky, ADMM loop, and polish without modifying dynamite-prod.
    timings: dict[str, float] = {}
    cache_saved: dict[str, object] = {}

    orig_gram = ws.NNLS.construct_gram_and_rhs_blockwise
    orig_dpotrf = ws.dpotrf
    orig_polish_attempt = ws._AdmmPolish._attempt

    def wrapped_gram(self_nnls, orblib, *a, **kw):
        t0 = time.perf_counter()
        gp = orig_gram(self_nnls, orblib, *a, **kw)
        timings["gram_s"] = time.perf_counter() - t0
        if cache_name is not None and gp.P is not None:
            cdir = f"{HC}/cache/{cache_name}"
            os.makedirs(cdir, exist_ok=True)
            t_save = save_upper_triangle_bin(gp.P, f"{cdir}/P_upper.bin")
            # Also extract KL prior vector using the same formula as _ridge_kl_diag
            st = orblib.settings
            n_ang = int(st["nI2"]) * int(st["nI3"])
            m_rad = np.asarray(
                Table.read(os.path.join(orblib.mod_dir, "datfil", "mass_radmass.ecsv"), format="ascii.ecsv")[
                    "mass_radmass"
                ]
            )
            p_kl = self_nnls.total_mass * ws._mrad_orbit_prior(m_rad, n_ang, 1.0e-5)
            np.savez(
                f"{cdir}/meta.npz",
                q=np.asarray(gp.q, dtype=np.float64),
                col_norm=np.asarray(gp.col_norm, dtype=np.float64),
                b_max=np.float64(gp.b_max),
                b_sq_rest=np.float64(gp.b_sq_rest),
                A_mass=np.asarray(gp.A_mass, dtype=np.float64),
                b_mass=np.asarray(gp.b_mass, dtype=np.float64),
                row0_vec=np.asarray(gp.row0_vec, dtype=np.float64),
                b0=np.float64(gp.b0),
                total_mass=np.float64(self_nnls.total_mass),
                p_kl=p_kl,
            )
            timings["cache_save_s"] = t_save
            cache_saved["dir"] = cdir
            print(f"[{tag}] saved exact Gram cache to {cdir} in {t_save:.2f}s", flush=True)
        return gp

    def wrapped_dpotrf(a, *args, **kwargs):
        t0 = time.perf_counter()
        out = orig_dpotrf(a, *args, **kwargs)
        dt = time.perf_counter() - t0
        if a.shape[0] >= 40000:
            timings["chol_45k_s"] = timings.get("chol_45k_s", 0.0) + dt
        else:
            timings["chol_sub_s"] = timings.get("chol_sub_s", 0.0) + dt
            timings["chol_sub_calls"] = timings.get("chol_sub_calls", 0) + 1
        return out

    def wrapped_polish_attempt(self_p, S):
        t0 = time.perf_counter()
        out = orig_polish_attempt(self_p, S)
        timings["polish_s"] = timings.get("polish_s", 0.0) + (time.perf_counter() - t0)
        return out

    ws.NNLS.construct_gram_and_rhs_blockwise = wrapped_gram
    ws.dpotrf = wrapped_dpotrf
    ws._AdmmPolish._attempt = wrapped_polish_attempt

    try:
        c = dyn.config_reader.Configuration(
            cfg_path,
            reset_logging=True,
            user_logfile=f"{run_dir}/dynamite",
            reset_existing_output=False,
        )
        model = c.all_models.get_model_from_row(0)
        orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
        t0 = time.perf_counter()
        model.get_weights(orblib=orblib)
        total_wall = time.perf_counter() - t0 - timings.get("cache_save_s", 0.0)
    finally:
        ws.NNLS.construct_gram_and_rhs_blockwise = orig_gram
        ws.dpotrf = orig_dpotrf
        ws._AdmmPolish._attempt = orig_polish_attempt

    wt = Table.read(f"{model.directory}orbit_weights.ecsv")
    w = np.asarray(wt["weights"], dtype=np.float64)
    np.save(f"{run_dir}/weights.npy", w)
    logtxt = "".join(open(f).read() for f in glob.glob(f"{run_dir}/dynamite*"))
    admm_lines = re.findall(r"ADMM (?:QP: status|done).*", logtxt)

    # Parse ADMM elapsed from log
    admm_s = np.nan
    for ln in admm_lines:
        m = re.search(r"elapsed=([0-9.]+)s", ln)
        if m:
            admm_s = float(m.group(1))
    admm_iter_s = admm_s - timings.get("chol_45k_s", 0.0) - timings.get("polish_s", 0.0)

    res = {
        "tag": tag,
        "library": lib_rel,
        "settings": wss,
        "wall_s": total_wall,
        "gram_s": timings.get("gram_s", np.nan),
        "admm_total_s": admm_s,
        "chol_45k_s": timings.get("chol_45k_s", 0.0),
        "admm_iter_s": admm_iter_s,
        "polish_s": timings.get("polish_s", 0.0),
        "chol_sub_s": timings.get("chol_sub_s", 0.0),
        "chol_sub_calls": timings.get("chol_sub_calls", 0),
        "cache_save_s": timings.get("cache_save_s", 0.0),
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "chi2_tot": float(model.chi2),
        "chi2_kin": float(model.kinchi2),
        "ref_grid_chi2": float(row["chi2"]),
        "ref_grid_kinchi2": float(row["kinchi2"]),
        "n_support": int(np.sum(w > 0)),
        "sum_w": float(np.sum(w)),
        "meta": {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in wt.meta.items()},
        "admm_lines": admm_lines[-3:],
    }
    json.dump(res, open(f"{run_dir}/result.json", "w"), indent=2)
    print(f"\n=== RESULT {tag} ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="orblib_012_002/ml02.91/")
    ap.add_argument("--stage-name", default="012_002_plain")
    ap.add_argument("--which", nargs="+", default=["kl10_prod", "kl10_fix1b", "ridge003_prod"])
    args = ap.parse_args()

    orb_dir, ml_dir = args.lib.rstrip("/").split("/")
    staged, decomp_times = stage_plain_library(orb_dir, ml_dir, args.stage_name, threads=16)
    if decomp_times:
        json.dump(decomp_times, open(f"{HC}/runs/{args.stage_name}_decomp.json", "w"), indent=2)

    all_res = {}
    if "kl10_prod" in args.which:
        all_res["kl10_prod"] = run_single_baseline(
            tag="step0_012_plain_kl10_prod",
            lib_rel=args.lib,
            staged_mod_dir=staged,
            wss_overrides={
                "ridge_mode": "pearson_kl_mrad",
                "ridge_kl_lambda": 10.0,
                "ridge_kl_prior": "mass_radmass",
                "ridge_kl_prior_floor": 1.0e-5,
                "admm_rho": 0.3,
                "admm_polish_gap": 1.0e-6,
                "admm_max_iters": 20000,
            },
            wss_unset=["ridge_lambda"],
            cache_name="012_prod",
        )
    if "kl10_fix1b" in args.which:
        all_res["kl10_fix1b"] = run_single_baseline(
            tag="step0_012_plain_kl10_fix1b",
            lib_rel=args.lib,
            staged_mod_dir=staged,
            wss_overrides={
                "ridge_mode": "pearson_kl_mrad",
                "ridge_kl_lambda": 10.0,
                "ridge_kl_prior": "mass_radmass",
                "ridge_kl_prior_floor": 1.0e-5,
                "admm_rho": 0.3,
                "admm_polish_gap": 1.0e-6,
                "admm_max_iters": 20000,
                "intrinsic_mass_mode": "shell_plus_outer_polar",
                "intrinsic_core_r_arcsec": 15.0,
                "intrinsic_shell_rel_err": 0.004,
                "intrinsic_polar_floor_rel": 0.02,
            },
            wss_unset=["ridge_lambda"],
            cache_name="012_fix1b",
        )
    if "ridge003_prod" in args.which:
        all_res["ridge003_prod"] = run_single_baseline(
            tag="step0_012_plain_ridge003_prod",
            lib_rel=args.lib,
            staged_mod_dir=staged,
            wss_overrides={
                "ridge_lambda": 0.03,
                "admm_polish_gap": 1.0e-6,
                "admm_max_iters": 20000,
            },
            wss_unset=["ridge_mode", "ridge_kl_lambda", "ridge_kl_prior", "ridge_kl_prior_floor", "admm_rho"],
            cache_name=None,
        )

    json.dump(all_res, open(f"{HC}/runs/step0_012_summary.json", "w"), indent=2)
    print("\nALL STEP 0 BASELINES COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
