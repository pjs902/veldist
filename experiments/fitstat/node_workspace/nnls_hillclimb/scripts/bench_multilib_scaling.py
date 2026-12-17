#!/usr/bin/env python3
"""Multi-Library (.bz2 Re-Solve), Thread-Scaling (8/16/24/32t), and Compiler (g++ vs icpx) Benchmark.

Purpose:
  Validate our winning Matrix-Free Compact-A solver (`MF-WSEQP-MP` + pure f64 `MF-WSEQP`)
  across:
    1. Thread scaling (`8, 16, 24, 32` threads) on `orblib_012_002` plain `.dat` (`012_kl10_fix1b`)
       to determine optimal Grid v3 batch scheduling (`ncpus_weights x threads`).
    2. Compiler comparison (`icpx -O3 -march=znver4 -qopenmp` + MKL INTEL vs
       `g++ -O3 -march=x86-64-v4 -fopenmp` + MKL GNU) at 16 threads.
    3. Multi-library `.bz2` re-solve exact-KKT parity validation on ALL remaining production
       45,000-orbit libraries:
       - `orblib_007_001/ml02.91/` (`.bz2`): KL lambda=10 `fix1b` & ridge 0.03 `prod`
         compared against `$W/audit_reg/out_cert/m701_cert_weights.npz` & `m701_cert_live_chi2.json`.
       - `orblib_001_001/ml02.66/` (`.bz2`, `m00`): KL lambda=10 `fix1b` cross-checked
         between `MF-WSEQP-MP` (f32-disc + f64-cert) and pure float64 `MF-WSEQP`.

Inputs:
  - `$W/nnls_hillclimb/src/libmf_nnls_v2.so` (and optional `libmf_nnls_icpx.so`)
  - `$W/nnls_hillclimb/libs/012_002_plain/`
  - `$W/dr4std/grid/NGC5139_output/models/orblib_007_001/` (`.bz2`)
  - `$W/dr4std/grid/NGC5139_output/models/orblib_001_001/` (`.bz2`)
  - `$W/audit_reg/out_cert/m701_cert_weights.npz` & `m701_cert_live_chi2.json`

Outputs:
  - `$W/nnls_hillclimb/runs/multilib_scaling_results.json`
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import resource
import shutil
import subprocess
import sys
import time

import numpy as np

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
HC = f"{W}/nnls_hillclimb"
GRID_OUT = f"{W}/dr4std/grid/NGC5139_output"

sys.path.insert(0, f"{HC}/scripts")
from bench_track_a import build_compact_problem_for_model, load_mf_lib  # noqa: E402


def _decompress_one(src_bz2: str, dst_plain: str, threads: int = 8) -> float:
    t0 = time.perf_counter()
    lbzip2 = shutil.which("lbzip2") or shutil.which("lbzip2", path=os.path.dirname(sys.executable))
    cmd = [lbzip2, "-d", "-c", "-n", str(threads), src_bz2] if lbzip2 else ["bunzip2", "-c", src_bz2]
    with open(dst_plain, "wb") as fout:
        proc = subprocess.run(cmd, stdout=fout, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Decompress failed for {src_bz2}: {proc.stderr.decode(errors='replace')}")
    return time.perf_counter() - t0


def stage_bz2_library(orb_dir: str, tmp_root: str, lbz_threads: int = 8) -> tuple[str, float]:
    """Decompress .bz2 files of a production orbit library into a temporary directory."""
    src_mod = f"{GRID_OUT}/models/{orb_dir}"
    staged = os.path.join(tmp_root, f"{orb_dir}_p{os.getpid()}")
    os.makedirs(os.path.join(staged, "datfil"), exist_ok=True)
    for item in os.listdir(src_mod):
        if item != "datfil" and not item.startswith("ml"):
            os.symlink(os.path.join(src_mod, item), os.path.join(staged, item))

    src_dat = os.path.join(src_mod, "datfil")
    dst_dat = os.path.join(staged, "datfil")
    bz2_targets = [
        "orblib_pm_hist.dat.bz2",
        "orblibbox_pm_hist.dat.bz2",
        "orblib_losvd_hist.dat.bz2",
        "orblibbox_losvd_hist.dat.bz2",
    ]
    # Also decompress qgrid ONLY if .dens.npz is missing (otherwise orblib reads .dens.npz directly!)
    for qf in ("orblib_qgrid.dat.bz2", "orblibbox_qgrid.dat.bz2"):
        if not os.path.isfile(os.path.join(src_dat, qf + ".dens.npz")) and os.path.isfile(os.path.join(src_dat, qf)):
            bz2_targets.append(qf)

    bz2_set = set(bz2_targets)
    for item in os.listdir(src_dat):
        if item not in bz2_set:
            os.symlink(os.path.join(src_dat, item), os.path.join(dst_dat, item))

    # Decompress in parallel (2 workers x lbz_threads = 16 threads total)
    t0 = time.perf_counter()
    jobs = []
    for fn in bz2_targets:
        src_p = os.path.join(src_dat, fn)
        if os.path.isfile(src_p):
            jobs.append((src_p, os.path.join(dst_dat, fn[:-4])))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_decompress_one, s, d, lbz_threads) for s, d in jobs]
        for f in futs:
            f.result()
    t_decomp = time.perf_counter() - t0
    return staged, t_decomp


def run_one_solve(
    lib,
    handle,
    info: dict,
    reg_type: str,
    reg_lam: float,
    fo_method: int,
    tol: float,
    w_ref: np.ndarray | None = None,
    ref_kin: float | None = None,
) -> tuple[dict, np.ndarray]:
    p = info["n_orbs"]
    diag_A = info["diag_A"]
    p_kl = info["p_kl"]
    total_mass = info["total_mass"]
    total_mass_err = info["total_mass_error"]

    if reg_type == "kl":
        d_raw = np.ascontiguousarray(reg_lam / p_kl, dtype=np.float64)
    else:
        p_diag_mean = float(np.mean(diag_A > 0.0))
        d_raw = np.ascontiguousarray(reg_lam * p_diag_mean * diag_A, dtype=np.float64)
    svec = np.ascontiguousarray(1.0 / np.sqrt(np.maximum(diag_A + d_raw, 1e-30)), dtype=np.float64)

    w_out = np.zeros(p, dtype=np.float64)
    stats = np.zeros(16, dtype=np.float64)
    rc = lib.mf_solve_nnls(
        handle,
        d_raw.ctypes.data,
        total_mass,
        tol,
        fo_method,
        svec.ctypes.data,
        0,
        0,
        0,
        40,
        -1,
        w_out.ctypes.data,
        stats.ctypes.data,
    )
    r0 = (float(np.sum(w_out)) - total_mass) / total_mass_err
    chi2_tot = float(stats[12]) + r0 * r0
    chi2_mass = float(stats[13])
    chi2_kin = float(stats[14])
    max_dw = float(np.max(np.abs(w_out - w_ref))) if w_ref is not None else float("nan")
    symd = int(np.sum((w_out > 0) != (w_ref > 0))) if w_ref is not None else -1
    dkin = (chi2_kin - ref_kin) if ref_kin is not None else float("nan")
    row = {
        "certified": bool(rc == 0),
        "load_s": float(info["t_load_total_s"]),
        "load_1d_qgrid_s": float(info["t_read_1d_qgrid_s"]),
        "load_pm_stream_s": float(info["t_load_pm_s"]),
        "load_misc_csc_s": float(info["t_misc_csc_s"]),
        "load_precomp_s": float(info["t_precomp_s"]),
        "solve_s": float(stats[1]),
        "e2e_plain_s": float(info["t_load_total_s"] + stats[1]),
        "gram_sub_s": float(stats[4]),
        "chol_sub_s": float(stats[5]),
        "spmv_polish_s": float(stats[6]),
        "polish_rounds": int(stats[9]),
        "gap_sc": float(stats[10]),
        "max_support": int(stats[11]),
        "nnz": int(stats[15]),
        "chi2_tot": chi2_tot,
        "chi2_kin": chi2_kin,
        "chi2_mass": chi2_mass,
        "max_abs_dw": max_dw,
        "dchi2_kin": dkin,
        "supp_symdiff": symd,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
    }
    return row, w_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["single_scale", "multilib"], required=True)
    ap.add_argument("--so", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--method", choices=["mp", "f64", "both"], default="mp")
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--tmp-root", default="/dev/shm/pesmith_nnls_bz2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lib = load_mf_lib(args.so)
    results = []

    if args.task == "single_scale":
        w_ref = np.load(f"{HC}/runs/step0_012_plain_kl10_fix1b/weights.npy")
        ref_j = json.load(open(f"{HC}/runs/step0_012_plain_kl10_fix1b/result.json"))
        h, info = build_compact_problem_for_model(
            lib, "orblib_012_002/ml02.91/", f"{HC}/libs/012_002_plain", "fix1b"
        )
        methods = [("MF-WSEQP-MP", 7)] if args.method == "mp" else ([("MF-WSEQP-f64", 4)] if args.method == "f64" else [("MF-WSEQP-MP", 7), ("MF-WSEQP-f64", 4)])
        for mname, mid in methods:
            row, _ = run_one_solve(lib, h, info, "kl", 10.0, mid, args.tol, w_ref, float(ref_j["chi2_kin"]))
            row.update(
                {
                    "task": "scaling",
                    "label": args.label,
                    "method": mname,
                    "threads": int(os.environ.get("OMP_NUM_THREADS", "16")),
                    "regime": "012_kl10_fix1b",
                }
            )
            results.append(row)
            print(
                f"[SCALE] {args.label:14s} {mname:13s} T={row['threads']:2d} cert={int(row['certified'])} "
                f"E2E={row['e2e_plain_s']:6.2f}s (load={row['load_s']:5.2f}s solve={row['solve_s']:5.2f}s G={row['gram_sub_s']:5.2f}s) "
                f"gap={row['gap_sc']:.2e} dw={row['max_abs_dw']:.2e} symd={row['supp_symdiff']} rss={row['peak_rss_gib']:.1f}GiB",
                flush=True,
            )
        lib.mf_destroy_problem(h)

    elif args.task == "multilib":
        # Pick tmp_root: use /dev/shm if >= 40 GB free, else $W/nnls_hillclimb/runs/_tmp_bz2
        tmp_root = args.tmp_root
        try:
            os.makedirs(tmp_root, exist_ok=True)
            st_vfs = os.statvfs(tmp_root)
            free_gb = (st_vfs.f_bavail * st_vfs.f_frsize) / 1024**3
            if free_gb < 40.0:
                tmp_root = f"{HC}/runs/_tmp_bz2"
                os.makedirs(tmp_root, exist_ok=True)
            print(f"[MULTILIB] Using tmp_root={tmp_root} (free={free_gb:.1f} GiB)", flush=True)
        except OSError:
            tmp_root = f"{HC}/runs/_tmp_bz2"
            os.makedirs(tmp_root, exist_ok=True)

        # 1. orblib_007_001/ml02.91/ (.bz2) vs certified m701 references!
        m701_w = np.load(f"{W}/audit_reg/out_cert/m701_cert_weights.npz")
        m701_j = json.load(open(f"{W}/audit_reg/out_cert/m701_cert_live_chi2.json"))
        staged_007, t_decomp_007 = stage_bz2_library("orblib_007_001", tmp_root, lbz_threads=8)
        print(f"[MULTILIB] Decompressed orblib_007_001 (.bz2 -> plain) in {t_decomp_007:.2f}s", flush=True)
        try:
            # 007 KL lambda=10 fix1b
            h, info = build_compact_problem_for_model(lib, "orblib_007_001/ml02.91/", staged_007, "fix1b")
            for mname, mid in [("MF-WSEQP-MP", 7), ("MF-WSEQP-f64", 4)]:
                row, _ = run_one_solve(
                    lib, h, info, "kl", 10.0, mid, args.tol,
                    w_ref=m701_w["fix1b_rad10"], ref_kin=float(m701_j["fix1b_rad10"]["kinchi2_gram"]),
                )
                row.update({"task": "multilib", "library": "007_001", "regime": "007_kl10_fix1b", "method": mname, "bz2_decomp_s": t_decomp_007, "e2e_bz2_s": t_decomp_007 + row["e2e_plain_s"]})
                results.append(row)
                print(
                    f"[007_kl10_fix1b] {mname:13s} cert={int(row['certified'])} plainE2E={row['e2e_plain_s']:6.2f}s bz2E2E={row['e2e_bz2_s']:6.2f}s "
                    f"(decomp={t_decomp_007:.1f}s load={row['load_s']:.1f}s solve={row['solve_s']:.1f}s) "
                    f"nnz={row['nnz']} gap={row['gap_sc']:.2e} dw={row['max_abs_dw']:.2e} dkin={row['dchi2_kin']:+.2e} symd={row['supp_symdiff']}",
                    flush=True,
                )
            lib.mf_destroy_problem(h)

            # 007 ridge 0.03 prod
            h, info = build_compact_problem_for_model(lib, "orblib_007_001/ml02.91/", staged_007, "legacy")
            row, _ = run_one_solve(
                lib, h, info, "ridge", 0.03, 7, args.tol,
                w_ref=m701_w["prod_col003"], ref_kin=float(m701_j["prod_col003"]["kinchi2_gram"]),
            )
            row.update({"task": "multilib", "library": "007_001", "regime": "007_ridge003_prod", "method": "MF-WSEQP-MP", "bz2_decomp_s": t_decomp_007, "e2e_bz2_s": t_decomp_007 + row["e2e_plain_s"]})
            results.append(row)
            print(
                f"[007_ridge003]   MF-WSEQP-MP   cert={int(row['certified'])} plainE2E={row['e2e_plain_s']:6.2f}s bz2E2E={row['e2e_bz2_s']:6.2f}s "
                f"nnz={row['nnz']} gap={row['gap_sc']:.2e} dw={row['max_abs_dw']:.2e} dkin={row['dchi2_kin']:+.2e} symd={row['supp_symdiff']}",
                flush=True,
            )
            lib.mf_destroy_problem(h)
        finally:
            shutil.rmtree(staged_007, ignore_errors=True)

        # 2. orblib_001_001/ml02.66/ (.bz2, m00) — cross-check MP vs pure f64 exact parity!
        staged_001, t_decomp_001 = stage_bz2_library("orblib_001_001", tmp_root, lbz_threads=8)
        print(f"[MULTILIB] Decompressed orblib_001_001 (.bz2 -> plain) in {t_decomp_001:.2f}s", flush=True)
        try:
            h, info = build_compact_problem_for_model(lib, "orblib_001_001/ml02.66/", staged_001, "fix1b")
            row_f64, w_f64 = run_one_solve(lib, h, info, "kl", 10.0, 4, args.tol)
            row_f64.update({"task": "multilib", "library": "001_001", "regime": "001_kl10_fix1b", "method": "MF-WSEQP-f64", "bz2_decomp_s": t_decomp_001, "e2e_bz2_s": t_decomp_001 + row_f64["e2e_plain_s"]})
            results.append(row_f64)
            print(
                f"[001_kl10_fix1b] MF-WSEQP-f64  cert={int(row_f64['certified'])} plainE2E={row_f64['e2e_plain_s']:6.2f}s bz2E2E={row_f64['e2e_bz2_s']:6.2f}s "
                f"nnz={row_f64['nnz']} gap={row_f64['gap_sc']:.2e} chi2_kin={row_f64['chi2_kin']:.4f}",
                flush=True,
            )
            row_mp, _ = run_one_solve(lib, h, info, "kl", 10.0, 7, args.tol, w_ref=w_f64, ref_kin=row_f64["chi2_kin"])
            row_mp.update({"task": "multilib", "library": "001_001", "regime": "001_kl10_fix1b", "method": "MF-WSEQP-MP", "bz2_decomp_s": t_decomp_001, "e2e_bz2_s": t_decomp_001 + row_mp["e2e_plain_s"]})
            results.append(row_mp)
            print(
                f"[001_kl10_fix1b] MF-WSEQP-MP   cert={int(row_mp['certified'])} plainE2E={row_mp['e2e_plain_s']:6.2f}s bz2E2E={row_mp['e2e_bz2_s']:6.2f}s "
                f"nnz={row_mp['nnz']} gap={row_mp['gap_sc']:.2e} dw(vs f64)={row_mp['max_abs_dw']:.2e} dkin={row_mp['dchi2_kin']:+.2e} symd={row_mp['supp_symdiff']}",
                flush=True,
            )
            lib.mf_destroy_problem(h)
        finally:
            shutil.rmtree(staged_001, ignore_errors=True)

    # Append or write JSON
    existing = []
    if os.path.isfile(args.out):
        try:
            existing = json.load(open(args.out))
        except Exception:
            existing = []
    existing.extend(results)
    with open(args.out, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"Saved {len(results)} rows (total {len(existing)}) to {args.out}", flush=True)


if __name__ == "__main__":
    main()
