#!/usr/bin/env python3
"""Track B Hill-Climbing Benchmark: Cholesky-Free & Conditioned Exact-KKT QP Solvers on 45k Gram P.

Purpose:
  Benchmark diverse exact-KKT QP solvers and diagonal conditionings directly on the
  cached exact 45,000 x 45,000 Gram matrices from Step 0 (`012_prod` and `012_fix1b`),
  avoiding the 45k x 45k Cholesky factorization (`dpotrf`) completely:
    - Conditioning: `none` (current), `diag_preg` (1/sqrt(1+d_reg)), `kl_iso` (sqrt(p_kl)/a),
      `ruiz` (5-pass Ruiz l_inf equilibration on P + diag(d_reg))
    - Solvers: `SPG-BB + ActiveSet`, `FISTA-restart + ActiveSet`, `GPCG + ActiveSet`,
      varying polish trigger (`first_iter`) and bulk-add cap (`max_add`), plus
      early-polish `AdmmNonNegSolver` comparison.
  Every run is verified against Step 0's certified reference weights (`max|dw|`,
  `|dchi2_tot|`, `|dchi2_kin|`, `supp_symdiff`, exact `gap_sc`).

Inputs:
  - `$W/nnls_hillclimb/cache/{012_prod,012_fix1b}/{P_upper.bin,meta.npz}`
  - `$W/nnls_hillclimb/runs/step0_012_plain_{kl10_prod,kl10_fix1b,ridge003_prod}/{weights.npy,result.json}`
  - `$W/nnls_hillclimb/src/libqp_gram.so`

Outputs:
  - `$W/nnls_hillclimb/runs/track_b_leaderboard.json`
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import resource
import sys
import time

import numpy as np

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
HC = f"{W}/nnls_hillclimb"
DYN_PROD = f"{W}/dynamite-prod"


def load_lib(so_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(so_path)
    lib.load_upper_bin_to_colmajor_f64.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int64]
    lib.load_upper_bin_to_colmajor_f64.restype = ctypes.c_int
    lib.ruiz_equilibrate_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.sparse_symv_f64_c.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
    lib.solve_qp_gram_c.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.solve_qp_gram_c.restype = ctypes.c_int
    return lib


def eval_chi2_exact_gram(
    lib: ctypes.CDLL, P: np.ndarray, meta: dict, x: np.ndarray
) -> tuple[float, float, float]:
    """Compute exact unregularised chi2_tot, chi2_kin, chi2_mass from x and P."""
    p = P.shape[0]
    Px = np.zeros(p, dtype=np.float64)
    lib.sparse_symv_f64_c(P.ctypes.data, p, x.ctypes.data, Px.ctypes.data)
    q = meta["q"]
    b_max = float(meta["b_max"])
    col_norm = meta["col_norm"]
    b_sq_rest = float(meta["b_sq_rest"])
    w = x * (b_max / col_norm)
    chi2_rest = b_max**2 * (float(x @ Px) + 2.0 * float(x @ q)) + b_sq_rest
    mass_resid = meta["A_mass"] @ w - meta["b_mass"]
    chi2_mass = float(mass_resid @ mass_resid)
    chi2_kin = chi2_rest - chi2_mass
    row0_resid = float(meta["row0_vec"] @ w) - float(meta["b0"])
    chi2_tot = row0_resid * row0_resid + chi2_rest
    return chi2_tot, chi2_kin, chi2_mass


def run_regime(
    lib: ctypes.CDLL,
    regime_name: str,
    cache_dir: str,
    ref_run_tag: str,
    reg_kind: str,
    lam: float,
    tol: float = 1e-10,
) -> list[dict]:
    """Run the Track B leaderboard sweep on one cached 45k Gram problem."""
    print(f"\n================ TRACK B REGIME: {regime_name} ================", flush=True)
    meta_npz = np.load(f"{cache_dir}/meta.npz")
    meta = {k: meta_npz[k] for k in meta_npz.files}
    q = np.ascontiguousarray(meta["q"], dtype=np.float64)
    col_norm = np.ascontiguousarray(meta["col_norm"], dtype=np.float64)
    b_max = float(meta["b_max"])
    total_mass = float(meta["total_mass"])
    p_kl = np.ascontiguousarray(meta["p_kl"], dtype=np.float64)
    p = q.size
    a = np.ascontiguousarray(b_max / col_norm, dtype=np.float64)

    t0 = time.perf_counter()
    P = np.empty((p, p), dtype=np.float64, order="F")
    rc = lib.load_upper_bin_to_colmajor_f64(f"{cache_dir}/P_upper.bin".encode(), P.ctypes.data, p)
    if rc != 0:
        raise RuntimeError(f"Failed to load P_upper.bin (rc={rc})")
    t_load = time.perf_counter() - t0
    print(f"[{regime_name}] Loaded {p}x{p} symmetric P in {t_load:.2f}s", flush=True)

    diag_P = np.diag(P).copy()
    if reg_kind == "kl":
        d_reg = np.ascontiguousarray(lam / (col_norm**2 * p_kl), dtype=np.float64)
    elif reg_kind == "ridge":
        shift = lam * float(np.mean(diag_P))
        d_reg = np.full(p, shift, dtype=np.float64)
    else:
        raise ValueError(reg_kind)

    print(
        f"[{regime_name}] d_reg stats: min={d_reg.min():.3e} med={np.median(d_reg):.3e} max={d_reg.max():.3e}",
        flush=True,
    )

    # Load Step 0 reference weights & chi2 if available (or fall back to first certified exact-KKT solution!)
    ref_dir = f"{HC}/runs/{ref_run_tag}"
    w_ref = np.load(f"{ref_dir}/weights.npy") if os.path.isfile(f"{ref_dir}/weights.npy") else None
    ref_json = json.load(open(f"{ref_dir}/result.json")) if os.path.isfile(f"{ref_dir}/result.json") else None
    chi2_ref_tot = float(ref_json["chi2_tot"]) if ref_json is not None else None
    chi2_ref_kin = float(ref_json["chi2_kin"]) if ref_json is not None else None

    # Precompute conditionings
    s_none = np.ones(p, dtype=np.float64)
    s_diag = np.ascontiguousarray(1.0 / np.sqrt(diag_P + d_reg), dtype=np.float64)
    s_kl = np.ascontiguousarray(np.sqrt(p_kl) / a, dtype=np.float64)
    t_ruiz0 = time.perf_counter()
    s_ruiz = np.ones(p, dtype=np.float64)
    lib.ruiz_equilibrate_f64(P.ctypes.data, d_reg.ctypes.data, p, 5, s_ruiz.ctypes.data)
    t_ruiz = time.perf_counter() - t_ruiz0
    print(f"[{regime_name}] Ruiz 5-iter equilibration took {t_ruiz:.2f}s", flush=True)

    scalings = {
        "none": (s_none, 0.0),
        "diag_preg": (s_diag, 0.0),
        "kl_iso": (s_kl, 0.0),
        "ruiz5": (s_ruiz, t_ruiz),
    }

    # Focused v7b hill-climbing grid (Fast-SPG(30)+ExactSnap WSEQP + Adaptive add_cap + SPG+Pol + DirectAS!)
    configs = [
        # (label, method_id, scaling_name, max_fo, first_it, every, max_rds, max_add)
        ("WSEQP v7b (adaptive)", 4, "diag_preg", 0, 0, 0, 35, -1),
        ("SPG(25)+WSEQP v7b kl_iso", 5, "kl_iso", 0, 25, 0, 35, -1),
        ("SPG(20)+WSEQP v7b diag_preg", 5, "diag_preg", 0, 20, 0, 35, -1),
        ("SPG-BB + kl_iso + Pol (f=25)", 0, "kl_iso", 120, 25, 50, 80, 1500),
        ("SPG-BB + diag_preg + Pol (f=25)", 0, "diag_preg", 120, 25, 50, 80, 1500),
        ("DirectAS (c=4000)", 3, "diag_preg", 0, 0, 0, 80, 4000),
    ]

    rows = []
    for label, mid, sname, max_fo, first_it, every, max_rds, max_add in configs:
        svec, s_setup_s = scalings[sname]
        x_out = np.zeros(p, dtype=np.float64)
        stats = np.zeros(12, dtype=np.float64)
        rc = lib.solve_qp_gram_c(
            P.ctypes.data,
            d_reg.ctypes.data,
            q.ctypes.data,
            a.ctypes.data,
            total_mass,
            b_max**2,
            tol,
            p,
            mid,
            svec.ctypes.data,
            max_fo,
            first_it,
            every,
            max_rds,
            max_add,
            x_out.ctypes.data,
            stats.ctypes.data,
        )
        w = x_out * a
        chi2_tot, chi2_kin, chi2_mass = eval_chi2_exact_gram(lib, P, meta, x_out)
        nnz = int(np.sum(w > 0))
        if rc == 0 and w_ref is None:
            w_ref = w.copy()
            chi2_ref_tot = chi2_tot
            chi2_ref_kin = chi2_kin
            np.save(f"{HC}/runs/track_b_best_{regime_name}_weights.npy", w)
            json.dump(
                {"chi2_tot": chi2_tot, "chi2_kin": chi2_kin, "chi2_mass": chi2_mass, "nnz": nnz, "gap": float(stats[10])},
                open(f"{HC}/runs/track_b_best_{regime_name}_result.json", "w"),
                indent=2,
            )
        max_dw = float(np.max(np.abs(w - w_ref))) if w_ref is not None else np.nan
        symd = int(np.sum((w > 0) != (w_ref > 0))) if w_ref is not None else -1
        dchi2_tot = (chi2_tot - chi2_ref_tot) if chi2_ref_tot is not None else np.nan
        dchi2_kin = (chi2_kin - chi2_ref_kin) if chi2_ref_kin is not None else np.nan

        row = {
            "regime": regime_name,
            "method": label,
            "certified": bool(rc == 0),
            "total_s": float(stats[1] + s_setup_s),
            "setup_s": float(s_setup_s),
            "fo_s": float(stats[2]),
            "polish_s": float(stats[3]),
            "polish_chol_s": float(stats[4]),
            "polish_gather_s": float(stats[5]),
            "polish_symv_s": float(stats[6]),
            "fo_iters": int(stats[7]),
            "polish_attempts": int(stats[8]),
            "polish_rounds": int(stats[9]),
            "gap_sc": float(stats[10]),
            "max_support": int(stats[11]),
            "nnz": nnz,
            "chi2_tot": chi2_tot,
            "chi2_kin": chi2_kin,
            "max_abs_dw": max_dw,
            "dchi2_tot": dchi2_tot,
            "dchi2_kin": dchi2_kin,
            "supp_symdiff": symd,
            "sum_w": float(np.sum(w)),
        }
        rows.append(row)
        print(
            f"  {label:35s} cert={int(row['certified'])} tot={row['total_s']:6.2f}s "
            f"(fo={row['fo_s']:5.2f}s[{row['fo_iters']:3d}] pol={row['polish_s']:5.2f}s[{row['polish_rounds']:2d}r/{row['polish_attempts']}a] "
            f"chol={row['polish_chol_s']:4.2f}s) gap={row['gap_sc']:.2e} max|dw|={max_dw:.2e} dkin={dchi2_kin:+.2e} symd={symd}",
            flush=True,
        )

    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=f"{HC}/src/libqp_gram.so")
    ap.add_argument("--regimes", nargs="+", default=["012_kl10_prod", "012_kl10_fix1b", "012_ridge003_prod"])
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--out", default=f"{HC}/runs/track_b_leaderboard.json")
    args = ap.parse_args()

    lib = load_lib(args.so)
    all_rows: list[dict] = []

    regime_specs = {
        "012_kl10_fix1b": (f"{HC}/cache/012_fix1b", "step0_012_plain_kl10_fix1b", "kl", 10.0),
        "012_ridge003_prod": (f"{HC}/cache/012_prod", "step0_012_plain_ridge003_prod", "ridge", 0.03),
        "012_kl10_prod": (f"{HC}/cache/012_prod", "step0_012_plain_kl10_prod", "kl", 10.0),
    }
    for reg in args.regimes:
        cdir, rtag, rkind, lam = regime_specs[reg]
        all_rows.extend(run_regime(lib, reg, cdir, rtag, rkind, lam, args.tol))
        # Save incrementally after each regime!
        json.dump(
            {"peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, "rows": all_rows},
            open(args.out, "w"),
            indent=2,
        )

    out_data = {
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "rows": all_rows,
    }
    json.dump(out_data, open(args.out, "w"), indent=2)
    print(f"\nSaved Track B leaderboard ({len(all_rows)} runs) to {args.out}", flush=True)


if __name__ == "__main__":
    main()
