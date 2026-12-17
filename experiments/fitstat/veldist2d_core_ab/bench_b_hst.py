#!/usr/bin/env python3
"""Benchmark B: Real HST omega Cen + 6 Cached Schwarzschild Models Benchmark.

Evaluates all 5 principled 2D veldist candidates (+ fast parametric Laplace ablations,
anchored GMRF, and EM iteration sweep with Neyman vs smooth data-driven denominators)
on real omega Cen HST proper motions (unsharpened per-star design matrix M) and scores
against the 6 cached Schwarzschild models in hst_6models_hmod.npz.

Two-tier execution (one self-contained script):
  - Tier 1 (ALL 1,406 HST apertures):
      * production veldist2d (gaussian_core from hst_veldist_pm_2dhist.npz)
      * no_reg_em sweep t in {0, 1, 2, 5, 10, 25, 100} (Neyman, smooth-GG, smooth-Gauss,
        Pearson, and KL denominators)
      * parametric-core MAP + exact Laplace: gauss_param, gg_param, gh_param
  - Tier 2 (Stratified 160-bin subset: 40 apertures per radial ring [0,30), [30,100),
            [100,200), [200,400) arcsec):
      * full NUTS for ALL 5 Bayesian candidates: gaussian_core, gg_core, gh_core,
        gmrf, gmrf_anchored
      * plus all Tier 1 methods restricted to the exact same 160 bins for apples-to-apples
        comparison of 4-ring moments, exact -2lnL deficit, variance calibration N*sigma^2/h,
        and 15-pair kappa / r vs exact per-star -2lnL_shape (raw sigma & multinomial floor).

Inputs (on astro-node-13):
  --hst-unsh   : $W/dr4std/grid/input/NGC5139_dr4grid_xeast/hst_veldist_pm_2dhist_unsharpened.npz
  --hst-prod   : $W/dr4std/grid/input/NGC5139_dr4grid_xeast/hst_veldist_pm_2dhist.npz
  --hmod-npz   : $W/dr4std/multinomial_ab/hst_6models_hmod.npz

Outputs:
  --out-dir    : bench_b_results.json, bench_b_subset_hists.npz, bench_b_full_fast.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from methods import (  # noqa: E402
    ParametricLaplaceSolver,
    ReusableNUTSRunner,
    multinomial_floor,
    run_no_reg_em,
)
from veldist.veldist2d import setup_grid_2d  # noqa: E402

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
DEFAULT_UNSH = W / "dr4std/grid/input/NGC5139_dr4grid_xeast/hst_veldist_pm_2dhist_unsharpened.npz"
DEFAULT_PROD = W / "dr4std/grid/input/NGC5139_dr4grid_xeast/hst_veldist_pm_2dhist.npz"
DEFAULT_HMOD = W / "dr4std/multinomial_ab/hst_6models_hmod.npz"
DEFAULT_OUT = W / "veldist2d_core_ab"

RINGS = ((0.0, 30.0), (30.0, 100.0), (100.0, 200.0), (200.0, 400.0))
EM_ITERS = (0, 1, 2, 5, 10, 25, 100)
PARAM_MODELS = ("gauss_param", "gg_param", "gh_param")
NUTS_MODELS = ("gaussian_core", "gg_core", "gh_core", "gmrf", "gmrf_anchored")


# ==============================================================================
# Data Loading & CSR Per-Aperture Extraction
# ==============================================================================


def load_hst_pack(unsh_path: Path, prod_path: Path, hmod_path: Path) -> dict[str, Any]:
    """Load unsharpened star CSR matrix, production veldist histograms, and 6 Schwarzschild models."""
    zu = np.load(unsh_path)
    zp = np.load(prod_path)
    zm = np.load(hmod_path)

    h3 = np.asarray(zp["PM_2dhist"], dtype=np.float64)
    n_ap, nx, ny = h3.shape
    h_prod_raw = h3.reshape(n_ap, -1)
    s_prod_raw = np.asarray(zp["PM_2dhist_sigma"], dtype=np.float64).reshape(n_ap, -1)
    sc = np.maximum(h_prod_raw.sum(axis=1, keepdims=True), 1e-30)
    h_prod = h_prod_raw / sc
    s_prod = s_prod_raw / sc

    n_stars = np.asarray(zu["nstarbin"], dtype=np.float64)
    rbin = np.hypot(np.asarray(zu["xbin"], dtype=np.float64), np.asarray(zu["ybin"], dtype=np.float64))
    vxr, vyr = float(zu["vxrange"]), float(zu["vyrange"])
    grid = setup_grid_2d((0.0, 0.0), (2.0 * vxr, 2.0 * vyr), (nx, ny))

    # Build exact aperture-grouped CSR indices for unsharpened stars
    ap_id = np.asarray(zu["PM_star_aperture"], dtype=np.int64)
    indptr = np.asarray(zu["PM_star_indptr"], dtype=np.int64)
    cell = np.asarray(zu["PM_star_cell"], dtype=np.int64)
    mass = np.asarray(zu["PM_star_mass"], dtype=np.float32)

    # Verify whether ap_id is already non-decreasing; support general ordering safely
    order = np.argsort(ap_id, kind="stable")
    is_sorted = bool(np.all(np.diff(ap_id) >= 0))
    cnt = np.bincount(ap_id, minlength=n_ap)
    ap_ptr = np.zeros(n_ap + 1, dtype=np.int64)
    np.cumsum(cnt, out=ap_ptr[1:])

    # Load sharpened stars too for exact parity check with Track 1 nll_exact_shape
    ap_id_p = np.asarray(zp["PM_star_aperture"], dtype=np.int64)
    indptr_p = np.asarray(zp["PM_star_indptr"], dtype=np.int64)
    cell_p = np.asarray(zp["PM_star_cell"], dtype=np.int64)
    mass_p = np.asarray(zp["PM_star_mass"], dtype=np.float32)
    cnt_p = np.bincount(ap_id_p, minlength=n_ap)
    ap_ptr_p = np.zeros(n_ap + 1, dtype=np.int64)
    np.cumsum(cnt_p, out=ap_ptr_p[1:])

    # 6 cached Schwarzschild models
    model_names = sorted(k[len("hmod_") :] for k in zm.files if k.startswith("hmod_"))
    hmods = {k: np.asarray(zm[f"hmod_{k}"], dtype=np.float64) for k in model_names}

    return {
        "n_ap": n_ap,
        "nx": nx,
        "ny": ny,
        "n_cells": nx * ny,
        "grid": grid,
        "rbin": rbin,
        "n_stars": n_stars,
        "h_prod": h_prod,
        "s_prod": s_prod,
        "unsh": {
            "indptr": indptr,
            "cell": cell,
            "mass": mass,
            "ap_ptr": ap_ptr,
            "order": None if is_sorted else order,
        },
        "sharp": {
            "indptr": indptr_p,
            "cell": cell_p,
            "mass": mass_p,
            "ap_ptr": ap_ptr_p,
        },
        "model_names": model_names,
        "hmods": hmods,
    }


def extract_aperture_matrix(csr: dict[str, Any], ap: int, n_cells: int) -> np.ndarray:
    """Materialise dense (N_ap, n_cells) float32 unsharpened design matrix for aperture ap."""
    s0, s1 = int(csr["ap_ptr"][ap]), int(csr["ap_ptr"][ap + 1])
    n_s = s1 - s0
    mat = np.zeros((n_s, n_cells), dtype=np.float32)
    indptr = csr["indptr"]
    cell = csr["cell"]
    mass = csr["mass"]
    order = csr.get("order")
    if order is None:
        for i in range(n_s):
            st = s0 + i
            i0, i1 = int(indptr[st]), int(indptr[st + 1])
            mat[i, cell[i0:i1]] = mass[i0:i1]
    else:
        for i in range(n_s):
            st = int(order[s0 + i])
            i0, i1 = int(indptr[st]), int(indptr[st + 1])
            mat[i, cell[i0:i1]] = mass[i0:i1]
    return np.clip(mat, 1e-30, None)


def exact_nll_per_ap(csr: dict[str, Any], h_norm: np.ndarray, ap_indices: np.ndarray | None = None) -> np.ndarray:
    """Compute exact per-star -2 ln L_shape for each aperture in ap_indices (or all)."""
    n_ap = len(csr["ap_ptr"]) - 1
    aps = np.arange(n_ap) if ap_indices is None else np.asarray(ap_indices, dtype=np.int64)
    out = np.zeros(len(aps), dtype=np.float64)
    indptr = csr["indptr"]
    cell = csr["cell"]
    mass = csr["mass"]
    order = csr.get("order")
    for k, a in enumerate(aps):
        s0, s1 = int(csr["ap_ptr"][a]), int(csr["ap_ptr"][a + 1])
        if s1 <= s0:
            continue
        ha = h_norm[k] if ap_indices is not None and len(h_norm) == len(aps) else h_norm[a]
        if order is None:
            i0, i1 = int(indptr[s0]), int(indptr[s1])
            sub_ptr = indptr[s0 : s1 + 1] - i0
            p = np.add.reduceat(mass[i0:i1].astype(np.float64) * ha[cell[i0:i1]], sub_ptr[:-1])
        else:
            p = np.empty(s1 - s0, dtype=np.float64)
            for i in range(s1 - s0):
                st = int(order[s0 + i])
                i0, i1 = int(indptr[st]), int(indptr[st + 1])
                p[i] = float(np.sum(mass[i0:i1].astype(np.float64) * ha[cell[i0:i1]]))
        out[k] = -2.0 * float(np.sum(np.log(np.maximum(p, 1e-30))))
    return out


def select_stratified_bins(rbin: np.ndarray, n_stars: np.ndarray, per_ring: int = 40) -> np.ndarray:
    """Select stratified apertures evenly across radius within each of the 4 HST radial rings."""
    chosen = []
    for r0, r1 in RINGS:
        idx = np.where((rbin >= r0) & (rbin < r1) & (n_stars >= 50))[0]
        # Sort by radius so quantiles evenly span each ring
        idx = idx[np.argsort(rbin[idx])]
        if len(idx) <= per_ring:
            chosen.append(idx)
        else:
            pos = np.linspace(0, len(idx) - 1, per_ring).round().astype(int)
            chosen.append(idx[pos])
    return np.concatenate(chosen)


# ==============================================================================
# Worker Functions (Parallel Across Apertures, 1 Thread / Process)
# ==============================================================================

_WORKER_DATA: dict[str, Any] = {}


def _init_worker(unsh_path: str, prod_path: str, hmod_path: str) -> None:
    _WORKER_DATA["pack"] = load_hst_pack(Path(unsh_path), Path(prod_path), Path(hmod_path))
    _WORKER_DATA["param_cache"] = {}
    _WORKER_DATA["nuts_cache"] = {}


def _bucket_pad(n_s: int) -> int:
    return int(((n_s + 255) // 256) * 256)


def _fast_chunk_worker(ap_chunk: list[int]) -> dict[str, Any]:
    """Tier 1 worker: runs EM sweep + gauss_param + gg_param + gh_param on a chunk of apertures."""
    pack = _WORKER_DATA["pack"]
    grid = pack["grid"]
    n_cells = pack["n_cells"]
    p_cache = _WORKER_DATA["param_cache"]

    out_em = {it: np.empty((len(ap_chunk), n_cells), dtype=np.float32) for it in EM_ITERS}
    out_p_h = {m: np.empty((len(ap_chunk), n_cells), dtype=np.float32) for m in PARAM_MODELS}
    out_p_s = {m: np.empty((len(ap_chunk), n_cells), dtype=np.float32) for m in PARAM_MODELS}
    out_beta = np.empty(len(ap_chunk), dtype=np.float32)
    out_gh = np.empty((len(ap_chunk), 4), dtype=np.float32)

    for j, ap in enumerate(ap_chunk):
        mat = extract_aperture_matrix(pack["unsh"], ap, n_cells)
        n_pad = _bucket_pad(len(mat))

        # EM sweep
        em_res = run_no_reg_em(mat, iters=EM_ITERS)
        for it in EM_ITERS:
            out_em[it][j] = em_res[it].astype(np.float32)

        # Parametric Laplace cores
        for m in PARAM_MODELS:
            key = (m, n_pad)
            if key not in p_cache:
                p_cache[key] = ParametricLaplaceSolver(m, grid, n_pad=n_pad)
            res = p_cache[key].fit(mat, seed=5000 + ap * 7, n_draws=600)
            out_p_h[m][j] = res["h_med"].astype(np.float32)
            out_p_s[m][j] = res["sigma"].astype(np.float32)
            if m == "gg_param":
                out_beta[j] = float(res["scalars"].get("beta_med", 1.0))
            elif m == "gh_param":
                out_gh[j] = [
                    float(res["scalars"].get("c3x_med", 0.0)),
                    float(res["scalars"].get("c3y_med", 0.0)),
                    float(res["scalars"].get("c4c_med", 0.0)),
                    float(res["scalars"].get("c4s_med", 0.0)),
                ]

    return {
        "aps": np.asarray(ap_chunk, dtype=np.int64),
        "em": out_em,
        "p_h": out_p_h,
        "p_s": out_p_s,
        "gg_beta": out_beta,
        "gh_coeffs": out_gh,
    }


def _nuts_chunk_worker(
    ap_chunk: list[int],
    models: tuple[str, ...],
    num_warmup: int,
    num_samples: int,
) -> dict[str, Any]:
    """Tier 2 worker: runs full NUTS for all Bayesian candidates on a chunk of apertures."""
    pack = _WORKER_DATA["pack"]
    grid = pack["grid"]
    n_cells = pack["n_cells"]
    n_cache = _WORKER_DATA["nuts_cache"]

    out_h = {m: np.empty((len(ap_chunk), n_cells), dtype=np.float32) for m in models}
    out_hmean = {m: np.empty((len(ap_chunk), n_cells), dtype=np.float32) for m in models}
    out_s = {m: np.empty((len(ap_chunk), n_cells), dtype=np.float32) for m in models}
    out_div = {m: np.zeros(len(ap_chunk), dtype=np.int32) for m in models}
    out_sec = {m: np.zeros(len(ap_chunk), dtype=np.float32) for m in models}
    out_scalars: dict[str, list[dict[str, float]]] = {m: [] for m in models}

    for j, ap in enumerate(ap_chunk):
        mat = extract_aperture_matrix(pack["unsh"], ap, n_cells)
        n_pad = _bucket_pad(len(mat))
        for m in models:
            key = (m, n_pad)
            if key not in n_cache:
                n_cache[key] = ReusableNUTSRunner(
                    m,
                    grid,
                    n_pad=n_pad,
                    num_warmup=num_warmup,
                    num_samples=num_samples,
                    target_accept_prob=0.92,
                )
            res = n_cache[key].fit(mat, seed=9000 + ap * 13)
            out_h[m][j] = res["h_med"].astype(np.float32)
            out_hmean[m][j] = res["h_mean"].astype(np.float32)
            out_s[m][j] = res["sigma"].astype(np.float32)
            out_div[m][j] = int(res["n_div"])
            out_sec[m][j] = float(res["elapsed_s"])
            out_scalars[m].append(res["scalars"])

    return {
        "aps": np.asarray(ap_chunk, dtype=np.int64),
        "h": out_h,
        "hmean": out_hmean,
        "s": out_s,
        "div": out_div,
        "sec": out_sec,
        "scalars": out_scalars,
    }


# ==============================================================================
# Scoring & Ring-Moment Diagnostics
# ==============================================================================


def ring_moments_table(h_norm: np.ndarray, rbin: np.ndarray, v2: np.ndarray) -> list[dict[str, Any]]:
    """Exact same 4-ring summary as Track 1 ab_hst_emp_vs_veldist.py."""
    out = []
    for r0, r1 in RINGS:
        m = (rbin >= r0) & (rbin < r1)
        if not np.any(m):
            continue
        hm = h_norm[m]
        hm = hm / np.maximum(hm.sum(axis=1, keepdims=True), 1e-30)
        sig = np.sqrt((hm @ v2) / 2.0)
        kurt = (hm @ (v2**2)) / np.maximum((hm @ v2) ** 2, 1e-30)
        p50 = hm[:, v2 > 50.0**2].sum(axis=1)
        out.append(
            {
                "r": [int(r0), int(r1)],
                "n_bins": int(m.sum()),
                "sig_1d_med": round(float(np.median(sig)), 3),
                "kurt_med": round(float(np.median(kurt)), 4),
                "p_v_gt_50": round(float(np.mean(p50)), 5),
                "peak_med": round(float(np.median(hm.max(axis=1))), 5),
            }
        )
    return out


def score_candidate_against_6models(
    h_est: np.ndarray,
    sig_raw: np.ndarray,
    n_stars: np.ndarray,
    rbin: np.ndarray,
    v2: np.ndarray,
    hmods: dict[str, np.ndarray],
    model_names: list[str],
    nll_ref_unsh: dict[str, float],
    nll_ref_sharp: dict[str, float],
    nll_est_unsh: float,
    nll_em_mle_unsh: float,
) -> dict[str, Any]:
    """Score one candidate (raw sigma & multinomial floor) against all 6 Schwarzschild models."""
    h = np.maximum(np.asarray(h_est, dtype=np.float64), 0.0)
    h = h / np.maximum(h.sum(axis=1, keepdims=True), 1e-30)
    s_raw = np.maximum(np.asarray(sig_raw, dtype=np.float64), 1e-30)
    s_fl = multinomial_floor(h, s_raw, n_stars)
    n_s = np.maximum(n_stars, 1.0)[:, None]

    # Variance calibration on active cells (h > 1e-4)
    act = h > 1e-4
    n_s_bc = np.broadcast_to(n_s, h.shape)
    cal_raw = float(np.median((n_s_bc[act] * (s_raw[act] ** 2)) / h[act])) if np.any(act) else 0.0
    cal_fl = float(np.median((n_s_bc[act] * (s_fl[act] ** 2)) / h[act])) if np.any(act) else 0.0

    # Evaluate quadratic chi2 (raw & floored), Pearson chi2, and KL for each of the 6 models
    chi2_raw: dict[str, float] = {}
    chi2_fl: dict[str, float] = {}
    chi2_pear: dict[str, float] = {}
    chi2_kl: dict[str, float] = {}
    for mk in model_names:
        hm = hmods[mk]
        chi2_raw[mk] = float(np.sum(((hm - h) / s_raw) ** 2))
        chi2_fl[mk] = float(np.sum(((hm - h) / s_fl) ** 2))
        chi2_pear[mk] = float(np.sum(n_s * ((hm - h) ** 2) / np.maximum(hm, 1.0 / n_s)))
        chi2_kl[mk] = float(
            np.sum(2.0 * n_s * np.where(h > 1e-15, h * np.log(np.maximum(h, 1e-30) / np.maximum(hm, 1e-30)), 0.0))
        )

    def _pair_stats(vals: dict[str, float], ref: dict[str, float]) -> dict[str, Any]:
        xs, ys = [], []
        for i in range(len(model_names)):
            for j in range(i + 1, len(model_names)):
                ma, mb = model_names[i], model_names[j]
                xs.append(ref[ma] - ref[mb])
                ys.append(vals[ma] - vals[mb])
        xa, ya = np.asarray(xs), np.asarray(ys)
        kap = float((xa @ ya) / max(float(xa @ xa), 1e-30))
        r = float(np.corrcoef(xa, ya)[0, 1]) if np.std(ya) > 0 else 0.0
        rank = [m.replace("orblib_", "") for m in sorted(model_names, key=lambda m: vals[m])]
        return {
            "kappa": round(kap, 4),
            "r": round(r, 4),
            "span": round(float(max(vals.values()) - min(vals.values())), 1),
            "rank": rank,
        }

    return {
        "nll_est_unsh": round(nll_est_unsh, 2),
        "dnll_vs_em100_total": round(nll_est_unsh - nll_em_mle_unsh, 2),
        "dnll_vs_em100_per_bin": round((nll_est_unsh - nll_em_mle_unsh) / max(len(h), 1), 2),
        "med_N_sig2_over_h_raw": round(cal_raw, 4),
        "med_N_sig2_over_h_fl": round(cal_fl, 4),
        "moments": ring_moments_table(h, rbin, v2),
        "vs_nll_unsh": {
            "raw_sigma": _pair_stats(chi2_raw, nll_ref_unsh),
            "floor_sigma": _pair_stats(chi2_fl, nll_ref_unsh),
            "pearson": _pair_stats(chi2_pear, nll_ref_unsh),
            "kl": _pair_stats(chi2_kl, nll_ref_unsh),
        },
        "vs_nll_sharp": {
            "raw_sigma": _pair_stats(chi2_raw, nll_ref_sharp),
            "floor_sigma": _pair_stats(chi2_fl, nll_ref_sharp),
        },
        "values_raw": {k: round(v, 2) for k, v in chi2_raw.items()},
        "values_fl": {k: round(v, 2) for k, v in chi2_fl.items()},
    }


# ==============================================================================
# Main Pipeline
# ==============================================================================


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hst-unsh", type=Path, default=DEFAULT_UNSH)
    ap.add_argument("--hst-prod", type=Path, default=DEFAULT_PROD)
    ap.add_argument("--hmod-npz", type=Path, default=DEFAULT_HMOD)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--per-ring", type=int, default=40)
    ap.add_argument("--num-warmup", type=int, default=300)
    ap.add_argument("--num-samples", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pack = load_hst_pack(args.hst_unsh, args.hst_prod, args.hmod_npz)
    n_ap = pack["n_ap"]
    n_cells = pack["n_cells"]
    rbin = pack["rbin"]
    n_stars = pack["n_stars"]
    c2d = pack["grid"]["centers_2d"]
    v2 = c2d[:, 0] ** 2 + c2d[:, 1] ** 2
    model_names = pack["model_names"]
    hmods_full = pack["hmods"]

    print(
        f"[init] Loaded HST: {n_ap} apertures, {n_cells} cells, {int(n_stars.sum())} stars, "
        f"{len(model_names)} models ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    # Exact per-star -2lnL_shape for the 6 Schwarzschild models (both unsharpened & sharpened)
    nll_mod_unsh_ap = {mk: exact_nll_per_ap(pack["unsh"], hmods_full[mk]) for mk in model_names}
    nll_mod_sharp_ap = {mk: exact_nll_per_ap(pack["sharp"], hmods_full[mk]) for mk in model_names}

    # --- Tier 1: ALL 1,406 apertures (EM sweep + parametric Laplace cores) ---
    t1 = time.perf_counter()
    chunks_full = [list(c) for c in np.array_split(np.arange(n_ap), args.n_jobs * 2) if len(c) > 0]
    em_full = {it: np.empty((n_ap, n_cells), dtype=np.float32) for it in EM_ITERS}
    p_h_full = {m: np.empty((n_ap, n_cells), dtype=np.float32) for m in PARAM_MODELS}
    p_s_full = {m: np.empty((n_ap, n_cells), dtype=np.float32) for m in PARAM_MODELS}
    gg_beta_full = np.empty(n_ap, dtype=np.float32)
    gh_coeffs_full = np.empty((n_ap, 4), dtype=np.float32)

    with ProcessPoolExecutor(
        max_workers=args.n_jobs,
        initializer=_init_worker,
        initargs=(str(args.hst_unsh), str(args.hst_prod), str(args.hmod_npz)),
    ) as ex:
        futs = [ex.submit(_fast_chunk_worker, ch) for ch in chunks_full]
        for fut in as_completed(futs):
            r = fut.result()
            aps = r["aps"]
            for it in EM_ITERS:
                em_full[it][aps] = r["em"][it]
            for m in PARAM_MODELS:
                p_h_full[m][aps] = r["p_h"][m]
                p_s_full[m][aps] = r["p_s"][m]
            gg_beta_full[aps] = r["gg_beta"]
            gh_coeffs_full[aps] = r["gh_coeffs"]

    t_tier1 = time.perf_counter() - t1
    print(f"[tier1] ALL {n_ap} bins fast methods done in {t_tier1:.1f}s (med gg_beta={np.median(gg_beta_full):.3f})", flush=True)

    # --- Tier 2: Stratified 160-bin subset (FULL NUTS for all 5 Bayesian candidates) ---
    sub_idx = select_stratified_bins(rbin, n_stars, per_ring=args.per_ring)
    n_sub = len(sub_idx)
    t2 = time.perf_counter()
    chunks_sub = [list(c) for c in np.array_split(sub_idx, args.n_jobs) if len(c) > 0]
    sub_pos = {int(ap): i for i, ap in enumerate(sub_idx)}

    nuts_h = {m: np.empty((n_sub, n_cells), dtype=np.float32) for m in NUTS_MODELS}
    nuts_hmean = {m: np.empty((n_sub, n_cells), dtype=np.float32) for m in NUTS_MODELS}
    nuts_s = {m: np.empty((n_sub, n_cells), dtype=np.float32) for m in NUTS_MODELS}
    nuts_div = {m: np.zeros(n_sub, dtype=np.int32) for m in NUTS_MODELS}
    nuts_sec = {m: np.zeros(n_sub, dtype=np.float32) for m in NUTS_MODELS}
    nuts_scalars: dict[str, list[dict[str, float]]] = {m: [{} for _ in range(n_sub)] for m in NUTS_MODELS}

    with ProcessPoolExecutor(
        max_workers=args.n_jobs,
        initializer=_init_worker,
        initargs=(str(args.hst_unsh), str(args.hst_prod), str(args.hmod_npz)),
    ) as ex:
        futs = [
            ex.submit(_nuts_chunk_worker, ch, NUTS_MODELS, args.num_warmup, args.num_samples)
            for ch in chunks_sub
        ]
        done_bins = 0
        for fut in as_completed(futs):
            r = fut.result()
            aps = r["aps"]
            pos = np.array([sub_pos[int(a)] for a in aps], dtype=np.int64)
            for m in NUTS_MODELS:
                nuts_h[m][pos] = r["h"][m]
                nuts_hmean[m][pos] = r["hmean"][m]
                nuts_s[m][pos] = r["s"][m]
                nuts_div[m][pos] = r["div"][m]
                nuts_sec[m][pos] = r["sec"][m]
                for idx_local, p_i in enumerate(pos):
                    nuts_scalars[m][int(p_i)] = r["scalars"][m][idx_local]
            done_bins += len(aps)
            print(f"[tier2] NUTS progress: {done_bins}/{n_sub} bins ({time.perf_counter() - t2:.1f}s)", flush=True)

    t_tier2 = time.perf_counter() - t2
    print(f"[tier2] ALL {n_sub} stratified bins x {len(NUTS_MODELS)} NUTS models done in {t_tier2:.1f}s", flush=True)

    # --- Score Tier 1 (ALL 1,406 bins) ---
    nll_full_ref_unsh = {mk: float(nll_mod_unsh_ap[mk].sum()) for mk in model_names}
    nll_full_ref_sharp = {mk: float(nll_mod_sharp_ap[mk].sum()) for mk in model_names}
    nll_em100_full = float(exact_nll_per_ap(pack["unsh"], em_full[100].astype(np.float64)).sum())

    sig_smgg_full = np.sqrt(np.maximum(p_h_full["gg_param"].astype(np.float64), 1.0 / n_stars[:, None]) / n_stars[:, None])
    sig_smg_full = np.sqrt(np.maximum(p_h_full["gauss_param"].astype(np.float64), 1.0 / n_stars[:, None]) / n_stars[:, None])

    tier1_candidates: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "prod_gaussian_core": (pack["h_prod"], pack["s_prod"]),
        "gauss_param": (p_h_full["gauss_param"], p_s_full["gauss_param"]),
        "gg_param": (p_h_full["gg_param"], p_s_full["gg_param"]),
        "gh_param": (p_h_full["gh_param"], p_s_full["gh_param"]),
    }
    for it in EM_ITERS:
        h_e = em_full[it].astype(np.float64)
        sig_ney = np.sqrt(np.maximum(h_e, 1.0 / n_stars[:, None]) / n_stars[:, None])
        tier1_candidates[f"em_t{it}_ney"] = (h_e, sig_ney)
        tier1_candidates[f"em_t{it}_smgg"] = (h_e, sig_smgg_full)
        if it in (0, 2, 10):
            tier1_candidates[f"em_t{it}_smg"] = (h_e, sig_smg_full)

    tier1_scores: dict[str, Any] = {}
    for cname, (hc, sc) in tier1_candidates.items():
        nll_c = float(exact_nll_per_ap(pack["unsh"], np.asarray(hc, dtype=np.float64)).sum())
        tier1_scores[cname] = score_candidate_against_6models(
            hc,
            sc,
            n_stars,
            rbin,
            v2,
            hmods_full,
            model_names,
            nll_full_ref_unsh,
            nll_full_ref_sharp,
            nll_c,
            nll_em100_full,
        )

    # --- Score Tier 2 (Stratified 160-bin subset: ALL 5 NUTS + Tier 1 apples-to-apples) ---
    rbin_sub = rbin[sub_idx]
    n_sub_stars = n_stars[sub_idx]
    hmods_sub = {mk: hmods_full[mk][sub_idx] for mk in model_names}
    nll_sub_ref_unsh = {mk: float(nll_mod_unsh_ap[mk][sub_idx].sum()) for mk in model_names}
    nll_sub_ref_sharp = {mk: float(nll_mod_sharp_ap[mk][sub_idx].sum()) for mk in model_names}
    nll_em100_sub = float(exact_nll_per_ap(pack["unsh"], em_full[100][sub_idx].astype(np.float64), sub_idx).sum())

    tier2_candidates: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cname, (hc, sc) in tier1_candidates.items():
        tier2_candidates[cname] = (hc[sub_idx], sc[sub_idx])
    for m in NUTS_MODELS:
        tier2_candidates[m] = (nuts_h[m], nuts_s[m])
        tier2_candidates[f"{m}_mean"] = (nuts_hmean[m], nuts_s[m])

    tier2_scores: dict[str, Any] = {}
    for cname, (hc, sc) in tier2_candidates.items():
        nll_c = float(exact_nll_per_ap(pack["unsh"], np.asarray(hc, dtype=np.float64), sub_idx).sum())
        tier2_scores[cname] = score_candidate_against_6models(
            hc,
            sc,
            n_sub_stars,
            rbin_sub,
            v2,
            hmods_sub,
            model_names,
            nll_sub_ref_unsh,
            nll_sub_ref_sharp,
            nll_c,
            nll_em100_sub,
        )

    # NUTS convergence & scalar parameter diagnostics
    nuts_diagnostics: dict[str, Any] = {}
    for m in NUTS_MODELS:
        d_entry: dict[str, Any] = {
            "total_divergences": int(nuts_div[m].sum()),
            "bins_with_div": int(np.sum(nuts_div[m] > 0)),
            "med_sec_per_bin": round(float(np.median(nuts_sec[m])), 2),
            "mean_sec_per_bin": round(float(np.mean(nuts_sec[m])), 2),
        }
        keys = set().union(*(s.keys() for s in nuts_scalars[m]))
        for k in sorted(keys):
            vals = [s[k] for s in nuts_scalars[m] if k in s]
            d_entry[k] = round(float(np.median(vals)), 4)
        nuts_diagnostics[m] = d_entry

    # Model moments for reference
    model_moments_full = {mk: ring_moments_table(hmods_full[mk], rbin, v2) for mk in model_names}
    model_moments_sub = {mk: ring_moments_table(hmods_sub[mk], rbin_sub, v2) for mk in model_names}

    # Per-ring beta summary for gg_param (all 1406) and gg_core (160)
    beta_by_ring_full = []
    for r0, r1 in RINGS:
        rm = (rbin >= r0) & (rbin < r1)
        beta_by_ring_full.append(
            {
                "r": [int(r0), int(r1)],
                "beta_med": round(float(np.median(gg_beta_full[rm])), 4),
                "beta_q16": round(float(np.percentile(gg_beta_full[rm], 16)), 4),
                "beta_q84": round(float(np.percentile(gg_beta_full[rm], 84)), 4),
            }
        )

    payload = {
        "meta": {
            "n_ap_full": n_ap,
            "n_ap_subset": n_sub,
            "per_ring": args.per_ring,
            "subset_indices": sub_idx.tolist(),
            "num_warmup": args.num_warmup,
            "num_samples": args.num_samples,
            "tier1_s": round(t_tier1, 1),
            "tier2_s": round(t_tier2, 1),
            "total_s": round(time.perf_counter() - t0, 1),
        },
        "nll_ref_full_unsh": nll_full_ref_unsh,
        "nll_ref_sub_unsh": nll_sub_ref_unsh,
        "model_moments_full": model_moments_full,
        "model_moments_sub": model_moments_sub,
        "beta_by_ring_full": beta_by_ring_full,
        "nuts_diagnostics": nuts_diagnostics,
        "tier1_full_1406": tier1_scores,
        "tier2_subset_160": tier2_scores,
    }

    out_json = args.out_dir / "bench_b_results.json"
    out_json.write_text(json.dumps(payload, indent=2))

    # Save subset histograms for visual inspection / residual maps
    np.savez_compressed(
        args.out_dir / "bench_b_subset_hists.npz",
        sub_idx=sub_idx,
        rbin=rbin_sub,
        n_stars=n_sub_stars,
        prod_h=pack["h_prod"][sub_idx].astype(np.float32),
        prod_s=pack["s_prod"][sub_idx].astype(np.float32),
        em0_h=em_full[0][sub_idx],
        em2_h=em_full[2][sub_idx],
        em10_h=em_full[10][sub_idx],
        gg_param_h=p_h_full["gg_param"][sub_idx],
        gh_param_h=p_h_full["gh_param"][sub_idx],
        **{f"nuts_h_{m}": nuts_h[m] for m in NUTS_MODELS},
        **{f"nuts_s_{m}": nuts_s[m] for m in NUTS_MODELS},
    )

    # Concise terminal summary
    print("\n================ BENCHMARK B: TIER 1 (ALL 1,406 HST BINS) ================")
    print(f"{'method':20s} {'dNLL/b':>7s} {'K_r0':>6s} {'K_r1':>6s} {'K_r2':>6s} {'K_r3':>6s} {'cal_r':>6s} {'kap_r':>7s} {'r_raw':>7s} {'kap_f':>7s} {'r_fl':>7s}")
    for cname, sc in tier1_scores.items():
        ks = [m["kurt_med"] for m in sc["moments"]]
        vr = sc["vs_nll_unsh"]["raw_sigma"]
        vf = sc["vs_nll_unsh"]["floor_sigma"]
        print(
            f"{cname:20s} {sc['dnll_vs_em100_per_bin']:+7.1f} "
            f"{ks[0]:6.3f} {ks[1]:6.3f} {ks[2]:6.3f} {ks[3]:6.3f} "
            f"{sc['med_N_sig2_over_h_raw']:6.3f} {vr['kappa']:+7.3f} {vr['r']:+7.3f} {vf['kappa']:+7.3f} {vf['r']:+7.3f}"
        )

    print(f"\n================ BENCHMARK B: TIER 2 (STRATIFIED {n_sub} BINS — FULL NUTS + FAST) ================")
    print(f"{'method':20s} {'dNLL/b':>7s} {'K_r0':>6s} {'K_r1':>6s} {'K_r2':>6s} {'K_r3':>6s} {'cal_r':>6s} {'kap_r':>7s} {'r_raw':>7s} {'kap_f':>7s} {'r_fl':>7s}")
    for cname in (
        "prod_gaussian_core",
        "gaussian_core",
        "gg_core",
        "gg_param",
        "gh_core",
        "gh_param",
        "gmrf",
        "gmrf_anchored",
        "em_t0_ney",
        "em_t0_smgg",
        "em_t2_smgg",
        "em_t10_smgg",
    ):
        sc = tier2_scores[cname]
        ks = [m["kurt_med"] for m in sc["moments"]]
        vr = sc["vs_nll_unsh"]["raw_sigma"]
        vf = sc["vs_nll_unsh"]["floor_sigma"]
        print(
            f"{cname:20s} {sc['dnll_vs_em100_per_bin']:+7.1f} "
            f"{ks[0]:6.3f} {ks[1]:6.3f} {ks[2]:6.3f} {ks[3]:6.3f} "
            f"{sc['med_N_sig2_over_h_raw']:6.3f} {vr['kappa']:+7.3f} {vr['r']:+7.3f} {vf['kappa']:+7.3f} {vf['r']:+7.3f}"
        )
    print(f"\nWrote {out_json} in {payload['meta']['total_s']:.1f}s")


if __name__ == "__main__":
    main()
