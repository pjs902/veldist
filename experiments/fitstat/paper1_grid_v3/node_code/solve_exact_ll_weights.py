#!/usr/bin/env python3
"""Direct Exact Per-Star Extended-Poisson Convex Weight Solver (Exact Working-Set Newton-SQP).

Minimizes the globally strongly convex exact negative log-posterior over w >= 0:
    J(w) = sum_d f_ext,d(w) + 0.5 * chi2_mass(w) + 0.5 * lambda_kl * sum_j (w_j^2 / p_j)
where:
  - f_ext,d(w) = sum_a [ N_a * (L_mod,a / L_obs,a - 1 + ln L_obs,a) - sum_{s in a} ln(K_s^T h_a(w) + eps_a) ]
    is the exact per-star extended-Poisson NLL (kappa = 1 identically, invariant to radial completeness).
  - chi2_mass(w) = chi2_totmass(w) + chi2_intr(w; shell_plus_outer_polar) + chi2_prj(w; sb_proj_rel_err=0.02)
    enforces the exact 3D MGE and projected surface-brightness constraints at solve time.
  - 0.5 * lambda_kl * sum_j (w_j^2 / p_j) is DYNAMITE's exact pearson_kl_mrad prior (lambda=0.50, floor=1e-5).

Uses mf_wseqp quadratic warm-start followed by Exact Working-Set Second-Order Newton-SQP
(exact star-Fisher Hessian via OpenMP C + MKL BLAS + Primal-Dual Active-Set Cholesky + Armijo line search)
and certifies a rigorous shell-bounded convex duality gap in -2 ln L units (kkt_gap_shell_m2lnL).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_PROC_BIND", "false")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np
from astropy.table import Table
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
LBZIP2 = "/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/lbzip2"
SO_PATH = W / "dr4std/grid_v4_exact/libexact_ll_solver.so"

CORE_SHELLS: list[tuple[str, float, float]] = [
    ("<3.5", 0.0, 3.5),
    ("3.5-6.5", 3.5, 6.5),
    ("6.5-10", 6.5, 10.0),
    ("10-15", 10.0, 15.0),
    ("15-30", 15.0, 30.0),
    ("30-100", 30.0, 100.0),
    ("100-300", 100.0, 300.0),
    (">300", 300.0, 1.0e9),
]

TENSION_SHELLS: list[tuple[str, float, float]] = [
    ("<15", 0.0, 15.0),
    ("15-60", 15.0, 60.0),
    ("60-120", 60.0, 120.0),
    ("120-240", 120.0, 240.0),
    ("240-400", 240.0, 400.0),
    ("<60", 0.0, 60.0),
]


def _load_c_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(SO_PATH))
    lib.load_pm_csr.argtypes = [
        ctypes.c_char_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
    ]
    lib.load_pm_csr.restype = ctypes.c_void_p
    lib.free_orbit_csr.argtypes = [ctypes.c_void_p]
    lib.free_orbit_csr.restype = None
    lib.get_csr_nnz.argtypes = [ctypes.c_void_p]
    lib.get_csr_nnz.restype = ctypes.c_int64
    lib.pm_forward.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.pm_forward.restype = ctypes.c_int
    lib.pm_backward.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.pm_backward.restype = ctypes.c_int
    lib.eval_dataset_ext_nll_and_grad.argtypes = [
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.eval_dataset_ext_nll_and_grad.restype = ctypes.c_int
    lib.build_aperture_fisher.argtypes = [
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_double, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.build_aperture_fisher.restype = ctypes.c_int
    lib.pm_project_working_set.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.pm_project_working_set.restype = ctypes.c_int
    return lib


def _bin_mean_radii_from_ap_bins(ap_path: Path, bins_path: Path, n_ap: int) -> np.ndarray:
    ap_lines = [ln.strip() for ln in ap_path.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    x0, y0 = map(float, ap_lines[0].split())
    lx, ly = map(float, ap_lines[1].split())
    nx, ny = map(int, ap_lines[3].split())
    xs = x0 + (np.arange(nx) + 0.5) * (lx / nx)
    ys = y0 + (np.arange(ny) + 0.5) * (ly / ny)
    xx, yy = np.meshgrid(xs, ys)
    rr = np.hypot(xx, yy).ravel()
    toks = bins_path.read_text().split()
    b = np.asarray(toks[2:], dtype=np.int64)
    assert len(b) == nx * ny, f"{bins_path}: len={len(b)} != {nx}*{ny}"
    r_mean = np.zeros(n_ap, dtype=np.float64)
    for bi in range(1, n_ap + 1):
        m = b == bi
        if np.any(m):
            r_mean[bi - 1] = float(rr[m].mean())
    return r_mean


def load_star_meta(pack_dir: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for kname, fn, ap_fn, bin_fn in [
        ("hst_pm", "hst_veldist_pm_2dhist.npz", "hst_veldist_aperture.dat", "hst_veldist_bins.dat"),
        ("gaia_pm", "gaia_veldist_pm_2dhist.npz", "gaia_veldist_aperture.dat", "gaia_veldist_bins.dat"),
    ]:
        z = np.load(pack_dir / fn)
        assert not bool(z["PM_star_sharpened"]), f"{kname} must be unsharpened in pack_v3!"
        xbin = np.asarray(z["xbin"], dtype=np.float64)
        ybin = np.asarray(z["ybin"], dtype=np.float64)
        n_ap = len(xbin)
        r_pix = _bin_mean_radii_from_ap_bins(pack_dir / ap_fn, pack_dir / bin_fn, n_ap)
        ap_id = np.asarray(z["PM_star_aperture"], dtype=np.int64)
        assert bool(np.all(ap_id[:-1] <= ap_id[1:])), f"{kname} aperture not sorted"
        cnt = np.bincount(ap_id, minlength=n_ap)
        ap_ptr = np.zeros(n_ap + 1, dtype=np.int64)
        np.cumsum(cnt, out=ap_ptr[1:])
        meta[kname] = {
            "kind": "pm",
            "xbin": xbin,
            "ybin": ybin,
            "rbin": r_pix,
            "n_stars": np.asarray(z["nstarbin"], dtype=np.float64),
            "vxrange": float(z["vxrange"]),
            "vyrange": float(z["vyrange"]),
            "indptr": np.ascontiguousarray(z["PM_star_indptr"], dtype=np.int64),
            "cell": np.ascontiguousarray(z["PM_star_cell"], dtype=np.int64),
            "mass": np.ascontiguousarray(z["PM_star_mass"], dtype=np.float32),
            "ap_ptr": np.ascontiguousarray(ap_ptr, dtype=np.int64),
        }

    for kname, ecsv_fn, star_rel, ap_fn, bin_fn in [
        ("veldist", "veldist_kinematics.ecsv", "stars_xeast/veldist_kinematics_stars.npz", "veldist_aperture.dat", "veldist_bins.dat"),
        ("rvs", "rvs_veldist_kinematics.ecsv", "stars_xeast/rvs_veldist_kinematics_stars.npz", "rvs_veldist_aperture.dat", "rvs_veldist_bins.dat"),
    ]:
        tbl = Table.read(pack_dir / ecsv_fn)
        xbin = np.asarray(tbl["xbin"], dtype=np.float64)
        ybin = np.asarray(tbl["ybin"], dtype=np.float64)
        n_ap = len(xbin)
        r_pix = _bin_mean_radii_from_ap_bins(pack_dir / ap_fn, pack_dir / bin_fn, n_ap)
        z = np.load(pack_dir / star_rel)
        assert not bool(z["LOS_star_sharpened"]), f"{kname} must be unsharpened in pack_v3!"
        ap_id = np.asarray(z["LOS_star_aperture"], dtype=np.int64)
        assert bool(np.all(ap_id[:-1] <= ap_id[1:])), f"{kname} aperture not sorted"
        cnt = np.bincount(ap_id, minlength=n_ap)
        ap_ptr = np.zeros(n_ap + 1, dtype=np.int64)
        np.cumsum(cnt, out=ap_ptr[1:])
        vcent = np.asarray(tbl.meta["vcent"], dtype=np.float64)
        meta[kname] = {
            "kind": "los",
            "xbin": xbin,
            "ybin": ybin,
            "rbin": r_pix,
            "n_stars": np.asarray(tbl["bin_flux"], dtype=np.float64),
            "vcent": vcent,
            "dv": float(tbl.meta["dv"]),
            "indptr": np.ascontiguousarray(z["LOS_star_indptr"], dtype=np.int64),
            "cell": np.ascontiguousarray(z["LOS_star_cell"], dtype=np.int64),
            "mass": np.ascontiguousarray(z["LOS_star_mass"], dtype=np.float32),
            "ap_ptr": np.ascontiguousarray(ap_ptr, dtype=np.int64),
        }
    return meta


def _pm_moments_by_shell(
    h_norm_3d: np.ndarray,
    xbin: np.ndarray,
    ybin: np.ndarray,
    rbin: np.ndarray,
    n_stars: np.ndarray,
    vxrange: float,
    vyrange: float,
    shells: list[tuple[str, float, float]],
) -> dict[str, dict[str, float]]:
    k0, k1 = h_norm_3d.shape[1], h_norm_3d.shape[2]
    ex = np.linspace(-vxrange, vxrange, k0 + 1)
    ey = np.linspace(-vyrange, vyrange, k1 + 1)
    cx = 0.5 * (ex[:-1] + ex[1:])
    cy = 0.5 * (ey[:-1] + ey[1:])
    px = h_norm_3d.sum(axis=2)
    py = h_norm_3d.sum(axis=1)
    mx = (px * cx[None, :]).sum(axis=1)
    my = (py * cy[None, :]).sum(axis=1)
    vx2 = np.maximum((px * (cx[None, :] - mx[:, None]) ** 2).sum(axis=1), 0.0)
    vy2 = np.maximum((py * (cy[None, :] - my[:, None]) ** 2).sum(axis=1), 0.0)
    cxy = (h_norm_3d * ((cx[None, :, None] - mx[:, None, None]) * (cy[None, None, :] - my[:, None, None]))).sum(
        axis=(1, 2)
    )
    phi = np.arctan2(ybin, xbin)
    cp, sp = np.cos(phi), np.sin(phi)
    var_r = np.maximum(cp**2 * vx2 + sp**2 * vy2 + 2.0 * cp * sp * cxy, 0.0)
    var_t = np.maximum(sp**2 * vx2 + cp**2 * vy2 - 2.0 * cp * sp * cxy, 0.0)
    out: dict[str, dict[str, float]] = {}
    for label, r0, r1 in shells:
        m = (rbin >= r0) & (rbin < r1)
        if not np.any(m):
            continue
        w = n_stars[m]
        sr = float(np.sqrt(np.average(var_r[m], weights=w)))
        st = float(np.sqrt(np.average(var_t[m], weights=w)))
        spm = float(np.sqrt(0.5 * (np.average(vx2[m], weights=w) + np.average(vy2[m], weights=w))))
        out[label] = {
            "r_med": round(float(np.average(rbin[m], weights=w)), 3),
            "n_stars": int(round(float(w.sum()))),
            "sR": round(sr, 4),
            "sT": round(st, 4),
            "sPM": round(spm, 4),
        }
    return out


def _los_moments_by_shell(
    h_norm_2d: np.ndarray,
    rbin: np.ndarray,
    n_stars: np.ndarray,
    vcent: np.ndarray,
    shells: list[tuple[str, float, float]],
) -> dict[str, dict[str, float]]:
    mlos = (h_norm_2d * vcent[None, :]).sum(axis=1)
    vlos2 = np.maximum((h_norm_2d * (vcent[None, :] - mlos[:, None]) ** 2).sum(axis=1), 0.0)
    out: dict[str, dict[str, float]] = {}
    for label, r0, r1 in shells:
        m = (rbin >= r0) & (rbin < r1)
        if not np.any(m):
            continue
        w = n_stars[m]
        out[label] = {
            "r_med": round(float(np.average(rbin[m], weights=w)), 3),
            "n_stars": int(round(float(w.sum()))),
            "sLOS": round(float(np.sqrt(np.average(vlos2[m], weights=w))), 4),
        }
    return out


def _factor_fisher_ap(fa: np.ndarray, rel_tol: float = 1.0e-8) -> np.ndarray:
    """Factor symmetric PSD F_a = R_a^T R_a, returning R_a in (n_cells, n_modes) col-major layout."""
    evals, evecs = np.linalg.eigh(fa)
    if evals.size == 0 or evals[-1] <= 0.0:
        return np.zeros((fa.shape[0], 0), dtype=np.float64)
    keep = evals > (rel_tol * evals[-1])
    if not np.any(keep):
        return np.zeros((fa.shape[0], 0), dtype=np.float64)
    # R_col[c, m] = evecs[c, m] * sqrt(evals[m]) -> shape (n_cells, n_modes), C-contiguous per cell!
    return np.ascontiguousarray(evecs[:, keep] * np.sqrt(evals[keep])[None, :], dtype=np.float64)


def _solve_box_qp_pdas(h_mat: np.ndarray, q_vec: np.ndarray, x_init: np.ndarray, g_init: np.ndarray) -> np.ndarray:
    """Solve strictly convex box QP: min_{x >= 0} 0.5 (x-x0)^T H (x-x0) + g0^T (x-x0).

    Formulated purely in displacement u = x - x0 (box u >= -x0) to eliminate catastrophic
    float64 cancellation from the 1e10 rank-1 total-mass penalty in H @ x0.
    Uses PDAS -> exact Barzilai-Borwein SPG -> Cholesky PDAS polish.
    """
    del q_vec  # unused: displacement formulation uses exact (h_mat, x_init, g_init) directly
    n = x_init.size
    diag = np.maximum(np.diag(h_mat), 1.0e-18)
    d = 1.0 / np.sqrt(diag)
    ht = (h_mat * d[:, None]) * d[None, :]
    x0 = np.maximum(x_init / d, 0.0)
    g0 = g_init * d
    lb = -x0  # u >= lb <=> x = x0 + u >= 0

    def _eval_u(u: np.ndarray) -> tuple[float, np.ndarray]:
        hu = ht @ u
        return 0.5 * float(np.dot(u, hu)) + float(np.dot(g0, u)), hu + g0

    def _cholesky_solve_face(act: np.ndarray) -> tuple[bool, np.ndarray]:
        # On inactive vars (~act): u_inact = lb_inact = -x0_inact (so x_inact = 0).
        # On active vars (act): H_aa u_a + H_ai u_i + g0_a = 0 => H_aa u_a = -g0_a - H_ai lb_i.
        u_out = lb.copy()
        idx = np.flatnonzero(act)
        if idx.size == 0:
            return True, u_out
        inact = np.flatnonzero(~act)
        rhs = -g0[idx]
        if inact.size > 0:
            # Only non-zero lb entries (where x0 > 0 was dropped from active set) contribute
            nz = inact[lb[inact] != 0.0]
            if nz.size > 0:
                rhs = rhs - ht[np.ix_(idx, nz)] @ lb[nz]
        h_sub = ht[np.ix_(idx, idx)]
        jitter = 1.0e-12
        for _ in range(6):
            try:
                cf = cho_factor(h_sub + jitter * np.eye(idx.size), lower=True, check_finite=False)
                u_out[idx] = cho_solve(cf, rhs, check_finite=False)
                return True, u_out
            except np.linalg.LinAlgError:
                jitter *= 100.0
        return False, u_out

    def _run_pdas(act_start: np.ndarray, max_rd: int, u_best: np.ndarray, f_best: float) -> tuple[bool, np.ndarray, float]:
        active = act_start.copy()
        seen: set[bytes] = set()
        for _ in range(max_rd):
            sig = active.tobytes()
            if sig in seen:
                return False, u_best, f_best
            seen.add(sig)
            ok, u_cur = _cholesky_solve_face(active)
            if not ok:
                return False, u_best, f_best
            idx = np.flatnonzero(active)
            if idx.size > 0 and np.any(u_cur[idx] <= lb[idx]):
                neg = idx[u_cur[idx] <= lb[idx]]
                active[neg] = False
                uc = np.maximum(u_cur, lb)
                fc, _ = _eval_u(uc)
                if fc < f_best:
                    f_best, u_best = fc, uc
                continue
            f_cur, mu = _eval_u(u_cur)
            if f_cur < f_best:
                f_best, u_best = f_cur, u_cur
            mu[active] = 0.0
            viol = np.flatnonzero((~active) & (mu < -1.0e-10))
            if viol.size == 0:
                return True, u_cur, f_cur
            if viol.size > 400:
                viol = viol[np.argsort(mu[viol])[:400]]
            active[viol] = True
        return False, u_best, f_best

    active0 = x0 > 0.0
    neg_g = np.flatnonzero((~active0) & (g0 < 0.0))
    if neg_g.size > 400:
        neg_g = neg_g[np.argsort(g0[neg_g])[:400]]
    active0[neg_g] = True
    if not np.any(active0):
        active0[int(np.argmin(g0))] = True

    u_best = np.zeros(n, dtype=np.float64)
    f_best = 0.0
    done, u_best, f_best = _run_pdas(active0, 35, u_best, f_best)
    if done:
        return np.maximum(d * (x0 + u_best), 0.0)

    # Phase 2: Exact displacement-form SPG (Barzilai-Borwein with exact quadratic line search)
    u = u_best.copy()
    f_u, g = _eval_u(u)
    alpha_bb = 1.0
    for k in range(2500):
        pg = np.where((u > lb) | (g < 0.0), g, 0.0)
        if float(np.max(np.abs(pg))) < 1.0e-10:
            break
        d_dir = np.maximum(u - alpha_bb * g, lb) - u
        gd = float(np.dot(g, d_dir))
        if gd >= 0.0:
            alpha_bb = 1.0
            d_dir = np.maximum(u - g, lb) - u
            gd = float(np.dot(g, d_dir))
            if gd >= 0.0:
                break
        hd = ht @ d_dir
        dhd = float(np.dot(d_dir, hd))
        t_step = 1.0 if dhd <= 0.0 else min(1.0, max(0.0, -gd / dhd))
        s = t_step * d_dir
        y = t_step * hd
        u = u + s
        g = g + y
        f_u = f_u + t_step * gd + 0.5 * t_step * t_step * dhd
        if f_u < f_best:
            f_best, u_best = f_u, u.copy()
        sy = float(np.dot(s, y))
        if sy > 1.0e-24:
            alpha_bb = (float(np.dot(s, s)) / sy) if (k % 2 == 0) else (sy / max(float(np.dot(y, y)), 1.0e-30))
            alpha_bb = float(np.clip(alpha_bb, 1.0e-10, 1.0e8))
        else:
            alpha_bb = 1.0

    # Phase 3: Exact Cholesky PDAS polish from the SPG-identified active face
    _, g_best = _eval_u(u_best)
    act_spg = (u_best > lb + 1.0e-15) | (g_best < -1.0e-10)
    done2, u_pol, f_pol = _run_pdas(act_spg, 35, u_best, f_best)
    if done2 or f_pol < f_best:
        u_best = u_pol
    return np.maximum(d * (x0 + u_best), 0.0)


def solve_model_exact_ll(
    cfg: Any,
    model: Any,
    mdir: Path,
    n_threads: int = 24,
    lbz_threads: int = 4,
    eps_floor: float = 1.0e-10,
    max_sqp_iter: int = 35,
    gap_tol: float = 5.0e-2,
    save_weights: bool = True,
    warm_from_exact: bool = False,
) -> dict[str, Any]:
    """Solve exact per-star extended-Poisson + exact 3D mass + pearson_kl_mrad weights via Newton-SQP."""
    t_start = time.perf_counter()
    import dynamite as dyn

    lib = _load_c_lib()
    stars = cfg.system.get_unique_triaxial_visible_component()
    pack_dir = Path(cfg.settings.io_settings["input_directory"])
    star_meta = load_star_meta(pack_dir)

    orblib = dyn.orblib.LegacyOrbitLibrary(config=cfg, mod_dir=str(mdir) + "/", parset=model.parset)
    ws = dyn.weight_solvers.NNLS(config=cfg, model=model)
    ws.get_observed_mass_constraints()

    oset = cfg.settings.orblib_settings
    n_e, n_i2, n_i3 = int(oset["nE"]), int(oset["nI2"]), int(oset["nI3"])
    n_ang = n_i2 * n_i3
    n_tube = n_e * n_ang
    n_box = n_tube
    n_orbs = 2 * n_tube + n_box

    datfil = mdir / "datfil" if (mdir / "datfil").is_dir() else mdir.parent / "datfil"
    assert (datfil / "orblib_pm_hist.dat.bz2").is_file(), f"Missing {datfil}/orblib_pm_hist.dat.bz2"

    sets_1d = [si for si, k in enumerate(stars.kinematic_data) if not isinstance(k, dyn.kinematics.ProperMotions)]

    # 1. Warm-start from certified mf_wseqp (or reuse cached warm weights)
    warm_file = mdir / "orbit_weights_warm_nnls.ecsv"
    exact_file = mdir / "orbit_weights_exact_ll.ecsv"
    if warm_from_exact and exact_file.is_file():
        w_warm = np.maximum(np.asarray(Table.read(exact_file)["weights"], dtype=np.float64), 0.0)
        print(f"  [WARM exact continuation] nnz={int((w_warm > 1e-12).sum())}", flush=True)
    elif warm_file.is_file():
        w_warm = np.maximum(np.asarray(Table.read(warm_file)["weights"], dtype=np.float64), 0.0)
        print(f"  [WARM cached] nnz={int((w_warm > 1e-12).sum())}", flush=True)
    else:
        orblib.read_vel_histograms(kin_sets=sets_1d, skip_density=False, dtype=np.float32)
        t_ws0 = time.perf_counter()
        w_warm, ws_chi2, ws_kinchi2 = ws._solve_mf_wseqp(orblib)
        w_warm = np.maximum(np.asarray(w_warm, dtype=np.float64), 0.0)
        Table({"weights": w_warm}).write(warm_file, format="ascii.ecsv", overwrite=True)
        print(
            f"  [WARM mf_wseqp] chi2={ws_chi2:.2f} kinchi2={ws_kinchi2:.2f} "
            f"nnz={int((w_warm > 1e-12).sum())} t={time.perf_counter() - t_ws0:.1f}s",
            flush=True,
        )

    if getattr(orblib, "intrinsic_masses", None) is None or any(getattr(orblib, "vel_histograms", [None]*10)[si] is None for si in sets_1d):
        orblib.read_vel_histograms(kin_sets=sets_1d, skip_density=False, dtype=np.float32)
    vel_scale = float(getattr(orblib, "velocity_scaling_factor", 1.0))
    assert abs(vel_scale - 1.0) < 1.0e-12, f"Expected reuse_orblib_across_ml=false (vel_scale={vel_scale})"

    # 2. Exact DYNAMITE mass constraints
    tot_mass = float(ws.total_mass)
    tot_mass_err = 1.0e-5  # enforces sum(w)=1 to 0.001% without numerical overflow in Hessian
    con_raw, econ_raw = ws._build_intrinsic_mass_obs_and_err()
    orb_raw_intr = ws._build_intrinsic_mass_orb_block(orblib)
    assert orb_raw_intr.shape[1] == n_orbs
    # Aggregate 20 fine 4.5-deg phi-bins into 4 coarse 22.5-deg azimuthal sectors (resolves triaxial cos(2*phi)
    # exactly while eliminating 200-period finite-time azimuthal beat-aliasing noise at R = 180"-1300"!).
    n_r, n_th, n_ph = ws._intr_dims
    k0 = ws._intr_k0
    assert n_ph % 4 == 0, f"Expected n_ph divisible by 4, got {n_ph}"
    grp = n_ph // 4
    con_sh = con_raw[:n_r].astype(np.float64)
    econ_sh = econ_raw[:n_r].astype(np.float64)
    orb_sh = orb_raw_intr[:n_r].astype(np.float64)
    con_pol = con_raw[n_r:].astype(np.float64).reshape(n_r - k0, n_th, 4, grp).sum(axis=3)
    sh_mean_4 = con_pol.mean(axis=(1, 2), keepdims=True)
    wset = cfg.settings.weight_solver_settings
    rel_err_pol = float(wset.get("lum_intr_rel_err", 0.01)) * 2.0  # 2% sector tolerance
    pol_floor = float(wset.get("intrinsic_polar_floor_rel", 0.02))
    econ_pol = np.maximum(rel_err_pol * con_pol, pol_floor * sh_mean_4).ravel()
    con_pol_f = con_pol.ravel()
    orb_pol = orb_raw_intr[n_r:].astype(np.float64).reshape(n_r - k0, n_th, 4, grp, n_orbs).sum(axis=3).reshape(-1, n_orbs)
    con_intr = np.concatenate([con_sh, con_pol_f])
    econ_intr = np.concatenate([econ_sh, econ_pol])
    orb_intr = np.vstack([orb_sh, orb_pol])
    a_intr = np.ascontiguousarray(orb_intr / econ_intr[:, None], dtype=np.float64)
    b_intr = np.ascontiguousarray(con_intr / econ_intr, dtype=np.float64)
    del orb_raw_intr, orb_sh, orb_pol, orb_intr

    # 3. Exact DYNAMITE pearson_kl_mrad prior + energy-shell bounds for rigorous KKT gap
    wset = cfg.settings.weight_solver_settings
    lam_kl = float(wset["ridge_kl_lambda"])
    kl_floor = float(wset.get("ridge_kl_prior_floor", 1.0e-5))
    m_rad_tbl = Table.read(datfil / "mass_radmass.ecsv")
    m_rad_col = "mass" if "mass" in m_rad_tbl.colnames else m_rad_tbl.colnames[-1]
    m_rad = np.asarray(m_rad_tbl[m_rad_col], dtype=np.float64)
    p_prior = tot_mass * dyn.weight_solvers._mrad_orbit_prior(m_rad, n_ang, kl_floor)
    inv_p = 1.0 / p_prior

    # Orbit-to-energy-shell mapping (for shell-bounded convex duality gap)
    shell_of_orb = np.concatenate([
        np.repeat(np.arange(n_e, dtype=np.int32), 2 * n_ang),
        np.repeat(np.arange(n_e, dtype=np.int32), n_ang),
    ])
    u_shell = np.minimum(1.1 * tot_mass, 5.0 * np.maximum(m_rad, 0.0) + 1.0e-12)

    # Diagonal scale for ranking candidate inactive orbits by 1D Newton improvement
    diag_mass_kl = np.einsum("ij,ij->j", a_intr, a_intr) + lam_kl * inv_p
    s_rank = 1.0 / np.sqrt(np.maximum(diag_mass_kl, 1.0))

    # 4. Build 1D LOSVD float64 orbit matrices + PM slice metadata + cell_to_ap/cell_local lookup
    los_blocks: list[dict[str, Any]] = []
    pm_slices: list[dict[str, Any]] = []
    ap_nv0_l: list[int] = []
    ap_nv1_l: list[int] = []
    ap_off_l: list[int] = []
    mirror_idx_l: list[int] = []
    cell_to_ap_l: list[int] = []
    cell_local_l: list[int] = []
    cursor = 0
    pm_ap_cursor = 0
    idx_ap = 0

    for si, kins in enumerate(stars.kinematic_data):
        kname = kins.name
        n_ap = int(kins.n_spatial_bins)
        prj_obs = np.ascontiguousarray(ws.projected_masses[idx_ap : idx_ap + n_ap], dtype=np.float64)
        prj_err = np.ascontiguousarray(np.abs(prj_obs * float(ws.projected_mass_error)), dtype=np.float64)
        idx_ap += n_ap
        mm = star_meta[kname]

        if isinstance(kins, dyn.kinematics.ProperMotions):
            nv0, nv1 = int(kins.hist_bins[0]), int(kins.hist_bins[1])
            n_cells = nv0 * nv1
            h2d = kins.as_histogram2d()
            width = np.asarray(kins.hist_width, dtype=np.float64)
            src_e0 = np.linspace(-width[0] / 2.0, width[0] / 2.0, nv0 + 1)
            src_e1 = np.linspace(-width[1] / 2.0, width[1] / 2.0, nv1 + 1)
            assert len(h2d.x[0]) == nv0 and len(h2d.x[1]) == nv1
            assert np.allclose(h2d.x[0], 0.5 * (src_e0[:-1] + src_e0[1:]))
            assert np.allclose(h2d.x[1], 0.5 * (src_e1[:-1] + src_e1[1:]))
            pm_slices.append({
                "name": kname,
                "offset": cursor,
                "pm_ap0": pm_ap_cursor,
                "n_ap": n_ap,
                "nv0": nv0,
                "nv1": nv1,
                "n_cells": n_cells,
                "prj_obs": prj_obs,
                "prj_err": prj_err,
                "mm": mm,
            })
            for _ in range(n_ap):
                ap_nv0_l.append(nv0)
                ap_nv1_l.append(nv1)
                ap_off_l.append(cursor)
                for b0 in range(nv0):
                    mb0 = nv0 - 1 - b0
                    for b1 in range(nv1):
                        mb1 = nv1 - 1 - b1
                        loc_c = b0 * nv1 + b1
                        mirror_idx_l.append(cursor + mb0 * nv1 + mb1)
                        cell_to_ap_l.append(pm_ap_cursor)
                        cell_local_l.append(loc_c)
                cursor += n_cells
                pm_ap_cursor += 1
        else:
            gh = orblib.vel_histograms[si]
            orb_raw = kins.transform_orblib_to_observables(gh, ws.settings)
            n_cells = int(orb_raw.shape[2])
            h_mat = np.ascontiguousarray(np.maximum(orb_raw.reshape(n_orbs, n_ap * n_cells), 0.0), dtype=np.float64)
            p_mat = np.ascontiguousarray(orblib.projected_masses[si], dtype=np.float64)
            a_prj = np.ascontiguousarray((p_mat / prj_err[None, :]).T, dtype=np.float64)
            b_prj = np.ascontiguousarray(prj_obs / prj_err, dtype=np.float64)
            los_blocks.append({
                "name": kname,
                "n_ap": n_ap,
                "n_cells": n_cells,
                "H": h_mat,
                "A_prj": a_prj,
                "b_prj": b_prj,
                "prj_obs": prj_obs,
                "prj_err": prj_err,
                "mm": mm,
            })
            del orb_raw

    orblib.vel_histograms = [None] * len(stars.kinematic_data)
    orblib.intrinsic_masses = None

    # 5. Load 2D PM orbit CSR matrices
    ap_nv0_a = np.ascontiguousarray(ap_nv0_l, dtype=np.int32)
    ap_nv1_a = np.ascontiguousarray(ap_nv1_l, dtype=np.int32)
    ap_off_a = np.ascontiguousarray(ap_off_l, dtype=np.int64)
    mirror_idx_a = np.ascontiguousarray(mirror_idx_l, dtype=np.int32)
    cell_to_ap_a = np.ascontiguousarray(cell_to_ap_l, dtype=np.int32)
    cell_local_a = np.ascontiguousarray(cell_local_l, dtype=np.int32)
    pm_total_len = int(cursor)
    n_pm_ap = int(pm_ap_cursor)

    t_load0 = time.perf_counter()
    cmd_tube = f"{LBZIP2} -dc -n {lbz_threads} {datfil}/orblib_pm_hist.dat.bz2".encode()
    cmd_box = f"{LBZIP2} -dc -n {lbz_threads} {datfil}/orblibbox_pm_hist.dat.bz2".encode()
    csr_tube = lib.load_pm_csr(
        cmd_tube, n_tube, n_pm_ap, ap_nv0_a.ctypes.data, ap_nv1_a.ctypes.data, ap_off_a.ctypes.data, pm_total_len
    )
    if not csr_tube:
        raise RuntimeError(f"Failed to load tube PM CSR from {datfil}")
    csr_box = lib.load_pm_csr(
        cmd_box, n_box, n_pm_ap, ap_nv0_a.ctypes.data, ap_nv1_a.ctypes.data, ap_off_a.ctypes.data, pm_total_len
    )
    if not csr_box:
        lib.free_orbit_csr(csr_tube)
        raise RuntimeError(f"Failed to load box PM CSR from {datfil}")
    t_load = time.perf_counter() - t_load0
    nnz_tube = int(lib.get_csr_nnz(csr_tube))
    nnz_box = int(lib.get_csr_nnz(csr_box))

    out_pm = np.zeros(pm_total_len, dtype=np.float64)
    g_pm = np.zeros(pm_total_len, dtype=np.float64)
    grad_w = np.zeros(n_orbs, dtype=np.float64)
    eval_state = {"n_fev": 0}

    try:
        def eval_w(w: np.ndarray, cur_eps: float = eps_floor) -> tuple[float, np.ndarray, dict[str, Any]]:
            eval_state["n_fev"] += 1
            grad_w.fill(0.0)
            rc = lib.pm_forward(
                csr_tube, csr_box, mirror_idx_a.ctypes.data, w.ctypes.data, out_pm.ctypes.data, n_threads
            )
            assert rc == 0
            g_pm.fill(0.0)
            f_ext_tot = 0.0
            f_shape_tot = 0.0
            chi2_prj_tot = 0.0
            ds_diag: dict[str, Any] = {}

            for sl in pm_slices:
                off, n_ap, n_cells = sl["offset"], sl["n_ap"], sl["n_cells"]
                h_view = np.ascontiguousarray(out_pm[off : off + n_ap * n_cells])
                g_view = np.zeros(n_ap * n_cells, dtype=np.float64)
                f_ext_ap = np.zeros(n_ap, dtype=np.float64)
                f_sh_ap = np.zeros(n_ap, dtype=np.float64)
                c2_prj_ap = np.zeros(n_ap, dtype=np.float64)
                n_clip = ctypes.c_int64(0)
                mm = sl["mm"]
                lib.eval_dataset_ext_nll_and_grad(
                    n_ap, n_cells, h_view.ctypes.data, sl["prj_obs"].ctypes.data, sl["prj_err"].ctypes.data,
                    mm["ap_ptr"].ctypes.data, mm["indptr"].ctypes.data, mm["cell"].ctypes.data, mm["mass"].ctypes.data,
                    float(cur_eps), g_view.ctypes.data, f_ext_ap.ctypes.data, f_sh_ap.ctypes.data,
                    c2_prj_ap.ctypes.data, ctypes.byref(n_clip), n_threads,
                )
                g_pm[off : off + n_ap * n_cells] = g_view
                f_ext_tot += float(f_ext_ap.sum())
                f_shape_tot += float(f_sh_ap.sum())
                chi2_prj_tot += float(c2_prj_ap.sum())
                ds_diag[sl["name"]] = {
                    "f_ext_ap": f_ext_ap, "f_sh_ap": f_sh_ap, "c2_prj_ap": c2_prj_ap,
                    "n_clip": int(n_clip.value), "h_flat": h_view, "h_raw": h_view.reshape(n_ap, sl["nv0"], sl["nv1"]),
                }

            rc = lib.pm_backward(
                csr_tube, csr_box, mirror_idx_a.ctypes.data, g_pm.ctypes.data, grad_w.ctypes.data, n_threads
            )
            assert rc == 0

            for blk in los_blocks:
                n_ap, n_cells = blk["n_ap"], blk["n_cells"]
                h_los = np.ascontiguousarray(w @ blk["H"], dtype=np.float64)
                g_los = np.zeros(n_ap * n_cells, dtype=np.float64)
                f_ext_ap = np.zeros(n_ap, dtype=np.float64)
                f_sh_ap = np.zeros(n_ap, dtype=np.float64)
                c2_prj_ap = np.zeros(n_ap, dtype=np.float64)
                n_clip = ctypes.c_int64(0)
                mm = blk["mm"]
                lib.eval_dataset_ext_nll_and_grad(
                    n_ap, n_cells, h_los.ctypes.data, blk["prj_obs"].ctypes.data, 0,
                    mm["ap_ptr"].ctypes.data, mm["indptr"].ctypes.data, mm["cell"].ctypes.data, mm["mass"].ctypes.data,
                    float(cur_eps), g_los.ctypes.data, f_ext_ap.ctypes.data, f_sh_ap.ctypes.data,
                    c2_prj_ap.ctypes.data, ctypes.byref(n_clip), n_threads,
                )
                grad_w[:] += blk["H"] @ g_los
                r_prj = blk["A_prj"] @ w - blk["b_prj"]
                c2_p_ap = r_prj * r_prj
                grad_w[:] += blk["A_prj"].T @ r_prj
                f_ext_tot += float(f_ext_ap.sum())
                f_shape_tot += float(f_sh_ap.sum())
                chi2_prj_tot += float(c2_p_ap.sum())
                ds_diag[blk["name"]] = {
                    "f_ext_ap": f_ext_ap, "f_sh_ap": f_sh_ap, "c2_prj_ap": c2_p_ap,
                    "n_clip": int(n_clip.value), "h_flat": h_los, "h_raw": h_los.reshape(n_ap, n_cells),
                }

            r_tot = (float(w.sum()) - tot_mass) / tot_mass_err
            chi2_totmass = r_tot * r_tot
            grad_w[:] += r_tot / tot_mass_err

            r_intr = a_intr @ w - b_intr
            chi2_intr = float(r_intr @ r_intr)
            grad_w[:] += a_intr.T @ r_intr

            kl_pen = lam_kl * float(np.dot(w * w, inv_p))
            grad_w[:] += (lam_kl * inv_p) * w

            chi2_mass = chi2_totmass + chi2_intr + chi2_prj_tot
            j_val = f_ext_tot + 0.5 * chi2_mass + 0.5 * kl_pen
            info = {
                "f_ext_tot": f_ext_tot, "f_shape_tot": f_shape_tot,
                "chi2_totmass": chi2_totmass, "chi2_intr": chi2_intr,
                "chi2_prj": chi2_prj_tot, "chi2_mass": chi2_mass,
                "kl_penalty": kl_pen, "ds": ds_diag,
            }
            return j_val, grad_w.copy(), info

        def shell_kkt_gap_raw(w: np.ndarray, g: np.ndarray) -> float:
            # Frank-Wolfe bound over {w >= 0, shell mass <= u_e} with the penalty's current multiplier (legacy)
            m_e = np.array([float(np.min(g[shell_of_orb == e])) for e in range(n_e)])
            return max(0.0, 2.0 * (float(np.dot(w, g)) + float(np.sum(u_shell * np.maximum(-m_e, 0.0)))))

        mu_sc = lam_kl * inv_p  # diagonal curvature of J's KL term (J = f_ext + 0.5|Bw-b|^2 + 0.5 sum mu w^2)
        dual_rows: dict[str, Any] = {}

        def _penalty_rows(w_chk: np.ndarray, info_chk: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
            # Every chi2_mass term is a linear residual: stack them as B w - b (rows already divided by errors).
            rows = [np.full((1, w_chk.size), 1.0 / tot_mass_err), a_intr]
            tgt = [np.array([tot_mass / tot_mass_err]), b_intr]
            for blk in los_blocks:
                rows.append(np.asarray(blk["A_prj"], dtype=np.float64))
                tgt.append(np.asarray(blk["b_prj"], dtype=np.float64))
            for sl in pm_slices:
                off, n_ap, n_cells = sl["offset"], sl["n_ap"], sl["n_cells"]
                blk_rows = np.zeros((n_ap, w_chk.size), dtype=np.float64)
                for ia in range(n_ap):
                    gp = np.zeros_like(g_pm)
                    gp[off + ia * n_cells : off + (ia + 1) * n_cells] = 1.0 / float(sl["prj_err"][ia])
                    row = np.zeros(w_chk.size, dtype=np.float64)
                    rc = lib.pm_backward(csr_tube, csr_box, mirror_idx_a.ctypes.data, gp.ctypes.data, row.ctypes.data, n_threads)
                    assert rc == 0
                    blk_rows[ia] = row
                rows.append(blk_rows)
                tgt.append(np.asarray(sl["prj_obs"], dtype=np.float64) / np.asarray(sl["prj_err"], dtype=np.float64))
            bmat, bvec = np.vstack(rows), np.concatenate(tgt)
            r_chk = bmat @ w_chk - bvec
            c2 = float(r_chk @ r_chk)
            assert abs(c2 - float(info_chk["chi2_mass"])) <= 1e-6 * max(1.0, abs(c2)), (c2, info_chk["chi2_mass"])
            return bmat, bvec

        def shell_kkt_gap(w: np.ndarray, g: np.ndarray, info_g: dict[str, Any] | None = None) -> float:
            # Rigorous Lagrange-dual bound J(w) - J* in -2 ln L units. f_ext is convex (linearised at w), the
            # penalty 0.5|Bw-b|^2 >= y.(Bw-b) - 0.5|y|^2 for every y, KL is exact. Any y gives a valid bound;
            # y is maximised with L-BFGS from y0 = Bw - b, so the bound is tight at the optimum.
            from scipy.optimize import minimize

            if "B" not in dual_rows:
                dual_rows["B"], dual_rows["b"] = _penalty_rows(w, info_g if info_g is not None else eval_w(w)[2])
            bmat, bvec = dual_rows["B"], dual_rows["b"]
            r = bmat @ w - bvec
            g_f = g - bmat.T @ r - mu_sc * w  # gradient of f_ext alone
            const = 0.5 * float(r @ r) + 0.5 * float(np.dot(mu_sc * w, w)) + float(np.dot(g_f, w))

            def obj(y: np.ndarray) -> tuple[float, np.ndarray]:
                t = g_f + bmat.T @ y
                v = np.maximum(-t, 0.0) / mu_sc  # minimiser w'(y) >= 0
                val = float(y @ bvec) + 0.5 * float(y @ y) + 0.5 * float(np.dot(mu_sc * v, v))
                return val, bvec + y - bmat @ v

            res = minimize(obj, r.copy(), jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-10, "ftol": 1e-15})
            return max(0.0, 2.0 * (const + min(float(res.fun), obj(r)[0])))

        def build_reduced_hessian(w_idx: np.ndarray, info: dict[str, Any]) -> np.ndarray:
            n_w = w_idx.size
            # A. Exact Mass + KL Hessian on W
            a_sub = np.ascontiguousarray(a_intr[:, w_idx])
            h_w = a_sub.T @ a_sub
            del a_sub
            h_w += (1.0 / (tot_mass_err * tot_mass_err))
            h_w[np.diag_indices(n_w)] += lam_kl * inv_p[w_idx]

            # B. Exact 1D LOSVD Fisher + 1D projected mass Hessian on W
            for blk in los_blocks:
                ap_sub = np.ascontiguousarray(blk["A_prj"][:, w_idx])
                h_w += ap_sub.T @ ap_sub
                del ap_sub
                n_ap, n_cells = blk["n_ap"], blk["n_cells"]
                mm = blk["mm"]
                f_all = np.empty((n_ap, n_cells, n_cells), dtype=np.float64)
                lib.build_aperture_fisher(
                    n_ap, n_cells, info["ds"][blk["name"]]["h_flat"].ctypes.data,
                    blk["prj_obs"].ctypes.data, 0,
                    mm["ap_ptr"].ctypes.data, mm["indptr"].ctypes.data, mm["cell"].ctypes.data, mm["mass"].ctypes.data,
                    float(eps_floor), f_all.ctypes.data, n_threads,
                )
                h_los_w = blk["H"][w_idx].reshape(n_w, n_ap, n_cells)
                b_list = []
                for a in range(n_ap):
                    r_col = _factor_fisher_ap(f_all[a], rel_tol=1.0e-8)
                    if r_col.shape[1] > 0:
                        b_list.append(h_los_w[:, a, :] @ r_col)
                if b_list:
                    b_los = np.hstack(b_list)
                    h_w += b_los @ b_los.T
                    del b_los

            # C. Exact 2D PM Fisher + 2D PM projected mass Hessian on W
            r_cols_all: list[np.ndarray] = [None] * n_pm_ap  # type: ignore[list-item]
            for sl in pm_slices:
                n_ap, n_cells, ap0 = sl["n_ap"], sl["n_cells"], sl["pm_ap0"]
                mm = sl["mm"]
                f_all = np.empty((n_ap, n_cells, n_cells), dtype=np.float64)
                lib.build_aperture_fisher(
                    n_ap, n_cells, info["ds"][sl["name"]]["h_flat"].ctypes.data,
                    sl["prj_obs"].ctypes.data, sl["prj_err"].ctypes.data,
                    mm["ap_ptr"].ctypes.data, mm["indptr"].ctypes.data, mm["cell"].ctypes.data, mm["mass"].ctypes.data,
                    float(eps_floor), f_all.ctypes.data, n_threads,
                )
                with ThreadPoolExecutor(max_workers=min(16, n_threads)) as ex:
                    factors = list(ex.map(lambda a: _factor_fisher_ap(f_all[a], 1.0e-8), range(n_ap)))
                for a in range(n_ap):
                    r_cols_all[ap0 + a] = factors[a]
                del f_all

            ap_mode_off = np.zeros(n_pm_ap + 1, dtype=np.int64)
            ap_r_off = np.zeros(n_pm_ap + 1, dtype=np.int64)
            for a in range(n_pm_ap):
                rc_a = r_cols_all[a]
                ap_mode_off[a + 1] = ap_mode_off[a] + rc_a.shape[1]
                ap_r_off[a + 1] = ap_r_off[a] + rc_a.size
            total_modes = int(ap_mode_off[-1])
            r_packed = np.empty(int(ap_r_off[-1]), dtype=np.float64)
            for a in range(n_pm_ap):
                r_packed[ap_r_off[a] : ap_r_off[a + 1]] = r_cols_all[a].ravel()
            del r_cols_all

            b_pm = np.empty((n_w, total_modes), dtype=np.float64)
            w_idx_c = np.ascontiguousarray(w_idx, dtype=np.int64)
            rc = lib.pm_project_working_set(
                csr_tube, csr_box, mirror_idx_a.ctypes.data,
                w_idx_c.ctypes.data, n_w,
                cell_to_ap_a.ctypes.data, cell_local_a.ctypes.data,
                ap_mode_off.ctypes.data, ap_r_off.ctypes.data, r_packed.ctypes.data,
                total_modes, b_pm.ctypes.data, n_threads,
            )
            assert rc == 0
            h_w += b_pm @ b_pm.T
            del b_pm, r_packed
            return h_w

        # === EXACT WORKING-SET NEWTON-SQP LOOP ===
        t_opt0 = time.perf_counter()
        w = w_warm.copy()
        j_cur, g_cur, info_cur = eval_w(w)
        gap_cur = shell_kkt_gap(w, g_cur, info_cur)
        print(
            f"  [AT WARM] tot={2.0*info_cur['f_ext_tot']+info_cur['chi2_mass']:.2f} "
            f"(nll={2.0*info_cur['f_ext_tot']:.2f}, c2m={info_cur['chi2_mass']:.2f}, kl={info_cur['kl_penalty']:.2f}) "
            f"gap_sh={gap_cur:.2e}",
            flush=True,
        )

        sqp_iters = 0
        for it in range(1, max_sqp_iter + 1):
            t_it0 = time.perf_counter()
            if gap_cur <= gap_tol:
                break
            sqp_iters = it

            active = np.flatnonzero(w > 1.0e-14)
            inact_viol = np.flatnonzero((w <= 1.0e-14) & (g_cur < -1.0e-9))
            max_w = 6000
            n_add = max(0, min(1200, max_w - active.size))
            if inact_viol.size > n_add and n_add > 0:
                score = (-g_cur[inact_viol]) * s_rank[inact_viol]
                pick = inact_viol[np.argpartition(score, -n_add)[-n_add:]]
            else:
                pick = inact_viol[:n_add] if n_add > 0 else np.empty(0, dtype=np.int64)
            w_idx = np.sort(np.concatenate([active, pick]))

            h_w = build_reduced_hessian(w_idx, info_cur)
            w_sub = w[w_idx]
            g_sub = g_cur[w_idx]
            q_sub = g_sub - (h_w @ w_sub)
            w_qp_sub = _solve_box_qp_pdas(h_w, q_sub, w_sub, g_sub)
            d_sub = w_qp_sub - w_sub
            g_dot_d = float(np.dot(g_sub, d_sub))
            del h_w

            if g_dot_d >= 0.0:
                print(f"    [SQP it={it:2d}] non-descent g.d={g_dot_d:.2e}, stopping.", flush=True)
                break

            # Exact Armijo backtracking line search
            alpha = 1.0
            accepted = False
            for _ in range(15):
                w_try = w.copy()
                w_try[w_idx] = np.maximum(w_sub + alpha * d_sub, 0.0)
                j_try, g_try, info_try = eval_w(w_try)
                if j_try <= j_cur + 1.0e-4 * alpha * g_dot_d:
                    accepted = True
                    break
                alpha *= 0.5

            if not accepted:
                print(f"    [SQP it={it:2d}] line search failed (g.d={g_dot_d:.2e}), stopping.", flush=True)
                break

            dj = 2.0 * (j_cur - j_try)
            w, j_cur, g_cur, info_cur = w_try, j_try, g_try, info_try
            gap_cur = shell_kkt_gap(w, g_cur, info_cur)
            print(
                f"    [SQP it={it:2d}] tot={2.0*info_cur['f_ext_tot']+info_cur['chi2_mass']:.2f} "
                f"(nll={2.0*info_cur['f_ext_tot']:.2f}, c2m={info_cur['chi2_mass']:.2f}, kl={info_cur['kl_penalty']:.2f}) "
                f"dJ={dj:+.4f} a={alpha:.2g} |W|={w_idx.size} |S|={int((w>1e-12).sum())} viol={inact_viol.size} "
                f"gap_sh={gap_cur:.2e} ({time.perf_counter()-t_it0:.1f}s)",
                flush=True,
            )
            if gap_cur <= gap_tol:
                break

        t_opt = time.perf_counter() - t_opt0
        w_opt, j_opt, g_opt, info = w, j_cur, g_cur, info_cur
        # Verify shell upper bounds were strictly non-binding at optimum
        shell_ratio_max = max(float(w_opt[shell_of_orb == e].sum() / u_shell[e]) for e in range(n_e))
        _, _, info_eps0 = eval_w(w_opt, cur_eps=0.0)

        if save_weights:
            wt_tbl = Table({"weights": w_opt})
            wt_tbl.meta["solver"] = "exact_ll_newton_sqp"
            wt_tbl.meta["kkt_gap_m2lnL"] = float(gap_cur)
            wt_tbl.meta["total_m2lnL_ext"] = float(2.0 * info["f_ext_tot"] + info["chi2_mass"])
            wt_tbl.write(mdir / "orbit_weights_exact_ll.ecsv", format="ascii.ecsv", overwrite=True)

        ds_summary: dict[str, Any] = {}
        for kname, dd in info["ds"].items():
            mm = star_meta[kname]
            rbin = mm["rbin"]
            f_ext_ap = dd["f_ext_ap"]
            f_sh_ap = dd["f_sh_ap"]
            c2_p_ap = dd["c2_prj_ap"]
            shells_nll = {}
            for slabel, r0, r1 in CORE_SHELLS:
                m = (rbin >= r0) & (rbin < r1)
                if np.any(m):
                    shells_nll[slabel] = {
                        "n_ap": int(m.sum()),
                        "n_stars": int(round(float(mm["n_stars"][m].sum()))),
                        "nll_ext": round(float(2.0 * f_ext_ap[m].sum()), 4),
                        "nll_shape": round(float(2.0 * f_sh_ap[m].sum()), 4),
                        "chi2_prj": round(float(c2_p_ap[m].sum()), 4),
                    }
            h_raw = dd["h_raw"]
            if mm["kind"] == "pm":
                lmod = np.maximum(h_raw.sum(axis=(1, 2)), 1.0e-30)
                h_norm = h_raw / lmod[:, None, None]
                mom_core = _pm_moments_by_shell(
                    h_norm, mm["xbin"], mm["ybin"], rbin, mm["n_stars"], mm["vxrange"], mm["vyrange"], CORE_SHELLS
                )
                mom_tens = _pm_moments_by_shell(
                    h_norm, mm["xbin"], mm["ybin"], rbin, mm["n_stars"], mm["vxrange"], mm["vyrange"], TENSION_SHELLS
                )
            else:
                lmod = np.maximum(h_raw.sum(axis=1), 1.0e-30)
                h_norm = h_raw / lmod[:, None]
                mom_core = _los_moments_by_shell(h_norm, rbin, mm["n_stars"], mm["vcent"], CORE_SHELLS)
                mom_tens = _los_moments_by_shell(h_norm, rbin, mm["n_stars"], mm["vcent"], TENSION_SHELLS)

            ds_summary[kname] = {
                "nll_ext": round(float(2.0 * f_ext_ap.sum()), 4),
                "nll_shape": round(float(2.0 * f_sh_ap.sum()), 4),
                "chi2_prj": round(float(c2_p_ap.sum()), 4),
                "n_clip_eps0": int(info_eps0["ds"][kname]["n_clip"]),
                "shells_nll": shells_nll,
                "moments_core": mom_core,
                "moments_tension": mom_tens,
            }

        r_intr_opt = a_intr @ w_opt - b_intr
        res_intr_sq = r_intr_opt * r_intr_opt
        n_r, _, _ = ws._intr_dims
        chi2_intr_sh = float(res_intr_sq[:n_r].sum())
        chi2_intr_pol = float(res_intr_sq[n_r:].sum())

        return {
            "total_m2lnL_ext": round(float(2.0 * info["f_ext_tot"] + info["chi2_mass"]), 4),
            "total_m2lnL_reg": round(float(2.0 * j_opt), 4),
            "total_m2lnL_ext_eps0": round(float(2.0 * info_eps0["f_ext_tot"] + info_eps0["chi2_mass"]), 4),
            "nll_ext_total": round(float(2.0 * info["f_ext_tot"]), 4),
            "nll_shape_total": round(float(2.0 * info["f_shape_tot"]), 4),
            "chi2_mass": round(float(info["chi2_mass"]), 4),
            "chi2_totmass": round(float(info["chi2_totmass"]), 6),
            "chi2_intr": round(float(info["chi2_intr"]), 4),
            "chi2_intr_shells": round(chi2_intr_sh, 4),
            "chi2_intr_polar": round(chi2_intr_pol, 4),
            "intr_phi_sectors": 4,
            "chi2_prj": round(float(info["chi2_prj"]), 4),
            "kl_penalty": round(float(info["kl_penalty"]), 4),
            "kkt_gap_m2lnL": float(gap_cur),
            "last_dJ": float(dj) if sqp_iters > 0 else 0.0,
            "converged": bool(gap_cur <= gap_tol),
            "kkt_gap_fw_raw": float(shell_kkt_gap_raw(w_opt, g_opt)),
            "gap_definition": "lagrange_dual_v3",
            "shell_bound_max_ratio": round(shell_ratio_max, 4),
            "w_sum": round(float(w_opt.sum()), 8),
            "n_nonzero_orbs": int(np.sum(w_opt > 1.0e-12)),
            "n_iter": int(sqp_iters),
            "n_fev": int(eval_state["n_fev"]),
            "nnz_pm_tube": nnz_tube,
            "nnz_pm_box": nnz_box,
            "t_load_s": round(t_load, 2),
            "t_opt_s": round(t_opt, 2),
            "t_total_s": round(time.perf_counter() - t_start, 2),
            "datasets": ds_summary,
        }
    finally:
        lib.free_orbit_csr(csr_tube)
        lib.free_orbit_csr(csr_box)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    logging.disable(logging.WARNING)
    sys.path.insert(0, str(W / "dynamite-prod"))
    import dynamite as dyn

    cfg = dyn.config_reader.Configuration(args.config, reset_logging=False, reset_existing_output=False)
    model = cfg.all_models.get_model_from_row(args.row)
    res = solve_model_exact_ll(cfg, model, Path(args.model_dir), n_threads=args.threads)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "datasets"}, indent=2))


if __name__ == "__main__":
    main()
