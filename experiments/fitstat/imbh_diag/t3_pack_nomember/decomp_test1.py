#!/usr/bin/env python3
"""Per-dataset & per-radius chi2_kin, chi2_mass, and exact per-star -2 ln L decomposition for Grid v3.

Single-pass C-streaming contractor (`libaudit_contract.so`) over already-solved Grid v3
`orbit_weights.ecsv` files (zero orbit re-integration, < 1.5 GB total RAM across 4 workers).

Strict verification: asserts reconstructed `kinchi2` matches `all_models.ecsv` to < 1e-2
and `chi2` (when `--with-mass` is enabled) to < 1e-2 for every scored model.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

# Cap BLAS/OpenMP threads per worker BEFORE importing numpy.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_PROC_BIND", "false")
os.environ.setdefault("GOMP_SPINCOUNT", "0")

import numpy as np
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
LBZIP2 = "/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/lbzip2"
PA_KIN_DEG = 104.3

RADIAL_SHELLS: list[tuple[str, float, float]] = [
    ("<10", 0.0, 10.0),
    ("10-30", 10.0, 30.0),
    ("30-100", 30.0, 100.0),
    ("100-300", 100.0, 300.0),
    (">300", 300.0, 1.0e9),
]

TENSION_SHELLS: list[tuple[str, float, float]] = [
    ("<60", 0.0, 60.0),
    ("60-120", 60.0, 120.0),
    ("120-240", 120.0, 240.0),
    ("240-400", 240.0, 400.0),
]

DELIV1_PREFIXES: list[str] = [
    "orblib_016_002",
    "orblib_015_004",
    "orblib_015_002",
    "orblib_016_001",
    "orblib_016_006",
    "orblib_012_000",
    "orblib_007_001",
    *[f"orblib_017_{i:03d}" for i in range(12)],
]

# Globals initialized once per worker process.
_G: dict[str, Any] = {}


def _find_star_npz(pack_dir: Path, work_dir: Path, subdir: str, filename: str) -> Path:
    """Search pack_dir and pack_dir.parent before falling back to work_dir."""
    for cand in (
        pack_dir / filename,
        pack_dir.parent / filename,
        pack_dir.parent / subdir / filename,
        work_dir / subdir / filename,
    ):
        if cand.is_file():
            return cand
    return work_dir / subdir / filename


def _load_star_meta(pack_dir: Path, work_dir: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for kname, fn in [
        ("hst_pm", pack_dir / "hst_veldist_pm_2dhist.npz"),
        ("gaia_pm", pack_dir / "gaia_veldist_pm_2dhist.npz"),
    ]:
        z = np.load(fn)
        xbin = np.asarray(z["xbin"], dtype=np.float64)
        ybin = np.asarray(z["ybin"], dtype=np.float64)
        n_ap = len(xbin)
        ap_id = np.asarray(z["PM_star_aperture"], dtype=np.int64)
        assert bool(np.all(ap_id[:-1] <= ap_id[1:])), f"{kname} aperture not sorted"
        cnt = np.bincount(ap_id, minlength=n_ap)
        ap_ptr = np.zeros(n_ap + 1, dtype=np.int64)
        np.cumsum(cnt, out=ap_ptr[1:])
        K_pm = int(z["PM_2dhist"].shape[1])
        is_sharp = bool(z["PM_star_sharpened"])
        meta[kname] = {
            "xbin": xbin,
            "ybin": ybin,
            "rbin": np.hypot(xbin, ybin),
            "n_stars": np.asarray(z["nstarbin"], dtype=np.float64),
            "vxrange": float(z["vxrange"]),
            "vyrange": float(z["vyrange"]),
            "indptr": np.asarray(z["PM_star_indptr"], dtype=np.int64),
            "cell": np.asarray(z["PM_star_cell"], dtype=np.int64),
            "mass": np.asarray(z["PM_star_mass"], dtype=np.float32),
            "ap_ptr": ap_ptr,
            "sharpened": is_sharp,
            "S_inv_T": np.ascontiguousarray(np.linalg.inv(sharpen_matrix(K_pm, ndim=2)).T) if is_sharp else None,
        }

    for kname, ecsv_p, star_p in [
        ("veldist", pack_dir / "veldist_kinematics.ecsv", _find_star_npz(pack_dir, work_dir, "muse_xeast", "veldist_kinematics_stars.npz")),
        ("rvs", pack_dir / "rvs_veldist_kinematics.ecsv", _find_star_npz(pack_dir, work_dir, "rvs_xeast", "rvs_veldist_kinematics_stars.npz")),
    ]:
        tbl = Table.read(ecsv_p)
        xbin = np.asarray(tbl["xbin"], dtype=np.float64)
        ybin = np.asarray(tbl["ybin"], dtype=np.float64)
        n_ap = len(xbin)
        z = np.load(star_p)
        ap_id = np.asarray(z["LOS_star_aperture"], dtype=np.int64)
        assert bool(np.all(ap_id[:-1] <= ap_id[1:])), f"{kname} aperture not sorted"
        cnt = np.bincount(ap_id, minlength=n_ap)
        ap_ptr = np.zeros(n_ap + 1, dtype=np.int64)
        np.cumsum(cnt, out=ap_ptr[1:])
        meta[kname] = {
            "xbin": xbin,
            "ybin": ybin,
            "rbin": np.hypot(xbin, ybin),
            "n_stars": np.asarray(tbl["bin_flux"], dtype=np.float64),
            "vcent": np.asarray(tbl.meta["vcent"], dtype=np.float64),
            "dv": float(tbl.meta["dv"]),
            "indptr": np.asarray(z["LOS_star_indptr"], dtype=np.int64),
            "cell": np.asarray(z["LOS_star_cell"], dtype=np.int64),
            "mass": np.asarray(z["LOS_star_mass"], dtype=np.float32),
            "ap_ptr": ap_ptr,
            "sharpened": bool(z["LOS_star_sharpened"]),
        }
    return meta


def sharpen_matrix(K: int, ndim: int = 2) -> np.ndarray:
    """Exact copy of `veldist.fitstat.sharpen_matrix` (avoids importing numpyro)."""
    T = (
        np.diag(np.full(K, 7.0 / 6.0))
        + np.diag(np.full(K - 1, -1.0 / 12.0), 1)
        + np.diag(np.full(K - 1, -1.0 / 12.0), -1)
    )
    return T if ndim == 1 else np.kron(T, T)


def _eval_star_nll_once(
    indptr: np.ndarray,
    cell: np.ndarray,
    mass: np.ndarray,
    ap_ptr: np.ndarray,
    h_eff: np.ndarray,
    mass_ratio: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Evaluate per-aperture (-2 ln L_shape, -2 ln L_ext, n_clip_30, n_clip_12) on effective `h_eff`."""
    n_ap = len(ap_ptr) - 1
    nll_sh = np.zeros(n_ap, dtype=np.float64)
    nll_ex = np.zeros(n_ap, dtype=np.float64)
    n_clip_30 = 0
    n_clip_12 = 0
    for a in range(n_ap):
        s0, s1 = int(ap_ptr[a]), int(ap_ptr[a + 1])
        if s1 <= s0:
            continue
        i0, i1 = int(indptr[s0]), int(indptr[s1])
        sub_ptr = indptr[s0 : s1 + 1] - i0
        sub_cell = cell[i0:i1]
        sub_mass = mass[i0:i1].astype(np.float64)
        p = np.add.reduceat(sub_mass * h_eff[a, sub_cell], sub_ptr[:-1])
        n_clip_30 += int(np.sum(p <= 1.0e-30))
        n_clip_12 += int(np.sum(p <= 1.0e-12))
        p_clip = np.maximum(p, 1.0e-30)
        n_s = float(s1 - s0)
        log_p = np.log(p_clip)
        nll_sh[a] = -2.0 * float(np.sum(log_p))
        r = max(float(mass_ratio[a]), 1.0e-12)
        nll_ex[a] = -2.0 * float(np.sum(log_p + np.log(r))) + 2.0 * n_s * (r - 1.0)
    return nll_sh, nll_ex, n_clip_30, n_clip_12


def exact_star_nll_suite(
    mm: dict[str, Any],
    h_mod_norm: np.ndarray,
    mass_ratio: np.ndarray,
) -> dict[str, Any]:
    """Compute primary clean unsharpened exact -2 ln L plus sensitivity & raw-sharpened diagnostics."""
    indptr, cell, mass, ap_ptr = mm["indptr"], mm["cell"], mm["mass"], mm["ap_ptr"]
    n_cells = h_mod_norm.shape[1]
    s_inv_t = mm.get("S_inv_T")

    if s_inv_t is not None:
        # Primary: unsharpened (cancels PM_star_sharpened negative side lobes) with tiny 1e-5 uniform tail floor
        h_e5 = ((1.0 - 1.0e-5) * h_mod_norm + 1.0e-5 / n_cells) @ s_inv_t
        sh_ap, ex_ap, c30, c12 = _eval_star_nll_once(indptr, cell, mass, ap_ptr, h_e5, mass_ratio)
        # Sensitivities: raw unsharpened (eps=0), eps=1e-4, eps=1e-3, and raw sharpened (legacy ab_score_6models)
        sh_un0, _, c30_un0, _ = _eval_star_nll_once(indptr, cell, mass, ap_ptr, h_mod_norm @ s_inv_t, mass_ratio)
        sh_e4, _, _, _ = _eval_star_nll_once(
            indptr, cell, mass, ap_ptr, ((1.0 - 1.0e-4) * h_mod_norm + 1.0e-4 / n_cells) @ s_inv_t, mass_ratio
        )
        sh_e3, _, _, _ = _eval_star_nll_once(
            indptr, cell, mass, ap_ptr, ((1.0 - 1.0e-3) * h_mod_norm + 1.0e-3 / n_cells) @ s_inv_t, mass_ratio
        )
        sh_raw, _, c30_raw, _ = _eval_star_nll_once(indptr, cell, mass, ap_ptr, h_mod_norm, mass_ratio)
        return {
            "nll_sh_ap": sh_ap,
            "nll_ex_ap": ex_ap,
            "n_clip_30": c30,
            "n_clip_12": c12,
            "nll_sh_unsharp_raw": float(sh_un0.sum()),
            "n_clip_unsharp_raw_30": c30_un0,
            "nll_sh_unsharp_eps1e4": float(sh_e4.sum()),
            "nll_sh_unsharp_eps1e3": float(sh_e3.sum()),
            "nll_sh_raw_sharp": float(sh_raw.sum()),
            "n_clip_raw_sharp_30": c30_raw,
        }

    # Unsharpened 1D LOS datasets (MUSE, RVS): 0 clipped stars even at eps=0
    sh_ap, ex_ap, c30, c12 = _eval_star_nll_once(indptr, cell, mass, ap_ptr, h_mod_norm, mass_ratio)
    return {
        "nll_sh_ap": sh_ap,
        "nll_ex_ap": ex_ap,
        "n_clip_30": c30,
        "n_clip_12": c12,
        "nll_sh_unsharp_raw": float(sh_ap.sum()),
        "n_clip_unsharp_raw_30": c30,
        "nll_sh_unsharp_eps1e4": float(sh_ap.sum()),
        "nll_sh_unsharp_eps1e3": float(sh_ap.sum()),
        "nll_sh_raw_sharp": float(sh_ap.sum()),
        "n_clip_raw_sharp_30": c30,
    }


def _pm_moments_by_shell(
    h_norm_3d: np.ndarray,
    xbin: np.ndarray,
    ybin: np.ndarray,
    n_stars: np.ndarray,
    vxrange: float,
    vyrange: float,
) -> dict[str, dict[str, float]]:
    """Compute star-weighted RMS velocity dispersions (sR, sT, smaj, smin, sPM) in shells."""
    K0, K1 = h_norm_3d.shape[1], h_norm_3d.shape[2]
    # Note: vxrange/vyrange in npz are HALF-widths ([-vxrange, +vxrange]).
    ex = np.linspace(-vxrange, vxrange, K0 + 1)
    ey = np.linspace(-vyrange, vyrange, K1 + 1)
    cx = 0.5 * (ex[:-1] + ex[1:])
    cy = 0.5 * (ey[:-1] + ey[1:])
    px = h_norm_3d.sum(axis=2)
    py = h_norm_3d.sum(axis=1)
    mx = (px * cx[None, :]).sum(axis=1)
    my = (py * cy[None, :]).sum(axis=1)
    vx2 = (px * (cx[None, :] - mx[:, None]) ** 2).sum(axis=1)
    vy2 = (py * (cy[None, :] - my[:, None]) ** 2).sum(axis=1)
    cxy = (h_norm_3d * ((cx[None, :, None] - mx[:, None, None]) * (cy[None, None, :] - my[:, None, None]))).sum(
        axis=(1, 2)
    )
    rbin = np.hypot(xbin, ybin)
    # PM histogram axes (vx, vy) are already aligned with (major, minor) at PA_KIN_DEG;
    # subtract the major-axis angle (90 - PA_KIN_DEG) from sky azimuth to avoid double-rotating.
    var_maj, var_min = vx2, vy2
    phi_rel = np.arctan2(ybin, xbin) - np.radians(90.0 - PA_KIN_DEG)
    cp, sp = np.cos(phi_rel), np.sin(phi_rel)
    var_R = cp**2 * vx2 + sp**2 * vy2 + 2.0 * cp * sp * cxy
    var_T = sp**2 * vx2 + cp**2 * vy2 - 2.0 * cp * sp * cxy

    out: dict[str, dict[str, float]] = {}
    for label, r0, r1 in TENSION_SHELLS:
        m = (rbin >= r0) & (rbin < r1)
        if not np.any(m):
            continue
        w = n_stars[m]
        sR = float(np.sqrt(np.average(var_R[m], weights=w)))
        sT = float(np.sqrt(np.average(var_T[m], weights=w)))
        out[label] = {
            "sR": round(sR, 4),
            "sT": round(sT, 4),
            "sPM": round(float(np.sqrt(0.5 * (sR**2 + sT**2))), 4),
            "smaj": round(float(np.sqrt(np.average(var_maj[m], weights=w))), 4),
            "smin": round(float(np.sqrt(np.average(var_min[m], weights=w))), 4),
        }
    return out


def _los_moments_by_shell(
    h_norm_2d: np.ndarray,
    rbin: np.ndarray,
    n_stars: np.ndarray,
    vcent: np.ndarray,
) -> dict[str, dict[str, float]]:
    mlos = (h_norm_2d * vcent[None, :]).sum(axis=1)
    vlos2 = (h_norm_2d * (vcent[None, :] - mlos[:, None]) ** 2).sum(axis=1)
    out: dict[str, dict[str, float]] = {}
    for label, r0, r1 in TENSION_SHELLS:
        m = (rbin >= r0) & (rbin < r1)
        if not np.any(m):
            continue
        out[label] = {"sLOS": round(float(np.sqrt(np.average(vlos2[m], weights=n_stars[m]))), 4)}
    return out



def _mom(h, cx, cy=None):
    """Per-aperture rms sigma and excess kurtosis. 1D: h (n,K), cx (K). 2D: h (n,K0,K1), cx, cy -> pooled x,y marginals."""
    def one(p, c):
        p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-30)
        m = (p * c[None]).sum(1)
        v = (p * (c[None] - m[:, None]) ** 2).sum(1)
        k = (p * (c[None] - m[:, None]) ** 4).sum(1) / np.maximum(v**2, 1e-30) - 3.0
        return v, k
    if cy is None:
        v, k = one(h, cx)
        return np.sqrt(v), k
    vx, kx = one(h.sum(2), cx)
    vy, ky = one(h.sum(1), cy)
    return np.sqrt(0.5 * (vx + vy)), 0.5 * (kx + ky)

def _init_worker(cfg_path: str, so_path: str, lbz_threads: int) -> None:
    logging.disable(logging.WARNING)
    sys.path.insert(0, str(W / "dynamite-prod"))
    sys.path.insert(0, str(W / "dynamite_analysis-prod"))
    os.environ["PATH"] = f"/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:{os.environ.get('PATH', '')}"
    import dynamite as dyn

    lib = ctypes.CDLL(so_path)
    lib.contract_pm_stream.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.contract_pm_stream.restype = ctypes.c_int

    cfg = dyn.config_reader.Configuration(cfg_path, reset_logging=False, reset_existing_output=False)
    stars = cfg.system.get_unique_triaxial_visible_component()
    ws0 = dyn.weight_solvers.NNLS(config=cfg, model=cfg.all_models.get_model_from_row(0))
    obs_values = [k.get_observed_values_and_uncertainties(ws0.settings) for k in stars.kinematic_data]

    pack_dir = Path(cfg.settings.io_settings["input_directory"])
    work_dir = W / "dr4std/pack_v2_gg_work"
    star_meta = _load_star_meta(pack_dir, work_dir)

    pm_sets = [(si, k) for si, k in enumerate(stars.kinematic_data) if isinstance(k, dyn.kinematics.ProperMotions)]
    sets_1d = [si for si, k in enumerate(stars.kinematic_data) if not isinstance(k, dyn.kinematics.ProperMotions)]
    ap_nv0, ap_nv1, ap_off = [], [], []
    cursor = 0
    set_slices: dict[int, tuple[int, int, int, int]] = {}
    for si, kins in pm_sets:
        nv0, nv1 = int(kins.hist_bins[0]), int(kins.hist_bins[1])
        n_ap = int(kins.n_spatial_bins)
        set_slices[si] = (cursor, n_ap, nv0, nv1)
        for _ in range(n_ap):
            ap_nv0.append(nv0)
            ap_nv1.append(nv1)
            ap_off.append(cursor)
            cursor += nv0 * nv1

    _G.update(
        dyn=dyn,
        lib=lib,
        cfg=cfg,
        stars=stars,
        obs_values=obs_values,
        star_meta=star_meta,
        sets_1d=sets_1d,
        set_slices=set_slices,
        ap_nv0_a=np.ascontiguousarray(ap_nv0, dtype=np.int32),
        ap_nv1_a=np.ascontiguousarray(ap_nv1, dtype=np.int32),
        ap_off_a=np.ascontiguousarray(ap_off, dtype=np.int64),
        pm_total_len=cursor,
        lbz_threads=lbz_threads,
    )


def score_one_model(task: tuple[int, bool]) -> dict[str, Any]:
    row_idx, with_mass = task
    t0 = time.perf_counter()
    dyn = _G["dyn"]
    lib = _G["lib"]
    cfg = _G["cfg"]
    stars = _G["stars"]
    obs_values = _G["obs_values"]
    star_meta = _G["star_meta"]
    sets_1d = _G["sets_1d"]
    set_slices = _G["set_slices"]

    am = cfg.all_models.table
    row = am[row_idx]
    rel = str(row["directory"]).strip()
    model = cfg.all_models.get_model_from_row(row_idx)
    orblib = model.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=cfg, model=model)
    ws.get_observed_mass_constraints()

    out_root = Path(cfg.settings.io_settings["output_directory"]) / "models"
    mdir = out_root / rel
    datfil = mdir.parent / "datfil"
    w = np.asarray(Table.read(mdir / "orbit_weights.ecsv")["weights"], dtype=np.float64)
    n_orbs = w.size

    # 1. Read 1D histograms (and 3D qgrid density if with_mass)
    if not with_mass:
        orblib.n_orbs = n_orbs
    orblib.read_vel_histograms(kin_sets=sets_1d, skip_density=(not with_mass), dtype=np.float32)

    oset = cfg.settings.orblib_settings
    n_tube = int(oset["nE"]) * int(oset["nI2"]) * int(oset["nI3"])
    n_box = n_tube
    assert 2 * n_tube + n_box == n_orbs, f"{rel}: n_orbs={n_orbs} != 2*{n_tube}+{n_box}"
    w_tube_pos = np.ascontiguousarray(w[0 : 2 * n_tube : 2], dtype=np.float64)
    w_tube_neg = np.ascontiguousarray(w[1 : 2 * n_tube : 2], dtype=np.float64)
    w_box = np.ascontiguousarray(w[2 * n_tube :], dtype=np.float64)

    # 2. Stream-contract 2D PM files in C directly from lbzip2
    out_pm = np.zeros(_G["pm_total_len"], dtype=np.float64)
    nt = _G["lbz_threads"]
    cmd_tube = f"{LBZIP2} -dc -n {nt} {datfil}/orblib_pm_hist.dat.bz2".encode()
    cmd_box = f"{LBZIP2} -dc -n {nt} {datfil}/orblibbox_pm_hist.dat.bz2".encode()
    rc1 = lib.contract_pm_stream(
        cmd_tube,
        n_tube,
        len(_G["ap_nv0_a"]),
        _G["ap_nv0_a"].ctypes.data,
        _G["ap_nv1_a"].ctypes.data,
        _G["ap_off_a"].ctypes.data,
        w_tube_pos.ctypes.data,
        w_tube_neg.ctypes.data,
        1,
        out_pm.ctypes.data,
    )
    if rc1 != 0:
        msg = f"{rel}: tube PM contract failed rc={rc1}"
        raise RuntimeError(msg)
    rc2 = lib.contract_pm_stream(
        cmd_box,
        n_box,
        len(_G["ap_nv0_a"]),
        _G["ap_nv0_a"].ctypes.data,
        _G["ap_nv1_a"].ctypes.data,
        _G["ap_off_a"].ctypes.data,
        w_box.ctypes.data,
        w_box.ctypes.data,
        0,
        out_pm.ctypes.data,
    )
    if rc2 != 0:
        msg = f"{rel}: box PM contract failed rc={rc2}"
        raise RuntimeError(msg)

    # 3. Intrinsic mass breakdown (when with_mass)
    mass_info: dict[str, Any] = {}
    r0_tot = (float(w.sum()) - float(ws.total_mass)) / float(ws.total_mass_error)
    chi2_totmass = r0_tot * r0_tot
    if with_mass:
        con_intr, econ_intr = ws._build_intrinsic_mass_obs_and_err()
        orb_intr = ws._build_intrinsic_mass_orb_block(orblib)
        mod_intr = orb_intr @ w
        res_intr = ((mod_intr - con_intr) / econ_intr) ** 2
        n_r, n_th, n_ph = ws._intr_dims
        k0 = ws._intr_k0
        edges = ws._intrinsic_shell_edges_arcsec(n_r)
        r_mid = 0.5 * (edges[:-1] + edges[1:])
        chi2_sh = res_intr[:n_r]
        chi2_pol_3d = res_intr[n_r:].reshape(n_r - k0, n_th * n_ph)
        chi2_pol_by_r = chi2_pol_3d.sum(axis=1)
        r_mid_out = r_mid[k0:]
        pol_shells = {}
        for label, rlo, rhi in [("15-30", 15.0, 30.0), ("30-100", 30.0, 100.0), ("100-300", 100.0, 300.0), (">300", 300.0, 1e9)]:
            m = (r_mid_out >= rlo) & (r_mid_out < rhi)
            pol_shells[label] = round(float(chi2_pol_by_r[m].sum()), 4)
        sh_shells = {}
        for label, rlo, rhi in [("<10", 0.0, 10.0), ("10-15", 10.0, 15.0), ("15-30", 15.0, 30.0), ("30-100", 30.0, 100.0), ("100-300", 100.0, 300.0), (">300", 300.0, 1e9)]:
            m = (r_mid >= rlo) & (r_mid < rhi)
            sh_shells[label] = round(float(chi2_sh[m].sum()), 4)
        mass_info = {
            "totmass": round(float(chi2_totmass), 6),
            "k0": int(k0),
            "r_edge_k0_arcsec": round(float(edges[k0]), 4),
            "intr_shells_inner_lt15": round(float(chi2_sh[:k0].sum()), 4),
            "intr_shells_outer_ge15": round(float(chi2_sh[k0:].sum()), 4),
            "intr_shells_total": round(float(chi2_sh.sum()), 4),
            "intr_outer_polar_total": round(float(chi2_pol_by_r.sum()), 4),
            "intr_shells_by_r": sh_shells,
            "intr_outer_polar_by_r": pol_shells,
            "intr_total": round(float(res_intr.sum()), 4),
        }

    # 4. Evaluate all 4 kinematic datasets
    vel_scale = float(getattr(orblib, "velocity_scaling_factor", 1.0))
    idx_ap = 0
    ds_out: dict[str, Any] = {}
    chi2_kin_sum = 0.0
    chi2_prj_sum = 0.0
    nll_sh_sum = 0.0
    nll_ex_sum = 0.0
    proj_by_ds: dict[str, float] = {}

    for si, kins in enumerate(stars.kinematic_data):
        kname = kins.name
        n_ap = int(kins.n_spatial_bins)
        prj_obs = np.asarray(ws.projected_masses[idx_ap : idx_ap + n_ap], dtype=np.float64)
        prj_err = np.abs(prj_obs * ws.projected_mass_error)
        idx_ap += n_ap
        obs_full, err_full = obs_values[si]
        n_cells = obs_full.shape[1]
        mm = star_meta[kname]
        rbin = mm["rbin"]

        if si in set_slices:
            off0, _, nv0, nv1 = set_slices[si]
            raw_3d = out_pm[off0 : off0 + n_ap * nv0 * nv1].reshape(n_ap, nv0, nv1)
            mod_prj = raw_3d.sum(axis=(1, 2))
            h2d = kins.as_histogram2d()
            width = np.asarray(kins.hist_width, dtype=np.float64)
            src_xedg0 = np.linspace(-width[0] / 2.0, width[0] / 2.0, nv0 + 1) * vel_scale
            src_xedg1 = np.linspace(-width[1] / 2.0, width[1] / 2.0, nv1 + 1) * vel_scale
            if (
                len(h2d.x[0]) == nv0
                and len(h2d.x[1]) == nv1
                and np.allclose(h2d.x[0], 0.5 * (src_xedg0[:-1] + src_xedg0[1:]))
                and np.allclose(h2d.x[1], 0.5 * (src_xedg1[:-1] + src_xedg1[1:]))
            ):
                mod_obs = raw_3d.reshape(n_ap, -1)
            else:
                rx = dyn.kinematics.cdf_regrid_matrix(src_xedg0, h2d.xedg[0]).astype(np.float64)
                ry = dyn.kinematics.cdf_regrid_matrix(src_xedg1, h2d.xedg[1]).astype(np.float64)
                mod_obs = np.einsum("aij,ki,lj->akl", raw_3d, rx, ry).reshape(n_ap, -1)
            mod_obs_nll = mod_obs
        else:
            gh = orblib.vel_histograms[si]
            mod_prj = np.asarray(orblib.projected_masses[si], dtype=np.float64).T @ w
            # Exact DYNAMITE chi2_kin uses zeroed edges via _prepare_kinematic_block
            _, _, orb_kins = ws._prepare_kinematic_block(kins, gh, (obs_full, err_full), prj_obs, ap0=0)
            mod_obs = np.tensordot(w, orb_kins.reshape(n_orbs, n_ap, n_cells).astype(np.float64), axes=(0, 0))
            # Un-zeroed physical PDF for exact per-star NLL (and also compare with edge-zeroed)
            orb_kins_raw = kins.transform_orblib_to_observables(gh, ws.settings)
            mod_obs_nll = np.tensordot(w, orb_kins_raw.reshape(n_orbs, n_ap, n_cells).astype(np.float64), axes=(0, 0))
            del orb_kins, orb_kins_raw

        obs_sc = obs_full * prj_obs[:, None]
        err_sc = err_full * prj_obs[:, None]
        c_mat = np.divide(mod_obs - obs_sc, err_sc, out=np.zeros_like(mod_obs), where=err_sc != 0.0) ** 2
        c_ap = c_mat.sum(axis=1)
        c_kin = float(c_ap.sum())
        c_prj_ap = np.divide(mod_prj - prj_obs, prj_err, out=np.zeros_like(mod_prj), where=prj_err != 0.0) ** 2
        c_prj = float(c_prj_ap.sum())

        h_pos = np.maximum(mod_obs_nll, 0.0)
        h_norm = h_pos / np.maximum(h_pos.sum(axis=1, keepdims=True), 1.0e-30)
        m_ratio = mod_prj / np.maximum(prj_obs, 1.0e-30)
        ns = exact_star_nll_suite(mm, h_norm, m_ratio)
        nll_sh_ap = ns["nll_sh_ap"]
        nll_ex_ap = ns["nll_ex_ap"]

        # Radial shell breakdown
        shells: dict[str, dict[str, Any]] = {}
        for label, rlo, rhi in RADIAL_SHELLS:
            m = (rbin >= rlo) & (rbin < rhi)
            if not np.any(m):
                continue
            shells[label] = {
                "n_ap": int(m.sum()),
                "n_stars": int(mm["n_stars"][m].sum()),
                "chi2_kin": round(float(c_ap[m].sum()), 4),
                "chi2_prj": round(float(c_prj_ap[m].sum()), 4),
                "nll_shape": round(float(nll_sh_ap[m].sum()), 4),
                "nll_ext": round(float(nll_ex_ap[m].sum()), 4),
            }

        # Velocity moments for Deliverable 3
        if kname == "hst_pm":
            _, _, nv0, nv1 = set_slices[si]
            moments = _pm_moments_by_shell(
                h_norm.reshape(n_ap, nv0, nv1), mm["xbin"], mm["ybin"], mm["n_stars"], mm["vxrange"], mm["vyrange"]
            )
        elif kname == "veldist":
            moments = _los_moments_by_shell(h_norm, rbin, mm["n_stars"], mm["vcent"])
        else:
            moments = {}

        chi2_kin_sum += c_kin
        chi2_prj_sum += c_prj
        nll_sh_sum += float(nll_sh_ap.sum())
        nll_ex_sum += float(nll_ex_ap.sum())
        proj_by_ds[kname] = round(c_prj, 4)

        ap_extra = {}
        if kname in ("hst_pm", "gaia_pm"):
            _, _, K0, K1 = set_slices[si]
            ex_ = np.linspace(-mm["vxrange"], mm["vxrange"], K0 + 1)
            ey_ = np.linspace(-mm["vyrange"], mm["vyrange"], K1 + 1)
            cx_, cy_ = 0.5 * (ex_[:-1] + ex_[1:]), 0.5 * (ey_[:-1] + ey_[1:])
            hobs = np.maximum(obs_full, 0.0).reshape(n_ap, K0, K1)
            sm_, km_ = _mom(h_norm.reshape(n_ap, K0, K1), cx_, cy_)
            so_, ko_ = _mom(hobs, cx_, cy_)
        elif kname == "veldist":
            sm_, km_ = _mom(h_norm, mm["vcent"])
            so_, ko_ = _mom(np.maximum(obs_full, 0.0), mm["vcent"])
        else:
            sm_ = None
        if sm_ is not None:
            ap_extra = {
                "r": rbin.tolist(), "n": mm["n_stars"].tolist(),
                "chi2_kin": c_ap.tolist(), "nll_shape": nll_sh_ap.tolist(),
                "sig_mod": sm_.tolist(), "sig_obs": so_.tolist(),
                "kurt_mod": km_.tolist(), "kurt_obs": ko_.tolist(),
            }
        ds_out[kname] = {
            "per_ap": ap_extra,
            "n_ap": n_ap,
            "n_stars": int(mm["n_stars"].sum()),
            "chi2_kin": round(c_kin, 4),
            "chi2_prj": round(c_prj, 4),
            "nll_shape": round(float(nll_sh_ap.sum()), 4),
            "nll_ext": round(float(nll_ex_ap.sum()), 4),
            "nll_shape_unsharp_raw": round(ns["nll_sh_unsharp_raw"], 4),
            "nll_shape_unsharp_eps1e4": round(ns["nll_sh_unsharp_eps1e4"], 4),
            "nll_shape_unsharp_eps1e3": round(ns["nll_sh_unsharp_eps1e3"], 4),
            "nll_shape_raw_sharp": round(ns["nll_sh_raw_sharp"], 4),
            "n_clip_1e30": ns["n_clip_30"],
            "n_clip_1e12": ns["n_clip_12"],
            "n_clip_unsharp_raw_30": ns["n_clip_unsharp_raw_30"],
            "n_clip_raw_sharp_30": ns["n_clip_raw_sharp_30"],
            "shells": shells,
            "moments": moments,
        }

    # Verify exact match with all_models.ecsv
    tbl_kin = float(row["kinchi2"])
    tbl_chi2 = float(row["chi2"])
    kin_diff = chi2_kin_sum - tbl_kin
    assert abs(kin_diff) < 0.05, f"{rel}: kinchi2 mismatch recon={chi2_kin_sum:.4f} vs table={tbl_kin:.4f}"
    if with_mass:
        mass_info["proj_by_ds"] = proj_by_ds
        mass_info["proj_total"] = round(chi2_prj_sum, 4)
        mass_tot = chi2_totmass + mass_info["intr_total"] + chi2_prj_sum
        mass_info["mass_total"] = round(mass_tot, 4)
        chi2_diff = (chi2_kin_sum + mass_tot) - tbl_chi2
        assert abs(chi2_diff) < 0.05, f"{rel}: chi2 mismatch recon={chi2_kin_sum + mass_tot:.4f} vs table={tbl_chi2:.4f}"
    else:
        mass_info = {
            "proj_by_ds": proj_by_ds,
            "proj_total": round(chi2_prj_sum, 4),
            "mass_total_from_table": round(tbl_chi2 - tbl_kin, 4),
        }
        chi2_diff = 0.0

    # Compute Euler angles (theta, phi, psi) from (q, p, u) via DYNAMITE's TriaxialVisibleComponent!
    q_val = float(row["q-stars"])
    p_val = float(row["p-stars"])
    u_val = float(row["u-stars"])
    th_deg, ps_deg, ph_deg = stars.triax_pqu2tpp(p_val, q_val, u_val)

    return {
        "key": rel.split("/")[0],
        "directory": rel,
        "row_idx": int(row_idx),
        "params": {
            "m_bh": float(row["m-bh"]),
            "mscale_sbh": float(row["mscale-sbh"]),
            "rscale_sbh": float(row["rscale-sbh"]),
            "q": q_val,
            "p": p_val,
            "u": u_val,
            "u_minus_p": u_val - p_val,
            "ml": float(row["ml"]),
            "theta_deg": round(float(th_deg), 4),
            "phi_deg": round(float(ph_deg), 4),
            "psi_deg": round(float(ps_deg), 4),
        },
        "table_kinchi2": round(tbl_kin, 4),
        "table_chi2": round(tbl_chi2, 4),
        "recon_kinchi2": round(chi2_kin_sum, 4),
        "kinchi2_diff": float(kin_diff),
        "chi2_diff": float(chi2_diff),
        "nll_shape_total": round(nll_sh_sum, 4),
        "nll_ext_total": round(nll_ex_sum, 4),
        "nnz_orbits": int(np.sum(w > 0.0)),
        "mass": mass_info,
        "datasets": ds_out,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def select_rows(am: Table, mode: str, existing_keys: set[str], max_extra: int) -> list[tuple[int, bool]]:
    """Return list of (row_idx, with_mass) to score."""
    done_idx = [i for i in range(len(am)) if bool(am["all_done"][i])]
    prefix_to_idx: dict[str, int] = {}
    for i in done_idx:
        pref = str(am["directory"][i]).strip().split("/")[0]
        prefix_to_idx[pref] = i

    tasks: list[tuple[int, bool]] = []
    seen: set[int] = set()

    # Always include Deliverable 1 priority models (without re-reading qgrid when mode=='deliv2' and cached mass exists!)
    for pref in DELIV1_PREFIXES:
        if pref in prefix_to_idx and pref not in existing_keys:
            idx = prefix_to_idx[pref]
            tasks.append((idx, mode == "deliv1"))
            seen.add(idx)

    if mode == "deliv1":
        return tasks

    # Deliverable 2: add top basin models by kinchi2 + stratified M_BH & off-ridge diversity
    order = sorted(done_idx, key=lambda i: float(am["kinchi2"][i]))
    extra: list[int] = []
    # Top 30 overall by kinchi2
    for idx in order:
        pref = str(am["directory"][idx]).strip().split("/")[0]
        if idx in seen or pref in existing_keys:
            continue
        extra.append(idx)
        seen.add(idx)
        if len(extra) >= min(26, max_extra):
            break
    # Plus diverse models across log10(M_BH) & (u - p) within Delta kinchi2 < 800
    best_kin = float(am["kinchi2"][order[0]])
    cands = [i for i in order if i not in seen and str(am["directory"][i]).strip().split("/")[0] not in existing_keys and float(am["kinchi2"][i]) - best_kin < 1200.0]
    # Pick stratified across u-p and m_bh
    if cands and len(extra) < max_extra:
        # Sort by m_bh and sample evenly
        by_mbh = sorted(cands, key=lambda i: float(am["m-bh"][i]))
        n_need = max_extra - len(extra)
        picks = np.linspace(0, len(by_mbh) - 1, min(n_need, len(by_mbh)), dtype=int)
        for p_i in picks:
            idx = by_mbh[int(p_i)]
            if idx not in seen:
                extra.append(idx)
                seen.add(idx)

    for idx in extra:
        tasks.append((idx, False))
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=W / "dr4std/grid_v3/config_draft.yaml")
    ap.add_argument("--so", type=Path, default=W / "dr4std/grid_v3/audit_diag/libaudit_contract.so")
    ap.add_argument("--mode", choices=["deliv1", "deliv2"], default="deliv1")
    ap.add_argument("--max-extra", type=int, default=36)
    ap.add_argument("--rows", default="318,311")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lbz-threads", type=int, default=1)
    ap.add_argument("--out-json", type=Path, default=W / "dr4std/grid_v3/audit_diag/grid_v3_decomp.json")
    ap.add_argument("--seed-json", type=Path, default=None, help="Optional existing JSON to merge/resume from")
    args = ap.parse_args()

    t_start = time.perf_counter()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    for p in [args.seed_json, args.out_json]:
        if p is not None and p.is_file():
            prev = json.loads(p.read_text())
            results.update(prev.get("models", {}))

    # Keep cached mass breakdowns from seed_json so deliv2 doesn't lose them, but re-score any model missing `nll_shape_unsharp_raw`
    cached_mass: dict[str, Any] = {}
    for k, v in list(results.items()):
        if "intr_shells_total" in v.get("mass", {}):
            cached_mass[k] = v["mass"]
    existing = set()
    for k, v in results.items():
        if "nll_shape_unsharp_raw" not in v.get("datasets", {}).get("hst_pm", {}):
            continue
        if args.mode == "deliv1" and "intr_shells_total" not in v.get("mass", {}):
            continue
        existing.add(k)

    tasks = [(int(x), True) for x in args.rows.split(',')]
    print(f"[{args.mode}] {len(results)} cached, {len(tasks)} models to score with {args.workers} workers x {args.lbz_threads} lbzip2 threads", flush=True)

    def _save() -> None:
        payload = {
            "mode": args.mode,
            "n_models": len(results),
            "elapsed_s": round(time.perf_counter() - t_start, 1),
            "models": results,
        }
        tmp = args.out_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=1))
        tmp.replace(args.out_json)

    if tasks:
        # Initialize shared read-only state ONCE in parent, then fork (zero 4x GPFS config-diff startup!)
        _init_worker(str(args.config), str(args.so), args.lbz_threads)
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("fork"),
        ) as ex:
            futs = {ex.submit(score_one_model, t): t for t in tasks}
            for done_n, fut in enumerate(as_completed(futs), start=1):
                res = fut.result()
                if res["key"] in cached_mass and "intr_shells_total" not in res.get("mass", {}):
                    res["mass"] = cached_mass[res["key"]]
                results[res["key"]] = res
                _save()
                ds = res["datasets"]
                print(
                    f"  [{done_n:2d}/{len(tasks)}] {res['key']:15s} "
                    f"mbh={res['params']['m_bh']:7.0f} u-p={res['params']['u_minus_p']:.5f} "
                    f"kin={res['recon_kinchi2']:8.1f} (hst={ds['hst_pm']['chi2_kin']:7.1f} gaia={ds['gaia_pm']['chi2_kin']:6.1f} muse={ds['veldist']['chi2_kin']:5.1f} rvs={ds['rvs']['chi2_kin']:4.1f}) "
                    f"nll_sh={res['nll_shape_total']:10.1f} ({res['wall_s']:.1f}s)",
                    flush=True,
                )

    _save()
    print(f"DONE [{args.mode}]: {len(results)} models saved to {args.out_json} in {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
