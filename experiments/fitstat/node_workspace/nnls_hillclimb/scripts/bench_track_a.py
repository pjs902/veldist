#!/usr/bin/env python3
"""Track A Hill-Climbing Benchmark: Matrix-Free Compact-A + Incremental Working-Set Exact-KKT NNLS.

Purpose:
  Run our native C++20/OpenMP/Intel-MKL matrix-free NNLS engine (`libmf_nnls.so`)
  end-to-end on real 45,000-orbit production libraries (`orblib_012_002` plain `.dat`),
  NEVER forming or factoring the 45,000 x 45,000 Gram matrix:
    1. Load raw PM files directly in C++ single-pass streaming (~7.1 GB float32)
       + compact CSC for intrinsic, projected, and 1D LOSVD/GH blocks (~1 GB).
    2. Precompute exact diag(A^T A) and v = A^T b.
    3. Solve KL lambda=10 (prod & fix1b) and ridge 0.03 (prod) with exact float64
       KKT certification (`gap_sc <= 1e-10`), sweeping warm-start method (`SPG-BB`
       vs `FISTA`), warm-start length (`polish_first_iter`), scaling, and `max_add`.
    4. Verify EVERY run against Step 0's certified reference weights (`max|dw|`,
       `|dchi2_tot|`, `|dchi2_kin|`, `supp_symdiff = 0`, peak RSS GiB).

Inputs:
  - `$W/nnls_hillclimb/libs/012_002_plain/` (plain `.dat` production library)
  - `$W/nnls_hillclimb/src/libmf_nnls.so`
  - `$W/nnls_hillclimb/runs/step0_012_plain_*/{weights.npy,result.json}`

Outputs:
  - `$W/nnls_hillclimb/runs/track_a_leaderboard.json`
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import resource
import shutil
import sys
import time

import numpy as np
import yaml

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
HC = f"{W}/nnls_hillclimb"
DYN_PROD = f"{W}/dynamite-prod"
GRID = f"{W}/dr4std/grid"
GRID_OUT = f"{GRID}/NGC5139_output"


def load_mf_lib(so_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(so_path)
    lib.mf_create_problem.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
    lib.mf_create_problem.restype = ctypes.c_void_p
    lib.mf_destroy_problem.argtypes = [ctypes.c_void_p]
    lib.mf_load_pm_files.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.mf_load_pm_files.restype = ctypes.c_int
    lib.mf_read_losvd_file_f32.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.mf_read_losvd_file_f32.restype = ctypes.c_int
    lib.mf_append_dense_block_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.mf_append_dense_orbs_x_rows_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.mf_finalize_precompute.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.mf_matvec_AT_Aw.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.mf_solve_nnls.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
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
    lib.mf_solve_nnls.restype = ctypes.c_int
    return lib


def build_compact_problem_for_model(
    lib: ctypes.CDLL,
    lib_rel: str,
    staged_mod_dir: str,
    intrinsic_mode: str = "legacy",
) -> tuple[ctypes.c_void_p, dict]:
    """Load real DYNAMITE orbit library into CompactProblem (zero 45k Gram!) and time every step."""
    if DYN_PROD not in sys.path:
        sys.path.insert(0, DYN_PROD)
    from astropy.table import Table
    import dynamite as dyn
    from dynamite import weight_solvers as ws

    t0_all = time.perf_counter()
    orb_dir, ml_dir = lib_rel.rstrip("/").split("/")
    scratch = f"{HC}/runs/_mf_setup_{intrinsic_mode}_{os.getpid()}"
    if os.path.exists(scratch):
        shutil.rmtree(scratch)
    out_dir = f"{scratch}/NGC5139_output/"
    mod_dir = f"{out_dir}models/{orb_dir}/"
    os.makedirs(f"{mod_dir}{ml_dir}", exist_ok=True)
    for item in os.listdir(staged_mod_dir):
        if item != ml_dir:
            os.symlink(f"{staged_mod_dir}/{item}", f"{mod_dir}{item}")
    shutil.copy2(f"{GRID_OUT}/mass_aper.ecsv", f"{out_dir}mass_aper.ecsv")

    t_all = Table.read(f"{GRID_OUT}/all_models.ecsv")
    row_i = [i for i, r in enumerate(t_all) if str(r["directory"]) == lib_rel][0]
    t1 = t_all[[row_i]]
    t1.write(f"{out_dir}all_models.ecsv", format="ascii.ecsv", overwrite=True)

    cfg = yaml.safe_load(open(f"{GRID}/config_turbo_v3.yaml"))
    cfg["io_settings"]["output_directory"] = out_dir
    wss = cfg["weight_solver_settings"]
    if intrinsic_mode == "fix1b":
        wss.update(
            {
                "intrinsic_mass_mode": "shell_plus_outer_polar",
                "intrinsic_core_r_arcsec": 15.0,
                "intrinsic_shell_rel_err": 0.004,
                "intrinsic_polar_floor_rel": 0.02,
            }
        )
    cfg_path = f"{scratch}/config.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"), sort_keys=False)

    c = dyn.config_reader.Configuration(
        cfg_path, reset_logging=True, user_logfile=f"{scratch}/dynamite", reset_existing_output=False
    )
    model = c.all_models.get_model_from_row(0)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    nnls = ws.NNLS(config=c, model=model)

    stars = nnls.system.get_unique_triaxial_visible_component()
    obs_values = [kins.get_observed_values_and_uncertainties(nnls.settings) for kins in stars.kinematic_data]
    mirror = not orblib.system.is_bar_disk_system()

    # Identify 1D vs 2D kinematic sets
    sets_1d = [si for si, k in enumerate(stars.kinematic_data) if isinstance(k.hist_bins, (int, np.integer))]
    sets_2d = [si for si, k in enumerate(stars.kinematic_data) if not isinstance(k.hist_bins, (int, np.integer))]

    # 1. Read qgrid (intrinsic density) via orblib's fast C reader (tiny set4 only) + ALL 1D LOSVD sets via C++!
    t_1d0 = time.perf_counter()
    from dynamite import kinematics as dyn_kin, orblib_chunks

    tiny_1d = min(sets_1d, key=lambda si: stars.kinematic_data[si].n_spatial_bins * int(stars.kinematic_data[si].hist_bins))
    orblib.read_vel_histograms(kin_sets=[tiny_1d], skip_density=False, dtype=nnls.nnls_dtype)
    ws._downcast_orblib(orblib, nnls.nnls_dtype)

    n_orbs = int(orblib.n_orbs)
    st = orblib.settings
    n_ang = int(st["nI2"]) * int(st["nI3"])
    n_tube = int(st["nE"]) * n_ang
    n_box = n_orbs - (2 * n_tube if mirror else n_tube)
    n_unique = n_tube + n_box

    # Fast C++ 1D LOSVD reader for ALL 1D sets (bit-identical to orblib.read_vel_histograms, ~0.5s vs 204s!)
    ap_set_list, ap_loc_list = [], []
    set_nv_arr = np.array([int(stars.kinematic_data[si].hist_bins) for si in sets_1d], dtype=np.int32)
    set_na_arr = np.array([int(stars.kinematic_data[si].n_spatial_bins) for si in sets_1d], dtype=np.int32)
    for local_s, si in enumerate(sets_1d):
        na = int(stars.kinematic_data[si].n_spatial_bins)
        ap_set_list.extend([local_s] * na)
        ap_loc_list.extend(range(na))
    ap_set_arr = np.asarray(ap_set_list, dtype=np.int32)
    ap_loc_arr = np.asarray(ap_loc_list, dtype=np.int32)
    n_ap_1d = int(ap_set_arr.size)

    def _read_losvd_fast(fname: str, n_o: int) -> list[np.ndarray]:
        mm = np.memmap(fname, dtype=np.uint8, mode="r")
        hdr_bytes = int(orblib_chunks.header_length(mm, orblib_chunks.HEADER_RECORDS["losvd_hist"]))
        del mm
        bufs = [np.zeros((n_o, int(set_nv_arr[s]), int(set_na_arr[s])), dtype=np.float32) for s in range(len(sets_1d))]
        ptrs = (ctypes.c_void_p * len(sets_1d))(*[b.ctypes.data for b in bufs])
        rc_l = lib.mf_read_losvd_file_f32(
            fname.encode(),
            hdr_bytes,
            n_o,
            n_ap_1d,
            ap_set_arr.ctypes.data,
            ap_loc_arr.ctypes.data,
            set_nv_arr.ctypes.data,
            set_na_arr.ctypes.data,
            len(sets_1d),
            ctypes.byref(ptrs),
        )
        if rc_l != 0:
            raise RuntimeError(f"mf_read_losvd_file_f32 failed on {fname} rc={rc_l}")
        return bufs

    tube_1d = _read_losvd_fast(os.path.join(orblib.mod_dir, "datfil", "orblib_losvd_hist.dat"), n_tube)
    box_1d = _read_losvd_fast(os.path.join(orblib.mod_dir, "datfil", "orblibbox_losvd_hist.dat"), n_box)
    for local_s, si in enumerate(sets_1d):
        kins = stars.kinematic_data[si]
        nv = int(kins.hist_bins)
        na = int(kins.n_spatial_bins)
        width = float(kins.hist_width)
        dvh = width / nv
        vedg = np.arange(nv + 1, dtype=np.float64) * dvh
        v_mid = 0.5 * (vedg[1:] + vedg[:-1])
        vedg -= v_mid[(nv - 1) // 2]
        comb = np.empty((n_orbs, nv, na), dtype=np.float32)
        if mirror:
            comb[0 : 2 * n_tube : 2] = tube_1d[local_s]
            comb[1 : 2 * n_tube : 2] = tube_1d[local_s][:, ::-1, :]
            comb[2 * n_tube :] = box_1d[local_s]
        else:
            comb[:n_tube] = tube_1d[local_s]
            comb[n_tube:] = box_1d[local_s]
        h1d = dyn_kin.Histogram(xedg=vedg, y=comb)
        h1d.scale_x_values(orblib.velocity_scaling_factor)
        orblib.vel_histograms[si] = h1d
        orblib.projected_masses[si] = np.sum(comb, axis=1)
    del tube_1d, box_1d
    t_read_1d_qgrid = time.perf_counter() - t_1d0

    handle = lib.mf_create_problem(n_tube, n_box, 1 if mirror else 0)

    # 2. Load 2D PM files directly in C++ single-pass streaming!
    t_pm0 = time.perf_counter()
    ap_nv0_list, ap_nv1_list, ap_c0_list, ap_c1_list, ap_row_base_list = [], [], [], [], []
    inv_e_pm_chunks, b_pm_chunks = [], []
    pm_prj_econ_chunks, pm_prj_b_chunks = [], []
    row_cursor = 0
    idx_ap_start = 0
    for si, kins in enumerate(stars.kinematic_data):
        n_ap = kins.n_spatial_bins
        if si in sets_2d:
            hb = [int(x) for x in kins.hist_bins]
            nv0, nv1 = hb[0], hb[1]
            c0, c1 = (nv0 - 1) // 2, (nv1 - 1) // 2
            prj_mass_i = nnls.projected_masses[idx_ap_start : idx_ap_start + n_ap]
            obs_i, err_i = obs_values[si]
            obs_scaled = np.ravel((obs_i.T * prj_mass_i).T).astype(np.float64)
            err_scaled = np.ravel((err_i.T * prj_mass_i).T).astype(np.float64)
            inv_e_i = np.where(err_scaled != 0.0, 1.0 / err_scaled, 0.0)
            b_i = np.zeros_like(obs_scaled)
            np.divide(obs_scaled, err_scaled, out=b_i, where=err_scaled != 0.0)
            inv_e_pm_chunks.append(inv_e_i)
            b_pm_chunks.append(b_i)
            for _ in range(n_ap):
                ap_nv0_list.append(nv0)
                ap_nv1_list.append(nv1)
                ap_c0_list.append(c0)
                ap_c1_list.append(c1)
                ap_row_base_list.append(row_cursor)
                row_cursor += nv0 * nv1
            econ_prj_i = np.abs(prj_mass_i * nnls.projected_mass_error).astype(np.float64)
            b_prj_i = np.zeros(n_ap, dtype=np.float64)
            np.divide(prj_mass_i, econ_prj_i, out=b_prj_i, where=econ_prj_i != 0.0)
            pm_prj_econ_chunks.append(econ_prj_i)
            pm_prj_b_chunks.append(b_prj_i)
        idx_ap_start += n_ap

    n_ap_file = len(ap_nv0_list)
    ap_nv0 = np.asarray(ap_nv0_list, dtype=np.int32)
    ap_nv1 = np.asarray(ap_nv1_list, dtype=np.int32)
    ap_c0 = np.asarray(ap_c0_list, dtype=np.int32)
    ap_c1 = np.asarray(ap_c1_list, dtype=np.int32)
    ap_row_base = np.asarray(ap_row_base_list, dtype=np.int32)
    inv_e_pm = np.ascontiguousarray(np.concatenate(inv_e_pm_chunks), dtype=np.float64)
    b_pm = np.ascontiguousarray(np.concatenate(b_pm_chunks), dtype=np.float64)
    prj_pm_out = np.zeros((n_unique, n_ap_file), dtype=np.float32)

    tube_pm_path = os.path.join(orblib.mod_dir, "datfil", "orblib_pm_hist.dat")
    box_pm_path = os.path.join(orblib.mod_dir, "datfil", "orblibbox_pm_hist.dat")
    rc = lib.mf_load_pm_files(
        handle,
        tube_pm_path.encode(),
        box_pm_path.encode(),
        n_ap_file,
        ap_nv0.ctypes.data,
        ap_nv1.ctypes.data,
        ap_c0.ctypes.data,
        ap_c1.ctypes.data,
        ap_row_base.ctypes.data,
        row_cursor,
        inv_e_pm.ctypes.data,
        b_pm.ctypes.data,
        prj_pm_out.ctypes.data,
    )
    if rc != 0:
        raise RuntimeError(f"mf_load_pm_files failed rc={rc}")
    t_load_pm = time.perf_counter() - t_pm0

    # 3. Feed intrinsic mass, projected mass (1D + 2D), and 1D kinematic sets into CSC!
    t_misc0 = time.perf_counter()
    con_intr, econ_intr = ws.NNLS._build_intrinsic_mass_obs_and_err(nnls)
    orb_int = ws.NNLS._build_intrinsic_mass_orb_block(nnls, orblib)  # (n_intrinsic, n_orbs)
    nnls._econ_divide_block(orb_int, econ_intr, row_offset=1)
    b_intr = np.zeros(con_intr.size, dtype=np.float64)
    np.divide(con_intr, econ_intr, out=b_intr, where=econ_intr != 0.0)
    if mirror:
        orb_int_u = np.ascontiguousarray(np.hstack([orb_int[:, 0 : 2 * n_tube : 2], orb_int[:, 2 * n_tube :]]))
    else:
        orb_int_u = np.ascontiguousarray(orb_int)
    lib.mf_append_dense_block_f64(
        handle, 1, 1, orb_int_u.ctypes.data, orb_int_u.shape[0], n_unique, np.ascontiguousarray(b_intr).ctypes.data
    )
    del orb_int, orb_int_u

    # PM projected mass block (zero-copy direct float32 (n_unique, n_ap_file) -> CSC!)
    pm_prj_econ = np.concatenate(pm_prj_econ_chunks)
    pm_prj_inv_e = np.ascontiguousarray(np.where(pm_prj_econ != 0.0, 1.0 / pm_prj_econ, 0.0), dtype=np.float64)
    pm_prj_b = np.ascontiguousarray(np.concatenate(pm_prj_b_chunks), dtype=np.float64)
    prj_pm_c = np.ascontiguousarray(prj_pm_out, dtype=np.float32)
    lib.mf_append_dense_orbs_x_rows_f32(
        handle, 1, 1, 0, prj_pm_c.ctypes.data, n_unique, prj_pm_c.shape[1], pm_prj_inv_e.ctypes.data, pm_prj_b.ctypes.data
    )
    del prj_pm_c, prj_pm_out

    # 1D sets (projected mass + kinematics) via zero-copy direct (n_orbs, m) float32 -> CSC!
    idx_ap_start = 0
    for si, kins in enumerate(stars.kinematic_data):
        n_ap = kins.n_spatial_bins
        prj_mass_i = nnls.projected_masses[idx_ap_start : idx_ap_start + n_ap]
        if si in sets_1d:
            econ_prj_i = np.abs(prj_mass_i * nnls.projected_mass_error).astype(np.float64)
            inv_e_prj_i = np.ascontiguousarray(np.where(econ_prj_i != 0.0, 1.0 / econ_prj_i, 0.0), dtype=np.float64)
            b_prj_i = np.ascontiguousarray(np.divide(prj_mass_i, econ_prj_i, out=np.zeros(n_ap), where=econ_prj_i != 0.0), dtype=np.float64)
            prj_arr_f32 = np.ascontiguousarray(orblib.projected_masses[si], dtype=np.float32)
            lib.mf_append_dense_orbs_x_rows_f32(
                handle, 1, 1, 1 if mirror else 0, prj_arr_f32.ctypes.data, n_orbs, n_ap, inv_e_prj_i.ctypes.data, b_prj_i.ctypes.data
            )
            del prj_arr_f32

            obs_kins, obs_kins_err, orb_kins = nnls._prepare_kinematic_block(
                kins, orblib.vel_histograms[si], obs_values[si], prj_mass_i
            )
            b_kin = np.ascontiguousarray(np.divide(obs_kins, obs_kins_err, out=np.zeros(obs_kins.size), where=obs_kins_err != 0.0), dtype=np.float64)
            if orb_kins.dtype == np.float32:
                inv_e_kin = np.ascontiguousarray(np.where(obs_kins_err != 0.0, 1.0 / obs_kins_err, 0.0), dtype=np.float64)
                orb_kins_2d = np.ascontiguousarray(orb_kins.reshape(n_orbs, -1), dtype=np.float32)
                lib.mf_append_dense_orbs_x_rows_f32(
                    handle, 0, 0, 0, orb_kins_2d.ctypes.data, n_orbs, orb_kins_2d.shape[1], inv_e_kin.ctypes.data, b_kin.ctypes.data
                )
                del orb_kins_2d
            else:
                kin_block = np.ascontiguousarray(orb_kins.reshape(n_orbs, -1).T, dtype=np.float64)
                nnls._econ_divide_block(kin_block, obs_kins_err, row_offset=1)
                lib.mf_append_dense_block_f64(
                    handle, 0, 0, kin_block.ctypes.data, kin_block.shape[0], n_orbs, b_kin.ctypes.data
                )
                del kin_block
            del orb_kins
            orblib.vel_histograms[si] = None
        idx_ap_start += n_ap
    t_misc_csc = time.perf_counter() - t_misc0

    # 4. Precompute exact diag(A^T A) and v = A^T b
    t_pre0 = time.perf_counter()
    diag_A = np.zeros(n_orbs, dtype=np.float64)
    v_A = np.zeros(n_orbs, dtype=np.float64)
    bstats = np.zeros(4, dtype=np.float64)
    lib.mf_finalize_precompute(handle, diag_A.ctypes.data, v_A.ctypes.data, bstats.ctypes.data)
    t_precomp = time.perf_counter() - t_pre0
    t_load_total = time.perf_counter() - t0_all

    # KL prior vector
    m_rad = np.asarray(
        Table.read(os.path.join(orblib.mod_dir, "datfil", "mass_radmass.ecsv"), format="ascii.ecsv")["mass_radmass"]
    )
    p_kl = float(nnls.total_mass) * ws._mrad_orbit_prior(m_rad, n_ang, 1.0e-5)

    info = {
        "n_orbs": n_orbs,
        "total_mass": float(nnls.total_mass),
        "total_mass_error": float(nnls.total_mass_error),
        "diag_A": diag_A,
        "v_A": v_A,
        "p_kl": p_kl,
        "b_sq_sum": float(bstats[0]),
        "b_max": float(bstats[1]),
        "pm_nnz": int(bstats[2]),
        "misc_nnz": int(bstats[3]),
        "t_read_1d_qgrid_s": t_read_1d_qgrid,
        "t_load_pm_s": t_load_pm,
        "t_misc_csc_s": t_misc_csc,
        "t_precomp_s": t_precomp,
        "t_load_total_s": t_load_total,
        "load_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
    }
    shutil.rmtree(scratch, ignore_errors=True)
    print(
        f"[MF-LOAD {intrinsic_mode}] total={t_load_total:.2f}s (1d+qgrid={t_read_1d_qgrid:.2f}s, "
        f"pm_stream={t_load_pm:.2f}s, misc_csc={t_misc_csc:.2f}s, precomp={t_precomp:.2f}s) | "
        f"pm_nnz={info['pm_nnz']/1e9:.2f}B, misc_nnz={info['misc_nnz']/1e6:.1f}M, rss={info['load_rss_gib']:.1f} GiB",
        flush=True,
    )
    return handle, info


def run_mf_sweep(
    lib: ctypes.CDLL,
    handle: ctypes.c_void_p,
    info: dict,
    regime_name: str,
    ref_run_tag: str,
    reg_kind: str,
    lam: float,
    tol: float = 1e-10,
) -> list[dict]:
    """Run Track A matrix-free solver sweep on an already-loaded CompactProblem."""
    print(f"\n================ TRACK A MATRIX-FREE REGIME: {regime_name} ================", flush=True)
    p = info["n_orbs"]
    diag_A = info["diag_A"]
    p_kl = info["p_kl"]
    total_mass = info["total_mass"]
    total_mass_err = info["total_mass_error"]

    if reg_kind == "kl":
        d_raw = np.ascontiguousarray(lam / p_kl, dtype=np.float64)
    elif reg_kind == "ridge":
        # Match DYNAMITE: P_jj = 1 for col_norm > 0 else 0, shift = lam * mean(diag(P))
        p_diag_mean = float(np.mean(diag_A > 0.0))
        d_raw = np.ascontiguousarray(lam * p_diag_mean * diag_A, dtype=np.float64)
    else:
        raise ValueError(reg_kind)

    ref_dir = f"{HC}/runs/{ref_run_tag}"
    w_ref = np.load(f"{ref_dir}/weights.npy") if os.path.isfile(f"{ref_dir}/weights.npy") else None
    ref_json = json.load(open(f"{ref_dir}/result.json")) if os.path.isfile(f"{ref_dir}/result.json") else None
    if w_ref is None and os.path.isfile(f"{HC}/runs/track_b_best_{regime_name}_weights.npy"):
        w_ref = np.load(f"{HC}/runs/track_b_best_{regime_name}_weights.npy")
        ref_json = json.load(open(f"{HC}/runs/track_b_best_{regime_name}_result.json"))

    # Verify exact SpMV parity on w_ref first!
    if w_ref is not None:
        g_chk = np.zeros(p, dtype=np.float64)
        c_chk = np.zeros(3, dtype=np.float64)
        t_sp0 = time.perf_counter()
        lib.mf_matvec_AT_Aw(handle, np.ascontiguousarray(w_ref).ctypes.data, g_chk.ctypes.data, c_chk.ctypes.data)
        t_sp = time.perf_counter() - t_sp0
        r0 = (float(np.sum(w_ref)) - total_mass) / total_mass_err
        chi2_tot_chk = c_chk[0] + r0 * r0
        chi2_kin_chk = c_chk[2]
        # Exact KKT gap of w_ref under our CompactProblem operator!
        gr = g_chk + d_raw * w_ref
        act = w_ref > 0
        gam = gr - float(np.median(gr[act]))
        r_kkt = np.where(act, gam, np.minimum(gam, 0.0))
        gap_ref_under_mf = float(np.sum(r_kkt**2 / d_raw))
        print(
            f"[PARITY CHECK on w_ref] 1 full SpMV(A+AT)={t_sp*1000:.1f}ms | "
            f"chi2_tot={chi2_tot_chk:.4f} (ref={ref_json['chi2_tot']:.4f}, diff={chi2_tot_chk - ref_json['chi2_tot']:+.4e}) | "
            f"chi2_kin={chi2_kin_chk:.4f} (ref={ref_json['chi2_kin']:.4f}, diff={chi2_kin_chk - ref_json['chi2_kin']:+.4e}) | "
            f"KKT_gap(w_ref under MF)={gap_ref_under_mf:.3e}",
            flush=True,
        )

    s_diag_H = np.ascontiguousarray(1.0 / np.sqrt(np.maximum(diag_A + d_raw, 1e-30)), dtype=np.float64)
    s_col = np.ascontiguousarray(1.0 / np.sqrt(np.maximum(diag_A, 1e-30)), dtype=np.float64)
    s_kl = np.ascontiguousarray(np.sqrt(p_kl), dtype=np.float64)

    scalings = {"diag_H": s_diag_H, "col_norm": s_col, "kl_iso": s_kl}

    configs = [
        # (label, fo_method, sname, max_fo, first_it, every, max_rds, max_add)
        ("MF-WSEQP-MP v9 (f32-disc+f64-cert)", 7, "diag_H", 0, 0, 0, 40, -1),
        ("MF-WSEQP v9 (pure f64 + tight-U)", 4, "diag_H", 0, 0, 0, 40, -1),
        ("MF-WSEQP-MP v9 (add=1200)", 7, "diag_H", 0, 0, 0, 40, 1200),
    ]

    rows = []
    for label, mid, sname, max_fo, first_it, every, max_rds, max_add in configs:
        svec = scalings[sname]
        w_out = np.zeros(p, dtype=np.float64)
        stats = np.zeros(16, dtype=np.float64)
        rc = lib.mf_solve_nnls(
            handle,
            d_raw.ctypes.data,
            total_mass,
            tol,
            mid,
            svec.ctypes.data,
            max_fo,
            first_it,
            every,
            max_rds,
            max_add,
            w_out.ctypes.data,
            stats.ctypes.data,
        )
        r0 = (float(np.sum(w_out)) - total_mass) / total_mass_err
        chi2_tot = float(stats[12]) + r0 * r0
        chi2_mass = float(stats[13])
        chi2_kin = float(stats[14])
        if rc == 0 and w_ref is None:
            w_ref = w_out.copy()
            ref_json = {"chi2_tot": chi2_tot, "chi2_kin": chi2_kin, "chi2_mass": chi2_mass}
        max_dw = float(np.max(np.abs(w_out - w_ref))) if w_ref is not None else np.nan
        symd = int(np.sum((w_out > 0) != (w_ref > 0))) if w_ref is not None else -1
        dchi2_tot = (chi2_tot - float(ref_json["chi2_tot"])) if ref_json is not None else np.nan
        dchi2_kin = (chi2_kin - float(ref_json["chi2_kin"])) if ref_json is not None else np.nan
        e2e_s = info["t_load_total_s"] + float(stats[1])

        row = {
            "regime": regime_name,
            "method": label,
            "certified": bool(rc == 0),
            "e2e_wall_s": e2e_s,
            "load_s": info["t_load_total_s"],
            "solve_s": float(stats[1]),
            "fo_s": float(stats[2]),
            "polish_s": float(stats[3]),
            "gram_sub_s": float(stats[4]),
            "chol_sub_s": float(stats[5]),
            "spmv_polish_s": float(stats[6]),
            "fo_iters": int(stats[7]),
            "polish_attempts": int(stats[8]),
            "polish_rounds": int(stats[9]),
            "gap_sc": float(stats[10]),
            "max_support": int(stats[11]),
            "nnz": int(stats[15]),
            "chi2_tot": chi2_tot,
            "chi2_kin": chi2_kin,
            "chi2_mass": chi2_mass,
            "max_abs_dw": max_dw,
            "dchi2_tot": dchi2_tot,
            "dchi2_kin": dchi2_kin,
            "supp_symdiff": symd,
            "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        }
        rows.append(row)
        if rc == 0 and not os.path.isfile(f"{HC}/runs/track_a_best_{regime_name}_weights.npy"):
            np.save(f"{HC}/runs/track_a_best_{regime_name}_weights.npy", w_out)
        print(
            f"  {label:36s} cert={int(row['certified'])} E2E={e2e_s:6.2f}s (load={info['t_load_total_s']:5.2f}s "
            f"solve={row['solve_s']:5.2f}s: fo={row['fo_s']:4.2f}s[{row['fo_iters']:3d}] "
            f"pol={row['polish_s']:5.2f}s[{row['polish_rounds']:2d}r: G={row['gram_sub_s']:4.2f}s C={row['chol_sub_s']:4.2f}s Sp={row['spmv_polish_s']:4.2f}s]) "
            f"gap={row['gap_sc']:.2e} max|dw|={max_dw:.2e} dkin={dchi2_kin:+.2e} symd={symd}",
            flush=True,
        )

    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default=f"{HC}/src/libmf_nnls.so")
    ap.add_argument("--lib", default="orblib_012_002/ml02.91/")
    ap.add_argument("--staged", default=f"{HC}/libs/012_002_plain")
    ap.add_argument("--modes", nargs="+", default=["prod", "fix1b"])
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--out", default=f"{HC}/runs/track_a_leaderboard.json")
    args = ap.parse_args()

    lib = load_mf_lib(args.so)
    all_rows: list[dict] = []
    load_profiles: dict[str, dict] = {}

    if "fix1b" in args.modes:
        h, info = build_compact_problem_for_model(lib, args.lib, args.staged, "fix1b")
        load_profiles["fix1b"] = {k: v for k, v in info.items() if not isinstance(v, np.ndarray)}
        all_rows.extend(
            run_mf_sweep(lib, h, info, "012_kl10_fix1b", "step0_012_plain_kl10_fix1b", "kl", 10.0, args.tol)
        )
        lib.mf_destroy_problem(h)
        json.dump({"load_profiles": load_profiles, "rows": all_rows}, open(args.out, "w"), indent=2)

    if "prod" in args.modes:
        h, info = build_compact_problem_for_model(lib, args.lib, args.staged, "legacy")
        load_profiles["prod"] = {k: v for k, v in info.items() if not isinstance(v, np.ndarray)}
        all_rows.extend(
            run_mf_sweep(lib, h, info, "012_ridge003_prod", "step0_012_plain_ridge003_prod", "ridge", 0.03, args.tol)
        )
        json.dump({"load_profiles": load_profiles, "rows": all_rows}, open(args.out, "w"), indent=2)
        all_rows.extend(run_mf_sweep(lib, h, info, "012_kl10_prod", "step0_012_plain_kl10_prod", "kl", 10.0, args.tol))
        lib.mf_destroy_problem(h)

    json.dump({"load_profiles": load_profiles, "rows": all_rows}, open(args.out, "w"), indent=2)
    print(f"\nSaved Track A leaderboard ({len(all_rows)} runs) to {args.out}", flush=True)


if __name__ == "__main__":
    main()
