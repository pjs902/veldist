#!/usr/bin/env python3
"""Assemble pack_p1_7set_v2, precompute mass_aper_v2.ecsv, and refresh common h0 expansion point.

Stages:
  1. provisional   : Copy 2D MGEs, DR4-bulk-PM Gaia PM & outer HST sets, HST/MUSE/RVS,
                     embed exact x-East Power-Diagram polygons in ALL 7 datasets, and
                     build provisional cov_*.npz files (~25s on 16 cores).
  2. run_h0        : Run ONE flagship 7-dataset DYNAMITE model (flat, M_IMBH=2e4,
                     M_sBH=2e5, a_sBH=92", ML=2.30, i=46 deg) in /dev/shm to precompute
                     mass_aper.ecsv ONCE (~45 min) + solve (~8 min) and extract the
                     7-dataset predicted histograms h0_expansion_model_v2.npz.
  3. refresh_h0    : Rebuild ALL 7 final cov_*.npz files around h0_expansion_model_v2.npz
                     (with H0_FLOOR=5e-3) and write pack_p1_7set_v2_manifest.json (~60s).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import yaml
from astropy.table import Table

W = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
P1V2 = W / "dr4std/p1_v2"
PACK_V1 = W / "dr4std/pack_p1_final"
PACK_V2 = P1V2 / "pack_p1_7set_v2"
MGE_FIT = P1V2 / "mge_fit"
MGE_IN = P1V2 / "mge_inputs"
GAIA_V2 = P1V2 / "gaia_pm_v2/xeast"
OUTER_V2 = P1V2 / "outer_hst_v2"
H0_RUN_DIR = P1V2 / "h0_flagship_run"
TEMPLATE_CFG = W / "dr4std/p1_grid_7set/flat_g1/config.yaml"

H0_FLOOR = 5e-3

# Dataset spec: (key, cov_name, kind, datafile, apfile, binfile, background)
DATASET_SPECS: list[tuple[str, str, str, str, str, str, float]] = [
    ("hst_pm", "cov_hst.npz", "PM", "hst_veldist_pm_2dhist.npz", "hst_veldist_aperture.dat", "hst_veldist_bins.dat", 1e-3),
    ("gaia_pm", "cov_gaia.npz", "PM", "gaia_veldist_pm_2dhist.npz", "gaia_veldist_aperture.dat", "gaia_veldist_bins.dat", 0.0),
    ("veldist", "cov_muse.npz", "LOS", "veldist_kinematics.ecsv", "veldist_aperture.dat", "veldist_bins.dat", 0.0),
    ("rvs", "cov_rvs.npz", "LOS", "rvs_veldist_kinematics.ecsv", "rvs_veldist_aperture.dat", "rvs_veldist_bins.dat", 0.0),
    ("ziliotto_pm", "cov_ziliotto.npz", "PM", "ziliotto_veldist_pm_2dhist.npz", "ziliotto_veldist_aperture.dat", "ziliotto_veldist_bins.dat", 1e-3),
    ("scalco_pm", "cov_scalco_f2f3.npz", "PM", "scalco_f2f3_veldist_pm_2dhist.npz", "scalco_f2f3_veldist_aperture.dat", "scalco_f2f3_veldist_bins.dat", 1e-3),
    ("bellini_pm", "cov_bellini_f1.npz", "PM", "bellini_f1_veldist_pm_2dhist.npz", "bellini_f1_veldist_aperture.dat", "bellini_f1_veldist_bins.dat", 1e-3),
]


def _add_paths() -> None:
    for p in (str(W / "veldist/src"), str(W / "dynamite-prod"), str(W / "dynamite_analysis-prod")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324


def _read_aperture(ap_path: Path, bins_path: Path) -> tuple[dict[str, Any], np.ndarray]:
    lines = [ln.strip() for ln in ap_path.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    x0, y0 = map(float, lines[0].split())
    xs, ys = map(float, lines[1].split())
    ang = float(lines[2].split()[0])
    nx, ny = map(int, lines[3].split())
    toks = [t for ln in bins_path.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#") for t in ln.split()]
    pix = np.array([int(v) for v in toks[1:]], dtype=int).reshape(ny, nx)
    return {"x_start": x0, "y_start": y0, "x_size": xs, "y_size": ys, "angle_deg": ang, "nx": nx, "ny": ny}, pix


def _recover_geom_dict(ap_path: Path, bins_path: Path) -> dict[str, np.ndarray]:
    from veldist.binning import pack_polygons, recover_power_diagram

    ap_meta, pix = _read_aperture(ap_path, bins_path)
    xe = np.linspace(ap_meta["x_start"], ap_meta["x_start"] + ap_meta["x_size"], ap_meta["nx"] + 1)
    ye = np.linspace(ap_meta["y_start"], ap_meta["y_start"] + ap_meta["y_size"], ap_meta["ny"] + 1)
    rec = recover_power_diagram(xe, ye, pix.T)
    ptr, xy = pack_polygons(rec["polygons"])
    return {
        "poly_indptr": ptr,
        "poly_xy": xy,
        "bin_gen_xy": rec["gen_xy"],
        "bin_rbin": rec["rbin"],
        "footprint_verts": rec["footprint_verts"],
        "footprint_codes": rec["footprint_codes"],
        "poly_pixel_accuracy": np.array(rec["pixel_accuracy"], dtype=np.float64),
    }


def _embed_pm_geometry(npz_path: Path, ap_path: Path, bins_path: Path) -> None:
    z = dict(np.load(npz_path, allow_pickle=True))
    if "poly_indptr" in z:
        return
    z.update(_recover_geom_dict(ap_path, bins_path))
    np.savez(npz_path, **z)


def _write_los_geometry(ecsv_path: Path, ap_path: Path, bins_path: Path) -> Path:
    geom_path = ecsv_path.with_name(ecsv_path.stem + "_geometry.npz")
    np.savez_compressed(geom_path, **_recover_geom_dict(ap_path, bins_path))
    return geom_path


def _build_one_cov_chunk(
    args: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int, int, int]
) -> tuple[int, np.ndarray, np.ndarray]:
    """Worker for parallel expected_terms + laplace_rows on a slice of apertures."""
    _add_paths()
    from scipy.sparse import csr_matrix
    from veldist import fitstat as F

    a_start, ap, ptr, cell, val, err, h0_slice, bg, n_cells, shape_k, edges = args
    n_local = len(h0_slice)
    sharp = F.sharpen_matrix((shape_k, shape_k)) if isinstance(shape_k, int) and shape_k * shape_k == n_cells else F.sharpen_matrix((n_cells,))
    M_all = csr_matrix((val, cell, ptr), shape=(len(ap), n_cells), dtype=float)
    order = np.argsort(ap, kind="stable")
    bounds = np.searchsorted(ap[order], np.arange(a_start, a_start + n_local + 1))

    lt = np.empty((n_local, n_cells, n_cells), dtype=np.float64)
    tgt = np.empty((n_local, n_cells), dtype=np.float64)
    for loc_i in range(n_local):
        stars = order[bounds[loc_i] : bounds[loc_i + 1]]
        m_mat = M_all[stars].toarray()
        y = h0_slice[loc_i]
        f_mat, g_vec = F.expected_terms(m_mat, y, err[stars], edges, background=bg, sharpen=sharp)
        lt[loc_i], tgt[loc_i] = F.laplace_rows(f_mat, g_vec, y, n_stars=len(stars))
    return a_start, lt, tgt


def build_cov_for_dataset(
    key: str,
    cov_name: str,
    kind: str,
    datafile: str,
    background: float,
    h0_custom: np.ndarray | None,
    n_workers: int = 16,
) -> dict[str, Any]:
    """Build native Laplace cov_*.npz for one dataset (1D LOS or 2D PM)."""
    _add_paths()
    from veldist import fitstat as F

    t0 = time.perf_counter()
    if kind == "PM":
        with np.load(PACK_V2 / datafile, allow_pickle=True) as z:
            pack = {kk: z[kk] for kk in z.files}
        prefix = "PM"
        h_lap = np.asarray(pack["PM_lap_h0"], dtype=np.float64)
        n_ap, k_grid = h_lap.shape[0], h_lap.shape[1]
        n_cells = k_grid * k_grid
        half = float(pack["vxrange"])
        edges = np.linspace(-half, half, k_grid + 1)
        xy = np.stack([pack["xbin"], pack["ybin"]], axis=1)
        w_n = np.asarray(pack["nstarbin"], dtype=np.float64)
        shape_k = k_grid
    else:
        ecsv_p = PACK_V2 / datafile
        t = Table.read(ecsv_p)
        stars_p = ecsv_p.with_name(ecsv_p.stem + "_stars.npz")
        with np.load(stars_p, allow_pickle=True) as z:
            pack = {kk: z[kk] for kk in z.files}
        prefix = "LOS"
        h_lap = np.asarray(pack["LOS_lap_h0"], dtype=np.float64)
        n_ap, n_cells = h_lap.shape
        dv = float(t.meta["dv"])
        vc = np.asarray(t.meta["vcent"], dtype=np.float64)
        edges = np.concatenate([[vc[0] - 0.5 * dv], vc + 0.5 * dv])
        xy = np.stack([np.asarray(t["xbin"], float), np.asarray(t["ybin"], float)], axis=1)
        ap_star = np.asarray(pack["LOS_star_aperture"], dtype=int)
        w_n = np.bincount(ap_star, minlength=n_ap).astype(float)
        shape_k = 0

    if h0_custom is None:
        k_pool = min(15, max(1, n_ap - 1))
        h0_base = F.pooled_h0(h_lap.reshape(n_ap, n_cells), w_n, xy, k=k_pool)
    else:
        h0_base = np.asarray(h0_custom, dtype=np.float64).reshape(n_ap, n_cells)
        h0_base = np.maximum(h0_base, 0.0)
        h0_base /= np.maximum(h0_base.sum(axis=1, keepdims=True), 1e-30)

    h0 = (1.0 - H0_FLOOR) * h0_base + H0_FLOOR / n_cells
    h0 /= h0.sum(axis=1, keepdims=True)

    ap = np.asarray(pack[f"{prefix}_star_aperture"], dtype=int)
    ptr = np.asarray(pack[f"{prefix}_star_indptr"], dtype=np.int64)
    cell = np.asarray(pack[f"{prefix}_star_cell"], dtype=np.int64)
    val = np.asarray(pack[f"{prefix}_star_mass"], dtype=np.float64)
    err = np.asarray(pack[f"{prefix}_star_err"], dtype=np.float64)
    n_stars = int(len(ap))

    # Parallelize large datasets (e.g., hst_pm 1406 bins) across workers
    if n_ap >= 60 and n_workers > 1:
        n_chunks = min(n_workers, n_ap)
        splits = np.array_split(np.arange(n_ap), n_chunks)
        tasks = []
        for idx in splits:
            if len(idx) == 0:
                continue
            a0, a1 = int(idx[0]), int(idx[-1]) + 1
            tasks.append((a0, ap, ptr, cell, val, err, h0[a0:a1], background, n_cells, shape_k, edges))
        lt = np.empty((n_ap, n_cells, n_cells), dtype=np.float64)
        tgt = np.empty((n_ap, n_cells), dtype=np.float64)
        with ProcessPoolExecutor(max_workers=n_chunks) as ex:
            for a0, lt_c, tgt_c in ex.map(_build_one_cov_chunk, tasks):
                lt[a0 : a0 + len(lt_c)] = lt_c
                tgt[a0 : a0 + len(tgt_c)] = tgt_c
    else:
        _, lt, tgt = _build_one_cov_chunk((0, ap, ptr, cell, val, err, h0, background, n_cells, shape_k, edges))

    assert np.all(np.isfinite(lt)) and np.all(np.isfinite(tgt)), f"{key}: non-finite Laplace rows!"
    cov_out = PACK_V2 / cov_name
    np.savez(cov_out, Lt=lt, target=tgt)
    dt = time.perf_counter() - t0
    print(f"[{key}] Built {cov_name} ({n_ap}x{n_cells}x{n_cells}, {n_stars:,} stars) in {dt:.1f}s", flush=True)
    return {"n_bins": int(n_ap), "n_stars": n_stars, "n_cells": int(n_cells), "background": background}


def stage_provisional(n_workers: int = 16) -> None:
    """Assemble pack_p1_7set_v2 with 2D MGEs, DR4 bulk PM, x-East polygons, and provisional cov_*.npz."""
    _add_paths()
    PACK_V2.mkdir(parents=True, exist_ok=True)

    # 1. Copy MGEs & frame config
    shutil.copy2(MGE_FIT / "mge_pot_2d_v2.ecsv", PACK_V2 / "mge_pot_2d_v2.ecsv")
    shutil.copy2(MGE_FIT / "mge_lum_2d_v2.ecsv", PACK_V2 / "mge_lum_2d_v2.ecsv")
    shutil.copy2(MGE_IN / "ocen_frame.json", PACK_V2 / "ocen_frame.json")
    for fn in ("mge_plummer_a92_unit1e5.ecsv", "mge_sbh_cmc5e3.ecsv", "mge_cmc_no_centre.ecsv"):
        shutil.copy2(PACK_V1 / fn, PACK_V2 / fn)

    # 2. Copy updated Gaia DR4 PM v2 & outer HST v2
    for fn in ("gaia_veldist_aperture.dat", "gaia_veldist_bins.dat", "gaia_veldist_pm_2dhist.npz"):
        shutil.copy2(GAIA_V2 / fn, PACK_V2 / fn)
    for name in ("ziliotto", "scalco_f2f3", "bellini_f1"):
        src_dir = OUTER_V2 / name / "xeast"
        for sfx in ("_veldist_aperture.dat", "_veldist_bins.dat", "_veldist_pm_2dhist.npz"):
            shutil.copy2(src_dir / f"{name}{sfx}", PACK_V2 / f"{name}{sfx}")

    # 3. Copy HST PM, MUSE LOS, RVS LOS from pack_p1_final
    for fn in (
        "hst_veldist_aperture.dat", "hst_veldist_bins.dat", "hst_veldist_pm_2dhist.npz",
        "veldist_aperture.dat", "veldist_bins.dat", "veldist_kinematics.ecsv", "veldist_kinematics_stars.npz",
        "rvs_veldist_aperture.dat", "rvs_veldist_bins.dat", "rvs_veldist_kinematics.ecsv", "rvs_veldist_kinematics_stars.npz",
    ):
        shutil.copy2(PACK_V1 / fn, PACK_V2 / fn)

    # 4. Embed exact x-East Power-Diagram polygons in ALL 7 datasets
    print("Embedding exact x-East Power-Diagram polygons for all 7 datasets...", flush=True)
    for key, _, kind, dfn, afn, bfn, _ in DATASET_SPECS:
        if kind == "PM":
            _embed_pm_geometry(PACK_V2 / dfn, PACK_V2 / afn, PACK_V2 / bfn)
            with np.load(PACK_V2 / dfn, allow_pickle=True) as z:
                assert "poly_indptr" in z.files, f"{key}: missing poly_indptr!"
        else:
            gp = _write_los_geometry(PACK_V2 / dfn, PACK_V2 / afn, PACK_V2 / bfn)
            assert gp.exists()
    print("All 7 datasets have verified x-East Power-Diagram geometry.", flush=True)

    # 5. Build provisional cov_*.npz (reuse existing hst/muse/rvs cov for fast provisional run; build fresh gaia + outer)
    for cov_fn in ("cov_hst.npz", "cov_muse.npz", "cov_rvs.npz"):
        shutil.copy2(PACK_V1 / cov_fn, PACK_V2 / cov_fn)
    for key, cov_name, kind, dfn, _, _, bg in DATASET_SPECS:
        if key in ("gaia_pm", "ziliotto_pm", "scalco_pm", "bellini_pm"):
            build_cov_for_dataset(key, cov_name, kind, dfn, bg, h0_custom=None, n_workers=n_workers)
    print(f"Provisional pack_p1_7set_v2 ready at {PACK_V2}", flush=True)


def stage_run_h0(n_cores: int = 32) -> None:
    """Run ONE flagship 7-dataset model to precompute mass_aper_v2.ecsv and extract h0_expansion_model_v2.npz."""
    _add_paths()
    import dynamite as dyn

    # Compute exact q_stars for i = 46 deg from mge_pot_2d_v2.ecsv
    m_pot = Table.read(PACK_V2 / "mge_pot_2d_v2.ecsv")
    q_min = float(np.min(m_pot["q"]))
    c46 = float(np.cos(np.radians(46.0)) ** 2)
    q_i46 = float(np.sqrt((q_min**2 - c46) / (1.0 - c46)))
    print(f"mge_pot_2d_v2: q_min={q_min:.5f} -> i=46 deg maps to q_stars={q_i46:.4f}", flush=True)

    cfg = yaml.safe_load(TEMPLATE_CFG.read_text())
    cfg["system_components"]["stars"]["mge_pot"] = "mge_pot_2d_v2.ecsv"
    cfg["system_components"]["stars"]["mge_lum"] = "mge_lum_2d_v2.ecsv"
    cfg["system_components"]["bh"]["parameters"]["m"]["value"] = float(np.log10(2.0e4))
    cfg["system_components"]["sbh"]["parameters"]["mscale"]["value"] = float(np.log10(2.0))
    cfg["system_components"]["sbh"]["parameters"]["rscale"]["value"] = float(np.log10(1.0))
    cfg["system_components"]["stars"]["parameters"]["q"]["value"] = q_i46
    cfg["system_components"]["stars"]["parameters"]["p"]["value"] = 0.998
    cfg["system_components"]["stars"]["parameters"]["u"]["value"] = 0.999
    cfg["system_parameters"]["ml"]["value"] = 2.30

    # Fix all parameters so LegacyGridSearch runs EXACTLY 1 model (zero neighbor models!)
    for comp in cfg["system_components"].values():
        for p in comp.get("parameters", {}).values():
            p["fixed"] = True
    for p in cfg["system_parameters"].values():
        p["fixed"] = True

    # Single-model LegacyGridSearch
    cfg["parameter_space_settings"] = {
        "generator_type": "LegacyGridSearch",
        "which_chi2": "kinchi2",
        "reuse_orblib_across_ml": False,
        "generator_settings": {"threshold_del_chi2_abs": 1.0e9},
        "stopping_criteria": {"min_delta_chi2_abs": 0.0, "n_max_mods": 1, "n_max_iter": 1},
    }
    if H0_RUN_DIR.exists():
        shutil.rmtree(H0_RUN_DIR)
    H0_RUN_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = H0_RUN_DIR / "NGC5139_output/"
    cfg["io_settings"]["input_directory"] = str(PACK_V2) + "/"
    cfg["io_settings"]["output_directory"] = str(out_dir) + "/"
    cfg["multiprocessing_settings"]["total_cores"] = n_cores
    cfg["multiprocessing_settings"]["ncpus"] = 1
    cfg["multiprocessing_settings"]["orblib_workers"] = n_cores
    cfg["multiprocessing_settings"]["orblib_mkl_threads"] = min(16, n_cores)
    cfg["multiprocessing_settings"]["ncpus_weights"] = 1
    cfg["multiprocessing_settings"]["modeliterator"] = "PooledModelIterator"

    cfg_path = H0_RUN_DIR / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    t0 = time.perf_counter()
    c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True)
    dyn.model_iterator.ModelIterator(c)
    dt = time.perf_counter() - t0
    print(f"Flagship h0 model completed in {dt / 60.0:.1f} min", flush=True)

    # Save precomputed mass_aper_v2.ecsv!
    mass_aper = out_dir / "models/orblib_000_000/mass_aper.ecsv"
    if not mass_aper.exists():
        # Check output_directory/mass_aper.ecsv or models/*/mass_aper.ecsv
        cands = list(out_dir.rglob("mass_aper.ecsv"))
        assert cands, f"mass_aper.ecsv not found under {out_dir}"
        mass_aper = cands[0]
    shutil.copy2(mass_aper, PACK_V2 / "mass_aper_v2.ecsv")
    print(f"Saved precomputed {PACK_V2 / 'mass_aper_v2.ecsv'} ({mass_aper.stat().st_size:,} bytes)", flush=True)

    # Extract 7-dataset predicted normalized histograms from solved model
    stage_extract_h0()


def stage_extract_h0() -> None:
    """Extract h0_expansion_model_v2.npz from the completed h0_flagship_run model."""
    _add_paths()
    import dynamite as dyn

    h0_dir = P1V2 / "h0_flagship_run"
    out_dir = h0_dir / "NGC5139_output"
    cfg_path = h0_dir / "config.yaml"

    all_m = Table.read(out_dir / "all_models.ecsv")
    print("all_models row 0:", dict(zip(all_m.colnames, [all_m[col][0] for col in all_m.colnames])), flush=True)
    mod_dir = out_dir / "models" / str(all_m["directory"][0]).strip()
    wt_cands = [mod_dir / "orbit_weights.ecsv", *mod_dir.rglob("orbit_weights.ecsv")]
    wt_path = next((p for p in wt_cands if p.exists()), None)
    assert wt_path is not None, f"orbit_weights.ecsv not found under {mod_dir}"
    wt_tbl = Table.read(wt_path)
    weights = np.asarray(wt_tbl["weights"], dtype=np.float64)
    print(f"Loaded {len(weights)} orbit weights from {wt_path} (sum={weights.sum():.6f})", flush=True)

    c2 = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True, user_logfile=False, reset_existing_output=False)
    model = c2.all_models.get_model_from_row(0)
    lib = dyn.orblib.LegacyOrbitLibrary(config=c2, mod_dir=model.directory_noml, parset=model.parset)
    lib.n_orbs = len(weights)
    stars_comp = c2.system.get_unique_triaxial_visible_component()
    h0_dict: dict[str, np.ndarray] = {}
    with lib.hold_decompressed():
        for ki, kin_obj in enumerate(stars_comp.kinematic_data):
            kname = str(kin_obj.name)
            n_ap = int(kin_obj.n_spatial_bins)
            if kname in ("hst_pm", "gaia_pm", "ziliotto_pm", "scalco_pm", "bellini_pm"):
                chunks = []
                for g0 in range(0, n_ap, 64):
                    g1 = min(g0 + 64, n_ap)
                    lib.read_vel_histograms(kin_sets=[ki], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                    vh = lib.vel_histograms[ki]
                    ok = np.asarray(
                        kin_obj.transform_orblib_to_observables(vh, c2.settings.weight_solver_settings),
                        dtype=np.float32,
                    )
                    flat = ok.reshape(ok.shape[0], -1)
                    mf = np.zeros(flat.shape[1], dtype=np.float64)
                    for o0 in range(0, ok.shape[0], 2048):
                        mf += weights[o0 : o0 + 2048] @ np.asarray(flat[o0 : o0 + 2048], dtype=np.float64)
                    chunks.append(mf.reshape(g1 - g0, -1))
                    lib.vel_histograms[ki] = None
                mh_raw = np.vstack(chunks)
            else:
                lib.read_vel_histograms(kin_sets=[ki], skip_density=True, dtype=np.float32)
                vh = lib.vel_histograms[ki]
                if len(vh.y[0, ..., 0].shape) == 1:
                    vh.y[:, 0, :] = 0.0
                    vh.y[:, -1, :] = 0.0
                ok = np.asarray(
                    kin_obj.transform_orblib_to_observables(vh, c2.settings.weight_solver_settings),
                    dtype=np.float32,
                )
                flat = ok.reshape(ok.shape[0], -1)
                mf = np.zeros(flat.shape[1], dtype=np.float64)
                for o0 in range(0, ok.shape[0], 2048):
                    mf += weights[o0 : o0 + 2048] @ np.asarray(flat[o0 : o0 + 2048], dtype=np.float64)
                mh_raw = mf.reshape(n_ap, -1)
                lib.vel_histograms[ki] = None
            pred_flat = np.maximum(mh_raw, 0.0)
            pred_flat /= np.maximum(pred_flat.sum(axis=1, keepdims=True), 1e-300)
            h0_dict[kname] = pred_flat
            print(f"  extracted h0[{kname}]: shape={pred_flat.shape}, min={pred_flat.min():.2e}, max={pred_flat.max():.4f}", flush=True)

    np.savez(PACK_V2 / "h0_expansion_model_v2.npz", **h0_dict)
    print(f"Wrote {PACK_V2 / 'h0_expansion_model_v2.npz'}", flush=True)


def stage_refresh_h0(n_workers: int = 16) -> None:
    """Rebuild ALL 7 final cov_*.npz files around h0_expansion_model_v2.npz and write manifest."""
    h0_path = PACK_V2 / "h0_expansion_model_v2.npz"
    assert h0_path.exists(), f"Missing {h0_path}; run stage run_h0 first!"
    h0_z = np.load(h0_path)
    t0 = time.perf_counter()

    ds_info: dict[str, Any] = {}
    for key, cov_name, kind, dfn, _, _, bg in DATASET_SPECS:
        assert key in h0_z.files, f"Missing {key} in {h0_path} (keys={list(h0_z.files)})"
        ds_info[key] = build_cov_for_dataset(
            key, cov_name, kind, dfn, bg, h0_custom=h0_z[key], n_workers=n_workers
        )

    m_pot = Table.read(PACK_V2 / "mge_pot_2d_v2.ecsv")
    q_min = float(np.min(m_pot["q"]))
    i_min = float(np.degrees(np.arccos(q_min)))

    files_md5 = {
        p.name: _md5(p)
        for p in sorted(PACK_V2.iterdir())
        if p.is_file() and not p.name.endswith("_manifest.json")
    }
    manifest = {
        "version": "p1_7set_v2",
        "expansion_model": "h0_flagship_run (flat, M_IMBH=2e4, M_sBH=2e5, a_sBH=92\", ML=2.30, i=46 deg, 2D MGE v2)",
        "h0_floor": H0_FLOOR,
        "mge_pot_q_min": round(q_min, 5),
        "mge_pot_i_min_deg": round(i_min, 2),
        "datasets": ds_info,
        "total_bins": sum(v["n_bins"] for v in ds_info.values()),
        "total_stars": sum(v["n_stars"] for v in ds_info.values()),
        "total_cells": sum(v["n_bins"] * v["n_cells"] for v in ds_info.values()),
        "refresh_wall_s": round(time.perf_counter() - t0, 1),
        "files_md5": files_md5,
    }
    (PACK_V2 / "pack_p1_7set_v2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"DONE refresh_h0 in {manifest['refresh_wall_s']}s! Manifest written to {PACK_V2 / 'pack_p1_7set_v2_manifest.json'}", flush=True)


def main() -> None:
    cmd = sys.argv[1]
    n_arg = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    if cmd == "provisional":
        stage_provisional(n_workers=n_arg)
    elif cmd == "run_h0":
        stage_run_h0(n_cores=n_arg)
    elif cmd == "extract_h0":
        stage_extract_h0()
    elif cmd == "refresh_h0":
        stage_refresh_h0(n_workers=n_arg)
    else:
        msg = f"Unknown command: {cmd}"
        raise SystemExit(msg)


if __name__ == "__main__":
    main()
