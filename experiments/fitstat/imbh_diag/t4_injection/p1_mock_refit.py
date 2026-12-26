#!/usr/bin/env python3
"""End-to-end matched 90-mock calibration on the Paper I four-dataset production stack (p1_grid_final).

Truth libraries (Grid 2, independent start grid):
  0     : cmc_g2  row 0 (no-IMBH CMC, ml=2.30)
  30000 : flat_g2 row 5 (3e4 IMBH, a_sBH=80", ml=2.30)
  50000 : flat_g2 row 7 (5e4 IMBH, a_sBH=100", ml=2.28)

Fitting libraries (Grid 1, exact Paper I production grid):
  0     : cmc_g1  row 1
  30000 : flat_g1 row 5
  50000 : flat_g1 row 7

Each of the 30 mocks (10 per truth) is drawn from the Grid-2 truth HST 2D distributions
(with partial equipartition offset D_TRUE = -0.10 inside R < 30" and shared astrometric noise),
converted to native F814W < 18.5 Laplace covariance terms around pack_p1_final's h0,
refitted jointly with all 4 datasets (MUSE, mock HST <18.5, Gaia PM, Gaia RVS) on all 3 Grid-1
libraries via mf_wseqp, and scored with score.py at both F814W < 18.5 and < 19.5.

Usage:
  python p1_mock_refit.py prep
  python p1_mock_refit.py solve <truth_tag> <idx_start> <idx_end> [--cores 14]
  python p1_mock_refit.py score
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from astropy.table import Table
from scipy.interpolate import CubicSpline
from scipy.sparse import csr_matrix, vstack

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
T4N = W / "dr4std/imbh_diag/t4_injection"
PACK = W / "dr4std/pack_p1_final"
ROOT = W / "dr4std/p1_grid_final"
MOCK_DIR = ROOT / "matched_mocks"
OUT_JSON = ROOT / "extracted/r3_10_p1_final.json"

TRUTH_SPEC: dict[str, tuple[str, int]] = {
    "0": ("cmc_g2", 0),
    "30000": ("flat_g2", 5),
    "50000": ("flat_g2", 7),
}
FIT_SPEC: dict[str, tuple[str, int]] = {
    "0": ("cmc_g1", 1),
    "30000": ("flat_g1", 5),
    "50000": ("flat_g1", 7),
}

N_MOCKS = 10
D_TRUE = -0.10
SUB = 6
HST_BACKGROUND = 1e-3
H0_FLOOR = 5e-3


def _setup_imports(cores: int) -> None:
    nt = str(max(1, int(cores)))
    for k, v in {
        "W": str(W),
        "OMP_PROC_BIND": "false",
        "GOMP_SPINCOUNT": "0",
        "OMP_WAIT_POLICY": "PASSIVE",
        "OMP_NUM_THREADS": nt,
        "MKL_NUM_THREADS": nt,
        "OPENBLAS_NUM_THREADS": "1",
        "DYNAMITE_PM_FLOAT32": "1",
        "MKL_ENABLE_INSTRUCTIONS": "AVX512_E4",
        "MKL_THREADING_LAYER": "GNU",
    }.items():
        os.environ[k] = v
    imbh_root = W / "veldist/experiments/fitstat/imbh_diag"
    extra_paths = [
        str(W / "dynamite-prod"),
        str(W / "veldist/src"),
        str(imbh_root / "t4_injection"),
        str(imbh_root),
        *[str(d) for d in sorted(imbh_root.iterdir()) if d.is_dir()],
    ]
    for p in extra_paths:
        if p not in sys.path:
            sys.path.insert(0, p)


def _contract_hst_full(batch: str, row: int) -> np.ndarray:
    """Contract full 1406 x 529 HST model histogram for (batch, row)."""
    import dynamite as dyn

    bdir = ROOT / batch
    c = dyn.config_reader.Configuration(
        str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    m = c.all_models.get_model_from_row(row)
    w = np.asarray(Table.read(Path(m.directory) / "orbit_weights.ecsv")["weights"], dtype=np.float64)
    lib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=m.directory_noml, parset=m.parset)
    kins = c.system.get_unique_triaxial_visible_component().kinematic_data
    ki_los = next(i for i, k in enumerate(kins) if str(k.name) == "veldist")
    ki_hst = next(i for i, k in enumerate(kins) if str(k.name) == "hst_pm")
    kobj = kins[ki_hst]
    n_ap = int(kobj.n_spatial_bins)
    lib.read_vel_histograms(kin_sets=[ki_los], skip_density=False, dtype=np.float32)
    lib.vel_histograms[ki_los] = None

    chunks = []
    with lib.hold_decompressed():
        for g0 in range(0, n_ap, 64):
            g1 = min(g0 + 64, n_ap)
            lib.read_vel_histograms(kin_sets=[ki_hst], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
            vh = lib.vel_histograms[ki_hst]
            ok = np.asarray(kobj.transform_orblib_to_observables(vh, c.settings.weight_solver_settings), dtype=np.float32)
            n_orb = ok.shape[0]
            flat = ok.reshape(n_orb, -1)
            m_flat = np.zeros(flat.shape[1], dtype=np.float64)
            for o0 in range(0, n_orb, 2048):
                m_flat += w[o0 : o0 + 2048] @ np.asarray(flat[o0 : o0 + 2048], dtype=np.float64)
            chunks.append(m_flat.reshape(g1 - g0, -1))
            lib.vel_histograms[ki_hst] = None
    h = np.maximum(np.vstack(chunks), 0.0)
    h /= np.maximum(h.sum(axis=1, keepdims=True), 1e-300)
    return h


def _extract_core_orblib(batch: str, row: int, core_aps: np.ndarray) -> np.ndarray:
    """Extract [n_orb, n_core, 529] float32 orbit histograms for core apertures (R < 30")."""
    import dynamite as dyn

    bdir = ROOT / batch
    c = dyn.config_reader.Configuration(
        str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    m = c.all_models.get_model_from_row(row)
    lib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=m.directory_noml, parset=m.parset)
    kins = c.system.get_unique_triaxial_visible_component().kinematic_data
    ki_los = next(i for i, k in enumerate(kins) if str(k.name) == "veldist")
    ki_hst = next(i for i, k in enumerate(kins) if str(k.name) == "hst_pm")
    kobj = kins[ki_hst]
    lib.read_vel_histograms(kin_sets=[ki_los], skip_density=False, dtype=np.float32)
    lib.vel_histograms[ki_los] = None

    g0, g1 = int(core_aps.min()), int(core_aps.max()) + 1
    with lib.hold_decompressed():
        lib.read_vel_histograms(kin_sets=[ki_hst], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
        vh = lib.vel_histograms[ki_hst]
        ok = np.asarray(kobj.transform_orblib_to_observables(vh, c.settings.weight_solver_settings), dtype=np.float32)
        lib.vel_histograms[ki_hst] = None
    rel = core_aps - g0
    return np.ascontiguousarray(ok[:, rel, :].reshape(ok.shape[0], len(core_aps), -1), dtype=np.float32)


def stage_prep() -> None:
    import eta_groups as E
    from score import K, ring_stars

    MOCK_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Save pack_p1_final h0 for HST
    h0_path = MOCK_DIR / "h0_hst.npy"
    if not h0_path.exists():
        rdir = T4N / "linked_refit/resolve/fullreal_a5_lib61/orblib_000_002_ml02.35"
        h_hst = np.maximum(np.asarray(np.load(rdir / "hst_h.npy"), dtype=np.float64), 0.0)
        h_hst /= np.maximum(h_hst.sum(axis=1, keepdims=True), 1e-300)
        h0 = (1.0 - H0_FLOOR) * h_hst + H0_FLOOR / h_hst.shape[1]
        np.save(h0_path, h0)
        print(f"Saved h0_hst.npy {h0.shape}", flush=True)

    # 2. Extract 3 Grid-2 truth HST histograms
    for mk, (batch, row) in TRUTH_SPEC.items():
        tp = MOCK_DIR / f"truth_h_{mk}.npy"
        if not tp.exists():
            t0 = time.time()
            h = _contract_hst_full(batch, row)
            np.save(tp, h)
            print(f"Extracted truth_h_{mk}.npy {h.shape} in {time.time()-t0:.1f}s", flush=True)

    # 3. Extract 3 Grid-1 core orbit histogram tensors for fast scoring
    with np.load(PACK / "hst_veldist_pm_2dhist.npz") as z:
        r_ap = np.hypot(z["xbin"], z["ybin"])
    core_aps = np.flatnonzero(r_ap < E.R_CORE)
    np.save(MOCK_DIR / "core_aps.npy", core_aps)
    for mk, (batch, row) in FIT_SPEC.items():
        cp = MOCK_DIR / f"orb_core_{mk}.npy"
        if not cp.exists():
            t0 = time.time()
            oc = _extract_core_orblib(batch, row, core_aps)
            np.save(cp, oc)
            print(f"Extracted orb_core_{mk}.npy {oc.shape} in {time.time()-t0:.1f}s", flush=True)

    # 4. Draw 30 synthetic star catalogs (10 per truth) matching mock_refit.py physics
    st, members, mag, r, eta, lnm = E.star_table()
    e = ring_stars()[-1]
    fine = np.linspace(e[0], e[-1], SUB * K + 1)
    basis = CubicSpline(e, np.vstack([np.zeros(K), np.tril(np.ones((K, K)))]), bc_type="clamped")
    b = np.diff(basis(fine), axis=0)
    L_cov = np.linalg.cholesky(st["cov"] * [[1.0, -1.0], [-1.0, 1.0]])
    f_eq = E.factors(eta, lnm, np.where(r < E.R_CORE, D_TRUE, 0.0))[:, None]

    for mk in ("0", "30000", "50000"):
        h = np.maximum(np.load(MOCK_DIR / f"truth_h_{mk}.npy"), 0.0).reshape(-1, K, K)
        for idx in range(N_MOCKS):
            mp = MOCK_DIR / f"mock_{mk}_{idx:02d}.npz"
            if mp.exists():
                continue
            g = np.random.default_rng([101, int(mk), idx])
            v = np.zeros((len(r), 2), dtype=np.float64)
            for a, star_i in enumerate(members):
                if len(star_i):
                    p = np.maximum(b @ h[a] @ b.T, 0.0).ravel()
                    j = np.stack(np.unravel_index(g.choice(len(p), len(star_i), p=p / p.sum()), (SUB * K,) * 2), 1)
                    v[star_i] = fine[j] + g.random((len(star_i), 2)) * (fine[1] - fine[0])
            v *= f_eq
            z_astrom = g.standard_normal(v.shape)
            v_fit = v + np.einsum("sij,sj->si", L_cov, z_astrom)
            np.savez(mp, true=v.astype(np.float32), fit=v_fit.astype(np.float32), z_astrom=z_astrom.astype(np.float32))
            print(f"Drew mock_{mk}_{idx:02d}.npz ({len(v)} stars, rms={v.std(0).round(2)})", flush=True)


def _bvn_cdf_std(h: np.ndarray, k: np.ndarray, rho: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr, owens_t

    h = np.where(h == 0.0, 1e-12, h)
    k = np.where(k == 0.0, 1e-12, k)
    s = np.sqrt(1.0 - rho * rho)
    beta = np.where((h > 0.0) == (k > 0.0), 0.0, 0.5)
    return 0.5 * (ndtr(h) + ndtr(k)) - owens_t(h, (k - rho * h) / (h * s)) - owens_t(k, (h - rho * k) / (k * s)) - beta


def _design_matrix_2d_exact(p1: np.ndarray, p2: np.ndarray, cov: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Exact 2D cell masses matching veldist2d.precompute_design_matrix_2d without jax/numpyro."""
    from scipy.special import ndtr

    n, k = len(p1), len(edges) - 1
    out = np.empty((n, k * k), dtype=np.float64)
    sx = np.sqrt(cov[:, 0, 0])
    sy = np.sqrt(cov[:, 1, 1])
    is_diag = np.abs(cov[:, 0, 1]) <= 1e-12 * sx * sy
    if np.any(is_diag):
        i = np.flatnonzero(is_diag)
        mx = np.diff(ndtr((edges[None, :] - p1[i, None]) / sx[i, None]), axis=1)
        my = np.diff(ndtr((edges[None, :] - p2[i, None]) / sy[i, None]), axis=1)
        out[i] = (mx[:, :, None] * my[:, None, :]).reshape(len(i), k * k)
    if np.any(~is_diag):
        i = np.flatnonzero(~is_diag)
        sxi = sx[i, None, None]
        syi = sy[i, None, None]
        rho = np.clip(cov[i, 0, 1] / (sx[i] * sy[i]), -(1.0 - 1e-12), 1.0 - 1e-12)[:, None, None]
        h = (edges[None, :, None] - p1[i, None, None]) / sxi
        kk = (edges[None, None, :] - p2[i, None, None]) / syi
        cdf = _bvn_cdf_std(h, kk, rho)
        out[i] = np.diff(np.diff(cdf, axis=1), axis=2).reshape(len(i), k * k)
    return np.clip(out, 1e-30, None)


def _build_mock_cov_hst(v_fit: np.ndarray, h0: np.ndarray, out_cov: Path) -> None:
    import eta_groups as E
    from veldist import fitstat as F

    st, members, mag, _, _, _ = E.star_table()
    with np.load(PACK / "hst_veldist_pm_2dhist.npz") as z:
        half = float(z["vxrange"])
        k = int(z["PM_2dhist"].shape[1])
        base_pack = {kk: z[kk] for kk in ("xbin", "ybin", "vxrange", "vyrange", "PM_2dhist")}
    edges = np.linspace(-half, half, k + 1)
    cov_xe = st["cov"] * np.array([[1.0, -1.0], [-1.0, 1.0]])

    ap_chunks, err_chunks, csr_chunks, n_per_ap = [], [], [], []
    for a, idx in enumerate(members):
        idx185 = idx[mag[idx] < 18.5]
        v_a = np.asarray(v_fit[idx185], dtype=np.float64)
        c_a = cov_xe[idx185]
        m = _design_matrix_2d_exact(v_a[:, 0], v_a[:, 1], c_a, edges)
        on = m.sum(axis=1) >= 1e-3
        m_on = m[on]
        e_on = np.sqrt(np.diagonal(c_a, axis1=1, axis2=2))[on]
        ap_chunks.append(np.full(len(m_on), a, dtype=np.int32))
        err_chunks.append(e_on.astype(np.float32))
        csr_chunks.append(csr_matrix(m_on))
        n_per_ap.append(len(m_on))

    M_all = vstack(csr_chunks, format="csr")
    pack = dict(base_pack)
    pack["PM_lap_h0"] = h0.reshape(len(h0), k, k)
    pack["PM_star_aperture"] = np.concatenate(ap_chunks)
    pack["PM_star_indptr"] = M_all.indptr.astype(np.int64)
    pack["PM_star_cell"] = M_all.indices.astype(np.int32)
    pack["PM_star_mass"] = M_all.data.astype(np.float32)
    pack["PM_star_err"] = np.concatenate(err_chunks, axis=0)
    pack["PM_star_sharpened"] = np.array(0, dtype=bool)

    n_ap, nc = len(members), k * k
    Lt = np.empty((n_ap, nc, nc), dtype=np.float64)
    tgt = np.empty((n_ap, nc), dtype=np.float64)
    for a, (Fi, gi, y) in enumerate(F.pack_terms(pack, "PM", edges, background=HST_BACKGROUND, h0=h0)):
        Lt[a], tgt[a] = F.laplace_rows(Fi, gi, y, n_stars=n_per_ap[a])
    assert np.all(np.isfinite(Lt)) and np.all(np.isfinite(tgt))
    np.savez(out_cov, Lt=Lt, target=tgt)


def stage_solve(truth_mk: str, idx_start: int, idx_end: int, cores: int) -> None:
    import dynamite as dyn

    h0 = np.load(MOCK_DIR / "h0_hst.npy")
    # Preload the 3 Grid-1 LegacyOrbitLibrary handles once per worker
    fit_handles: dict[str, tuple[Any, Path, dict[str, Any], Table, Path]] = {}
    for fk, (batch, row) in FIT_SPEC.items():
        bdir = ROOT / batch
        cfg = dyn.config_reader.Configuration(
            str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False
        )
        m = cfg.all_models.get_model_from_row(row)
        orblib = dyn.orblib.LegacyOrbitLibrary(config=cfg, mod_dir=m.directory_noml, parset=m.parset)
        base_cfg = yaml.safe_load((bdir / "config.yaml").read_text())
        tbl_row = Table.read(bdir / "NGC5139_output/all_models.ecsv")[row : row + 1]
        fit_handles[fk] = (orblib, bdir, base_cfg, tbl_row, Path(m.directory_noml))

    wdir_out = MOCK_DIR / "weights"
    wdir_out.mkdir(parents=True, exist_ok=True)
    work_root = MOCK_DIR / f"work_{truth_mk}_{idx_start}_{idx_end}"
    work_root.mkdir(parents=True, exist_ok=True)

    for idx in range(idx_start, idx_end):
        tag = f"{truth_mk}_{idx:02d}"
        needed = [fk for fk in ("0", "30000", "50000") if not (wdir_out / f"w_{tag}_fit{fk}.npy").exists()]
        if not needed:
            print(f"Mock {tag}: all 3 fits already cached, skipping.", flush=True)
            continue

        t0 = time.time()
        with np.load(MOCK_DIR / f"mock_{tag}.npz") as mz:
            v_fit = np.asarray(mz["fit"], dtype=np.float64)
        cov_path = work_root / f"cov_hst_{tag}.npz"
        _build_mock_cov_hst(v_fit, h0, cov_path)
        print(f"Mock {tag}: built F814W<18.5 cov_hst in {time.time()-t0:.1f}s", flush=True)

        for fk in needed:
            ts = time.time()
            orblib, bdir, base_cfg, tbl_row, mod_src = fit_handles[fk]
            vdir = work_root / f"{tag}_fit{fk}"
            if vdir.exists():
                shutil.rmtree(vdir)
            out_v = vdir / "NGC5139_output"
            mod_v = out_v / "models" / mod_src.name
            ml_name = Path(str(tbl_row["directory"][0]).rstrip("/")).name
            ml_v = mod_v / ml_name
            ml_v.mkdir(parents=True, exist_ok=True)

            ma_src = bdir / "NGC5139_output/mass_aper.ecsv"
            if ma_src.exists():
                os.symlink(ma_src, out_v / "mass_aper.ecsv")
            dat_v = mod_v / "datfil"
            dat_v.mkdir(parents=True, exist_ok=True)
            for mf in (mod_src / "datfil").glob("mass_*"):
                os.symlink(mf, dat_v / mf.name)

            vc = yaml.safe_load(yaml.safe_dump(base_cfg, sort_keys=False))
            vc["io_settings"]["output_directory"] = str(out_v) + "/"
            vc["multiprocessing_settings"]["orblib_mkl_threads"] = int(cores)
            vc["multiprocessing_settings"]["total_cores"] = int(cores)
            vc["system_components"]["stars"]["kinematics"]["hst_pm"]["cov_file"] = str(cov_path)
            vcfg = vdir / "config.yaml"
            vcfg.write_text(yaml.safe_dump(vc, sort_keys=False))

            t1 = tbl_row.copy()
            t1["orblib_done"] = False
            t1["weights_done"] = False
            t1["all_done"] = False
            t1.write(out_v / "all_models.ecsv", format="ascii.ecsv", overwrite=True)

            cv = dyn.config_reader.Configuration(
                str(vcfg), reset_logging=True, user_logfile=False, reset_existing_output=False
            )
            mv = cv.all_models.get_model_from_row(0)
            mv.get_weights(orblib=orblib)
            wv = np.asarray(mv.weights, dtype=np.float64)
            if not (np.isfinite(wv).all() and wv.sum() > 0.5):
                raise RuntimeError(f"Mock {tag} fit {fk} failed: sum={wv.sum()}, kinchi2={mv.kinchi2}")
            np.save(wdir_out / f"w_{tag}_fit{fk}.npy", wv)
            shutil.rmtree(vdir, ignore_errors=True)
            print(
                f"Mock {tag} fit {fk}: kinchi2={mv.kinchi2:.1f}, nnz={(wv>0).sum()} in {time.time()-ts:.1f}s",
                flush=True,
            )
        cov_path.unlink(missing_ok=True)
    shutil.rmtree(work_root, ignore_errors=True)


def stage_score() -> None:
    import eta_groups as E
    from score import CUTS, K, d_table, ring_stars, star_lnl

    core_aps = np.load(MOCK_DIR / "core_aps.npy")
    n_ap_full = 1406
    orb_cores = {fk: np.load(MOCK_DIR / f"orb_core_{fk}.npy") for fk in ("0", "30000", "50000")}

    _, members, mag, _, _, _ = E.star_table()
    core_idx = np.concatenate([members[a][mag[members[a]] < CUTS[-1]] for a in core_aps])

    raw_d: dict[str, dict[str, dict[str, list[float]]]] = {
        "18.5_c0": {t: {"30000": [], "50000": []} for t in ("0", "30000", "50000")},
        "19.5_c0": {t: {"30000": [], "50000": []} for t in ("0", "30000", "50000")},
    }
    wdir_out = MOCK_DIR / "weights"

    for truth_mk in ("0", "30000", "50000"):
        for idx in range(N_MOCKS):
            tag = f"{truth_mk}_{idx:02d}"
            with np.load(MOCK_DIR / f"mock_{tag}.npz") as mz:
                true_v = np.asarray(mz["true"], dtype=np.float64)
                z_raw = np.asarray(mz["z_astrom"], dtype=np.float64)[core_idx]
            v, cov, ap, mg, eta, lnm, e = ring_stars(velocity=true_v)
            v = v + np.einsum("sij,sj->si", np.linalg.cholesky(cov), z_raw)

            hs = []
            for fk in ("0", "30000", "50000"):
                wv = np.load(wdir_out / f"w_{tag}_fit{fk}.npy")
                oc = orb_cores[fk]  # [n_orb, n_core, 529]
                hc = np.tensordot(wv, oc.astype(np.float64), axes=([0], [0]))  # [n_core, 529]
                h_full = np.zeros((n_ap_full, K * K), dtype=np.float64)
                h_full[core_aps] = np.maximum(hc, 0.0)
                hs.append(h_full)

            lnl = star_lnl((v, cov, ap, mg, eta, lnm, e), hs)
            for cut_val, ckey in ((18.5, "18.5_c0"), (19.5, "19.5_c0")):
                d_vals = d_table(lnl, mg < cut_val, -0.075, n_boot=2)[0]  # [0, 30000, 50000]
                raw_d[ckey][truth_mk]["30000"].append(float(d_vals[1]))
                raw_d[ckey][truth_mk]["50000"].append(float(d_vals[2]))
            print(
                f"Scored {tag}: <18.5 D=({raw_d['18.5_c0'][truth_mk]['30000'][-1]:+.1f}, "
                f"{raw_d['18.5_c0'][truth_mk]['50000'][-1]:+.1f}) | "
                f"<19.5 D=({raw_d['19.5_c0'][truth_mk]['30000'][-1]:+.1f}, "
                f"{raw_d['19.5_c0'][truth_mk]['50000'][-1]:+.1f})",
                flush=True,
            )

    # Load observed p1_grid_scores.json to bundle matched observed + matched mock calibration
    p1_scores = json.loads((ROOT / "extracted/p1_grid_scores.json").read_text())
    out: dict[str, Any] = {
        "is_placeholder": False,
        "calibration_label": "Matched p1_grid_final 4-dataset F814W<18.5 refitted mocks (N=10/truth, prior -0.075, shared noise)",
        "n_mocks": N_MOCKS,
        "cuts": {},
    }
    for ckey, lab in (("18.5_c0", "F814W < 18.5 (prior -0.075)"), ("19.5_c0", "F814W < 19.5 (prior -0.075)")):
        mocks_summary: dict[str, Any] = {}
        for mk in ("30000", "50000"):
            a0 = np.array(raw_d[ckey]["0"][mk], dtype=float)
            am = np.array(raw_d[ckey][mk][mk], dtype=float)
            mocks_summary[mk] = {
                "truth_0": [round(float(a0.mean()), 2), round(float(a0.std(ddof=1)), 2)],
                "truth_m": [round(float(am.mean()), 2), round(float(am.std(ddof=1)), 2)],
                "truth_0_vals": [round(float(x), 3) for x in a0],
                "truth_m_vals": [round(float(x), 3) for x in am],
            }
        out["cuts"][ckey] = {
            "label": lab,
            "observed_grid1": p1_scores[ckey]["grid1"],
            "observed_grid2": p1_scores[ckey]["grid2"],
            "mocks": mocks_summary,
        }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT_JSON}", flush=True)
    for ckey in ("18.5_c0", "19.5_c0"):
        print(f"=== {ckey} ===")
        for mk in ("30000", "50000"):
            ms = out["cuts"][ckey]["mocks"][mk]
            print(f"  M={mk}: truth_0={ms['truth_0']}  truth_m={ms['truth_m']}")


def main() -> None:
    cmd = sys.argv[1]
    cores = 16
    if "--cores" in sys.argv:
        cores = int(sys.argv[sys.argv.index("--cores") + 1])
    _setup_imports(cores)
    if cmd == "prep":
        stage_prep()
    elif cmd == "solve":
        stage_solve(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), cores=cores)
    elif cmd == "score":
        stage_score()
    else:
        raise SystemExit(f"Unknown command: {cmd}")


if __name__ == "__main__":
    main()
