#!/usr/bin/env python3
"""Active 5D GP-infill selector for p1_grid_7set (Wave 2: flat_gp_infill).

Reads all completed axisymmetric flat-core Grid-1 models (flat_g1 + flat_gp_sobol),
computes exact central R < 30" raw HST D_18.5 contrasts vs. cmc_g1, calibrates
orbit-library Monte Carlo jitter from Grid-1 vs. Grid-2 pairs, fits 5D ARD Matern-5/2
GPs to BOTH global 7-dataset kinchi2(theta) and central D_18.5(theta), and selects
16 Kriging-Believer p_GP * sigma_GP infill points:
  - 8 points targeting the global 7-dataset potential posterior basin
  - 8 points targeting the joint calibrated central-D + fast-stars A-L IMBH basin

Usage (node):
  ENV_mkl python select_7set_gp_infill.py [--n-global 8] [--n-joint 8] [--workers 8]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table
from scipy.stats.qmc import Sobol
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

W = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
ROOT = W / "dr4std/p1_grid_7set"
R3_8_JSON = W / "dr4std/p1_grid_final/extracted/r3_8_final_3dsel.json"
R3_10_JSON = W / "dr4std/p1_grid_final/extracted/r3_10_p1_final.json"

COLS = ("m_bh", "mscale_sbh", "rscale_sbh", "ml", "q")
GP_BOX: dict[str, tuple[float, float]] = {
    "m_bh": (0.0, 6.0e4),
    "mscale_sbh": (0.60, 5.20),
    "rscale_sbh": (0.35, 1.55),
    "ml": (2.05, 2.45),
    "q": (0.34, 0.54),
}


def _setup_env(cores: int = 2) -> None:
    nt = str(max(1, int(cores)))
    for k, v in {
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
    imbh_dir = W / "veldist/experiments/fitstat/imbh_diag"
    extras = [W / "dynamite-prod", W / "dynamite_analysis-prod", W / "veldist/src", imbh_dir]
    if imbh_dir.is_dir():
        extras.extend(sorted(p for p in imbh_dir.iterdir() if p.is_dir()))
    for p in extras:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def _hst_central_one(task: tuple[str, int]) -> tuple[str, int, np.ndarray]:
    """Extract normalized HST PM histograms for inner 260 apertures (covering R < 30")."""
    _setup_env(1)
    import dynamite as dyn

    batch, row_idx = task
    bdir = ROOT / batch
    c = dyn.config_reader.Configuration(
        str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    m = c.all_models.get_model_from_row(row_idx)
    w = np.asarray(Table.read(Path(m.directory) / "orbit_weights.ecsv")["weights"], dtype=np.float64)
    lib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=m.directory_noml, parset=m.parset)
    lib.n_orbs = len(w)
    kins = c.system.get_unique_triaxial_visible_component().kinematic_data
    ki = next(i for i, k in enumerate(kins) if str(k.name) == "hst_pm")
    kobj = kins[ki]
    n_ap = min(260, int(kobj.n_spatial_bins))
    chunks = []
    with lib.hold_decompressed():
        for g0 in range(0, n_ap, 64):
            g1 = min(g0 + 64, n_ap)
            lib.read_vel_histograms(kin_sets=[ki], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
            vh = lib.vel_histograms[ki]
            ok = np.asarray(kobj.transform_orblib_to_observables(vh, c.settings.weight_solver_settings), dtype=np.float32)
            flat = ok.reshape(ok.shape[0], -1)
            mf = np.zeros(flat.shape[1], dtype=np.float64)
            for o0 in range(0, ok.shape[0], 2048):
                mf += w[o0 : o0 + 2048] @ np.asarray(flat[o0 : o0 + 2048], dtype=np.float64)
            chunks.append(mf.reshape(g1 - g0, -1))
            lib.vel_histograms[ki] = None
    mh = np.maximum(np.vstack(chunks), 0.0)
    mh /= np.maximum(mh.sum(axis=1, keepdims=True), 1e-300)
    return batch, row_idx, mh.astype(np.float64)


def _load_batch_rows(batch: str) -> list[dict[str, Any]]:
    bdir = ROOT / batch
    ecsv = bdir / "NGC5139_output/all_models.ecsv"
    if not ecsv.exists():
        return []
    t = Table.read(ecsv)
    recs = json.loads((bdir / "rows.json").read_text()) if (bdir / "rows.json").exists() else []
    out = []
    for i, r in enumerate(t):
        if not bool(r["all_done"]) or not np.isfinite(float(r["kinchi2"])):
            continue
        lbl = recs[i]["label"] if i < len(recs) else f"{batch}_{i:02d}"
        out.append(
            {
                "batch": batch,
                "row": i,
                "label": lbl,
                "m_bh": float(r["m-bh"]),
                "mscale_sbh": float(r["mscale-sbh"]),
                "rscale_sbh": float(r["rscale-sbh"]),
                "ml": float(r["ml"]),
                "q": float(r["q-stars"]),
                "p": float(r["p-stars"]),
                "u": float(r["u-stars"]),
                "kinchi2": float(r["kinchi2"]),
                "directory": str(r["directory"]).strip(),
            }
        )
    return out


def _bulk_llr_unequal_var(m_vals: np.ndarray, d_vals: np.ndarray, mocks: dict[str, Any]) -> np.ndarray:
    """Strictly monotone pooled-variance calibrated Gaussian LLR: (D - mu_mid(M)) / T_D(M)."""
    m0_3, s0_3 = map(float, mocks["30000"]["truth_0"])
    mm_3, sm_3 = map(float, mocks["30000"]["truth_m"])
    m0_5, s0_5 = map(float, mocks["50000"]["truth_0"])
    mm_5, sm_5 = map(float, mocks["50000"]["truth_m"])
    td_3 = 0.5 * (s0_3**2 + sm_3**2) / (2.0 * max(m0_3 - mm_3, 1.0))
    td_5 = 0.5 * (s0_5**2 + sm_5**2) / (2.0 * max(m0_5 - mm_5, 1.0))
    mid_3 = 0.5 * (m0_3 + mm_3)
    out = np.zeros_like(m_vals, dtype=np.float64)
    for i, (m, d) in enumerate(zip(m_vals, d_vals, strict=True)):
        if m <= 3e4:
            f = max(m, 0.0) / 3e4
            mu_mid = (f * f) * mid_3
            td = td_3
        else:
            t = np.clip((m - 3e4) / 2e4, 0.0, 1.5)
            mu0 = (1.0 - t) * m0_3 + t * m0_5
            mum = (1.0 - t) * mm_3 + t * mm_5
            sd0 = max((1.0 - t) * s0_3 + t * s0_5, 1e-3)
            sdm = max((1.0 - t) * sm_3 + t * sm_5, 1e-3)
            mu_mid = 0.5 * (mu0 + mum)
            td = max(0.5 * (sd0**2 + sdm**2) / (2.0 * max(mu0 - mum, 1.0)), min(td_3, td_5) * 0.5)
        out[i] = (d - mu_mid) / td
    return out


def _to_unit(X: np.ndarray) -> np.ndarray:
    lo = np.array([GP_BOX[c][0] for c in COLS], dtype=np.float64)
    hi = np.array([GP_BOX[c][1] for c in COLS], dtype=np.float64)
    return (X - lo) / (hi - lo)


def _from_unit(U: np.ndarray) -> np.ndarray:
    lo = np.array([GP_BOX[c][0] for c in COLS], dtype=np.float64)
    hi = np.array([GP_BOX[c][1] for c in COLS], dtype=np.float64)
    return lo + U * (hi - lo)


def _fit_gp(U: np.ndarray, y: np.ndarray, noise_floor: float, seed: int = 42) -> tuple[GaussianProcessRegressor, float, float]:
    ym, ys = float(np.mean(y)), float(max(np.std(y), 1e-6))
    z = (y - ym) / ys
    nf = float((noise_floor / ys) ** 2)
    kern = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(np.ones(U.shape[1]), (0.08, 25.0), nu=2.5) + WhiteKernel(
        noise_level=max(nf, 1e-5), noise_level_bounds=(max(nf * 0.25, 1e-6), 1.0)
    )
    gp = GaussianProcessRegressor(kern, n_restarts_optimizer=8, random_state=seed)
    gp.fit(U, z)
    return gp, ym, ys


def _kb_select(
    gp: GaussianProcessRegressor,
    ys: float,
    cand_u: np.ndarray,
    log_p: np.ndarray,
    n_pick: int,
    noise_sd: float,
    existing_u: np.ndarray,
    min_dist: float = 0.045,
) -> np.ndarray:
    """Kriging-Believer p_GP * sigma_GP batch selection with minimum distance guard."""
    _, sd_z = gp.predict(cand_u, return_std=True)
    sd = sd_z * ys
    lp = log_p - np.max(log_p)
    w = np.exp(np.clip(lp, -700.0, 0.0))
    top_idx = np.argsort(w * sd)[-min(2500, len(cand_u)) :]
    C = cand_u[top_idx]
    p_c = w[top_idx]
    _, cov_z = gp.predict(C, return_cov=True)
    cov = cov_z * (ys**2)
    var = np.maximum(1e-12, np.diag(cov).copy())
    used = np.zeros(len(C), dtype=bool)
    # Exclude points too close to existing training points
    d_ex = np.min(np.linalg.norm(C[:, None, :] - existing_u[None, :, :], axis=2), axis=1)
    used |= d_ex < min_dist
    chosen = []
    for _ in range(n_pick):
        sc = np.where(used, -1.0, p_c * np.sqrt(var))
        j = int(np.argmax(sc))
        if sc[j] <= 0.0:
            break
        chosen.append(C[j])
        used[j] = True
        used |= np.linalg.norm(C - C[j], axis=1) < min_dist
        col = cov[:, j].copy()
        cov -= np.outer(col, col) / (var[j] + noise_sd**2)
        var = np.maximum(1e-12, np.diag(cov).copy())
    return np.asarray(chosen, dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-global", type=int, default=8)
    ap.add_argument("--n-joint", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()
    _setup_env(2)
    import score as sc

    # Load all completed Grid-1 flat-core axisymmetric models + cmc_g1 reference + flat_g2 for noise calibration
    g1_rows = [r for r in _load_batch_rows("flat_g1") + _load_batch_rows("flat_gp_sobol") if r["p"] > 0.995]
    g2_rows = [r for r in _load_batch_rows("flat_g2") if r["p"] > 0.995]
    cmc_rows = [r for r in _load_batch_rows("cmc_g1") if r["label"] == "cmc_bh000_m100_ml230"]
    if not cmc_rows:
        cmc_rows = [r for r in _load_batch_rows("cmc_g1") if r["p"] > 0.995]
    assert g1_rows and cmc_rows, f"Missing completed rows: g1={len(g1_rows)}, cmc={len(cmc_rows)}"
    cmc_ref = cmc_rows[0]
    print(f"Loaded {len(g1_rows)} Grid-1 flat models, {len(g2_rows)} Grid-2 models, ref={cmc_ref['label']}", flush=True)

    # Empirical Grid-1 vs Grid-2 kinchi2 noise
    g1_by_lbl = {r["label"]: r for r in g1_rows}
    diffs_q = [r["kinchi2"] - g1_by_lbl[r["label"]]["kinchi2"] for r in g2_rows if r["label"] in g1_by_lbl]
    sig_q = float(np.std(diffs_q, ddof=1) / np.sqrt(2.0)) if len(diffs_q) >= 3 else 4.0
    print(f"Empirical Grid-1/2 kinchi2 jitter: sigma_grid = {sig_q:.2f} (from {len(diffs_q)} matched pairs)", flush=True)

    # Extract central HST histograms in parallel (with per-model disk cache)
    cache_dir = ROOT / "gp_posteriors/hst_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(cmc_ref["batch"], cmc_ref["row"])] + [(r["batch"], r["row"]) for r in g1_rows]
    missing = [(b, i) for b, i in tasks if not (cache_dir / f"{b}_{i:03d}.npy").exists()]
    if missing:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for b, i, mh in ex.map(_hst_central_one, missing):
                np.save(cache_dir / f"{b}_{i:03d}.npy", mh.astype(np.float32))
    hs = [np.load(cache_dir / f"{b}_{i:03d}.npy").astype(np.float64) for b, i in tasks]
    stars = sc.ring_stars(raw=True)
    lnl = sc.star_lnl(stars, hs)
    d185, e185, _ = sc.d_table(lnl, stars[3] < 18.5, centre=-0.075)
    d_vals = np.asarray(d185[1:], dtype=np.float64)

    X = np.array([[r[c] for c in COLS] for r in g1_rows], dtype=np.float64)
    U = _to_unit(X)
    y_q = np.array([r["kinchi2"] for r in g1_rows], dtype=np.float64)

    # Log-linear transform for global kinchi2 so large outliers don't distort the GP basin
    dy_q = y_q - y_q.min()
    s0 = 800.0
    g_q = np.where(dy_q <= 1200.0, dy_q, 1200.0 + s0 * np.log1p(np.maximum(dy_q - 1200.0, 0.0) / s0))

    gp_q, ym_q, ys_q = _fit_gp(U, g_q, noise_floor=max(sig_q, 2.5), seed=args.seed)
    gp_d, ym_d, ys_d = _fit_gp(U, d_vals, noise_floor=1.2, seed=args.seed + 1)

    # Candidate pool: 32,768 Sobol points in 5D unit box
    cand_u = Sobol(d=5, scramble=True, seed=args.seed + 99).random(32768)
    cand_x = _from_unit(cand_u)
    mu_q = gp_q.predict(cand_u) * ys_q + ym_q
    mu_q_lin = np.where(mu_q <= 1200.0, mu_q, 1200.0 + s0 * np.expm1(np.clip((mu_q - 1200.0) / s0, -10, 10)))
    mu_d = gp_d.predict(cand_u) * ys_d + ym_d

    # 1. Global 7-dataset basin acquisition (tempered T=35 to span 3-sigma basin cleanly)
    log_p_global = -0.5 * (mu_q_lin - mu_q_lin.min()) / 35.0
    pick_glob = _kb_select(gp_q, ys_q, cand_u, log_p_global, args.n_global, max(sig_q, 2.5), U, min_dist=0.05)

    # 2. Joint calibrated central D + fast stars A-L + global nuisance acquisition
    r38 = json.loads(R3_8_JSON.read_text())
    r310 = json.loads(R3_10_JSON.read_text())
    mocks_185 = r310["cuts"]["18.5_c0"]["mocks"]
    mg = np.asarray(r38["mass_grid_msun"], dtype=np.float64)
    fast_flat = np.asarray(r38["samples"]["AL"]["fast_flat_full"], dtype=np.float64)
    ll_bulk_cal = _bulk_llr_unequal_var(cand_x[:, 0], mu_d, mocks_185)
    ll_fast = np.interp(cand_x[:, 0], mg, fast_flat)
    # Include tempered global potential constraint (T=120) so infill stays in the physically valid dark-halo/M/L/q ridge
    log_p_joint = -0.5 * (ll_bulk_cal + ll_fast) - 0.5 * (mu_q_lin - mu_q_lin.min()) / 120.0
    existing_all = np.vstack([U, pick_glob]) if len(pick_glob) else U
    pick_joint = _kb_select(gp_d, ys_d, cand_u, log_p_joint, args.n_joint, 1.5, existing_all, min_dist=0.05)

    picks_u = np.vstack([pick_glob, pick_joint])
    picks_x = _from_unit(picks_u)
    recs = []
    for idx, row_x in enumerate(picks_x):
        tag = f"gp_infill_g{idx:02d}" if idx < len(pick_glob) else f"gp_infill_j{idx - len(pick_glob):02d}"
        recs.append(
            {
                "label": tag,
                "params": {
                    "m-bh": round(float(row_x[0]), 1),
                    "a-bh": 0.01,
                    "mscale-sbh": round(float(row_x[1]), 4),
                    "rscale-sbh": round(float(row_x[2]), 4),
                    "c-dh": 5.0,
                    "f-dh": 1e-6,
                    "q-stars": round(float(row_x[4]), 4),
                    "p-stars": 0.998,
                    "u-stars": 0.999,
                    "a-vesc": 0.0,
                    "ml": round(float(row_x[3]), 4),
                },
            }
        )
        print(
            f"  {tag:14s}: M_BH={row_x[0]:7.0f}  ms={row_x[1]:.3f}  rs={row_x[2]:.3f}  ml={row_x[3]:.3f}  q={row_x[4]:.3f}",
            flush=True,
        )

    out_dir = ROOT / "flat_gp_infill"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "infill_rows.json").write_text(json.dumps(recs, indent=2) + "\n")
    print(f"Wrote {len(recs)} active GP-infill rows to {out_dir / 'infill_rows.json'}", flush=True)


if __name__ == "__main__":
    main()
