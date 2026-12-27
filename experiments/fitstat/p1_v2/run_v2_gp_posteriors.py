#!/usr/bin/env python3
"""Full 5D Gaussian-Process Bayesian posterior engine for p1_7set_v2.

Combines ALL completed Grid-1 axisymmetric flat-core models in grid_7set_v2
(flat_g1, flat_gp_sobol, flat_gp_infill, flat_gp_basin_a, flat_gp_basin_b),
independent-seed Grid-2 replicas (flat_g2), and CMC reference (cmc_g1) on
pack_p1_7set_v2 (core-rounded 2D MGE, q_min = 0.80301, exact 2D fast-star table).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg as sla
import scipy.stats as stats
from scipy.interpolate import RegularGridInterpolator
from scipy.special import logsumexp
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

W = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
P1V2 = W / "dr4std/p1_v2"
ROOT = P1V2 / "grid_7set_v2"
PACK = P1V2 / "pack_p1_7set_v2"
OUT = P1V2 / "gp_posteriors"
R3_8_V2 = P1V2 / "extracted/r3_8_p1_v2.json"
FAST_2D_V2 = P1V2 / "extracted/fast_star_2d_table_v2.npz"
R3_10_V2 = P1V2 / "extracted/r3_10_p1_v2.json"
R3_10_FALLBACK = W / "dr4std/p1_grid_7set/extracted/r3_10_p1_7set.json"

COLS = ("m_bh", "mscale_sbh", "rscale_sbh", "ml", "q")
GP_BOX: dict[str, tuple[float, float]] = {
    "m_bh": (0.0, 5.5e4),
    "mscale_sbh": (0.60, 5.20),
    "rscale_sbh": (0.35, 1.55),
    "ml": (2.05, 2.45),
    "q": (0.485, 0.630),
}

G_KMS = 4.30091727003628e-3
PC_PER_ARCSEC = 5494.0 * np.pi / (180.0 * 3600.0)
R_TIDAL_ARCSEC = 2904.0

sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_v2_gp_infill as sel  # noqa: E402


_TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")  # noqa: B009


def _read_mge(p: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    for ln in p.read_text().splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("I"):
            continue
        parts = s.replace(",", " ").split()
        with contextlib.suppress(ValueError):
            rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
    arr = np.asarray(rows, dtype=np.float64)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def _to_unit(X: np.ndarray, *, shear: bool = False) -> np.ndarray:
    lo = np.array([GP_BOX[c][0] for c in COLS], dtype=np.float64)
    hi = np.array([GP_BOX[c][1] for c in COLS], dtype=np.float64)
    U = (np.asarray(X, dtype=np.float64) - lo) / (hi - lo)
    if shear:
        U = U.copy()
        ms = np.asarray(X, dtype=np.float64)[:, 1]
        rs = np.asarray(X, dtype=np.float64)[:, 2]
        ml = np.asarray(X, dtype=np.float64)[:, 3]
        U[:, 2] = (rs - 0.2729 * ms - 0.345) / 0.80 + 0.5
        U[:, 3] = (ml + 0.0759 * ms - 2.457) / 0.30 + 0.5
    return U


def _linlog_fwd(dy: np.ndarray, cut: float = 400.0, scale: float = 250.0) -> np.ndarray:
    return np.where(dy <= cut, dy, cut + scale * np.log1p(np.maximum(dy - cut, 0.0) / scale))


def _linlog_inv(g: np.ndarray, cut: float = 400.0, scale: float = 250.0) -> np.ndarray:
    return np.where(g <= cut, g, cut + scale * np.expm1(np.clip((g - cut) / scale, -10.0, 12.0)))


def _d_linlog_fwd(d: np.ndarray, cut: float = 50.0, scale: float = 40.0) -> np.ndarray:
    return np.where(d <= cut, d, cut + scale * np.log1p(np.maximum(d - cut, 0.0) / scale))


def _d_linlog_inv(g: np.ndarray, cut: float = 50.0, scale: float = 40.0) -> np.ndarray:
    return np.where(g <= cut, g, cut + scale * np.expm1(np.clip((g - cut) / scale, -10.0, 10.0)))


def _fit_gp(U: np.ndarray, y: np.ndarray, noise_floor: float, seed: int = 42) -> tuple[GaussianProcessRegressor, float, float]:
    ym, ys = float(np.mean(y)), float(max(np.std(y), 1e-6))
    z = (y - ym) / ys
    nf = float((noise_floor / ys) ** 2)
    kern = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(np.ones(U.shape[1]), (0.08, 25.0), nu=2.5) + WhiteKernel(
        noise_level=max(nf, 1e-5), noise_level_bounds=(max(nf * 0.25, 1e-6), 1.0)
    )
    gp = GaussianProcessRegressor(kern, n_restarts_optimizer=12, random_state=seed)
    gp.fit(U, z)
    return gp, ym, ys


def _loo_audit(
    U: np.ndarray,
    y_raw: np.ndarray,
    gp: GaussianProcessRegressor,
    ym: float,
    ys: float,
    *,
    fwd_fn: Any = None,
    inv_fn: Any = None,
    basin_mask: np.ndarray | None = None,
) -> dict[str, float]:
    y_fit = fwd_fn(y_raw) if fwd_fn is not None else y_raw
    z = (y_fit - ym) / ys
    K = gp.kernel_(U)
    K_inv = np.linalg.inv(K + 1e-10 * np.eye(len(U)))
    alpha = K_inv @ z
    diag = np.diag(K_inv)
    z_loo = z - alpha / diag
    sd_loo = np.sqrt(np.maximum(1.0 / diag, 1e-12))
    y_loo_fit = z_loo * ys + ym
    y_loo = inv_fn(y_loo_fit) if inv_fn is not None else y_loo_fit
    err = y_loo - y_raw
    z_res = (y_loo_fit - y_fit) / (sd_loo * ys)
    res: dict[str, float] = {
        "loo_rmse": round(float(np.sqrt(np.mean(err**2))), 3),
        "loo_mae": round(float(np.mean(np.abs(err))), 3),
        "loo_z_std": round(float(np.std(z_res, ddof=1)), 3),
        "loo_max_abs_err": round(float(np.max(np.abs(err))), 3),
    }
    if basin_mask is not None and int(np.sum(basin_mask)) >= 5:
        eb = err[basin_mask]
        zb = z_res[basin_mask]
        res["basin_n"] = int(np.sum(basin_mask))
        res["basin_loo_rmse"] = round(float(np.sqrt(np.mean(eb**2))), 3)
        res["basin_loo_mae"] = round(float(np.mean(np.abs(eb))), 3)
        res["basin_loo_z_std"] = round(float(np.std(zb, ddof=1)), 3)
    return res


def _sample_latent_gp(
    gp: GaussianProcessRegressor,
    U_eval: np.ndarray,
    ym: float,
    ys: float,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    k_lat = gp.kernel_.k1
    U_tr = gp.X_train_
    K_sX = k_lat(U_eval, U_tr)
    mu_z = K_sX @ gp.alpha_
    K_ss = k_lat(U_eval, U_eval)
    v = sla.cho_solve((gp.L_, True), K_sX.T)
    cov_z = K_ss - K_sX @ v
    cov_z = 0.5 * (cov_z + cov_z.T)
    evals, evecs = np.linalg.eigh(cov_z)
    evals = np.maximum(evals, 0.0)
    L_fac = evecs * np.sqrt(evals)[None, :]
    Z_std = rng.standard_normal((len(U_eval), n_draws))
    draws_z = mu_z[:, None] + L_fac @ Z_std
    return (draws_z.T * ys + ym).astype(np.float64)


def _bulk_llr_monotone_vec(
    m: np.ndarray,
    d: np.ndarray,
    m0_3: float,
    s0_3: float,
    mm_3: float,
    sm_3: float,
    m0_5: float,
    s0_5: float,
    mm_5: float,
    sm_5: float,
) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    dmu_3 = max(m0_3 - mm_3, 1.0)
    dmu_5 = max(m0_5 - mm_5, 1.0)
    td_3 = 0.5 * (s0_3**2 + sm_3**2) / (2.0 * dmu_3)
    td_5 = 0.5 * (s0_5**2 + sm_5**2) / (2.0 * dmu_5)
    mid_3 = 0.5 * (m0_3 + mm_3)

    lo = m <= 3.0e4
    mu_mid = np.empty_like(m, dtype=np.float64)
    td = np.empty_like(m, dtype=np.float64)
    if np.any(lo):
        f = np.maximum(m[lo], 0.0) / 3.0e4
        mu_mid[lo] = (f * f) * mid_3
        td[lo] = td_3
    hi = ~lo
    if np.any(hi):
        t = np.clip((m[hi] - 3.0e4) / 2.0e4, 0.0, 1.0)
        s = t * t * (3.0 - 2.0 * t)
        mu0 = (1.0 - s) * m0_3 + s * m0_5
        mum = (1.0 - s) * mm_3 + s * mm_5
        sd0 = np.maximum((1.0 - s) * s0_3 + s * s0_5, 1e-3)
        sdm = np.maximum((1.0 - s) * sm_3 + s * sm_5, 1e-3)
        mu_mid[hi] = 0.5 * (mu0 + mum)
        td[hi] = np.maximum(0.5 * (sd0**2 + sdm**2) / (2.0 * np.maximum(mu0 - mum, 1.0)), min(td_3, td_5))
    diff = d - mu_mid
    td_hi_floor = np.maximum(td, td_3)
    w_pos = 1.0 / (1.0 + np.exp(-np.clip(diff / 3.0, -30.0, 30.0)))
    td_eff = w_pos * td + (1.0 - w_pos) * td_hi_floor
    return diff / td_eff


def _build_vesc_cl_evaluator_v2() -> tuple[Any, float]:
    sys.path.insert(0, str(W / "veldist/experiments/fitstat/paper1_grid_v3"))
    from fast_star_bounds import mge_triaxial_potential_avg

    si, ss, sq = _read_mge(PACK / "mge_pot_2d_v2.ecsv")
    di, dsg, dq = _read_mge(PACK / "mge_plummer_a92_unit1e5.ecsv")
    q_min = float(np.min(sq))
    rp = np.array([1.0, R_TIDAL_ARCSEC], dtype=np.float64) * PC_PER_ARCSEC

    q_grid = np.linspace(0.46, 0.66, 25)
    dphi_stars_unit = np.array(
        [
            float(np.diff(mge_triaxial_potential_avg(rp, si, ss, sq, q_intr=float(qv), p_intr=0.998, scale_mass=1.0))[0])
            for qv in q_grid
        ],
        dtype=np.float64,
    )
    rs_grid = np.linspace(0.30, 1.65, 45)
    dphi_dark_unit = np.array(
        [
            float(
                np.diff(
                    mge_triaxial_potential_avg(
                        rp, di, dsg, dq, q_intr=0.9999, p_intr=0.99995, scale_mass=1.0, scale_r=float(rv)
                    )
                )[0]
            )
            for rv in rs_grid
        ],
        dtype=np.float64,
    )

    def _vesc2(th: np.ndarray) -> np.ndarray:
        ms = th[:, 1]
        rs = th[:, 2]
        ml = th[:, 3]
        q = th[:, 4]
        dp_s = ml * np.interp(q, q_grid, dphi_stars_unit)
        dp_d = ms * np.interp(rs, rs_grid, dphi_dark_unit)
        return np.maximum(2.0 * (dp_s + dp_d), 0.0)

    return _vesc2, q_min


def _hst_central_and_qcore_one(
    task: tuple[str, int, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[str, int, np.ndarray, float]:
    batch, row_idx, core_idx, Lt_core, tgt_core = task
    sel._setup_env(1)
    import dynamite as dyn
    from astropy.table import Table

    bdir = ROOT / batch
    c = dyn.config_reader.Configuration(
        str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    m = c.all_models.get_model_from_row(row_idx)
    w = np.asarray(Table.read(Path(m.directory) / "orbit_weights.ecsv")["weights"], dtype=np.float64)
    lib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=m.directory_noml, parset=m.parset)
    lib.n_orbs = len(w)
    stars_comp = c.system.get_unique_triaxial_visible_component()
    kins = stars_comp.kinematic_data
    ki = next(i for i, k in enumerate(kins) if str(k.name) == "hst_pm")
    kobj = kins[ki]
    all_prj = np.asarray(stars_comp.mge_lum.get_projected_masses(nocalc=True), dtype=np.float64)
    ap_off = sum(int(k.n_spatial_bins) for k in kins[:ki])
    prj_mass = all_prj[ap_off : ap_off + int(kobj.n_spatial_bins)]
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
    mh_raw = np.vstack(chunks)
    q_core = 0.0
    for k_loc, a in enumerate(core_idx):
        pm = float(prj_mass[a])
        if pm > 0.0:
            res = (mh_raw[a] / pm) @ Lt_core[k_loc].T - tgt_core[k_loc]
            q_core += float(res @ res)
    mh = np.maximum(mh_raw, 0.0)
    mh /= np.maximum(mh.sum(axis=1, keepdims=True), 1e-300)
    return batch, row_idx, mh.astype(np.float64), q_core


def _weighted_quantiles(x: np.ndarray, w: np.ndarray, qs: tuple[float, ...]) -> list[float]:
    idx = np.argsort(x)
    xs = x[idx]
    cw = np.cumsum(w[idx])
    cw /= max(float(cw[-1]), 1e-300)
    return [float(np.interp(q, cw, xs)) for q in qs]


def _summarize_samples(samples: np.ndarray, q_min: float, weights: np.ndarray | None = None) -> dict[str, Any]:
    w = np.ones(len(samples), dtype=np.float64) / len(samples) if weights is None else np.asarray(weights, float)
    w = w / np.sum(w)
    out: dict[str, Any] = {}
    for j, col in enumerate(COLS):
        x = samples[:, j]
        q025, q05, q16, q50, q84, q95, q975 = _weighted_quantiles(x, w, (0.025, 0.05, 0.16, 0.50, 0.84, 0.95, 0.975))
        mean = float(np.sum(w * x))
        std = float(np.sqrt(np.sum(w * (x - mean) ** 2)))
        out[col] = {
            "mean": round(mean, 5),
            "std": round(std, 5),
            "median": round(q50, 5),
            "lo68": round(q16, 5),
            "hi68": round(q84, 5),
            "lo95": round(q025, 5),
            "hi95": round(q975, 5),
            "p05": round(q05, 5),
            "p95": round(q95, 5),
        }
    qv = np.clip(samples[:, COLS.index("q")], 0.01, q_min - 1e-4)
    cos2_i = np.clip((q_min**2 - qv**2) / (1.0 - qv**2), 0.0, 1.0)
    inc_deg = np.degrees(np.arccos(np.sqrt(cos2_i)))
    i025, i05, i16, i50, i84, i95, i975 = _weighted_quantiles(inc_deg, w, (0.025, 0.05, 0.16, 0.50, 0.84, 0.95, 0.975))
    imean = float(np.sum(w * inc_deg))
    istd = float(np.sqrt(np.sum(w * (inc_deg - imean) ** 2)))
    out["inc_deg"] = {
        "mean": round(imean, 3),
        "std": round(istd, 3),
        "median": round(i50, 3),
        "lo68": round(i16, 3),
        "hi68": round(i84, 3),
        "lo95": round(i025, 3),
        "hi95": round(i975, 3),
        "p05": round(i05, 3),
        "p95": round(i95, 3),
    }
    return out


def _run_pocomc(
    log_like_fn: Any, n_eff: int = 512, n_act: int = 256, n_tot: int = 4096, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    import pocomc as pc

    prior = pc.Prior([stats.uniform(loc=GP_BOX[c][0], scale=GP_BOX[c][1] - GP_BOX[c][0]) for c in COLS])
    sampler = pc.Sampler(
        prior=prior,
        likelihood=log_like_fn,
        vectorize=True,
        n_effective=n_eff,
        n_active=n_act,
        random_state=seed,
    )
    sampler.run(n_total=n_tot, progress=False)
    samples, weights, logl, _ = sampler.posterior()
    w = np.asarray(weights, dtype=np.float64)
    w /= np.sum(w)
    rng = np.random.default_rng(seed + 101)
    idx = rng.choice(len(samples), size=n_tot, replace=True, p=w)
    return np.asarray(samples[idx], dtype=np.float64), np.asarray(logl[idx], dtype=np.float64)


def _kde_reflected_1d(
    samples: np.ndarray, weights: np.ndarray, grid: np.ndarray, lo: float = 0.0, hi: float = 5.5e4, bw: float = 1.6e3
) -> np.ndarray:
    s = np.asarray(samples, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-300)
    d0 = (grid[:, None] - s[None, :]) / bw
    d_lo = (grid[:, None] - (2.0 * lo - s[None, :])) / bw
    d_hi = (grid[:, None] - (2.0 * hi - s[None, :])) / bw
    y = (np.exp(-0.5 * d0 * d0) + np.exp(-0.5 * d_lo * d_lo) + np.exp(-0.5 * d_hi * d_hi)) @ w
    y = np.maximum(y, 0.0)
    area = float(_TRAPZ(y, grid))
    return y / max(area, 1e-300)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-draws", type=int, default=128)
    ap.add_argument("--n-total", type=int, default=4096)
    ap.add_argument("--t-nuis", type=float, default=35.0)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    sel._setup_env(2)
    if str(W / "pocomc_pkgs") not in sys.path:
        sys.path.insert(0, str(W / "pocomc_pkgs"))
    import score as sc

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    g1_batches = ("flat_g1", "flat_gp_sobol", "flat_gp_infill", "flat_gp_basin_a", "flat_gp_basin_b")
    g1_rows: list[dict[str, Any]] = []
    for b in g1_batches:
        rows_b = [r for r in sel.load_batch_rows(b) if r["p"] > 0.995]
        print(f"  [v2] batch {b:16s}: {len(rows_b):2d} axisymmetric models", flush=True)
        g1_rows.extend(rows_b)
    g2_rows = [r for r in sel.load_batch_rows("flat_g2") if r["p"] > 0.995]
    cmc_rows = [r for r in sel.load_batch_rows("cmc_g1") if r["label"] == "cmc_bh000_m100_ml230"]
    if not cmc_rows:
        cmc_rows = [r for r in sel.load_batch_rows("cmc_g1") if r["p"] > 0.995]
    if not g1_rows or not cmc_rows:
        msg = f"Missing models: g1={len(g1_rows)}, cmc={len(cmc_rows)}"
        raise RuntimeError(msg)
    cmc_ref = cmc_rows[0]
    print(f"[v2] GP input: {len(g1_rows)} Grid-1 flat, {len(g2_rows)} Grid-2, ref={cmc_ref['label']}", flush=True)

    with np.load(PACK / "hst_veldist_pm_2dhist.npz") as hz:
        R_hst = np.hypot(np.asarray(hz["xbin"], float), np.asarray(hz["ybin"], float))
    core_idx = np.flatnonzero(R_hst < 30.0)
    with np.load(PACK / "cov_hst.npz") as cz:
        Lt_core = np.asarray(cz["Lt"], dtype=np.float64)[core_idx]
        tgt_core = np.asarray(cz["target"], dtype=np.float64).reshape(len(R_hst), -1)[core_idx]

    cache_dir = OUT / "hst_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    qcore_path = OUT / "q_hst_core_cache.json"
    qcore_cache: dict[str, float] = json.loads(qcore_path.read_text()) if qcore_path.exists() else {}

    all_rows = [cmc_ref, *g1_rows, *g2_rows]
    tasks_all = [(r["batch"], r["row"]) for r in all_rows]
    missing = [
        (b, i, core_idx, Lt_core, tgt_core)
        for b, i in tasks_all
        if not (cache_dir / f"{b}_{i:03d}.npy").exists() or f"{b}_{i:03d}" not in qcore_cache
    ]
    if missing:
        print(f"[v2] Extracting {len(missing)} uncached central HST + Q_core...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for b, i, mh, qc in ex.map(_hst_central_and_qcore_one, missing):
                np.save(cache_dir / f"{b}_{i:03d}.npy", mh.astype(np.float32))
                qcore_cache[f"{b}_{i:03d}"] = float(qc)
        qcore_path.write_text(json.dumps(qcore_cache, indent=1) + "\n")

    hs = [np.load(cache_dir / f"{b}_{i:03d}.npy").astype(np.float64) for b, i in tasks_all]
    qcore_all = np.array([qcore_cache[f"{b}_{i:03d}"] for b, i in tasks_all], dtype=np.float64)
    stars = sc.ring_stars(raw=True)
    lnl = sc.star_lnl(stars, hs)
    d185_all, e185_all, _ = sc.d_table(lnl, stars[3] < 18.5, centre=-0.075)
    d195_all, e195_all, _ = sc.d_table(lnl, stars[3] < 19.5, centre=-0.075)
    np.savez_compressed(
        OUT / "central_hst_cache.npz", d185=d185_all, e185=e185_all, d195=d195_all, e195=e195_all, q_hst_core=qcore_all
    )

    n1 = len(g1_rows)
    d185_g1 = np.asarray(d185_all[1 : 1 + n1], dtype=np.float64)
    d195_g1 = np.asarray(d195_all[1 : 1 + n1], dtype=np.float64)
    qcore_g1 = qcore_all[1 : 1 + n1]
    d185_g2 = np.asarray(d185_all[1 + n1 :], dtype=np.float64)
    d195_g2 = np.asarray(d195_all[1 + n1 :], dtype=np.float64)
    qcore_g2 = qcore_all[1 + n1 :]

    y_qtot1 = np.array([r["kinchi2"] for r in g1_rows], dtype=np.float64)
    y_qout1 = y_qtot1 - qcore_g1
    y_qtot2 = np.array([r["kinchi2"] for r in g2_rows], dtype=np.float64)
    y_qout2 = y_qtot2 - qcore_g2

    g1_idx = {r["label"]: i for i, r in enumerate(g1_rows)}
    dq_pair, dd185_pair, dd195_pair = [], [], []
    for j, r in enumerate(g2_rows):
        if r["label"] in g1_idx:
            i = g1_idx[r["label"]]
            dq_pair.append(y_qout2[j] - y_qout1[i])
            dd185_pair.append(d185_g2[j] - d185_g1[i])
            dd195_pair.append(d195_g2[j] - d195_g1[i])
    sig_q = float(np.std(dq_pair, ddof=1) / np.sqrt(2.0)) if len(dq_pair) >= 3 else 4.0
    sig_d185 = float(np.std(dd185_pair, ddof=1) / np.sqrt(2.0)) if len(dd185_pair) >= 3 else 1.2
    sig_d195 = float(np.std(dd195_pair, ddof=1) / np.sqrt(2.0)) if len(dd195_pair) >= 3 else 1.5
    print(f"[v2] Grid-1/2 jitter ({len(dq_pair)} pairs): sig_Q_outer={sig_q:.2f}, sig_D185={sig_d185:.2f}, sig_D195={sig_d195:.2f}", flush=True)

    X1 = np.array([[r[c] for c in COLS] for r in g1_rows], dtype=np.float64)
    qout_min = float(np.min(y_qout1))
    dy_qout1 = y_qout1 - qout_min
    g_qout1 = _linlog_fwd(dy_qout1)
    basin_mask = dy_qout1 < 400.0

    best_shear = False
    best_q_pack: Any = None
    best_q_loo: dict[str, float] | None = None
    for use_shear in (False, True):
        U_try = _to_unit(X1, shear=use_shear)
        gp_try, ym_try, ys_try = _fit_gp(U_try, g_qout1, noise_floor=max(sig_q, 2.0), seed=args.seed)
        loo_try = _loo_audit(
            U_try, dy_qout1, gp_try, ym_try, ys_try, fwd_fn=_linlog_fwd, inv_fn=_linlog_inv, basin_mask=basin_mask
        )
        print(f"  [v2] Q_outer GP (shear={use_shear}): basin_loo_rmse={loo_try.get('basin_loo_rmse')}", flush=True)
        if best_q_loo is None or loo_try.get("basin_loo_rmse", 1e9) < best_q_loo.get("basin_loo_rmse", 1e9):
            best_shear = use_shear
            best_q_pack = (gp_try, ym_try, ys_try)
            best_q_loo = loo_try

    gp_q, ym_q, ys_q = best_q_pack
    U1_d = _to_unit(X1, shear=best_shear)
    gp_d185, ym_d185, ys_d185 = _fit_gp(U1_d, _d_linlog_fwd(d185_g1), noise_floor=max(sig_d185, 0.8), seed=args.seed + 1)
    gp_d195, ym_d195, ys_d195 = _fit_gp(U1_d, _d_linlog_fwd(d195_g1), noise_floor=max(sig_d195, 1.0), seed=args.seed + 2)

    loo_d185 = _loo_audit(U1_d, d185_g1, gp_d185, ym_d185, ys_d185, fwd_fn=_d_linlog_fwd, inv_fn=_d_linlog_inv, basin_mask=basin_mask)
    loo_d195 = _loo_audit(U1_d, d195_g1, gp_d195, ym_d195, ys_d195, fwd_fn=_d_linlog_fwd, inv_fn=_d_linlog_inv, basin_mask=basin_mask)

    basin_rmse_q = float(best_q_loo.get("basin_loo_rmse", best_q_loo["loo_rmse"]))
    t_outer = max(float(args.t_nuis), round(1.25 * basin_rmse_q, 1))
    print(f"[v2] Selected shear={best_shear}, basin_loo_rmse={basin_rmse_q:.2f} -> T_outer={t_outer:.1f}", flush=True)

    audit: dict[str, Any] = {
        "n_grid1": n1,
        "n_grid2": len(g2_rows),
        "q_outer_shear": best_shear,
        "q_outer_min": round(qout_min, 2),
        "t_outer": t_outer,
        "sigma_grid_Q_outer": round(sig_q, 3),
        "sigma_grid_D185": round(sig_d185, 3),
        "sigma_grid_D195": round(sig_d195, 3),
        "gp_Q_outer_loo": best_q_loo,
        "gp_D185_loo": loo_d185,
        "gp_D195_loo": loo_d195,
    }
    if g2_rows:
        X2 = np.array([[r[c] for c in COLS] for r in g2_rows], dtype=np.float64)
        U2 = _to_unit(X2, shear=best_shear)
        pq2 = _linlog_inv(gp_q.predict(U2) * ys_q + ym_q) + qout_min
        pd185_2 = _d_linlog_inv(gp_d185.predict(U2) * ys_d185 + ym_d185)
        pd195_2 = _d_linlog_inv(gp_d195.predict(U2) * ys_d195 + ym_d195)
        audit["gp_Q_outer_oos_g2_rmse"] = round(float(np.sqrt(np.mean((pq2 - y_qout2) ** 2))), 2)
        audit["gp_D185_oos_g2_rmse"] = round(float(np.sqrt(np.mean((pd185_2 - d185_g2) ** 2))), 2)
        audit["gp_D195_oos_g2_rmse"] = round(float(np.sqrt(np.mean((pd195_2 - d195_g2) ** 2))), 2)
    print("[v2] GP Audit:", json.dumps(audit, indent=2), flush=True)

    r38 = json.loads(R3_8_V2.read_text())
    r310_path = R3_10_V2 if R3_10_V2.exists() else R3_10_FALLBACK
    r310 = json.loads(r310_path.read_text())
    print(f"[v2] Using mock calibration: {r310_path.name} (n_mocks={r310.get('n_mocks')})", flush=True)
    n_mock = int(r310.get("n_mocks", 10))
    nu_mock = max(n_mock - 1, 1)
    f_cusp_cmc0 = float(r38["samples"]["AL"]["fast_cmc_full"][0])
    f_floor_cmc0 = float(r38["samples"]["AL"]["fast_cmc_floor"][0])

    vesc2_cl_fn, q_min_v2 = _build_vesc_cl_evaluator_v2()
    fz = np.load(FAST_2D_V2)
    mg_2d = np.asarray(fz["mass_grid"], dtype=np.float64)
    vg_2d = np.asarray(fz["vesc_cl_grid"], dtype=np.float64)
    interp_cusp_2d = RegularGridInterpolator((mg_2d, vg_2d), np.asarray(fz["cusp_2d"], dtype=np.float64), method="linear")
    interp_floor_2d = RegularGridInterpolator((mg_2d, vg_2d), np.asarray(fz["floor_2d"], dtype=np.float64), method="linear")

    def _fast_eval_5d(th: np.ndarray, mode: str) -> np.ndarray:
        vcl = np.sqrt(np.maximum(vesc2_cl_fn(th), 1.0))
        pts = np.column_stack([
            np.clip(th[:, 0], float(mg_2d[0]), float(mg_2d[-1])),
            np.clip(vcl, float(vg_2d[0]), float(vg_2d[-1])),
        ])
        return interp_cusp_2d(pts) if mode == "cusp" else interp_floor_2d(pts)

    def _mock_params(cut_key: str) -> tuple[float, ...]:
        mk = r310["cuts"][cut_key]["mocks"]
        return (
            float(mk["30000"]["truth_0"][0]),
            float(mk["30000"]["truth_0"][1]),
            float(mk["30000"]["truth_m"][0]),
            float(mk["30000"]["truth_m"][1]),
            float(mk["50000"]["truth_0"][0]),
            float(mk["50000"]["truth_0"][1]),
            float(mk["50000"]["truth_m"][0]),
            float(mk["50000"]["truth_m"][1]),
        )

    mp185 = _mock_params("18.5_c0")
    mp195 = _mock_params("19.5_c0")

    def _pred_qout(theta: np.ndarray) -> np.ndarray:
        U = _to_unit(np.atleast_2d(theta), shear=best_shear)
        return _linlog_inv(gp_q.predict(U) * ys_q + ym_q)

    def _pred_d(theta: np.ndarray, cut: str) -> np.ndarray:
        U = _to_unit(np.atleast_2d(theta), shear=best_shear)
        if cut == "18.5_c0":
            return _d_linlog_inv(gp_d185.predict(U) * ys_d185 + ym_d185)
        return _d_linlog_inv(gp_d195.predict(U) * ys_d195 + ym_d195)

    def _bulk_cal_ll(th: np.ndarray, cut: str, mp: tuple[float, ...]) -> np.ndarray:
        return _bulk_llr_monotone_vec(th[:, 0], _pred_d(th, cut), *mp)

    liks = {
        "global_7set_temp": lambda th: -0.5 * _pred_qout(th) / t_outer,
        "cal_bulk_185": lambda th: -0.5 * _bulk_cal_ll(th, "18.5_c0", mp185) - 0.5 * _pred_qout(th) / t_outer,
        "joint_cusp_185": lambda th: (
            -0.5 * _bulk_cal_ll(th, "18.5_c0", mp185)
            - 0.5 * _fast_eval_5d(th, "cusp")
            - 0.5 * _pred_qout(th) / t_outer
        ),
        "joint_cusp_195": lambda th: (
            -0.5 * _bulk_cal_ll(th, "19.5_c0", mp195)
            - 0.5 * _fast_eval_5d(th, "cusp")
            - 0.5 * _pred_qout(th) / t_outer
        ),
        "joint_floor_185": lambda th: (
            -0.5 * _bulk_cal_ll(th, "18.5_c0", mp185)
            - 0.5 * _fast_eval_5d(th, "floor")
            - 0.5 * _pred_qout(th) / t_outer
        ),
    }

    npz_out: dict[str, np.ndarray] = {
        "X_g1": X1,
        "kinchi2_g1": y_qtot1,
        "q_outer_g1": y_qout1,
        "q_hst_core_g1": qcore_g1,
        "d185_g1": d185_g1,
        "d195_g1": d195_g1,
        "q_min_mge": np.array(q_min_v2),
    }
    summaries: dict[str, Any] = {}
    samps_by_name: dict[str, np.ndarray] = {}
    for name, fn in liks.items():
        ts = time.perf_counter()
        samps, logl = _run_pocomc(fn, n_tot=args.n_total, seed=args.seed)
        dt = time.perf_counter() - ts
        samps_by_name[name] = samps
        npz_out[f"samples_{name}"] = samps.astype(np.float32)
        npz_out[f"logl_{name}"] = logl.astype(np.float32)
        summaries[name] = _summarize_samples(samps, q_min=q_min_v2)
        mb = summaries[name]["m_bh"]
        ms = summaries[name]["mscale_sbh"]
        ml = summaries[name]["ml"]
        inc = summaries[name]["inc_deg"]
        print(
            f"  [v2] pocoMC {name:18s}: M_BH={mb['median']/1e4:.2f} [{mb['lo68']/1e4:.2f},{mb['hi68']/1e4:.2f}] "
            f"(95% [{mb['lo95']/1e4:.2f},{mb['hi95']/1e4:.2f}]) | M_sBH={ms['median']:.2f} | "
            f"ML={ml['median']:.3f} | i={inc['median']:.1f} deg ({dt:.1f}s)",
            flush=True,
        )

    m_grid = np.linspace(0.0, 5.5e4, 221)
    rng = np.random.default_rng(args.seed + 777)
    n_ep = int(args.n_draws)
    n_sub = 1200

    def _draw_mock(mp: tuple[float, ...]) -> tuple[float, ...]:
        out_m = []
        for idx in range(0, 8, 2):
            mu_hat, s_hat = mp[idx], mp[idx + 1]
            var = nu_mock * (s_hat**2) / rng.chisquare(nu_mock)
            sd = float(np.sqrt(var))
            mu = float(rng.normal(mu_hat, sd / np.sqrt(n_mock)))
            out_m.extend([mu, sd])
        return tuple(out_m)

    mock_draws_185 = [_draw_mock(mp185) for _ in range(n_ep)]
    mock_draws_195 = [_draw_mock(mp195) for _ in range(n_ep)]

    ep_out: dict[str, np.ndarray] = {}
    ep_summaries: dict[str, Any] = {}
    ep_5d_summaries: dict[str, Any] = {}

    for key, cut, mdraws, fmode in (
        ("joint_cusp_185", "18.5_c0", mock_draws_185, "cusp"),
        ("joint_cusp_195", "19.5_c0", mock_draws_195, "cusp"),
        ("joint_floor_185", "18.5_c0", mock_draws_185, "floor"),
        ("cal_bulk_185", "18.5_c0", mock_draws_185, "none"),
    ):
        th_eval = samps_by_name[key][rng.choice(len(samps_by_name[key]), size=n_sub, replace=False)]
        ll_prop = liks[key](th_eval)
        fast_eval = np.zeros(n_sub, dtype=np.float64) if fmode == "none" else _fast_eval_5d(th_eval, fmode)

        U_eval = _to_unit(th_eval, shear=best_shear)
        q_lat = _linlog_inv(_sample_latent_gp(gp_q, U_eval, ym_q, ys_q, n_ep, rng))
        gp_d, ym_d, ys_d = (gp_d185, ym_d185, ys_d185) if cut == "18.5_c0" else (gp_d195, ym_d195, ys_d195)
        d_lat = _d_linlog_inv(_sample_latent_gp(gp_d, U_eval, ym_d, ys_d, n_ep, rng))

        pdfs_ep = np.empty((n_ep, len(m_grid)), dtype=np.float64)
        w_all = np.empty((n_ep, n_sub), dtype=np.float64)
        ess_list = []
        for k in range(n_ep):
            lb_k = _bulk_llr_monotone_vec(th_eval[:, 0], d_lat[k], *mdraws[k])
            ll_k = -0.5 * lb_k - 0.5 * fast_eval - 0.5 * q_lat[k] / t_outer
            lw = ll_k - ll_prop
            lw -= np.max(lw)
            wk = np.exp(np.clip(lw, -700.0, 0.0))
            wk /= np.sum(wk)
            w_all[k] = wk
            ess_list.append(float(1.0 / np.sum(wk * wk)))
            bw = 2.4e3 if fmode == "none" else 1.6e3
            pdfs_ep[k] = _kde_reflected_1d(th_eval[:, 0], wk, m_grid, lo=0.0, hi=5.5e4, bw=bw)

        w_marg = np.mean(w_all, axis=0)
        w_marg /= np.sum(w_marg)
        pdf_marg = np.mean(pdfs_ep, axis=0)
        area_m = float(_TRAPZ(pdf_marg, m_grid))
        pdf_marg /= area_m
        cdf = np.cumsum(0.5 * (pdf_marg[:-1] + pdf_marg[1:]) * np.diff(m_grid))
        cdf = np.concatenate([[0.0], cdf / cdf[-1]])
        q025, q16, q50, q84, q975 = [float(np.interp(q, cdf, m_grid)) for q in (0.025, 0.16, 0.50, 0.84, 0.975)]

        ep_out[f"ep5d_{key}_pdfs"] = pdfs_ep.astype(np.float32)
        ep_out[f"ep5d_{key}_pdf_marg"] = pdf_marg.astype(np.float32)
        ep_5d_summaries[key] = _summarize_samples(th_eval, q_min=q_min_v2, weights=w_marg)
        ep_summaries[key] = {
            "map_1e4": round(float(m_grid[int(np.argmax(pdf_marg))]) / 1e4, 3),
            "median_1e4": round(q50 / 1e4, 3),
            "lo68_1e4": round(q16 / 1e4, 3),
            "hi68_1e4": round(q84 / 1e4, 3),
            "lo95_1e4": round(q025 / 1e4, 3),
            "hi95_1e4": round(q975 / 1e4, 3),
            "median_ess": round(float(np.median(ess_list)), 1),
        }
        print(f"  [v2] Epistemic 5D {key:16s}: {ep_summaries[key]}", flush=True)

    prof_out: dict[str, np.ndarray] = {}
    for key, cut, mp_base, fmode in (
        ("joint_cusp_185", "18.5_c0", mp185, "cusp"),
        ("joint_cusp_195", "19.5_c0", mp195, "cusp"),
        ("joint_floor_185", "18.5_c0", mp185, "floor"),
        ("cal_bulk_185", "18.5_c0", mp185, "none"),
    ):
        n_nuis = 512
        nuis_draws = samps_by_name["global_7set_temp"][
            rng.choice(len(samps_by_name["global_7set_temp"]), size=n_nuis, replace=False), 1:
        ]
        dll_m = np.empty(len(m_grid), dtype=np.float64)
        for im, mv in enumerate(m_grid):
            th_m = np.column_stack([np.full(n_nuis, mv), nuis_draws])
            ll_bulk = _bulk_cal_ll(th_m, cut, mp_base)
            ll_fast = np.zeros(n_nuis) if fmode == "none" else _fast_eval_5d(th_m, fmode)
            dll_m[im] = -2.0 * (logsumexp(-0.5 * (ll_bulk + ll_fast)) - np.log(n_nuis))
        dll_m -= np.min(dll_m)
        prof_out[f"marg_dll_{key}"] = dll_m.astype(np.float32)

    cmc_qout = float(cmc_ref["kinchi2"] - qcore_all[0])
    cmc_ref_info = {
        "label": cmc_ref["label"],
        "kinchi2": round(float(cmc_ref["kinchi2"]), 2),
        "q_outer": round(cmc_qout, 2),
        "q_hst_core": round(float(qcore_all[0]), 2),
        "fast_cmc0_cusp": round(f_cusp_cmc0, 2),
        "fast_cmc0_floor": round(f_floor_cmc0, 2),
    }

    npz_out["m_grid"] = m_grid.astype(np.float32)
    npz_out.update(ep_out)
    npz_out.update(prof_out)
    np.savez_compressed(OUT / "gp_posteriors_v2.npz", **npz_out)

    t_outer_sens: dict[str, Any] = {}
    th_j = samps_by_name["joint_cusp_185"]
    q_j = _pred_qout(th_j)
    for tv in (25.0, 40.0, float(t_outer)):
        lw = -0.5 * q_j * (1.0 / tv - 1.0 / t_outer)
        lw -= float(np.max(lw))
        wt = np.exp(np.clip(lw, -700.0, 0.0))
        wt /= float(np.sum(wt))
        ess_t = float(1.0 / np.sum(wt * wt))
        st = _summarize_samples(th_j, q_min=q_min_v2, weights=wt)
        t_outer_sens[f"T_{tv:.1f}"] = {
            "ess": round(ess_t, 1),
            "m_bh": st["m_bh"],
            "q": st["q"],
            "inc_deg": st["inc_deg"],
            "ml": st["ml"],
            "mscale_sbh": st["mscale_sbh"],
        }

    full_summary = {
        "audit": audit,
        "q_min_mge": round(q_min_v2, 5),
        "t_outer": t_outer,
        "t_outer_sensitivity": t_outer_sens,
        "cmc_ref": cmc_ref_info,
        "pocomc_5d": summaries,
        "epistemic_5d": ep_5d_summaries,
        "epistemic_1d": ep_summaries,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (OUT / "gp_posteriors_v2_summary.json").write_text(json.dumps(full_summary, indent=2) + "\n")
    print(f"[v2] Wrote {OUT / 'gp_posteriors_v2_summary.json'} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
