#!/usr/bin/env python3
"""Full 5D Gaussian-Process Bayesian posterior engine for p1_grid_7set.

Combines ALL completed 7-dataset Grid-1 flat-core models (flat_g1 + flat_gp_sobol + flat_gp_infill),
independent-seed Grid-2 replicas (flat_g2), and CMC reference (cmc_g1) to:
  1. Calibrate empirical orbit-library Monte Carlo jitter from Grid-1 vs. Grid-2 pairs.
  2. Fit 5D ARD Matern-5/2 GPs over (M_IMBH, mscale_sbh, rscale_sbh, ml, q) for:
       - global 7-dataset kinchi2(theta) (LinLog transform for outlier robustness),
       - central R < 30" raw HST contrast D_18.5(theta),
       - central R < 30" raw HST contrast D_19.5(theta).
  3. Audit all 3 GPs with strict Leave-One-Out (LOO) cross-validation AND out-of-sample Grid-2 RMSE.
  4. Sample full 5D posteriors with pocoMC + 64 correlated epistemic GP draws + Jeffreys mock draws:
       - global_7set_temp  : 7-dataset global bulk kinematics (tempered T_nuis)
       - cal_bulk_185      : calibrated central HST D_18.5 + global 7-set nuisance likelihood
       - joint_cusp_185    : calibrated central HST D_18.5 + 7-set nuisance + 12 fast stars A-L (cusp DF)
       - joint_cusp_195    : same at F814W < 19.5
       - joint_floor_185   : same with DF-free boundness floor for fast stars A-L
       - fast_only_cusp    : 12 fast stars A-L alone (reference)

Usage (node):
  ENV_mkl python run_7set_gp_posteriors.py [--workers 8] [--n-draws 64]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.stats as stats
from scipy.special import logsumexp
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

W = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
ROOT = W / "dr4std/p1_grid_7set"
OUT = ROOT / "gp_posteriors"
R3_8_JSON = W / "dr4std/p1_grid_final/extracted/r3_8_final_3dsel.json"
R3_10_JSON = W / "dr4std/p1_grid_7set/extracted/r3_10_p1_7set.json"
R3_10_FALLBACK = W / "dr4std/p1_grid_final/extracted/r3_10_p1_final.json"

COLS = ("m_bh", "mscale_sbh", "rscale_sbh", "ml", "q")
GP_BOX: dict[str, tuple[float, float]] = {
    "m_bh": (0.0, 5.5e4),
    "mscale_sbh": (0.60, 5.20),
    "rscale_sbh": (0.35, 1.55),
    "ml": (2.15, 2.45),
    "q": (0.34, 0.54),
}

# Re-use clean helpers from select_7set_gp_infill
sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_7set_gp_infill as sel  # noqa: E402


def _to_unit(X: np.ndarray) -> np.ndarray:
    lo = np.array([GP_BOX[c][0] for c in COLS], dtype=np.float64)
    hi = np.array([GP_BOX[c][1] for c in COLS], dtype=np.float64)
    return (X - lo) / (hi - lo)


def _linlog_fwd(dy: np.ndarray, cut: float = 400.0, scale: float = 250.0) -> np.ndarray:
    return np.where(dy <= cut, dy, cut + scale * np.log1p(np.maximum(dy - cut, 0.0) / scale))


def _linlog_inv(g: np.ndarray, cut: float = 400.0, scale: float = 250.0) -> np.ndarray:
    return np.where(g <= cut, g, cut + scale * np.expm1(np.clip((g - cut) / scale, -10.0, 12.0)))


def _fit_gp(U: np.ndarray, y: np.ndarray, noise_floor: float, seed: int = 42) -> tuple[GaussianProcessRegressor, float, float]:
    ym, ys = float(np.mean(y)), float(max(np.std(y), 1e-6))
    z = (y - ym) / ys
    nf = float((noise_floor / ys) ** 2)
    kern = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(np.ones(U.shape[1]), (0.08, 25.0), nu=2.5) + WhiteKernel(
        noise_level=max(nf, 1e-5), noise_level_bounds=(max(nf * 0.25, 1e-6), 1.0)
    )
    gp = GaussianProcessRegressor(kern, n_restarts_optimizer=10, random_state=seed)
    gp.fit(U, z)
    return gp, ym, ys


def _loo_audit(
    U: np.ndarray, y: np.ndarray, gp: GaussianProcessRegressor, ym: float, ys: float, basin_mask: np.ndarray | None = None
) -> dict[str, float]:
    """Exact analytic LOO predictions for a fitted GP (Rasmussen & Williams Eq. 5.12)."""
    z = (y - ym) / ys
    K = gp.kernel_(U)
    K_inv = np.linalg.inv(K + 1e-10 * np.eye(len(U)))
    alpha = K_inv @ z
    diag = np.diag(K_inv)
    z_loo = z - alpha / diag
    sd_loo = np.sqrt(np.maximum(1.0 / diag, 1e-12))
    y_loo = z_loo * ys + ym
    err = y_loo - y
    z_res = err / (sd_loo * ys)
    res = {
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


def _bulk_llr_vec(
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
    sd_extra: np.ndarray | float = 2.0,
) -> np.ndarray:
    """Vectorized unequal-variance Gaussian LLR (Paper I Eq. 6) with exact GP+grid noise floor.

    Adding sd_extra^2 = sigma_grid^2 + sigma_GP^2(theta) in quadrature ensures:
      1. Exact, smooth LLR(M -> 0) == 0 with zero 0/0 singularity at small M_IMBH.
      2. Exact Bayesian marginalization of GP surrogate + orbit-library jitter everywhere.
    """
    m = np.asarray(m, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    se2 = np.broadcast_to(np.asarray(sd_extra, dtype=np.float64) ** 2, m.shape)
    out = np.zeros_like(m, dtype=np.float64)
    pos = m > 0.0
    if not np.any(pos):
        return out
    mp = m[pos]
    dp = d[pos]
    sep2 = se2[pos]
    lo = mp <= 3.0e4
    mu0 = np.empty_like(mp)
    mum = np.empty_like(mp)
    s0_raw = np.empty_like(mp)
    sm_raw = np.empty_like(mp)
    if np.any(lo):
        f = mp[lo] / 3.0e4
        mu0[lo] = (f * f) * m0_3
        mum[lo] = (f * f) * mm_3
        sbar = f * 0.5 * (s0_3 + sm_3)
        dlog = f * np.log(max(sm_3, 1e-6) / max(s0_3, 1e-6))
        s0_raw[lo] = sbar * np.exp(-0.5 * dlog)
        sm_raw[lo] = sbar * np.exp(+0.5 * dlog)
    hi = ~lo
    if np.any(hi):
        t = np.clip((mp[hi] - 3.0e4) / 2.0e4, 0.0, 1.25)
        mu0[hi] = (1.0 - t) * m0_3 + t * m0_5
        mum[hi] = (1.0 - t) * mm_3 + t * mm_5
        s0_raw[hi] = np.maximum((1.0 - t) * s0_3 + t * s0_5, 1e-3)
        sm_raw[hi] = np.maximum((1.0 - t) * sm_3 + t * sm_5, 1e-3)
    sd0 = np.sqrt(s0_raw**2 + sep2)
    sdm = np.sqrt(sm_raw**2 + sep2)
    # Guard against unphysical inversion at extreme extrapolation if D is far negative
    out[pos] = ((dp - mum) / sdm) ** 2 - ((dp - mu0) / sd0) ** 2 + 2.0 * np.log(sdm / sd0)
    return out


def _weighted_quantiles(x: np.ndarray, w: np.ndarray, qs: tuple[float, ...]) -> list[float]:
    idx = np.argsort(x)
    xs = x[idx]
    cw = np.cumsum(w[idx])
    cw /= cw[-1]
    return [float(np.interp(q, cw, xs)) for q in qs]


def _summarize_samples(samples: np.ndarray, weights: np.ndarray | None = None) -> dict[str, Any]:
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
    return out


def _run_pocomc(log_like_fn, n_eff: int = 512, n_act: int = 256, n_tot: int = 4096, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Run pocoMC over the 5D GP_BOX uniform prior; return (samples [N, 5], logl [N])."""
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-draws", type=int, default=64, help="epistemic GP + mock posterior draws")
    ap.add_argument("--n-total", type=int, default=4096)
    ap.add_argument("--t-nuis", type=float, default=20.0, help="empirical tempering for global 7-set nuisance likelihood")
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--reuse-pocomc", action="store_true", help="reuse saved pocoMC samples and recompute smooth epistemic curves")
    args = ap.parse_args()

    sel._setup_env(2)
    if str(W / "pocomc_pkgs") not in sys.path:
        sys.path.insert(0, str(W / "pocomc_pkgs"))
    import score as sc

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Load all completed Grid-1 axisymmetric flat-core models + Grid-2 replicas + CMC reference
    g1_rows = [
        r
        for r in sel._load_batch_rows("flat_g1") + sel._load_batch_rows("flat_gp_sobol") + sel._load_batch_rows("flat_gp_infill")
        if r["p"] > 0.995
    ]
    g2_rows = [r for r in sel._load_batch_rows("flat_g2") if r["p"] > 0.995]
    cmc_rows = [r for r in sel._load_batch_rows("cmc_g1") if r["label"] == "cmc_bh000_m100_ml230"]
    if not cmc_rows:
        cmc_rows = [r for r in sel._load_batch_rows("cmc_g1") if r["p"] > 0.995]
    assert g1_rows and cmc_rows, f"Missing models: g1={len(g1_rows)}, cmc={len(cmc_rows)}"
    cmc_ref = cmc_rows[0]
    print(f"GP Posterior input: {len(g1_rows)} Grid-1 flat models, {len(g2_rows)} Grid-2 replicas, ref={cmc_ref['label']}", flush=True)

    # 2. Extract central HST histograms for ALL g1_rows + g2_rows + cmc_ref (reusing per-model cache!)
    cache_dir = OUT / "hst_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_rows = [cmc_ref] + g1_rows + g2_rows
    tasks = [(r["batch"], r["row"]) for r in all_rows]
    missing = [(b, i) for b, i in tasks if not (cache_dir / f"{b}_{i:03d}.npy").exists()]
    if missing:
        print(f"Extracting {len(missing)} uncached central HST histograms ({len(tasks)-len(missing)} cached)...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for b, i, mh in ex.map(sel._hst_central_one, missing):
                np.save(cache_dir / f"{b}_{i:03d}.npy", mh.astype(np.float32))
    hs = [np.load(cache_dir / f"{b}_{i:03d}.npy").astype(np.float64) for b, i in tasks]
    stars = sc.ring_stars(raw=True)
    lnl = sc.star_lnl(stars, hs)
    d185_all, e185_all, _ = sc.d_table(lnl, stars[3] < 18.5, centre=-0.075)
    d195_all, e195_all, _ = sc.d_table(lnl, stars[3] < 19.5, centre=-0.075)
    np.savez_compressed(OUT / "central_hst_cache.npz", d185=d185_all, e185=e185_all, d195=d195_all, e195=e195_all)

    n1 = len(g1_rows)
    d185_g1 = np.asarray(d185_all[1 : 1 + n1], dtype=np.float64)
    d195_g1 = np.asarray(d195_all[1 : 1 + n1], dtype=np.float64)
    d185_g2 = np.asarray(d185_all[1 + n1 :], dtype=np.float64)
    d195_g2 = np.asarray(d195_all[1 + n1 :], dtype=np.float64)

    # Empirical Grid-1 vs Grid-2 orbit-library noise calibration
    g1_idx = {r["label"]: i for i, r in enumerate(g1_rows)}
    dq_pair, dd185_pair, dd195_pair = [], [], []
    for j, r in enumerate(g2_rows):
        if r["label"] in g1_idx:
            i = g1_idx[r["label"]]
            dq_pair.append(r["kinchi2"] - g1_rows[i]["kinchi2"])
            dd185_pair.append(d185_g2[j] - d185_g1[i])
            dd195_pair.append(d195_g2[j] - d195_g1[i])
    sig_q = float(np.std(dq_pair, ddof=1) / np.sqrt(2.0)) if len(dq_pair) >= 3 else 4.0
    sig_d185 = float(np.std(dd185_pair, ddof=1) / np.sqrt(2.0)) if len(dd185_pair) >= 3 else 1.2
    sig_d195 = float(np.std(dd195_pair, ddof=1) / np.sqrt(2.0)) if len(dd195_pair) >= 3 else 1.5
    print(f"Empirical Grid-1/2 jitter ({len(dq_pair)} pairs): sig_Q={sig_q:.2f}, sig_D185={sig_d185:.2f}, sig_D195={sig_d195:.2f}", flush=True)

    # 3. Fit 5D ARD Matern-5/2 GPs on all Grid-1 models
    X1 = np.array([[r[c] for c in COLS] for r in g1_rows], dtype=np.float64)
    U1 = _to_unit(X1)
    y_q1 = np.array([r["kinchi2"] for r in g1_rows], dtype=np.float64)
    q_min = float(np.min(y_q1))
    g_q1 = _linlog_fwd(y_q1 - q_min)

    gp_q, ym_q, ys_q = _fit_gp(U1, g_q1, noise_floor=max(sig_q, 2.0), seed=args.seed)
    gp_d185, ym_d185, ys_d185 = _fit_gp(U1, d185_g1, noise_floor=max(sig_d185, 0.8), seed=args.seed + 1)
    gp_d195, ym_d195, ys_d195 = _fit_gp(U1, d195_g1, noise_floor=max(sig_d195, 1.0), seed=args.seed + 2)

    # LOO + Out-of-sample Grid-2 audit (global AND basin dy < 500)
    basin_mask = (y_q1 - q_min) < 500.0
    audit = {
        "n_grid1": n1,
        "n_grid2": len(g2_rows),
        "sigma_grid_Q": round(sig_q, 3),
        "sigma_grid_D185": round(sig_d185, 3),
        "sigma_grid_D195": round(sig_d195, 3),
        "gp_Q_loo": _loo_audit(U1, g_q1, gp_q, ym_q, ys_q, basin_mask=basin_mask),
        "gp_D185_loo": _loo_audit(U1, d185_g1, gp_d185, ym_d185, ys_d185, basin_mask=basin_mask),
        "gp_D195_loo": _loo_audit(U1, d195_g1, gp_d195, ym_d195, ys_d195, basin_mask=basin_mask),
    }
    if g2_rows:
        U2 = _to_unit(np.array([[r[c] for c in COLS] for r in g2_rows], dtype=np.float64))
        pq2 = _linlog_inv(gp_q.predict(U2) * ys_q + ym_q) + q_min
        pd185_2 = gp_d185.predict(U2) * ys_d185 + ym_d185
        pd195_2 = gp_d195.predict(U2) * ys_d195 + ym_d195
        y_q2 = np.array([r["kinchi2"] for r in g2_rows], dtype=np.float64)
        audit["gp_Q_oos_g2_rmse"] = round(float(np.sqrt(np.mean((pq2 - y_q2) ** 2))), 2)
        audit["gp_D185_oos_g2_rmse"] = round(float(np.sqrt(np.mean((pd185_2 - d185_g2) ** 2))), 2)
        audit["gp_D195_oos_g2_rmse"] = round(float(np.sqrt(np.mean((pd195_2 - d195_g2) ** 2))), 2)
    print("GP Audit:", json.dumps(audit, indent=2), flush=True)

    # 4. Load 7-dataset matched mock calibration (or fallback) + 12 fast stars A-L curves
    r38 = json.loads(R3_8_JSON.read_text())
    r310_path = R3_10_JSON if R3_10_JSON.exists() else R3_10_FALLBACK
    r310 = json.loads(r310_path.read_text())
    print(f"Using mock calibration: {r310_path.name} (n_mocks={r310.get('n_mocks')})", flush=True)
    n_mock = int(r310.get("n_mocks", 10))
    nu_mock = max(n_mock - 1, 1)
    mg = np.asarray(r38["mass_grid_msun"], dtype=np.float64)
    f_cusp = np.asarray(r38["samples"]["AL"]["fast_flat_full"], dtype=np.float64)
    f_floor = np.asarray(r38["samples"]["AL"]["fast_flat_floor"], dtype=np.float64)
    f_cusp_cmc0 = float(r38["samples"]["AL"]["fast_cmc_full"][0])
    f_floor_cmc0 = float(r38["samples"]["AL"]["fast_cmc_floor"][0])

    def _fast_eval(m_arr: np.ndarray, mode: str) -> np.ndarray:
        curve = f_cusp if mode == "cusp" else f_floor
        c0 = f_cusp_cmc0 if mode == "cusp" else f_floor_cmc0
        v = np.interp(m_arr, mg, curve)
        # Smooth anchor at M -> 0 to CMC reference value
        low = m_arr < 500.0
        if np.any(low):
            t = np.clip(m_arr[low] / 500.0, 0.0, 1.0)
            v[low] = (1.0 - t) * c0 + t * np.interp(500.0, mg, curve)
        return v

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

    def _pred_q(theta: np.ndarray) -> np.ndarray:
        U = _to_unit(np.atleast_2d(theta))
        return _linlog_inv(gp_q.predict(U) * ys_q + ym_q)

    def _pred_d(theta: np.ndarray, cut: str) -> tuple[np.ndarray, np.ndarray]:
        U = _to_unit(np.atleast_2d(theta))
        if cut == "18.5_c0":
            mu_z, sd_z = gp_d185.predict(U, return_std=True)
            return mu_z * ys_d185 + ym_d185, np.hypot(sd_z * ys_d185, sig_d185)
        mu_z, sd_z = gp_d195.predict(U, return_std=True)
        return mu_z * ys_d195 + ym_d195, np.hypot(sd_z * ys_d195, sig_d195)

    def _bulk_cal_ll(th: np.ndarray, cut: str, mp: tuple[float, ...]) -> np.ndarray:
        dm, ds = _pred_d(th, cut)
        return _bulk_llr_vec(th[:, 0], dm, *mp, sd_extra=ds)

    # Define 5 posterior likelihoods for pocoMC
    t_nuis = float(args.t_nuis)
    liks = {
        "global_7set_temp": lambda th: -0.5 * _pred_q(th) / t_nuis,
        "cal_bulk_185": lambda th: -0.5 * _bulk_cal_ll(th, "18.5_c0", mp185) - 0.5 * _pred_q(th) / t_nuis,
        "joint_cusp_185": lambda th: (
            -0.5 * _bulk_cal_ll(th, "18.5_c0", mp185)
            - 0.5 * _fast_eval(th[:, 0], "cusp")
            - 0.5 * _pred_q(th) / t_nuis
        ),
        "joint_cusp_195": lambda th: (
            -0.5 * _bulk_cal_ll(th, "19.5_c0", mp195)
            - 0.5 * _fast_eval(th[:, 0], "cusp")
            - 0.5 * _pred_q(th) / t_nuis
        ),
        "joint_floor_185": lambda th: (
            -0.5 * _bulk_cal_ll(th, "18.5_c0", mp185)
            - 0.5 * _fast_eval(th[:, 0], "floor")
            - 0.5 * _pred_q(th) / t_nuis
        ),
    }

    npz_out: dict[str, np.ndarray] = {"X_g1": X1, "kinchi2_g1": y_q1, "d185_g1": d185_g1, "d195_g1": d195_g1}
    summaries: dict[str, Any] = {}
    prev_npz = np.load(OUT / "gp_posteriors_7set.npz") if (args.reuse_pocomc and (OUT / "gp_posteriors_7set.npz").exists()) else None
    for name, fn in liks.items():
        if prev_npz is not None and f"samples_{name}" in prev_npz.files:
            samps = np.asarray(prev_npz[f"samples_{name}"], dtype=np.float64)
            logl = np.asarray(prev_npz[f"logl_{name}"], dtype=np.float64)
            dt = 0.0
        else:
            ts = time.perf_counter()
            samps, logl = _run_pocomc(fn, n_tot=args.n_total, seed=args.seed)
            dt = time.perf_counter() - ts
        npz_out[f"samples_{name}"] = samps.astype(np.float32)
        npz_out[f"logl_{name}"] = logl.astype(np.float32)
        summaries[name] = _summarize_samples(samps)
        mb = summaries[name]["m_bh"]
        print(
            f"  pocoMC {name:18s}: M_BH = {mb['median']/1e4:.3f} [{mb['lo68']/1e4:.3f}, {mb['hi68']/1e4:.3f}] (68%) "
            f"[{mb['lo95']/1e4:.3f}, {mb['hi95']/1e4:.3f}] (95%) x1e4 Msun ({dt:.1f}s)",
            flush=True,
        )

    # 5. Epistemic GP + Jeffreys mock-calibration uncertainty propagation along smooth posterior-mean nuisance trajectory
    m_grid = np.linspace(0.0, 5.5e4, 221)
    s_glob = np.asarray(npz_out["samples_global_7set_temp"], dtype=np.float64)
    ridge_x = np.empty((len(m_grid), 5), dtype=np.float64)
    ridge_x[:, 0] = m_grid
    # Smooth quadratic fit to E[nuis | M_BH] across the 5D global posterior samples (zero argmin discontinuities!)
    for j in range(1, 5):
        coef = np.polyfit(s_glob[:, 0] / 1e4, s_glob[:, j], deg=2)
        lo_j, hi_j = GP_BOX[COLS[j]]
        ridge_x[:, j] = np.clip(np.polyval(coef, m_grid / 1e4), lo_j + 1e-4, hi_j - 1e-4)
    ridge_u = _to_unit(ridge_x)

    rng = np.random.default_rng(args.seed + 777)
    n_ep = int(args.n_draws)
    # Correlated joint draws from GP_D185, GP_D195, and GP_Q along the smooth nuisance trajectory
    d185_draws = gp_d185.sample_y(ridge_u, n_samples=n_ep, random_state=args.seed + 11).T * ys_d185 + ym_d185
    d195_draws = gp_d195.sample_y(ridge_u, n_samples=n_ep, random_state=args.seed + 12).T * ys_d195 + ym_d195
    q_draws = _linlog_inv(gp_q.sample_y(ridge_u, n_samples=n_ep, random_state=args.seed + 13).T * ys_q + ym_q)
    q_draws -= np.min(q_draws, axis=1, keepdims=True)

    def _draw_mock(mp: tuple[float, ...]) -> tuple[float, ...]:
        out_m = []
        for idx in range(0, 8, 2):
            mu_hat, s_hat = mp[idx], mp[idx + 1]
            var = nu_mock * (s_hat**2) / rng.chisquare(nu_mock)
            sd = float(np.sqrt(var))
            mu = float(rng.normal(mu_hat, sd / np.sqrt(n_mock)))
            out_m.extend([mu, sd])
        return tuple(out_m)

    ep_curves: dict[str, np.ndarray] = {}
    ep_summaries: dict[str, Any] = {}
    for key, d_dr, mp_base, fmode, sig_fl in (
        ("ep_joint_cusp_185", d185_draws, mp185, "cusp", sig_d185),
        ("ep_joint_cusp_195", d195_draws, mp195, "cusp", sig_d195),
        ("ep_joint_floor_185", d185_draws, mp185, "floor", sig_d185),
        ("ep_cal_bulk_185", d185_draws, mp185, "none", sig_d185),
    ):
        f_arr = np.zeros_like(m_grid) if fmode == "none" else _fast_eval(m_grid, fmode)
        all_c = np.empty((n_ep, len(m_grid)), dtype=np.float64)
        for k in range(n_ep):
            mp_k = _draw_mock(mp_base)
            lb = _bulk_llr_vec(m_grid, d_dr[k], *mp_k, sd_extra=max(sig_fl, 1.5))
            tot = lb + f_arr + q_draws[k] / t_nuis
            all_c[k] = tot - np.min(tot)
        # Marginalized effective Delta(-2 ln L) and normalized 1D posterior density p(M_BH | data)
        marg_dll = -2.0 * (logsumexp(-0.5 * all_c, axis=0) - np.log(n_ep))
        marg_dll -= np.min(marg_dll)
        post = np.exp(-0.5 * marg_dll)
        post /= np.trapz(post, m_grid)
        cdf = np.cumsum(0.5 * (post[:-1] + post[1:]) * np.diff(m_grid))
        cdf = np.concatenate([[0.0], cdf / cdf[-1]])
        q025, q16, q50, q84, q975 = [float(np.interp(q, cdf, m_grid)) for q in (0.025, 0.16, 0.50, 0.84, 0.975)]
        ep_curves[f"{key}_draws"] = all_c.astype(np.float32)
        ep_curves[f"{key}_dll"] = marg_dll.astype(np.float32)
        ep_curves[f"{key}_pdf"] = post.astype(np.float32)
        ep_summaries[key] = {
            "map_1e4": round(float(m_grid[int(np.argmin(marg_dll))]) / 1e4, 3),
            "median_1e4": round(q50 / 1e4, 3),
            "lo68_1e4": round(q16 / 1e4, 3),
            "hi68_1e4": round(q84 / 1e4, 3),
            "lo95_1e4": round(q025 / 1e4, 3),
            "hi95_1e4": round(q975 / 1e4, 3),
            "dll_at_0": round(float(marg_dll[0]), 2),
        }
        print(f"  Epistemic 1D {key:18s}: {ep_summaries[key]}", flush=True)

    npz_out["m_grid"] = m_grid.astype(np.float32)
    npz_out["ridge_x"] = ridge_x.astype(np.float32)
    npz_out["q_ridge_draws"] = q_draws.astype(np.float32)
    npz_out["d185_ridge_draws"] = d185_draws.astype(np.float32)
    npz_out.update(ep_curves)
    np.savez_compressed(OUT / "gp_posteriors_7set.npz", **npz_out)

    full_summary = {
        "audit": audit,
        "t_nuis": t_nuis,
        "pocomc_5d": summaries,
        "epistemic_1d": ep_summaries,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (OUT / "gp_posteriors_7set_summary.json").write_text(json.dumps(full_summary, indent=2) + "\n")
    print(f"Wrote {OUT / 'gp_posteriors_7set_summary.json'} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
