"""Benchmark A: Synthetic Ground-Truth Suite for 2D veldist2d Core A/B Comparison.

Tests all 5 principled candidates (+ parametric Laplace ablations & anchored GMRF)
on 3 realistic 2D velocity-distribution truths (N = 430 stars, 23x23 grid, realistic
HST measurement errors 0.5-2.0 km/s):
  1. ``king_platy``       : Platykurtic King/omega-Cen-like truth (K ~ 1.70, P(v>50) = 0)
  2. ``biv_gauss``        : Pure bivariate Gaussian truth (K = 2.00, zero-regression check)
  3. ``skew_aniso_platy`` : Skewed + anisotropic + truncated two-component rotating truth

Outputs:
  experiments/fitstat/veldist2d_core_ab/bench_a_results.json
  experiments/fitstat/veldist2d_core_ab/bench_a_hists.npz
"""

from __future__ import annotations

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
from numpy.polynomial.legendre import leggauss

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from methods import (  # noqa: E402
    ParametricLaplaceSolver,
    ReusableNUTSRunner,
    distribution_moments,
    multinomial_floor,
    run_no_reg_em,
)
from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d  # noqa: E402

EM_ITERS = (0, 1, 2, 5, 10, 25, 100)
NUTS_MODELS = ("gaussian_core", "gg_core", "gh_core", "gmrf", "gmrf_anchored")
PARAM_MODELS = ("gauss_param", "gg_param", "gh_param")


# ==============================================================================
# Ground-Truth 2D Velocity Distributions (Independent of Candidate Parametrizations)
# ==============================================================================


def _density_king_platy(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Truncated King-like platykurtic truth: (1 - r^2/v_esc^2)^3.5, v_esc=50 km/s."""
    r2 = vx**2 + vy**2
    v_esc2 = 50.0**2
    return np.where(r2 < v_esc2, np.maximum(1.0 - r2 / v_esc2, 0.0) ** 3.5, 0.0)


def _density_biv_gauss(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Pure correlated bivariate Gaussian: sx=18, sy=16, rho=0.25."""
    sx, sy, rho = 18.0, 16.0, 0.25
    dx = vx / sx
    dy = vy / sy
    q = (dx**2 - 2.0 * rho * dx * dy + dy**2) / (1.0 - rho**2)
    return np.exp(-0.5 * q)


def _density_skew_aniso_platy(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Skewed, anisotropic, boxy-truncated rotating 2-component cluster truth (P(v>50)=0).

    Superposition of a warm prograde component and a broader slower counter-rotating
    component inside a shared escape boundary r < 50 km/s, with flattening along vy
    and zero match to the parametric GG or GH basis functions.
    """
    r2 = vx**2 + vy**2
    v_esc2 = 50.0**2
    trunc = np.where(r2 < v_esc2, np.maximum(1.0 - r2 / v_esc2, 0.0) ** 1.5, 0.0)
    # Component 1: sharper prograde peak shifted to +vx
    c1 = 0.62 * np.exp(-0.5 * (((vx - 8.5) / 14.5) ** 2 + (vy / 11.5) ** 2))
    # Component 2: broader retrograde wing shifted to -vx, slightly tilted
    u2 = (vx + 13.5) / 21.0
    v2 = (vy - 0.15 * (vx + 13.5)) / 15.5
    c2 = 0.38 * np.exp(-0.5 * (u2**2 + v2**2))
    return trunc * (c1 + c2)


TRUTH_FNS = {
    "king_platy": _density_king_platy,
    "biv_gauss": _density_biv_gauss,
    "skew_aniso_platy": _density_skew_aniso_platy,
}


def exact_cell_masses(density_fn, grid: dict[str, Any], n_gl: int = 8) -> np.ndarray:
    """Integrate continuous 2D density over every cell via n_gl x n_gl Gauss-Legendre."""
    nodes, weights = leggauss(n_gl)
    ex = grid["edges_x"]
    ey = grid["edges_y"]
    kx, ky = grid["shape"]
    masses = np.zeros((kx, ky), dtype=np.float64)
    for ix in range(kx):
        x_pts = 0.5 * (ex[ix] + ex[ix + 1]) + 0.5 * (ex[ix + 1] - ex[ix]) * nodes
        for iy in range(ky):
            y_pts = 0.5 * (ey[iy] + ey[iy + 1]) + 0.5 * (ey[iy + 1] - ey[iy]) * nodes
            xx, yy = np.meshgrid(x_pts, y_pts, indexing="ij")
            ww = weights[:, None] * weights[None, :]
            masses[ix, iy] = float(np.sum(ww * density_fn(xx, yy)))
    h = masses.ravel()
    return h / float(h.sum())


def sample_stars_from_density(
    density_fn,
    n_stars: int,
    rng: np.random.Generator,
    vmax: float = 68.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rejection-sample exact stars + realistic HST 2x2 measurement covariances."""
    # Find density upper bound on fine grid
    g = np.linspace(-vmax, vmax, 201)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    p_max = float(np.max(density_fn(gx, gy))) * 1.05

    pts = []
    n_have = 0
    while n_have < n_stars:
        cand = rng.uniform(-vmax, vmax, size=(max(4000, n_stars * 8), 2))
        p_val = density_fn(cand[:, 0], cand[:, 1])
        keep = rng.uniform(0.0, p_max, size=len(cand)) < p_val
        if np.any(keep):
            pts.append(cand[keep])
            n_have += int(np.sum(keep))
    v_true = np.vstack(pts)[:n_stars]

    # Realistic HST PM errors: 0.5 - 2.0 km/s, mild correlations [-0.3, 0.3]
    sx = rng.uniform(0.5, 2.0, size=n_stars)
    sy = rng.uniform(0.5, 2.0, size=n_stars)
    rho = rng.uniform(-0.3, 0.3, size=n_stars)
    cov = np.zeros((n_stars, 2, 2), dtype=np.float64)
    cov[:, 0, 0] = sx**2
    cov[:, 1, 1] = sy**2
    cov[:, 0, 1] = rho * sx * sy
    cov[:, 1, 0] = cov[:, 0, 1]

    # Draw correlated measurement noise
    z = rng.normal(size=(n_stars, 2))
    eps_x = sx * z[:, 0]
    eps_y = sy * (rho * z[:, 0] + np.sqrt(1.0 - rho**2) * z[:, 1])
    v_obs = v_true + np.column_stack([eps_x, eps_y])
    # Keep stars strictly on grid
    on_grid = (np.abs(v_obs[:, 0]) < vmax - 1e-3) & (np.abs(v_obs[:, 1]) < vmax - 1e-3)
    if not np.all(on_grid):
        # Resample rare off-grid stars to keep exact N = n_stars
        idx = np.where(~on_grid)[0]
        v_obs[idx] = np.clip(v_obs[idx], -(vmax - 0.1), vmax - 0.1)
    return v_obs[:, 0], v_obs[:, 1], cov


def eval_estimator(
    h_est: np.ndarray,
    sig_raw: np.ndarray,
    h_true: np.ndarray,
    centers_2d: np.ndarray,
    m_train: np.ndarray,
    m_test: np.ndarray,
    n_stars: int,
    h_alt_models: list[np.ndarray],
) -> dict[str, float]:
    """Evaluate comprehensive accuracy, likelihood, variance calibration, and chi2 slope."""
    h = np.maximum(np.asarray(h_est, dtype=np.float64), 0.0)
    h = h / max(float(h.sum()), 1e-30)
    sig_r = np.maximum(np.asarray(sig_raw, dtype=np.float64), 1e-30)
    sig_fl = multinomial_floor(h, sig_r, n_stars)

    mom_est = distribution_moments(h, centers_2d)
    mom_true = distribution_moments(h_true, centers_2d)

    l2_err = float(np.sqrt(np.sum((h - h_true) ** 2)))
    # Forward KL * 2N: expected excess exact -2lnL relative to truth
    mask_pos = h_true > 1e-15
    kl_2n = float(2.0 * n_stars * np.sum(h_true[mask_pos] * np.log(h_true[mask_pos] / np.maximum(h[mask_pos], 1e-30))))

    # Exact per-star -2lnL deficit on training AND independent held-out stars
    p_tr_est = np.maximum(m_train @ h, 1e-30)
    p_tr_true = np.maximum(m_train @ h_true, 1e-30)
    dnll_train = float(-2.0 * np.sum(np.log(p_tr_est) - np.log(p_tr_true)))

    p_te_est = np.maximum(m_test @ h, 1e-30)
    p_te_true = np.maximum(m_test @ h_true, 1e-30)
    # Scaled to per-N_train stars for direct comparison with kl_2n
    dnll_test = float(-2.0 * (n_stars / len(m_test)) * np.sum(np.log(p_te_est) - np.log(p_te_true)))

    # Variance calibration on active cells (h_true > 1e-4)
    act = h_true > 1e-4
    cal_raw = float(np.median(n_stars * (sig_r[act] ** 2) / h_true[act]))
    cal_fl = float(np.median(n_stars * (sig_fl[act] ** 2) / h_true[act]))
    cov68_raw = float(np.mean(np.abs(h[act] - h_true[act]) <= sig_r[act]))
    cov68_fl = float(np.mean(np.abs(h[act] - h_true[act]) <= sig_fl[act]))

    # Chi2 of truth itself (for unbiased variance check)
    chi2_true_raw = float(np.sum(((h_true - h) / sig_r) ** 2))
    chi2_true_fl = float(np.sum(((h_true - h) / sig_fl) ** 2))

    # Synthetic model-discrimination kappa & r across perturbation models (truth + 4 alts)
    all_mods = [h_true, *h_alt_models]
    nlls = np.array([-2.0 * float(np.sum(np.log(np.maximum(m_train @ hm, 1e-30)))) for hm in all_mods])
    c_raw = np.array([float(np.sum(((hm - h) / sig_r) ** 2)) for hm in all_mods])
    c_fl = np.array([float(np.sum(((hm - h) / sig_fl) ** 2)) for hm in all_mods])

    dx, dy_r, dy_f = [], [], []
    for i in range(len(all_mods)):
        for j in range(i + 1, len(all_mods)):
            dx.append(nlls[i] - nlls[j])
            dy_r.append(c_raw[i] - c_raw[j])
            dy_f.append(c_fl[i] - c_fl[j])
    dx_a, dyr_a, dyf_a = np.array(dx), np.array(dy_r), np.array(dy_f)
    denom = max(float(dx_a @ dx_a), 1e-30)
    kappa_raw = float((dx_a @ dyr_a) / denom)
    kappa_fl = float((dx_a @ dyf_a) / denom)
    r_raw = float(np.corrcoef(dx_a, dyr_a)[0, 1]) if np.std(dyr_a) > 0 else 0.0
    r_fl = float(np.corrcoef(dx_a, dyf_a)[0, 1]) if np.std(dyf_a) > 0 else 0.0

    return {
        "l2_err": l2_err,
        "kl_2n": kl_2n,
        "dnll_train": dnll_train,
        "dnll_test": dnll_test,
        "kurt": mom_est["kurt"],
        "kurt_bias": mom_est["kurt"] - mom_true["kurt"],
        "sig_1d": mom_est["sig_1d"],
        "sig_1d_bias": mom_est["sig_1d"] - mom_true["sig_1d"],
        "p50": mom_est["p_v_gt_50"],
        "p50_bias": mom_est["p_v_gt_50"] - mom_true["p_v_gt_50"],
        "cal_raw": cal_raw,
        "cal_fl": cal_fl,
        "cov68_raw": cov68_raw,
        "cov68_fl": cov68_fl,
        "chi2_true_raw": chi2_true_raw,
        "chi2_true_fl": chi2_true_fl,
        "kappa_raw": kappa_raw,
        "kappa_fl": kappa_fl,
        "r_raw": r_raw,
        "r_fl": r_fl,
    }


def _build_alt_models(truth_name: str, grid: dict[str, Any]) -> list[np.ndarray]:
    """Create 4 realistic alternative dynamical models around each truth for kappa test."""
    fn = TRUTH_FNS[truth_name]
    cx, cy = grid["centers_2d"][:, 0], grid["centers_2d"][:, 1]
    h0 = exact_cell_masses(fn, grid)
    mom = distribution_moments(h0, grid["centers_2d"])
    s0 = mom["sig_1d"]

    # Alt 1: +5% hotter truth
    alt1 = exact_cell_masses(lambda x, y: fn(x / 1.05, y / 1.05), grid)
    # Alt 2: -5% colder truth
    alt2 = exact_cell_masses(lambda x, y: fn(x / 0.95, y / 0.95), grid)
    # Alt 3: Gaussianized version (same dispersion, K = 2.0)
    alt3 = exact_cell_masses(lambda x, y: np.exp(-0.5 * ((x**2 + y**2) / (s0**2))), grid)
    # Alt 4: Mildly more platykurtic / shifted dispersion (+3% & sharper)
    alt4 = exact_cell_masses(
        lambda x, y: np.where(x**2 + y**2 < 52.0**2, np.maximum(1.0 - (x**2 + y**2) / 52.0**2, 0.0) ** 2.5, 0.0),
        grid,
    )
    del cx, cy
    return [alt1, alt2, alt3, alt4]


def _run_truth_worker(truth_name: str, n_rep: int, n_stars: int, num_warmup: int, num_samples: int) -> dict[str, Any]:
    """Run all realizations and all estimators for one ground truth (single process)."""
    t0 = time.perf_counter()
    grid = setup_grid_2d((0.0, 0.0), (136.0, 136.0), 23)
    centers_2d = grid["centers_2d"]
    fn = TRUTH_FNS[truth_name]
    h_true = exact_cell_masses(fn, grid, n_gl=8)
    true_mom = distribution_moments(h_true, centers_2d)
    h_alts = _build_alt_models(truth_name, grid)

    # Fixed held-out test set of 3,000 stars for exact predictive -2lnL
    rng_test = np.random.default_rng(9000 + abs(hash(truth_name)) % 1000)
    tx, ty, tcov = sample_stars_from_density(fn, 3000, rng_test)
    m_test = precompute_design_matrix_2d(tx, ty, tcov, grid)

    # Pre-instantiate reusable solvers (1 JIT compile per method across all n_rep!)
    n_pad = n_stars
    param_solvers = {m: ParametricLaplaceSolver(m, grid, n_pad=n_pad) for m in PARAM_MODELS}
    nuts_runners = {
        m: ReusableNUTSRunner(
            m,
            grid,
            n_pad=n_pad,
            num_warmup=num_warmup,
            num_samples=num_samples,
            target_accept_prob=0.92,
        )
        for m in NUTS_MODELS
    }

    records: dict[str, list[dict[str, float]]] = {}
    mean_hists: dict[str, list[np.ndarray]] = {}
    diag_stats: dict[str, list[dict[str, Any]]] = {m: [] for m in (*NUTS_MODELS, *PARAM_MODELS)}

    def _add(key: str, h_est: np.ndarray, sig_raw: np.ndarray, m_train: np.ndarray) -> None:
        ev = eval_estimator(h_est, sig_raw, h_true, centers_2d, m_train, m_test, n_stars, h_alts)
        records.setdefault(key, []).append(ev)
        mean_hists.setdefault(key, []).append(h_est.astype(np.float64))

    base_seed = {"king_platy": 1000, "biv_gauss": 2000, "skew_aniso_platy": 3000}[truth_name]
    for rep in range(n_rep):
        rng = np.random.default_rng(base_seed + rep * 37)
        px, py, cov = sample_stars_from_density(fn, n_stars, rng)
        m_train = precompute_design_matrix_2d(px, py, cov, grid)

        # 1. Parametric Laplace cores (also provides smooth denominator h_gg_param)
        param_out = {}
        for m in PARAM_MODELS:
            res = param_solvers[m].fit(m_train, seed=base_seed + rep * 100 + 1)
            param_out[m] = res
            _add(m, res["h_med"], res["sigma"], m_train)
            diag_stats[m].append({"elapsed_s": res["elapsed_s"], **res["scalars"]})

        h_smooth_gg = param_out["gg_param"]["h_med"]
        sig_smooth_gg = np.sqrt(np.maximum(h_smooth_gg, 1.0 / n_stars) / n_stars)

        # 2. Unregularized EM sweep (both Neyman and smooth-GG denominator!)
        em_dict = run_no_reg_em(m_train, iters=EM_ITERS)
        for it in EM_ITERS:
            h_em = em_dict[it]
            sig_ney = np.sqrt(np.maximum(h_em, 1.0 / n_stars) / n_stars)
            _add(f"em_t{it}_ney", h_em, sig_ney, m_train)
            _add(f"em_t{it}_smgg", h_em, sig_smooth_gg, m_train)

        # 3. Full NUTS models (5 candidates)
        for m in NUTS_MODELS:
            res = nuts_runners[m].fit(m_train, seed=base_seed + rep * 100 + 17)
            _add(m, res["h_med"], res["sigma"], m_train)
            _add(f"{m}_mean", res["h_mean"], res["sigma"], m_train)
            diag_stats[m].append({"n_div": res["n_div"], "elapsed_s": res["elapsed_s"], **res["scalars"]})

        print(
            f"[{truth_name}] rep {rep + 1}/{n_rep} done ({time.perf_counter() - t0:.1f}s) | "
            f"K: true={true_mom['kurt']:.3f} gauss={records['gaussian_core'][-1]['kurt']:.3f} "
            f"gg={records['gg_core'][-1]['kurt']:.3f} gh={records['gh_core'][-1]['kurt']:.3f} "
            f"gmrf={records['gmrf'][-1]['kurt']:.3f} em0={records['em_t0_ney'][-1]['kurt']:.3f}",
            flush=True,
        )

    # Aggregate mean +/- std across realizations
    summary: dict[str, dict[str, float]] = {}
    for key, lst in records.items():
        agg: dict[str, float] = {}
        for metric in lst[0]:
            vals = np.array([r[metric] for r in lst], dtype=np.float64)
            agg[f"{metric}_mean"] = float(np.mean(vals))
            agg[f"{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            agg[f"{metric}_med"] = float(np.median(vals))
        summary[key] = agg

    avg_hists = {key: np.mean(np.stack(arrs, axis=0), axis=0).astype(np.float32) for key, arrs in mean_hists.items()}
    return {
        "truth_name": truth_name,
        "true_moments": true_mom,
        "h_true": h_true.astype(np.float32),
        "summary": summary,
        "diagnostics": diag_stats,
        "avg_hists": avg_hists,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    t0 = time.perf_counter()
    n_rep = 8
    n_stars = 430
    num_warmup = 300
    num_samples = 800

    truths = ("king_platy", "biv_gauss", "skew_aniso_platy")
    results: dict[str, Any] = {}
    npz_payload: dict[str, np.ndarray] = {}

    # Run all 3 truths in parallel (3 worker processes, 1 thread each)
    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(_run_truth_worker, t, n_rep, n_stars, num_warmup, num_samples): t for t in truths}
        for fut in as_completed(futs):
            res = fut.result()
            tname = res["truth_name"]
            npz_payload[f"{tname}__h_true"] = res.pop("h_true")
            for k, arr in res.pop("avg_hists").items():
                npz_payload[f"{tname}__{k}"] = arr
            results[tname] = res

    out_json = THIS_DIR / "bench_a_results.json"
    out_npz = THIS_DIR / "bench_a_hists.npz"
    payload = {
        "meta": {
            "n_rep": n_rep,
            "n_stars": n_stars,
            "grid": "23x23 over [-68, 68] km/s",
            "num_warmup": num_warmup,
            "num_samples": num_samples,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "truths": results,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    np.savez_compressed(out_npz, **npz_payload)

    print("\n================ BENCHMARK A SUMMARY ================")
    for tname in truths:
        tm = results[tname]["true_moments"]
        print(f"\n--- {tname} (true: sig={tm['sig_1d']:.2f}, K={tm['kurt']:.3f}, P50={tm['p_v_gt_50']:.5f}) ---")
        hdr = f"{'method':16s} {'L2':>7s} {'2N*KL':>7s} {'dNLL_te':>8s} {'dK':>7s} {'dsig':>6s} {'dP50':>8s} {'cal_r':>6s} {'kap_r':>6s} {'kap_f':>6s} {'r_fl':>6s}"
        print(hdr)
        show = [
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
            "em_t100_smgg",
        ]
        for k in show:
            s = results[tname]["summary"][k]
            print(
                f"{k:16s} {s['l2_err_mean']:7.4f} {s['kl_2n_mean']:7.1f} {s['dnll_test_mean']:8.1f} "
                f"{s['kurt_bias_mean']:+7.3f} {s['sig_1d_bias_mean']:+6.2f} {s['p50_bias_mean']:+8.5f} "
                f"{s['cal_raw_mean']:6.2f} {s['kappa_raw_mean']:+6.2f} {s['kappa_fl_mean']:+6.2f} {s['r_fl_mean']:+6.3f}"
            )
    print(f"\nSaved {out_json} and {out_npz} in {payload['meta']['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
