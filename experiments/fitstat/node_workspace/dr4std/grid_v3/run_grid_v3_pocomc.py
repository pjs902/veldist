#!/usr/bin/env python3
"""Grid v3 Posterior & Evidence (ln Z) via pocoMC on the converged fixed-noise GP surrogate.

Reuses LinLogFixedNoiseGP (grid_v3_driver.py), pocoMC ($W/pocomc_pkgs), and the Option-B-complete
soft fast-star escape likelihood ($W/dynamite_analysis-prod @ 14d36ef):
  1. Fits LinLogFixedNoiseGP (linear M_BH + non-degenerate geometric viewing-angle features) to
     completed Grid v3 models with measured sigma_mc.
  2. Runs vectorized pocoMC on the GP mean log-likelihood:
       ln L(theta) = -0.5 * (f_GP(theta) - y_min) / kappa  [+ ln P_bound(theta) if --escape-soft]
     respecting exact triaxial deprojection feasibility, producing posterior samples, quantiles,
     isotropic viewing-angle prior reweighted quantiles, and Bayesian evidence (both relative and
     absolute logZ with MC + GP epistemic errors and feasible prior-volume correction).
  3. Draws K (default 64) joint GP posterior function realisations over a deduplicated subsample
     of the pocoMC cloud (using exact eigh-floored sampling, normalised before averaging) to
     quantify GP interpolation error vs posterior width (< 10% convergence gate) and epistemic
     uncertainty on logZ.

Usage (on node, via launch.sh):
  PYTHONPATH=$W/dynamite-prod:$W/dynamite_analysis-prod:$W/pocomc_pkgs:$W/dr4std/grid_v3 \
    ENV_mkl/bin/python -u run_grid_v3_pocomc.py --config config_draft.yaml \
    --sigma-mc <SIGMA_MC> --kappa <KAPPA> --out-dir $W/dr4std/grid_v3/pocomc_kin
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

os.environ["OMP_PROC_BIND"] = "false"
os.environ.setdefault("GOMP_SPINCOUNT", "0")

import numpy as np
import scipy.stats as stats
from astropy.table import Table
from scipy.special import logsumexp

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
for _p in (W / "pocomc_pkgs", W / "dynamite_analysis-prod", W / "dynamite-prod", Path(__file__).resolve().parent):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if TYPE_CHECKING:
    from grid_v3_driver import LinLogFixedNoiseGP, ParAdapter


def _weighted_quantiles(vals: np.ndarray, weights: np.ndarray, qs=(0.16, 0.50, 0.84)) -> list[float]:
    o = np.argsort(vals)
    c = np.cumsum(weights[o]) / np.sum(weights)
    return [float(np.interp(q, c, vals[o])) for q in qs]


def _pqu_to_angles_rad(
    q: np.ndarray, p: np.ndarray, u: np.ndarray, qobs: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized triaxial (q, p, u) -> viewing angles (theta, phi, psi) in radians."""
    o2 = qobs * qobs
    q2, p2, u2 = q * q, p * p, u * u
    w1 = np.clip((u2 - q2) * (o2 * u2 - q2) / np.maximum((1.0 - q2) * (p2 - q2), 1e-18), 0.0, 1.0)
    w2 = np.maximum(
        (u2 - p2) * (p2 - o2 * u2) * (1.0 - q2) / np.maximum((1.0 - u2) * (1.0 - o2 * u2) * (p2 - q2), 1e-18),
        0.0,
    )
    inv_w3 = np.maximum(
        (1.0 - u2) * (u2 - p2) * (o2 * u2 - q2) / np.maximum((1.0 - o2 * u2) * (p2 - o2 * u2) * (u2 - q2), 1e-18),
        0.0,
    )
    theta = np.arccos(np.sqrt(w1))
    phi = np.arctan(np.sqrt(w2))
    psi = 0.5 * np.pi + np.arctan(np.sqrt(inv_w3))
    return theta, phi, psi


def _isotropic_angle_weights(adapter: ParAdapter, samples: np.ndarray, base_w: np.ndarray) -> np.ndarray | None:
    """Reweight uniform-(q,p,u) samples to an isotropic viewing-angle prior sin(theta) dtheta dphi dpsi.

    Uses the exact closed-form triaxial viewing-angle Jacobian identity:
        sin(theta) * |det d(theta, phi, psi) / d(q, p, u)|
        = |det d(-cos theta, phi, psi) / d(q, p, u)|
        = 2 * q * p / (u * (1 - q**2) * (1 - p**2) * (p**2 - q**2)),
    which is exact to machine precision everywhere in the feasible triaxial domain including
    all u-boundaries (u -> p, u -> 1, u -> q/qobs, u -> p/qobs) and avoids the catastrophic
    finite-difference cancellation near the prolate (q -> p) and oblate (p -> 1) limits.
    """
    if len(adapter.qpu_idx) != 3 or len(samples) == 0:
        return None
    iq, ip, iu = adapter.qpu_idx["q"], adapter.qpu_idx["p"], adapter.qpu_idx["u"]
    q = np.asarray(samples[:, iq], dtype=np.float64)
    p = np.asarray(samples[:, ip], dtype=np.float64)
    u = np.asarray(samples[:, iu], dtype=np.float64)
    q2, p2 = q * q, p * p
    u_min = np.maximum(p, q / adapter.qobs)
    u_max = np.minimum(p / adapter.qobs, 1.0)
    valid = (q > 0.0) & (q < p) & (p < 1.0) & (u > 0.0) & (u >= u_min - 1e-12) & (u <= u_max + 1e-12)
    denom = u * (1.0 - q2) * (1.0 - p2) * (p2 - q2)
    safe = valid & (denom > 0.0)
    factor = np.zeros_like(q)
    factor[safe] = (2.0 * q[safe] * p[safe]) / denom[safe]
    finite = np.isfinite(factor) & (factor > 0.0)
    if not np.any(finite):
        return None
    factor = np.where(finite, factor, 0.0)
    w_iso = np.asarray(base_w, dtype=np.float64) * factor
    s = float(np.sum(w_iso))
    return w_iso / s if (s > 0.0 and np.isfinite(s)) else None


def build_escape_fn(
    config,
    adapter: ParAdapter,
    fast_stars_path: Path,
    r_t_arcsec: float,
    *,
    fast_stars_dist_kpc: float = 5.43,
    escape_2d_only: bool = False,
    bh_offset_arcsec: tuple[float, float] = (0.0, 0.0),
):
    """Build soft log P_bound(theta) evaluator with exact distance scaling, tidal cutoff, and BH offset.

    Avoids the EscapeFeasibility.setup(config) crash when config_draft.yaml's default parset
    is not present in all_models.ecsv (Sobol Wave 1) by temporarily aligning parspace to row 0.
    """
    import torch  # noqa: PLC0415
    from dynamite_analysis.escape import load_fast_stars  # noqa: PLC0415
    from dynamite_analysis.escape_feasibility import EscapeFeasibility  # noqa: PLC0415

    stars = dict(load_fast_stars(str(fast_stars_path)))
    d_model_kpc = float(config.system.distMPc) * 1000.0
    dist_scale = d_model_kpc / float(fast_stars_dist_kpc)
    stars["v2d"] = np.asarray(stars["v2d"], dtype=float) * dist_scale
    stars["v2d_err"] = np.asarray(stars["v2d_err"], dtype=float) * dist_scale
    if escape_2d_only:
        stars.pop("vlos", None)
        stars.pop("vlos_err", None)
    dx_bh, dy_bh = float(bh_offset_arcsec[0]), float(bh_offset_arcsec[1])
    imbh_offset = (dx_bh, dy_bh) if (dx_bh != 0.0 or dy_bh != 0.0) else None

    ef = EscapeFeasibility(fast_stars=stars, imbh_offset=imbh_offset)

    # Align parspace temporarily to a completed row so EscapeFeasibility.setup(config) never crashes
    tbl = config.all_models.table
    done_idx = np.where(np.asarray(tbl["all_done"], bool))[0]
    if len(done_idx) == 0:
        msg = "No completed rows in all_models.ecsv for EscapeFeasibility.setup"
        raise RuntimeError(msg)
    row0 = tbl[int(done_idx[0])]
    orig_vals = [p.par_value for p in config.parspace]
    try:
        for p in config.parspace:
            if p.name in tbl.colnames:
                p.par_value = float(row0[p.name])
        ef.setup(config)
    finally:
        for p, v in zip(config.parspace, orig_vals, strict=True):
            p.par_value = v

    for inf_dir in (W / "dr4std/inference", Path(__file__).resolve().parent.parent / "inference"):
        if inf_dir.is_dir() and str(inf_dir) not in sys.path:
            sys.path.insert(0, str(inf_dir))
    prev_threads = torch.get_num_threads()
    try:
        import active_gp_inference_v2 as ag2  # noqa: PLC0415
    finally:
        if torch.get_num_threads() != prev_threads:
            torch.set_num_threads(prev_threads)

    wrapped = ag2._TidalEscapeWrapper(ef, config, r_t_arcsec=r_t_arcsec)  # noqa: SLF001

    def log_p_bound(theta_batch: np.ndarray) -> np.ndarray:
        theta_2d = np.atleast_2d(np.asarray(theta_batch, dtype=np.float64))
        phys = adapter.raw_to_phys(theta_2d)
        phys_dict = {name: torch.tensor(phys[:, j], dtype=torch.double) for j, name in enumerate(adapter.names)}
        with torch.no_grad():
            return wrapped.log_p_torch(phys_dict).cpu().numpy().ravel()

    return log_p_bound


def _estimate_feasible_volume_frac(adapter: ParAdapter, n_mc: int = 200_000, seed: int = 12345) -> float:
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, size=(n_mc, adapter.dim))
    if not adapter.qpu_idx:
        return 1.0
    raw = adapter.unit_to_raw(u)
    q = raw[:, adapter.qpu_idx["q"]]
    p = raw[:, adapter.qpu_idx["p"]]
    uu = raw[:, adapter.qpu_idx["u"]]
    tri = (q <= p) & (uu >= np.maximum(q / adapter.qobs, p)) & (uu <= np.minimum(p / adapter.qobs, 1.0))
    return float(np.mean(tri))


def _sample_mvn_eigh(mu: np.ndarray, cov: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Numerically bullet-proof MVN sampling via symmetric eigendecomposition with relative floor."""
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    floor = max(1e-8, 1e-10 * float(np.max(eigvals)))
    sqrt_e = np.sqrt(np.maximum(eigvals, floor))
    z = rng.standard_normal((n_draws, len(mu)))
    return mu[None, :] + (z * sqrt_e[None, :]) @ eigvecs.T


def _epistemic_width_frac(sub_vals: np.ndarray, w0: np.ndarray, w_marg: np.ndarray) -> float:
    """Paired (common-random-numbers) GP epistemic width fraction on the same subsample.

    Compares the marginalised half-width under ``w_marg`` against the unperturbed subsample
    half-width under ``w0`` so multinomial resampling noise cancels identically when GP
    variance is zero.
    """
    s_sub0 = _weighted_quantiles(sub_vals, w0)
    s_marg = _weighted_quantiles(sub_vals, w_marg)
    hw_sub0 = max(0.5 * (s_sub0[2] - s_sub0[0]), 1e-12)
    hw_marg = 0.5 * (s_marg[2] - s_marg[0])
    return float(np.sqrt(max(0.0, hw_marg**2 - hw_sub0**2)) / hw_marg) if hw_marg > 0.0 else 0.0


def _epistemic_marginalise(
    gp: LinLogFixedNoiseGP,
    adapter: ParAdapter,
    samples: np.ndarray,
    weights: np.ndarray,
    kappa: float,
    n_gp_draws: int,
    rng: np.random.Generator,
    max_sub: int = 1024,
) -> dict:
    """Joint GP posterior function-draw marginalisation via unbiased with-replacement resampling.

    Draws ``n_sub`` indices with replacement from ``weights`` and deduplicates drawn particle
    coordinates so ``cov_g`` stays strictly full-rank (even if ``samples`` contains duplicate
    rows) while every GP draw is weighted by ``w0 = counts / n_sub``.
    """
    samples_arr = np.asarray(samples, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if samples_arr.ndim != 2 or len(samples_arr) == 0 or len(w) != len(samples_arr):
        msg = "samples must be a non-empty 2D array matching weights length"
        raise ValueError(msg)
    if not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        msg = "weights must be finite, non-negative, and have positive total weight"
        raise ValueError(msg)
    if float(kappa) <= 0.0 or int(n_gp_draws) < 1 or int(max_sub) < 1:
        msg = "kappa must be positive and n_gp_draws, max_sub must be >= 1"
        raise ValueError(msg)
    w = w / float(np.sum(w))
    n_sub = int(max_sub)
    idx_sub = rng.choice(len(samples_arr), size=n_sub, replace=True, p=w)
    sub_theta, counts = np.unique(samples_arr[idx_sub], axis=0, return_counts=True)
    w0 = counts.astype(np.float64) / float(n_sub)

    span = adapter.hi - adapter.lo
    sub_u = np.clip((sub_theta - adapter.lo) / span, 0.0, 1.0)
    mu_g, cov_g = gp.predict_g(adapter.to_gp_features(sub_u), full_cov=True)
    g_draws = _sample_mvn_eigh(mu_g, cov_g, int(n_gp_draws), rng)
    dy_draws = gp.inv(g_draws)
    dy_mean = gp.inv(mu_g)

    # Importance weight ratio per GP draw weighted by w0 (unshifted for exact epistemic logZ variance)
    log_r = -0.5 * (dy_draws - dy_mean[None, :]) / float(kappa)
    log_r_w = log_r + np.log(w0)[None, :]
    dlogz_draws = logsumexp(log_r_w, axis=1)
    logz_epistemic_sd = float(np.std(dlogz_draws, ddof=1)) if len(dlogz_draws) > 1 else 0.0

    log_r_norm = log_r_w - log_r_w.max(axis=1, keepdims=True)
    w_draws = np.exp(log_r_norm)
    w_draws /= w_draws.sum(axis=1, keepdims=True)
    ess_draws = 1.0 / np.sum(w_draws**2, axis=1)
    w_marg = w_draws.mean(axis=0)
    mean_sd_g = float(np.sum(w0 * np.sqrt(np.maximum(np.diag(cov_g), 0.0))))

    return {
        "sub_theta": sub_theta,
        "w0": w0,
        "w_marg": w_marg,
        "ess_draws": ess_draws,
        "dlogz_draws": dlogz_draws,
        "logz_epistemic_sd": logz_epistemic_sd,
        "n_sub": n_sub,
        "n_unique": int(len(sub_theta)),
        "mean_sd_g": mean_sd_g,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="pocoMC posterior & evidence on converged Grid v3 GP.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--table", type=Path, default=None, help="Defaults to config all_models.ecsv.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sigma-mc", type=float, required=True, help="Measured basin sigma_mc [chi2 units].")
    ap.add_argument("--kappa", type=float, required=True, help="Calibrated likelihood scale kappa.")
    ap.add_argument("--basin-cut", type=float, default=2500.0, help="Linlog warp knee matching grid_v3_driver.py.")
    ap.add_argument("--escape-soft", action="store_true", help="Include soft fast-star log P_bound (not /kappa).")
    ap.add_argument("--escape-2d-only", action="store_true", help="Ignore NIRSpec vlos and score 2D speeds only.")
    ap.add_argument(
        "--fast-stars",
        type=Path,
        default=Path(
            "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inference/fast_stars_goold26.ecsv"
        ),
    )
    ap.add_argument(
        "--fast-stars-dist-kpc", type=float, default=5.43, help="Distance assumed in fast_stars table [kpc]."
    )
    ap.add_argument("--tidal-radius-arcsec", type=float, default=2904.0, help="Tidal truncation radius r_t [arcsec].")
    ap.add_argument(
        "--bh-offset-arcsec",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        metavar=("DX", "DY"),
        help="IMBH center offset (dx_E, dy_N) from AvdM10 [arcsec] (Goold+26 min-mass = -0.372 +0.408).",
    )
    ap.add_argument("--n-effective", type=int, default=512)
    ap.add_argument("--n-active", type=int, default=256)
    ap.add_argument("--n-total", type=int, default=4096)
    ap.add_argument("--n-gp-draws", type=int, default=64)
    ap.add_argument(
        "--fix-rscale",
        type=float,
        default=None,
        help="Optional fixed physical rscale-sbh value (e.g. 1.0); samples the remaining 6D subspace.",
    )
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    import dynamite as dyn  # noqa: PLC0415

    os.environ["OMP_PROC_BIND"] = "false"
    os.environ["GOMP_SPINCOUNT"] = "0"
    from grid_v3_driver import LinLogFixedNoiseGP, ParAdapter  # noqa: PLC0415
    import pocomc as pc  # noqa: PLC0415

    t0 = time.perf_counter()
    cfg = dyn.config_reader.Configuration(str(args.config), reset_logging=False, reset_existing_output=False)
    adapter = ParAdapter(cfg)
    tbl = cfg.all_models.table if args.table is None else Table.read(args.table)
    X_tr, y_tr = adapter.table_to_xy(tbl)
    if len(y_tr) < 20:
        sys.exit(f"Too few completed models ({len(y_tr)})")

    gp = LinLogFixedNoiseGP(sigma_mc=args.sigma_mc, basin_cut=args.basin_cut)
    gp.fit(adapter.to_gp_features(X_tr), y_tr)
    escape_fn = (
        build_escape_fn(
            cfg,
            adapter,
            args.fast_stars,
            args.tidal_radius_arcsec,
            fast_stars_dist_kpc=args.fast_stars_dist_kpc,
            escape_2d_only=args.escape_2d_only,
            bh_offset_arcsec=tuple(args.bh_offset_arcsec),
        )
        if args.escape_soft
        else None
    )

    span = adapter.hi - adapter.lo
    if args.fix_rscale is not None:
        j_rs = adapter.names.index("rscale-sbh")
        rs_raw = float(np.log10(args.fix_rscale)) if adapter.log_mask[j_rs] else float(args.fix_rscale)
        free_idx = [j for j in range(adapter.dim) if j != j_rs]

        def _expand_theta(theta_free: np.ndarray) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(theta_free, dtype=np.float64))
            full = np.empty((len(arr), adapter.dim), dtype=np.float64)
            full[:, free_idx] = arr
            full[:, j_rs] = rs_raw
            return full
    else:
        j_rs = -1
        free_idx = list(range(adapter.dim))

        def _expand_theta(theta_free: np.ndarray) -> np.ndarray:
            return np.atleast_2d(np.asarray(theta_free, dtype=np.float64))

    prior = pc.Prior([stats.uniform(loc=adapter.lo[j], scale=adapter.hi[j] - adapter.lo[j]) for j in free_idx])
    v_feas_frac = _estimate_feasible_volume_frac(adapter)
    log_v_feas = float(np.log(max(v_feas_frac, 1e-12)))

    def log_like_vec(theta_free: np.ndarray) -> np.ndarray:
        theta_batch = _expand_theta(theta_free)
        out = np.full(len(theta_batch), -np.inf, dtype=np.float64)
        u = (theta_batch - adapter.lo) / span
        ok = adapter.feasible_mask(u)
        if not np.any(ok):
            return out
        mu_g, _ = gp.predict_g(adapter.to_gp_features(u[ok]), full_cov=False)
        dy = gp.inv(mu_g)
        ll = -0.5 * dy / float(args.kappa)
        if escape_fn is not None:
            ll = ll + escape_fn(theta_batch[ok])
        out[ok] = ll
        return out

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sampler = pc.Sampler(
        prior=prior,
        likelihood=log_like_vec,
        n_dim=len(free_idx),
        n_effective=args.n_effective,
        n_active=args.n_active,
        vectorize=True,
        pytorch_threads=1,
        output_dir=str(args.out_dir),
        output_label="grid_v3_pocomc",
        random_state=args.seed,
    )
    sampler.run(n_total=args.n_total, n_evidence=args.n_total, progress=False)
    samples_free, weights, logl, logp = sampler.posterior()
    samples = _expand_theta(samples_free)
    logz, logz_err = sampler.evidence()
    w = weights / np.sum(weights)

    # Joint GP posterior function draw marginalisation via unbiased with-replacement resampling
    rng = np.random.default_rng(args.seed + 1)
    epi = _epistemic_marginalise(gp, adapter, samples, w, float(args.kappa), args.n_gp_draws, rng)
    sub_theta = epi["sub_theta"]
    w0_sub = epi["w0"]
    w_marg = epi["w_marg"]
    ess_draws = epi["ess_draws"]
    logz_epistemic_sd = float(epi["logz_epistemic_sd"])
    n_sub = int(epi["n_sub"])
    n_unique = int(epi["n_unique"])
    w_iso = _isotropic_angle_weights(adapter, samples, w)
    iso_prior_ess = float(1.0 / np.sum(w_iso**2)) if w_iso is not None else None

    logz_abs = float(logz) - 0.5 * float(gp.y_min) / float(args.kappa) - log_v_feas

    summary: dict = {
        "n_train": int(len(y_tr)),
        "y_min": float(gp.y_min),
        "sigma_mc": float(args.sigma_mc),
        "kappa": float(args.kappa),
        "escape_soft": bool(args.escape_soft),
        "escape_2d_only": bool(args.escape_2d_only),
        "fixed_rscale_sbh": None if args.fix_rscale is None else float(args.fix_rscale),
        "fast_stars_dist_kpc": float(args.fast_stars_dist_kpc),
        "model_dist_kpc": float(cfg.system.distMPc) * 1000.0,
        "tidal_radius_arcsec": float(args.tidal_radius_arcsec),
        "bh_offset_arcsec": [float(args.bh_offset_arcsec[0]), float(args.bh_offset_arcsec[1])],
        "v_feas_frac": float(v_feas_frac),
        "log_v_feas": float(log_v_feas),
        "logZ": float(logz),
        "logZ_rel": float(logz),
        "logZ_abs": float(logz_abs),
        "logZ_err": float(logz_err),
        "logZ_mc_err": float(logz_err),
        "logZ_epistemic_sd": float(logz_epistemic_sd),
        "gp_lengthscales": {n: float(ls) for n, ls in zip(adapter.gp_feature_names, gp.lengthscales, strict=True)},
        "epistemic_median_ess": float(np.median(ess_draws)),
        "epistemic_n_sub": int(n_sub),
        "epistemic_n_unique": int(n_unique),
        "epistemic_mean_sd_g": float(epi["mean_sd_g"]),
        "iso_prior_ess": iso_prior_ess,
        "wall_s": float(time.perf_counter() - t0),
        "params": {},
    }

    for j, name in enumerate(adapter.names):
        is_log = bool(adapter.log_mask[j])
        vals_all = 10.0 ** samples[:, j] if is_log else samples[:, j]
        vals_sub = 10.0 ** sub_theta[:, j] if is_log else sub_theta[:, j]
        q_mean = _weighted_quantiles(vals_all, w)
        q_marg = _weighted_quantiles(vals_sub, w_marg)
        epi_frac = 0.0 if j == j_rs else _epistemic_width_frac(sub_theta[:, j], w0_sub, w_marg)
        entry: dict = {
            "mean_gp_q16_50_84": q_mean,
            "marg_gp_q16_50_84": q_marg,
            "epistemic_width_frac": epi_frac,
            "passes_10pct_gate": bool(epi_frac < 0.10),
        }
        if w_iso is not None:
            entry["iso_angle_prior_q16_50_84"] = _weighted_quantiles(vals_all, w_iso)
        summary["params"][name] = entry

    np.savez(
        args.out_dir / "pocomc_posterior.npz",
        samples=samples,
        weights=w,
        weights_iso=w_iso if w_iso is not None else np.array([]),
        logl=logl,
        logp=logp,
        names=np.array(adapter.names),
    )
    (args.out_dir / "pocomc_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"=== Grid v3 pocoMC COMPLETE in {summary['wall_s']:.1f}s | "
        f"logZ_abs={logz_abs:.2f} (mc={logz_err:.2f}, epi={logz_epistemic_sd:.2f}) ==="
    )
    iso_ess_str = f" | iso_prior_ess = {iso_prior_ess:.1f}" if iso_prior_ess is not None else ""
    print(
        f"  Epistemic draw median ESS = {summary['epistemic_median_ess']:.1f} / {n_unique} "
        f"(n_sub={n_sub}) | E[sd_g] = {summary['epistemic_mean_sd_g']:.1f}{iso_ess_str}"
    )
    for name, info in summary["params"].items():
        q = info["marg_gp_q16_50_84"]
        iso_str = ""
        if "iso_angle_prior_q16_50_84" in info:
            qi = info["iso_angle_prior_q16_50_84"]
            iso_str = f" | iso={qi[1]:.4g}[{qi[0]:.4g},{qi[2]:.4g}]"
        print(
            f"  {name:12s}: {q[1]:10.4g} [{q[0]:.4g}, {q[2]:.4g}] | "
            f"epi_frac={100 * info['epistemic_width_frac']:4.1f}% "
            f"({'OK' if info['passes_10pct_gate'] else 'WARN>10%'}){iso_str}"
        )


if __name__ == "__main__":
    main()
