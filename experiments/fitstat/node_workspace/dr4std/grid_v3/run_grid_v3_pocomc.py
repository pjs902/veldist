#!/usr/bin/env python3
"""Grid v3 Posterior & Evidence (ln Z) via pocoMC on the converged fixed-noise GP surrogate.

Reuses LinLogFixedNoiseGP (grid_v3_driver.py), pocoMC ($W/pocomc_pkgs), and the Option-B-complete
soft fast-star escape likelihood ($W/dynamite_analysis-prod @ 14d36ef):
  1. Fits LinLogFixedNoiseGP to completed Grid v3 models with measured sigma_mc (from Phase-3
     replicas / Wave 3 validation).
  2. Runs vectorized pocoMC on the GP mean log-likelihood:
       ln L(theta) = -0.5 * (f_GP(theta) - y_min) / kappa  [+ ln P_bound(theta) if --escape-soft]
     respecting exact triaxial deprojection feasibility, producing posterior samples, quantiles,
     and Bayesian evidence logZ +/- logZ_err.
  3. Draws K (default 64) joint GP posterior function realisations over the pocoMC posterior cloud
     (importance-reweighted per draw, normalised before averaging) to quantify GP interpolation
     error vs posterior width and check the < 5-10% convergence target!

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

os.environ["OMP_PROC_BIND"] = "false"
os.environ.setdefault("GOMP_SPINCOUNT", "0")

import numpy as np
import scipy.stats as stats
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
for _p in (W / "pocomc_pkgs", W / "dynamite_analysis-prod", W / "dynamite-prod", Path(__file__).resolve().parent):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dynamite as dyn  # noqa: E402
import pocomc as pc  # noqa: E402
from grid_v3_driver import LinLogFixedNoiseGP, ParAdapter, torch  # noqa: E402


def _weighted_quantiles(vals: np.ndarray, weights: np.ndarray, qs=(0.16, 0.50, 0.84)) -> list[float]:
    o = np.argsort(vals)
    c = np.cumsum(weights[o]) / np.sum(weights)
    return [float(np.interp(q, c, vals[o])) for q in qs]


def build_escape_fn(config, adapter: ParAdapter, fast_stars_path: Path, r_t_arcsec: float):
    """Build soft log P_bound(theta) evaluator using dynamite_analysis-prod (includes MassSegregationMGE)."""
    from dynamite_analysis.escape_feasibility import EscapeFeasibility  # noqa: PLC0415

    ef = EscapeFeasibility(fast_stars=str(fast_stars_path))
    ef.setup(config)
    # Tidal zero-point shift: Phi(r_t) = -G M_tot / r_t handled cleanly if supported by active_gp_inference_v2
    inf_dir = W / "dr4std/inference"
    if inf_dir.is_dir() and str(inf_dir) not in sys.path:
        sys.path.insert(0, str(inf_dir))
    import active_gp_inference_v2 as ag2  # noqa: PLC0415

    wrapped = ag2._TidalEscapeWrapper(ef, config, r_t_arcsec=r_t_arcsec)  # noqa: SLF001

    def log_p_bound(theta_batch: np.ndarray) -> np.ndarray:
        phys = adapter.raw_to_phys(theta_batch)
        phys_dict = {name: torch.tensor(phys[:, j], dtype=torch.double) for j, name in enumerate(adapter.names)}
        with torch.no_grad():
            return wrapped.log_p_torch(phys_dict).cpu().numpy().ravel()

    return log_p_bound


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="pocoMC posterior & evidence on converged Grid v3 GP.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--table", type=Path, default=None, help="Defaults to config output all_models.ecsv.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sigma-mc", type=float, required=True, help="Measured basin sigma_mc [chi2 units].")
    ap.add_argument("--kappa", type=float, required=True, help="Calibrated likelihood scale kappa.")
    ap.add_argument("--basin-cut", type=float, default=2500.0, help="Linlog warp knee matching grid_v3_driver.py.")
    ap.add_argument("--escape-soft", action="store_true", help="Include soft fast-star log P_bound (not /kappa).")
    ap.add_argument(
        "--fast-stars",
        type=Path,
        default=Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inference/fast_stars_goold26.ecsv"),
    )
    ap.add_argument("--tidal-radius-arcsec", type=float, default=2800.0)
    ap.add_argument("--n-effective", type=int, default=512)
    ap.add_argument("--n-active", type=int, default=256)
    ap.add_argument("--n-total", type=int, default=4096)
    ap.add_argument("--n-gp-draws", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    cfg = dyn.config_reader.Configuration(str(args.config), reset_logging=False, reset_existing_output=False)
    adapter = ParAdapter(cfg)
    tbl_path = args.table or (Path(cfg.settings.io_settings["output_directory"]) / "all_models.ecsv")
    X_tr, y_tr = adapter.table_to_xy(Table.read(tbl_path))
    if len(y_tr) < 20:
        sys.exit(f"Too few completed models ({len(y_tr)}) in {tbl_path}")

    gp = LinLogFixedNoiseGP(sigma_mc=args.sigma_mc, basin_cut=args.basin_cut)
    gp.fit(X_tr, y_tr)
    escape_fn = build_escape_fn(cfg, adapter, args.fast_stars, args.tidal_radius_arcsec) if args.escape_soft else None

    span = adapter.hi - adapter.lo
    prior = pc.Prior([stats.uniform(loc=lo, scale=hi - lo) for lo, hi in zip(adapter.lo, adapter.hi, strict=True)])

    def log_like_vec(theta_batch: np.ndarray) -> np.ndarray:
        theta_batch = np.atleast_2d(theta_batch)
        out = np.full(len(theta_batch), -np.inf, dtype=np.float64)
        u = (theta_batch - adapter.lo) / span
        ok = adapter.feasible_mask(u)
        if not np.any(ok):
            return out
        mu_g, _ = gp.predict_g(u[ok], full_cov=False)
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
        n_dim=adapter.dim,
        n_effective=args.n_effective,
        n_active=args.n_active,
        vectorize=True,
        pytorch_threads=1,
        output_dir=str(args.out_dir),
        output_label="grid_v3_pocomc",
        random_state=args.seed,
    )
    sampler.run(n_total=args.n_total, n_evidence=args.n_total, progress=False)
    samples, weights, logl, logp = sampler.posterior()
    logz, logz_err = sampler.evidence()
    w = weights / np.sum(weights)

    # Joint GP posterior function draw marginalisation on a 1024-point subsample of the pocoMC cloud
    rng = np.random.default_rng(args.seed + 1)
    n_sub = min(1024, len(samples))
    idx_sub = rng.choice(len(samples), size=n_sub, replace=True, p=w)
    sub_theta = samples[idx_sub]
    sub_u = np.clip((sub_theta - adapter.lo) / span, 0.0, 1.0)
    mu_g, cov_g = gp.predict_g(sub_u, full_cov=True)
    L = np.linalg.cholesky(cov_g + 1e-6 * np.eye(n_sub))
    g_draws = mu_g[None, :] + rng.standard_normal((args.n_gp_draws, n_sub)) @ L.T
    dy_draws = gp.inv(g_draws)
    dy_mean = gp.inv(mu_g)
    log_r = -0.5 * (dy_draws - dy_mean[None, :]) / float(args.kappa)
    log_r -= log_r.max(axis=1, keepdims=True)
    w_draws = np.exp(log_r)
    w_draws /= w_draws.sum(axis=1, keepdims=True)
    ess_draws = 1.0 / np.sum(w_draws**2, axis=1)
    w_marg = w_draws.mean(axis=0)

    summary: dict = {
        "n_train": int(len(y_tr)),
        "y_min": float(gp.y_min),
        "sigma_mc": float(args.sigma_mc),
        "kappa": float(args.kappa),
        "escape_soft": bool(args.escape_soft),
        "tidal_radius_arcsec": float(args.tidal_radius_arcsec),
        "logZ": float(logz),
        "logZ_err": float(logz_err),
        "gp_lengthscales": {n: float(ls) for n, ls in zip(adapter.names, gp.lengthscales, strict=True)},
        "epistemic_median_ess": float(np.median(ess_draws)),
        "epistemic_n_sub": int(n_sub),
        "wall_s": float(time.perf_counter() - t0),
        "params": {},
    }

    for j, name in enumerate(adapter.names):
        is_log = bool(adapter.log_mask[j])
        vals_all = 10.0 ** samples[:, j] if is_log else samples[:, j]
        vals_sub = 10.0 ** sub_theta[:, j] if is_log else sub_theta[:, j]
        q_mean = _weighted_quantiles(vals_all, w)
        q_marg = _weighted_quantiles(vals_sub, w_marg)
        # Sampling-space width inflation from GP epistemic uncertainty
        s_mean = _weighted_quantiles(samples[:, j], w)
        s_marg = _weighted_quantiles(sub_theta[:, j], w_marg)
        hw_mean = max(0.5 * (s_mean[2] - s_mean[0]), 1e-12)
        hw_marg = 0.5 * (s_marg[2] - s_marg[0])
        epi_frac = float(np.sqrt(max(0.0, hw_marg**2 - hw_mean**2)) / hw_marg) if hw_marg > 0 else 0.0
        summary["params"][name] = {
            "mean_gp_q16_50_84": q_mean,
            "marg_gp_q16_50_84": q_marg,
            "epistemic_width_frac": epi_frac,
            "passes_10pct_gate": bool(epi_frac < 0.10),
        }

    np.savez(
        args.out_dir / "pocomc_posterior.npz",
        samples=samples,
        weights=w,
        logl=logl,
        logp=logp,
        names=np.array(adapter.names),
    )
    (args.out_dir / "pocomc_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== Grid v3 pocoMC COMPLETE in {summary['wall_s']:.1f}s | logZ={logz:.2f} +/- {logz_err:.2f} ===")
    print(f"  Epistemic draw median ESS = {summary['epistemic_median_ess']:.1f} / {n_sub}")
    for name, info in summary["params"].items():
        q = info["marg_gp_q16_50_84"]
        print(
            f"  {name:12s}: {q[1]:10.4g} [{q[0]:.4g}, {q[2]:.4g}] | "
            f"epi_frac={100 * info['epistemic_width_frac']:4.1f}% ({'OK' if info['passes_10pct_gate'] else 'WARN>10%'})"
        )


if __name__ == "__main__":
    main()
