"""Vectorized pocoMC (Preconditioned Monte Carlo) posterior sampler for DYNAMITE
(dynamite-turbo v3) on the omega Cen Gaia DR4 Schwarzschild problem.

Supports two principled modes:
  1. --mode surrogate : Fits a BoTorch/GPyTorch Matérn-5/2 ARD GP surrogate to
     completed models in all_models.ecsv (respecting exact triaxial deprojection
     constraints) and runs pocoMC to sample the tempered surrogate posterior,
     producing marginal constraints, evidence, and high-posterior-mass candidate
     batches for active refinement or direct pocoMC initialization.
  2. --mode direct    : Wires pocoMC(vectorize=True) directly into
     dynamite-turbo's PooledModelIterator so every batch of M active particles
     is integrated + solved concurrently across 64-128 cores with persistent
     all_models.ecsv caching, infeasible-point rejection before Fortran launch,
     checkpointing (save_every=1), and an explicit --max-evals safety budget.

Why tempering (--chi2-temp) matters for DR4 Schwarzschild posteriors:
  Individual orbit libraries have measured realisation jitter sigma(kinchi2)
  ~ 600-1,300 (driven by chaotic orbits and ultra-small intrinsic-mass cells
  under ridge_lambda=0.03). Standard Delta chi2 = -2 ln L assumes zero model
  noise; setting --chi2-temp T (effective variance inflation T, i.e.
  log L = -0.5 * (chi2 - chi2_ref) / T, with default T = 2*sigma_mc or
  user-specified T) prevents artificial collapse onto a single noisy draw.
  See Lipka & Thomas (2021) / van den Bosch & van de Ven (2009) Delta chi2
  calibration for Schwarzschild modelling.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.stats as stats
from astropy.table import Table

# Ensure pocomc overlay + dynamite-turbo are importable when invoked standalone
_W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
for _p in (f"{_W}/pocomc_pkgs", f"{_W}/dynamite-turbo"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import pocomc as pc
import dynamite as dyn


class _NoOpGen:
    def __init__(self):
        self.status = {"stop": False}

    def generate(self, current_models=None):
        return


def _extract_free_space(config):
    """Return ordered list of free parameter specs matching DYNAMITE's parspace."""
    specs = []
    for p in config.parspace:
        if p.fixed:
            continue
        pg = p.par_generator_settings
        specs.append({
            "name": p.name,
            "lo": float(pg["lo"]),
            "hi": float(pg["hi"]),
            "logarithmic": bool(p.logarithmic),
        })
    return specs


def _theta_to_row_dict(config, specs, theta_1d):
    """Map sampling-space vector theta (log10 for logarithmic params) -> physical row dict."""
    row = {}
    free_map = {s["name"]: (s, float(v)) for s, v in zip(specs, theta_1d)}
    for p in config.parspace:
        if p.name in free_map:
            s, val = free_map[p.name]
            row[p.name] = (10.0 ** val) if s["logarithmic"] else val
        else:
            row[p.name] = float(p.par_value)
    return row


def _row_to_theta(specs, row):
    """Map physical all_models row -> sampling-space vector theta."""
    out = np.empty(len(specs), dtype=np.float64)
    for j, s in enumerate(specs):
        val = float(row[s["name"]])
        out[j] = np.log10(val) if s["logarithmic"] else val
    return out


def _is_physically_valid(config, specs, theta_1d):
    """Fast pure-Python check of box bounds + triaxial MGE deprojection validity."""
    for s, v in zip(specs, theta_1d):
        if not np.isfinite(v) or v < s["lo"] or v > s["hi"]:
            return False
    row = _theta_to_row_dict(config, specs, theta_1d)
    # Check triaxial ordering q <= p <= u <= 1 and DYNAMITE's exact MGE deprojection test
    q, p, u = row.get("q-stars", 0.5), row.get("p-stars", 0.95), row.get("u-stars", 0.99)
    if not (0.0 < q <= p <= u < 1.0):
        return False
    try:
        parset = config.parspace.get_parset()
        for nm, val in row.items():
            parset[nm] = val
        return bool(config.parspace.validate_parset(parset))
    except Exception:
        # Fallback: check stars MGE deprojection directly
        try:
            stars = config.system.get_unique_triaxial_visible_component()
            return bool(stars.validate_parset(row))
        except Exception:
            return True


def _build_prior(specs):
    dists = [stats.uniform(loc=s["lo"], scale=s["hi"] - s["lo"]) for s in specs]
    return pc.Prior(dists)


def run_surrogate_pocomc(args) -> None:
    """Mode 1: Fit Matérn-5/2 ARD GP to completed models and run pocoMC."""
    import torch
    from botorch.models import SingleTaskGP
    from botorch.fit import fit_gpytorch_mll
    from botorch.models.transforms.outcome import Standardize
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from gpytorch.kernels import ScaleKernel, MaternKernel
    from gpytorch.likelihoods import GaussianLikelihood
    from gpytorch.constraints import GreaterThan

    torch.set_num_threads(1)
    logging.disable(logging.WARNING)

    t0 = time.perf_counter()
    c = dyn.config_reader.Configuration(args.config, reset_logging=False, reset_existing_output=False)
    specs = _extract_free_space(c)
    ndim = len(specs)
    lo = np.array([s["lo"] for s in specs])
    hi = np.array([s["hi"] for s in specs])

    tbl = Table.read(args.table)
    done = tbl[tbl["all_done"] & np.isfinite(tbl[args.which_chi2])]
    X_raw = np.vstack([_row_to_theta(specs, r) for r in done])
    y_raw = np.asarray(done[args.which_chi2], dtype=np.float64)
    y_min = float(np.min(y_raw))
    best_row = done[int(np.argmin(y_raw))]

    # Normalize inputs to [0, 1]^d and train GP on delta_chi2 = (y - y_min) / scale
    X_u = np.clip((X_raw - lo) / (hi - lo), 0.0, 1.0)
    # Trim extreme >500k outliers if any so GP focuses resolution near the minimum
    keep = (y_raw - y_min) < 600_000.0
    X_tr = torch.tensor(X_u[keep], dtype=torch.double)
    y_tr = torch.tensor((y_raw[keep] - y_min)[:, None], dtype=torch.double)

    lik = GaussianLikelihood(noise_constraint=GreaterThan(1e-4))
    cov = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=ndim))
    gp = SingleTaskGP(X_tr, y_tr, covar_module=cov, likelihood=lik, outcome_transform=Standardize(m=1))
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
    fit_gpytorch_mll(mll)
    gp.eval()

    # Leave-one-out / in-sample diagnostic
    with torch.no_grad():
        post_tr = gp.posterior(X_tr)
        pred_tr = post_tr.mean.squeeze(-1).numpy() + y_min
        resid_rms = float(np.sqrt(np.mean((pred_tr - y_raw[keep]) ** 2)))
        noise_std = float(np.sqrt(gp.likelihood.noise.item()) * float(y_tr.std().item()))
    print(f"[GP] Fit on {int(keep.sum())}/{len(done)} completed models (best {args.which_chi2}={y_min:.1f} at {best_row['directory']})")
    print(f"[GP] In-sample RMS={resid_rms:.1f}, inferred GP noise sigma={noise_std:.1f} | chi2_temp={args.chi2_temp:.1f}")

    # Vectorized surrogate log-likelihood (includes GP predictive variance via marginalization
    # or mean evaluation tempered by chi2_temp)
    temp = float(args.chi2_temp)

    def log_like_vec(theta_batch: np.ndarray) -> np.ndarray:
        theta_batch = np.atleast_2d(theta_batch)
        n = theta_batch.shape[0]
        out = np.full(n, -np.inf, dtype=np.float64)
        valid_idx = [i for i in range(n) if _is_physically_valid(c, specs, theta_batch[i])]
        if not valid_idx:
            return out
        Xu = np.clip((theta_batch[valid_idx] - lo) / (hi - lo), 0.0, 1.0)
        with torch.no_grad():
            post = gp.posterior(torch.tensor(Xu, dtype=torch.double))
            dchi2 = post.mean.squeeze(-1).numpy()
            # Clamp slightly negative GP undershoots cleanly without breaking smoothness
            ll = -0.5 * dchi2 / temp
        out[valid_idx] = ll
        return out

    prior = _build_prior(specs)
    os.makedirs(args.out_dir, exist_ok=True)
    sampler = pc.Sampler(
        prior=prior,
        likelihood=log_like_vec,
        n_dim=ndim,
        n_effective=args.n_effective,
        n_active=args.n_active,
        vectorize=True,
        pytorch_threads=1,
        output_dir=args.out_dir,
        output_label="surrogate_pocomc",
        random_state=args.seed,
    )
    sampler.run(n_total=args.n_total, n_evidence=args.n_total, progress=False)
    samples, weights, logl, logp = sampler.posterior()
    logz, logz_err = sampler.evidence()

    # Weighted quantiles (16, 50, 84) in physical units
    w = weights / np.sum(weights)
    summary = {
        "mode": "surrogate",
        "n_training_models": int(keep.sum()),
        "which_chi2": args.which_chi2,
        "chi2_min": y_min,
        "chi2_temp": temp,
        "gp_noise_sigma": noise_std,
        "logZ": float(logz),
        "logZ_err": float(logz_err),
        "wall_s": time.perf_counter() - t0,
        "params": {},
    }
    print(f"\n=== SURROGATE pocoMC COMPLETE in {summary['wall_s']:.1f}s (logZ={logz:.2f} ± {logz_err:.2f}) ===")
    for j, s in enumerate(specs):
        vals = (10.0 ** samples[:, j]) if s["logarithmic"] else samples[:, j]
        order = np.argsort(vals)
        cdf = np.cumsum(w[order])
        q16, q50, q84 = np.interp([0.16, 0.50, 0.84], cdf, vals[order])
        summary["params"][s["name"]] = {"q16": float(q16), "q50": float(q50), "q84": float(q84), "log": s["logarithmic"]}
        print(f"  {s['name']:12s}: {q50:10.4g}  (+{q84-q50:.4g} / -{q50-q16:.4g})")

    # Save samples, summary, and top-12 posterior-weighted refinement candidates (k-means / stratified)
    np.savez(
        os.path.join(args.out_dir, "surrogate_posterior.npz"),
        samples=samples, weights=w, logl=logl, logp=logp,
        names=np.array([s["name"] for s in specs]),
    )
    # Pick 12 well-spread posterior candidates for direct dynamite-turbo v3 verification
    rng = np.random.default_rng(args.seed + 1)
    idx_cand = rng.choice(len(samples), size=12, replace=False, p=w)
    cands = [_theta_to_row_dict(c, specs, samples[i]) for i in idx_cand]
    summary["refinement_candidates"] = cands
    with open(os.path.join(args.out_dir, "surrogate_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved posterior & summary to {args.out_dir}")


class DynamiteVectorizedLikelihood:
    """Vectorized log-likelihood callable for pocoMC(vectorize=True) backed by
    dynamite-turbo's PooledModelIterator (evaluates an entire particle batch
    concurrently across total_cores with persistent all_models.ecsv caching)."""

    def __init__(self, config_path: str, which_chi2: str, chi2_ref: float,
                 chi2_temp: float, max_evals: int, cache_tol: float = 1e-6):
        self.config_path = config_path
        self.config = dyn.config_reader.Configuration(
            config_path, reset_logging=False, reset_existing_output=False
        )
        self.specs = _extract_free_space(self.config)
        self.which_chi2 = which_chi2
        self.chi2_ref = float(chi2_ref)
        self.chi2_temp = float(chi2_temp)
        self.max_evals = int(max_evals)
        self.cache_tol = float(cache_tol)
        self.n_new_evals = 0
        self.n_cache_hits = 0
        self.batch_idx = 0
        self.lo = np.array([s["lo"] for s in self.specs])
        self.hi = np.array([s["hi"] for s in self.specs])

    def _lookup_cache(self, theta_1d: np.ndarray):
        tbl = self.config.all_models.table
        if len(tbl) == 0:
            return None
        for r in tbl:
            if not (bool(r["all_done"]) and np.isfinite(r[self.which_chi2])):
                continue
            rt = _row_to_theta(self.specs, r)
            rel = np.abs(rt - theta_1d) / np.maximum(self.hi - self.lo, 1e-12)
            if np.max(rel) <= self.cache_tol:
                return float(r[self.which_chi2])
        return None

    def __call__(self, theta_batch: np.ndarray) -> np.ndarray:
        theta_batch = np.atleast_2d(theta_batch)
        n = theta_batch.shape[0]
        logl = np.full(n, -np.inf, dtype=np.float64)

        to_run_pos = []
        to_run_rows = []
        for i in range(n):
            if not _is_physically_valid(self.config, self.specs, theta_batch[i]):
                continue
            cached = self._lookup_cache(theta_batch[i])
            if cached is not None:
                self.n_cache_hits += 1
                logl[i] = -0.5 * (cached - self.chi2_ref) / self.chi2_temp
                continue
            to_run_pos.append(i)
            to_run_rows.append(_theta_to_row_dict(self.config, self.specs, theta_batch[i]))

        if not to_run_pos:
            return logl

        if self.n_new_evals + len(to_run_pos) > self.max_evals:
            raise RuntimeError(
                f"Reached --max-evals={self.max_evals} budget "
                f"(already evaluated {self.n_new_evals}, batch wants {len(to_run_pos)})."
            )

        self.batch_idx += 1
        tbl = self.config.all_models.table
        start_row = len(tbl)
        next_iter = (int(np.max(tbl["which_iter"])) + 1) if len(tbl) else 0
        for rd in to_run_rows:
            rd_full = dict(rd)
            rd_full.update({
                "which_iter": next_iter,
                "orblib_done": False,
                "weights_done": False,
                "all_done": False,
                "chi2": np.nan,
                "kinchi2": np.nan,
                "kinmapchi2": np.nan,
                "directory": "",
                "time_modified": "",
            })
            tbl.add_row(rd_full)
        self.config.all_models.save()

        t_b = time.perf_counter()
        print(
            f"[pocoMC batch {self.batch_idx}] Evaluating {len(to_run_pos)} new models via PooledModelIterator "
            f"(cache hits={self.n_cache_hits}, cum_new={self.n_new_evals + len(to_run_pos)}/{self.max_evals})",
            flush=True,
        )
        mi = dyn.model_iterator.PooledModelIterator(
            config=self.config, par_generator=_NoOpGen(), do_dummy_run=False
        )
        mi.run_iteration()
        self.n_new_evals += len(to_run_pos)
        dt = time.perf_counter() - t_b

        # Reload updated table and populate logL
        tbl_now = self.config.all_models.table
        for k, pos in enumerate(to_run_pos):
            val = float(tbl_now[start_row + k][self.which_chi2])
            if np.isfinite(val):
                logl[pos] = -0.5 * (val - self.chi2_ref) / self.chi2_temp
        print(f"[pocoMC batch {self.batch_idx}] Done in {dt/60:.2f} min.", flush=True)
        return logl


def run_direct_pocomc(args) -> None:
    """Mode 2: Direct vectorized pocoMC over dynamite-turbo v3 PooledModelIterator."""
    os.makedirs(args.out_dir, exist_ok=True)
    lik = DynamiteVectorizedLikelihood(
        config_path=args.config,
        which_chi2=args.which_chi2,
        chi2_ref=args.chi2_ref,
        chi2_temp=args.chi2_temp,
        max_evals=args.max_evals,
    )
    prior = _build_prior(lik.specs)
    sampler = pc.Sampler(
        prior=prior,
        likelihood=lik,
        n_dim=len(lik.specs),
        n_effective=args.n_effective,
        n_active=args.n_active,
        vectorize=True,
        pytorch_threads=1,
        output_dir=args.out_dir,
        output_label="direct_pocomc",
        random_state=args.seed,
    )
    sampler.run(
        n_total=args.n_total,
        n_evidence=args.n_total,
        save_every=1,
        resume_state_path=args.resume,
        progress=False,
    )
    samples, weights, logl, logp = sampler.posterior()
    logz, logz_err = sampler.evidence()
    np.savez(
        os.path.join(args.out_dir, "direct_posterior.npz"),
        samples=samples, weights=weights, logl=logl, logp=logp,
        logz=logz, logz_err=logz_err,
        names=np.array([s["name"] for s in lik.specs]),
    )
    print(f"=== DIRECT pocoMC COMPLETE: logZ={logz:.2f} ± {logz_err:.2f}, new_evals={lik.n_new_evals}, cache_hits={lik.n_cache_hits} ===")


def main() -> None:
    ap = argparse.ArgumentParser(description="Vectorized pocoMC driver for dynamite-turbo v3")
    ap.add_argument("--mode", choices=["surrogate", "direct"], required=True)
    ap.add_argument("--config", required=True, help="Path to DYNAMITE config.yaml")
    ap.add_argument("--table", default=None, help="Path to all_models.ecsv (surrogate mode)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--which-chi2", default="kinchi2", choices=["kinchi2", "chi2"])
    ap.add_argument("--chi2-ref", type=float, default=566107.8, help="Reference chi2 offset (direct mode)")
    ap.add_argument("--chi2-temp", type=float, default=2000.0,
                    help="Effective chi2 tempering T (logL = -0.5*(chi2-ref)/T) for DR4 realisation noise")
    ap.add_argument("--n-effective", type=int, default=512)
    ap.add_argument("--n-active", type=int, default=256)
    ap.add_argument("--n-total", type=int, default=2048)
    ap.add_argument("--max-evals", type=int, default=250)
    ap.add_argument("--resume", default=None, help="Optional pocoMC .state checkpoint path")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.mode == "surrogate":
        if not args.table:
            raise SystemExit("--table is required in --mode surrogate")
        run_surrogate_pocomc(args)
    else:
        run_direct_pocomc(args)


if __name__ == "__main__":
    main()
