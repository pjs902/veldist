#!/usr/bin/env python3
"""Calibrated kinematic posterior: ln L = -chi2/(2 kappa), orbit-library noise sigma_mc as FIXED GP noise.

Replaces the hand-set temperature T of active_gp_inference_v2.py for the REPORTED posterior
(docs/handover-2026-12-16/09-posterior-scale.md, recommendation and C3). The BAPE driver is not touched;
its GP (WarpedChi2GP: Matern-5/2 ARD, same priors) and ParameterSpaceAdapter are reused, and only the
observation noise is fixed at sigma_mc instead of learned.

    p(theta | data) = E_f[ exp(-f(theta) / (2 kappa)) pi(theta) / Z_f ],   f ~ GP posterior given the grid,

evaluated on candidates drawn from a defensive mixture (uniform over the prior box + small boxes around the best
models and the GP-mean minimum) with exact prior/q importance weights.
Each GP draw is normalised before averaging. Per kappa in {1, measured, 4.7, sqrt(2N)} it reports M_BH
q16/q50/q84 (GP-marginalised and GP-mean only), the median per-draw ESS (about 1 = surrogate-limited: the
posterior is then the spread of each draw's minimiser and does not depend on kappa), the Laplace width at the
GP-mean minimum (the converged, data-limited limit), and extrapolation flags.

kappa: --kappa, or fitted from ab_scorecard JSON(s) (--kappa-json) as the slope of total chi2_unw against
total -2lnL_exact over models (sets with an exact term only; LVM has none). sqrt(2N) = 1263.4 is the
vdB09 value used in run_final_audited_posteriors.py (--kappa-vdb).
sigma_mc: --sigma-mc, or pooled within-model sd from replica tables (--rerun-tables). Use ml-perturbed replicas
(posterior_scale_jobs/replicas_basin.sh); seed-only replicas (rerun_top) are flagged as a lower bound.
Kinematics only unless --escape-mode prior|hard (the escape term is not divided by kappa, as in v2).

Node (needs torch/botorch/pocomc, i.e. ENV_mkl, and dynamite-turbo for --config):
  cd $W/dr4std/inference && PYTHONPATH=$W/dynamite-turbo OMP_NUM_THREADS=4 nice -n 19 $W/../ENV_mkl/bin/python \
    posterior_kappa.py --out-dir posterior_kappa/run1 --sigma-mc 200 \
    --tables $W/dr4std/grid/NGC5139_output/all_models.ecsv $W/dr4std/lowmbh/A/NGC5139_output/all_models.ecsv
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
GRID_TABLE = f"{W}/dr4std/grid/NGC5139_output/all_models.ecsv"
GRID_CONFIG = f"{W}/dr4std/grid/config_turbo_v3.yaml"
KAPPA_STAGE0_HST = 4.7  # stage0 HST ratio (09-posterior-scale.md)
KAPPA_VDB = 1263.4  # sqrt(2 N_obs), run_final_audited_posteriors.py
ESS_RESOLVED = 10.0  # median per-draw ESS below this: surrogate-limited


# ---------------------------------------------------------------------------
# numpy core (no torch; unit-tested in test_posterior_kappa.py)
# ---------------------------------------------------------------------------
def pooled_sigma_mc(groups: list) -> dict:
    """Pooled within-model sd of kinchi2 over groups of realisations of the same model."""
    gs = [np.asarray(g, float) for g in groups if len(g) >= 2]
    dof = sum(len(g) - 1 for g in gs)
    if dof == 0:
        raise ValueError("no model has two realisations")
    ss = sum(float(((g - g.mean()) ** 2).sum()) for g in gs)
    return {
        "sigma_mc": math.sqrt(ss / dof),
        "dof": dof,
        "per_model_sd": [float(g.std(ddof=1)) for g in gs],
        "n_models": len(gs),
    }


def rerun_groups(phys_ref, kin_ref, phys_rep, kin_rep, rtol=1e-5) -> tuple[list, int, int, int, list]:
    """Group replica kinchi2 with the reference row of identical parameters (matched by value, not name).

    A replica equal to its reference within 0.01 is a reproduction (same seed), not a new realisation: dropped.
    Returns (groups, n_unmatched, n_reproductions, n_identical_params, kept replica indices). Replicas with
    parameters IDENTICAL to their
    reference (seed-only) sample the orbit output phase and PSF draws but not the trajectory chaos that separates
    neighbouring grid points, so they give a lower bound on sigma_mc; perturb ml (replicas_basin.sh) for the nugget.
    """
    groups: dict[int, list] = {}
    unmatched = repro = identical = 0
    kept = []
    for j, (p, k) in enumerate(zip(phys_rep, kin_rep, strict=True)):
        m = np.where(np.all(np.isclose(phys_ref, p, rtol=rtol, atol=0.0), axis=1))[0]
        if len(m) != 1:
            unmatched += 1
            continue
        i = int(m[0])
        identical += int(np.array_equal(phys_ref[i], p))
        if abs(k - kin_ref[i]) < 0.01:
            repro += 1
            continue
        groups.setdefault(i, [float(kin_ref[i])]).append(float(k))
        kept.append(j)
    return list(groups.values()), unmatched, repro, identical, kept


def fit_kappa(scorecard: dict, nll_key: str = "nll_exact_shape", kin_by_model: dict | None = None) -> dict:
    """kappa = slope of total chi2_unw against total -2lnL_exact over models (sets that have nll_key)."""
    entries = sorted(scorecard.values(), key=lambda e: e["model"])
    sets = sorted(d for d, v in entries[0]["datasets"].items() if nll_key in v)
    for e in entries:
        if sorted(d for d, v in e["datasets"].items() if nll_key in v) != sets:
            raise ValueError(f"{e['model']}: exact-likelihood datasets differ from {sets}")
    x = np.array([sum(e["datasets"][d][nll_key][0] for d in sets) for e in entries])
    y = np.array([sum(e["datasets"][d]["chi2_unw"][0] for d in sets) for e in entries])
    if len(entries) < 3:
        raise ValueError("need >= 3 models for a slope with a residual")
    kappa, c = np.polyfit(x, y, 1)
    resid = y - (kappa * x + c)
    out = {
        "kappa": float(kappa),
        "intercept": float(c),
        "n_models": len(entries),
        "datasets": sets,
        "nll_key": nll_key,
        "resid_sd": float(np.sqrt((resid**2).sum() / (len(x) - 2))),
        "kappa_by_dataset": {
            d: float(
                np.polyfit(
                    [e["datasets"][d][nll_key][0] for e in entries],
                    [e["datasets"][d]["chi2_unw"][0] for e in entries],
                    1,
                )[0]
            )
            for d in sets
        },
    }
    if kin_by_model is not None:  # chi2_unw summed over ALL sets must reproduce the grid kinchi2
        kin_by_model = {k.rstrip("/"): v for k, v in kin_by_model.items()}
        missing = [e["model"] for e in entries if e["model"].rstrip("/") not in kin_by_model]
        if missing:
            raise KeyError(f"scorecard models not in the tables: {missing}")
        out["kinchi2_check"] = {
            e["model"]: float(
                sum(v["chi2_unw"][0] for v in e["datasets"].values()) - kin_by_model[e["model"].rstrip("/")]
            )
            for e in entries
        }
    return out


def draw_posterior(f_draws, kappa: float, extra_lp=None) -> tuple[np.ndarray, np.ndarray]:
    """Per-draw normalised exp(-f/(2 kappa)) averaged over draws; returns (weights, per-draw ESS)."""
    lw = -0.5 * np.atleast_2d(f_draws) / kappa
    if extra_lp is not None:
        lw = lw + extra_lp[None, :]
    lw = lw - lw.max(axis=1, keepdims=True)
    w = np.exp(lw)
    w /= w.sum(axis=1, keepdims=True)
    return w.mean(axis=0), 1.0 / (w**2).sum(axis=1)


def wquantiles(x, w, qs=(0.16, 0.5, 0.84)) -> list:
    o = np.argsort(x)
    c = np.cumsum(w[o]) / np.sum(w)
    return [float(np.interp(q, c, x[o])) for q in qs]


def nn_scaled_distance(cand_u, train_u, lengthscales, chunk=2000) -> np.ndarray:
    """Distance to the nearest training point in ARD-lengthscale units."""
    a, b = cand_u / lengthscales, train_u / lengthscales
    out = np.empty(len(a))
    for s in range(0, len(a), chunk):
        out[s : s + chunk] = np.sqrt(((a[s : s + chunk, None, :] - b[None]) ** 2).sum(-1)).min(1)
    return out


def train_nn_threshold(train_u, lengthscales, pct=95.0) -> float:
    a = train_u / lengthscales
    d = np.sqrt(((a[:, None, :] - a[None]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    return float(np.percentile(d.min(1), pct))


def extrapolation_flags(w, nn_dist, epi_sd, sigma_mc, cand_u, names, nn_thr=1.0, margin=0.02) -> dict:
    """Posterior mass that rests on extrapolation: far from every model, GP-uncertain, or at a prior bound.

    nn_thr: distance (lengthscale units) beyond which a point counts as unsampled; run() uses the 95th percentile
    of the models' own nearest-neighbour distances ("further from any model than models are from each other").
    """
    w = w / w.sum()
    at_bound = (cand_u < margin) | (cand_u > 1.0 - margin)
    return {
        "nn_thr": float(nn_thr),
        "mass_beyond_nn_thr": float(w[nn_dist > nn_thr].sum()),
        "mass_epi_gt_2sigma_mc": float(w[epi_sd > 2.0 * sigma_mc].sum()),
        "mass_within_2pct_of_bound": {n: float(w[at_bound[:, j]].sum()) for j, n in enumerate(names)},
    }


def laplace_sd(fun, z0, free, kappas, j, span, h=0.01) -> dict:
    """sd of parameter j (sampling space) under ln L = -fun/(2 kappa), Hessian of fun by central differences."""
    if j not in free:
        return {str(k): None for k in kappas}
    n = len(free)
    hess = np.zeros((n, n))
    for a, i in enumerate(free):
        for b, k in enumerate(free):

            def fe(di, dk, i=i, k=k):
                z = z0.copy()
                z[i] += di
                z[k] += dk
                return fun(z)

            hess[a, b] = (fe(h, h) - fe(h, -h) - fe(-h, h) + fe(-h, -h)) / (4 * h * h)
    if np.linalg.eigvalsh(hess).min() <= 0:
        return {str(k): None for k in kappas}
    hinv = np.linalg.inv(hess)[free.index(j), free.index(j)]
    return {str(k): float(np.sqrt(2.0 * k * hinv) * span) for k in kappas}


# ---------------------------------------------------------------------------
# GP (torch; reuses active_gp_inference_v2)
# ---------------------------------------------------------------------------
def _ag():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import active_gp_inference_v2 as ag  # noqa: PLC0415

    return ag


def make_fixed_noise_gp(sigma_mc: float, basin_cut: float):
    """v2 WarpedChi2GP, unwarped on the basin, with the observation noise FIXED at sigma_mc (chi2 units)."""
    ag = _ag()
    torch = ag.torch

    class FixedNoiseChi2GP(ag.WarpedChi2GP):
        def fit(self, X_u, y_raw):  # noqa: N803
            self.y_min = float(np.min(y_raw))
            dy = np.asarray(y_raw, float) - self.y_min
            keep = dy < self.basin_cut
            self.X_tr_np, self.dy_tr_np = np.asarray(X_u, float)[keep], dy[keep]
            self.g_tr_np = self.dy_tr_np.copy()
            x_t = torch.tensor(self.X_tr_np, dtype=torch.double)
            g_t = torch.tensor(self.g_tr_np[:, None], dtype=torch.double)
            cov = ag.ScaleKernel(
                ag.MaternKernel(nu=self.nu, ard_num_dims=x_t.shape[1], lengthscale_prior=ag.GammaPrior(3.0, 6.0)),
                outputscale_prior=ag.GammaPrior(2.0, 0.15),
            )
            gp = ag.SingleTaskGP(
                x_t,
                g_t,
                train_Yvar=torch.full_like(g_t, sigma_mc**2),
                covar_module=cov,
                outcome_transform=ag.Standardize(m=1),
            )
            ag.fit_gpytorch_mll(ag.ExactMarginalLogLikelihood(gp.likelihood, gp))
            gp.eval()
            self.gp = gp
            self.g_mean = float(gp.outcome_transform.means.item())
            self.g_std = float(gp.outcome_transform.stdvs.item())
            self.noise_std_g = self.noise_std_chi2_at_min = float(sigma_mc)
            self.lengthscales = gp.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel().copy()
            self.loo_diagnostics = {}  # v2 LOO assumes a scalar learned noise
            ag._restore_affinity(ag._INITIAL_AFFINITY)
            return self.loo_diagnostics

    return FixedNoiseChi2GP(warp="linear", basin_cut=basin_cut, noise_chi2_floor=0.0)


def load_rows(paths, adapter, min_iter: int) -> dict:
    """Completed rows of one or more all_models tables (grid + sibling outputs).

    Repeated runs of the same parameters are KEPT: with fixed noise they are information on sigma_mc and f.
    """
    from astropy.table import Table  # noqa: PLC0415

    theta, y, src = [], [], []
    for p in paths:
        t = Table.read(p)
        ok = np.asarray(t["all_done"], bool) & np.isfinite(np.asarray(t["kinchi2"], float))
        ok &= np.asarray(t["which_iter"], int) >= min_iter
        for r in t[ok]:
            theta.append(adapter.row_to_theta(r))
            y.append(float(r["kinchi2"]))
            src.append(f"{p}::{r['directory']}")
    theta, y = np.array(theta), np.array(y)
    n_repeat = len(y) - len(np.unique(np.round(theta, 9), axis=0))
    return {"theta": theta, "y": y, "src": src, "n_repeated_parameter_rows": n_repeat}


def resolve_sigma_mc(args, rows, adapter) -> dict:
    if args.sigma_mc is not None:
        return {"sigma_mc": float(args.sigma_mc), "source": "--sigma-mc"}
    if not args.rerun_tables:
        sys.exit("give --sigma-mc or --rerun-tables (no default: sigma_mc must be measured)")
    rep = load_rows(args.rerun_tables, adapter, min_iter=-1)
    groups, unmatched, repro, identical, kept = rerun_groups(
        adapter.theta_to_phys_array(rows["theta"]), rows["y"], adapter.theta_to_phys_array(rep["theta"]), rep["y"]
    )
    out = pooled_sigma_mc(groups)
    out.update(
        {
            "source": "rerun tables",
            "tables": args.rerun_tables,
            "n_unmatched": unmatched,
            "n_reproductions_dropped": repro,
            "n_seed_only_replicas": identical,
            "n_replicas_added_to_training": len(kept),
        }
    )
    if identical:
        out["note"] = "seed-only replicas (identical parameters): lower bound on sigma_mc, not the grid nugget"
    # replicas are new realisations of f: train on them too (same-seed reproductions were dropped above)
    out["_train"] = {"theta": rep["theta"][kept], "y": rep["y"][kept], "src": [rep["src"][j] for j in kept]}
    return out


def resolve_kappas(args, rows) -> dict:
    kap = {"1": 1.0, "stage0_hst": KAPPA_STAGE0_HST, "sqrt2N": args.kappa_vdb}
    info = None
    if args.kappa is not None:
        kap["measured"], info = float(args.kappa), {"source": "--kappa"}
    elif args.kappa_json:
        sc = {}
        for f in sorted(glob.glob(args.kappa_json)):
            sc.update({e["model"]: e for e in json.loads(Path(f).read_text()).values()})
        kin = {s.split("::")[1]: y for s, y in zip(rows["src"], rows["y"], strict=True)}
        info = fit_kappa(sc, args.nll_key, kin)
        kap["measured"] = info["kappa"]
    return {"kappas": kap, "measured_info": info}


def mixture_candidates(
    rng,
    n: int,
    centres,
    h: float,
    alpha: float,
    *,
    extra_boxes: tuple[tuple[np.ndarray, float, float], ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Draw n points in [0,1]^d from a defensive mixture of Uniform([0,1]^d), local boxes around
    ``centres`` (half-width ``h``), and optional ``extra_boxes`` ``(centre, half_width, weight)``.

    Returns ``(u, log q(u))`` with the exact mixture density, so prior/q importance weights stay unbiased
    while local (and multi-scale z0) boxes resolve narrow small-kappa posteriors.
    """
    d = centres.shape[1]
    lo, hi = np.clip(centres - h, 0, 1), np.clip(centres + h, 0, 1)
    vol = np.prod(hi - lo, axis=1)
    w_extra = sum(w for _, _, w in extra_boxes)
    w_centres = 1.0 - alpha - w_extra
    if w_centres < -1e-12 or alpha < 0 or any(w < 0 for _, _, w in extra_boxes):
        msg = f"invalid mixture weights: alpha={alpha}, extra_boxes={w_extra}"
        raise ValueError(msg)
    w_centres = max(w_centres, 0.0)

    n_u = int(round(alpha * n))
    parts = [rng.random((n_u, d))]
    ex_bounds = []
    n_used = n_u
    for c_ex, h_ex, w_ex in extra_boxes:
        c_arr = np.asarray(c_ex, dtype=float).ravel()
        lo_e, hi_e = np.clip(c_arr - h_ex, 0, 1), np.clip(c_arr + h_ex, 0, 1)
        vol_e = float(np.prod(hi_e - lo_e))
        ex_bounds.append((lo_e, hi_e, vol_e, float(w_ex)))
        n_e = int(round(w_ex * n))
        if n_e > 0:
            parts.append(lo_e + rng.random((n_e, d)) * (hi_e - lo_e))
            n_used += n_e
    n_c = max(0, n - n_used)
    if n_c > 0:
        k = rng.integers(len(centres), size=n_c)
        parts.append(lo[k] + rng.random((n_c, d)) * (hi[k] - lo[k]))
    u = np.vstack(parts)

    q = np.full(len(u), alpha, dtype=float)
    if w_centres > 0.0:
        inside = np.all((u[:, None, :] >= lo[None]) & (u[:, None, :] <= hi[None]), axis=2)
        q += (w_centres / len(centres)) * (inside / vol[None]).sum(axis=1)
    for lo_e, hi_e, vol_e, w_ex in ex_bounds:
        in_e = np.all((u >= lo_e) & (u <= hi_e), axis=1)
        q += (w_ex / vol_e) * in_e
    return u, np.log(q)


def candidates(adapter, wall_gp, centres, z0, args, rng) -> tuple[np.ndarray, np.ndarray, int]:
    """Feasible mixture candidates minus those a wall GP fitted on ALL models puts above the basin cut.

    Dedicates an explicit multi-scale share of the mixture to the GP-mean minimum ``z0`` so its
    neighbourhood is densely resolved even in 7D corner bounds.
    Returns (u, log prior/q incl. the escape term when --escape-mode prior, n_wall_excluded).
    """
    w_z0_tot = min(0.20, 0.5 * (1.0 - args.alpha_uniform))
    extra_boxes = (
        (z0, args.box_half_width, 0.5 * w_z0_tot),
        (z0, 0.2 * args.box_half_width, 0.5 * w_z0_tot),
    )
    cu, log_q = mixture_candidates(
        rng, args.n_cand, centres, args.box_half_width, args.alpha_uniform, extra_boxes=extra_boxes
    )
    valid, extra = adapter.feasibility_and_log_prior_extra(adapter.unit_to_theta(cu))
    wall_mu, _ = wall_gp.predict_dy(cu)
    inside = wall_mu < args.basin_cut
    lp = (extra if args.escape_mode == "prior" else 0.0) - log_q
    return cu[valid & inside], lp[valid & inside], int((valid & ~inside).sum())


def gp_mean_minimum(gp, train_u, train_dy, extra_starts):
    """Multi-start L-BFGS-B on the GP mean in the unit box (8 best models + Sobol starts); bounds are allowed."""
    from scipy.optimize import minimize  # noqa: PLC0415

    fun = lambda z: float(gp.predict_dy(np.clip(z, 0, 1)[None, :])[0][0])  # noqa: E731
    starts = np.vstack([train_u[np.argsort(train_dy)[:8]], extra_starts])
    best = min((minimize(fun, s, method="L-BFGS-B", bounds=[(0, 1)] * len(s)) for s in starts), key=lambda r: r.fun)
    return fun, best.x, float(best.fun)


def stratified_cap(
    idx,
    score,
    n_max: int,
    rng,
    *,
    extra_scores: tuple[np.ndarray, ...] = (),
    must_keep=(),
) -> tuple[np.ndarray, np.ndarray]:
    """Importance-preserving stratified cap to ``n_max`` candidates.

    Deterministically keeps (inclusion probability 1, ``log_incl = 0``):
      - lowest-score candidates (and lowest under each array in ``extra_scores``, e.g. ``mu`` itself,
        so the GP-mean minimum neighbourhood is never displaced by high-uncertainty far-field points);
      - any ``must_keep`` indices present in ``idx`` (e.g. nearest candidates to basin training points),
        capped so at least ``n_max // 4`` slots remain for uniform subsampling of the tail.
    Draws the remainder uniformly without replacement and returns exact Horvitz-Thompson
    ``log(1 / inclusion_probability)`` weights so importance estimates remain unbiased.
    """
    idx = np.asarray(idx, dtype=int)
    if len(idx) <= n_max:
        return idx, np.zeros(len(idx))

    all_scores = (score, *extra_scores)
    per_score = max(1, (n_max // 2) // len(all_scores))
    chosen: list[int] = []
    seen: set[int] = set()
    for sc in all_scores:
        for i in idx[np.argsort(sc[idx])[:per_score]]:
            ii = int(i)
            if ii not in seen:
                seen.add(ii)
                chosen.append(ii)

    idx_set = set(idx.tolist())
    max_det = max(len(chosen), (3 * n_max) // 4)
    for i in must_keep:
        if len(chosen) >= max_det:
            break
        ii = int(i)
        if ii in idx_set and ii not in seen:
            seen.add(ii)
            chosen.append(ii)

    top = np.asarray(chosen, dtype=int)
    rest = np.asarray([i for i in idx.tolist() if i not in seen], dtype=int)
    n_pick = n_max - len(top)
    if n_pick <= 0 or len(rest) == 0:
        return top[:n_max], np.zeros(min(len(top), n_max))
    if n_pick >= len(rest):
        return np.concatenate([top, rest]), np.zeros(len(top) + len(rest))
    pick = rng.choice(rest, n_pick, replace=False)
    return np.concatenate([top, pick]), np.concatenate(
        [np.zeros(len(top)), np.full(len(pick), np.log(len(rest) / len(pick)))]
    )


def nearest_candidate_indices(cand_u: np.ndarray, train_u: np.ndarray, lengthscales: np.ndarray) -> np.ndarray:
    """Unique index in ``cand_u`` closest to each point in ``train_u`` (ARD-lengthscale metric)."""
    a, b = cand_u / lengthscales, train_u / lengthscales
    best = []
    for row in b:
        best.append(int(np.argmin(np.sum((a - row[None, :]) ** 2, axis=1))))
    return np.unique(np.asarray(best, dtype=int))


def posterior_for_kappa(name, kappa, ctx, rng) -> dict:
    """GP-marginalised and GP-mean posterior of M_BH on the candidates that can matter at this kappa."""
    mu, sd = ctx["mu"], ctx["sd"]
    keep = np.where(mu - 5 * sd < np.min(mu + 3 * sd) + 40.0 * kappa)[0]  # others: weight < e^-20 in every draw
    # Always guarantee argmin(mu) is inside the candidate pool before capping
    j_min = int(np.argmin(mu))
    if j_min not in set(keep.tolist()):
        keep = np.append(keep, j_min)
    keep, log_incl = stratified_cap(
        keep,
        mu - 2 * sd,
        ctx["n_cand_max"],
        rng,
        extra_scores=(mu,),
        must_keep=ctx.get("train_nearest", ()),
    )
    capped = bool(np.any(log_incl != 0))
    cu = ctx["cand_u"][keep]
    lp = ctx["extra_lp"][keep] + log_incl
    w_marg, ess = draw_posterior(ctx["gp"].sample_joint_dy(cu, n_draws=ctx["n_draws"], seed=ctx["seed"]), kappa, lp)
    w_mean, ess_mean = draw_posterior(mu[keep][None, :], kappa, lp)
    logm = ctx["theta"][keep, ctx["jm"]]
    flags = extrapolation_flags(w_marg, ctx["nn"][keep], sd[keep], ctx["sigma_mc"], cu, ctx["names"], ctx["nn_thr"])
    edges = np.linspace(ctx["lo"][ctx["jm"]], ctx["hi"][ctx["jm"]], 7)
    tm = ctx["train_theta"][:, ctx["jm"]]
    return {
        "kappa": kappa,
        "n_cand": len(keep),
        "capped": capped,
        "MBH_q16_q50_q84_marg": [10**v for v in wquantiles(logm, w_marg)],
        "MBH_q16_q50_q84_gpmean": [10**v for v in wquantiles(logm, w_mean)],
        "P_MBH_lt_5k": float(w_marg[logm < np.log10(5e3)].sum()),
        "P_MBH_lt_10k": float(w_marg[logm < 4.0].sum()),
        "median_per_draw_ess": float(np.median(ess)),
        "surrogate_limited": bool(np.median(ess) < ESS_RESOLVED),
        "gpmean_ess": float(ess_mean[0]),
        "candidate_resolution_limited": bool(ess_mean[0] < ESS_RESOLVED),
        "logM_bins": [
            {
                "logM": [float(a), float(b)],
                "mass": float(w_marg[(logm >= a) & (logm < b)].sum()),
                "n_basin_models": int(((tm >= a) & (tm < b)).sum()),
            }
            for a, b in zip(edges[:-1], edges[1:], strict=True)
        ],
        "extrapolation": flags,
        "label": name,
    }


def run(args) -> dict:
    import dynamite as dyn  # noqa: PLC0415

    ag = _ag()
    config = dyn.config_reader.Configuration(args.config, reset_logging=False, reset_existing_output=False)
    adapter = ag.ParameterSpaceAdapter.from_dynamite_config(config, escape_mode=args.escape_mode)
    rows = load_rows(args.tables, adapter, args.min_iter)
    sig = resolve_sigma_mc(args, rows, adapter)
    kap = resolve_kappas(args, rows)
    if "_train" in sig:
        add = sig.pop("_train")
        rows = {
            **rows,
            "theta": np.vstack([rows["theta"], add["theta"]]),
            "y": np.concatenate([rows["y"], add["y"]]),
            "src": rows["src"] + add["src"],
        }
    x_u = adapter.theta_to_unit(rows["theta"])
    gp = make_fixed_noise_gp(sig["sigma_mc"], args.basin_cut)
    gp.fit(x_u, rows["y"])
    wall = ag.WarpedChi2GP(warp="log1p", warp_scale=15_000.0, noise_chi2_floor=250.0)  # v2 wall guard
    wall.fit(x_u, rows["y"])
    fun, z0, fmin = gp_mean_minimum(gp, gp.X_tr_np, gp.dy_tr_np, adapter.sample_feasible_sobol(20, seed=args.seed))
    free = [i for i in range(len(z0)) if 0.01 < z0[i] < 0.99]
    rng = np.random.default_rng(args.seed)
    # local boxes around EVERY basin model and the GP-mean minimiser (boxes are clipped exactly at the bounds,
    # where the best models sit in mscale, u and rscale)
    centres = np.vstack([gp.X_tr_np, z0[None, :]])
    cand_u, extra_lp, n_wall = candidates(adapter, wall, centres, z0, args, rng)
    mu, sd = gp.predict_dy(cand_u)
    jm = adapter.names.index("m-bh")
    train_nearest = nearest_candidate_indices(cand_u, gp.X_tr_np, gp.lengthscales)
    ctx = {
        "gp": gp,
        "mu": mu,
        "sd": sd,
        "cand_u": cand_u,
        "theta": adapter.unit_to_theta(cand_u),
        "extra_lp": extra_lp,
        "n_draws": args.n_draws,
        "n_cand_max": args.n_cand_max,
        "seed": args.seed,
        "jm": jm,
        "names": adapter.names,
        "nn": nn_scaled_distance(cand_u, gp.X_tr_np, gp.lengthscales),
        "nn_thr": train_nn_threshold(gp.X_tr_np, gp.lengthscales),
        "train_nearest": train_nearest,
        "sigma_mc": sig["sigma_mc"],
        "lo": adapter.lo,
        "hi": adapter.hi,
        "train_theta": adapter.unit_to_theta(gp.X_tr_np),
    }
    post = {n: posterior_for_kappa(n, k, ctx, rng) for n, k in kap["kappas"].items()}
    lap = laplace_sd(fun, z0, free, list(kap["kappas"].values()), jm, adapter.span[jm])
    return {
        "tables": args.tables,
        "min_iter": int(args.min_iter),
        "n_models": len(rows["y"]),
        "n_basin": len(gp.dy_tr_np),
        "n_repeated_parameter_rows": rows["n_repeated_parameter_rows"],
        "y_min": gp.y_min,
        "best_model": rows["src"][int(np.argmin(rows["y"]))],
        "sigma_mc": sig,
        "kappa": kap,
        "escape_mode": adapter.escape_mode,
        "names": adapter.names,
        "lengthscales_unit": gp.lengthscales.tolist(),
        "n_cand_after_wall": len(cand_u),
        "n_wall_excluded": n_wall,
        "gpmean_min": {
            "theta": adapter.unit_to_theta(z0)[0].tolist(),
            "dy": fmin,
            "free_dims": [adapter.names[i] for i in free],
            "below_best_model_by_gt_2sigma_mc": bool(fmin < -2.0 * sig["sigma_mc"]),
            "laplace_sd_log10MBH_by_kappa": lap,
        },
        "posterior": post,
    }


def report(s: dict) -> str:
    gm = s["gpmean_min"]
    lines = [
        f"models {s['n_models']} (basin {s['n_basin']}, min_iter {s.get('min_iter', '?')}), "
        f"best {s['best_model']}, y_min {s['y_min']:.1f}",
        f"sigma_mc {s['sigma_mc']['sigma_mc']:.1f} ({s['sigma_mc']['source']}); escape {s['escape_mode']}",
        f"GP-mean min dy {gm['dy']:+.0f} at log M_BH {gm['theta'][s['names'].index('m-bh')]:.3f}"
        f" (extrapolated below best model: {gm['below_best_model_by_gt_2sigma_mc']})",
        f"{'kappa':>16} {'M_BH q16/q50/q84 (GP-marg)':>28} {'(GP-mean)':>24} {'ESS/draw':>8} {'far':>5}"
        f" {'Laplace x/':>10}",
    ]
    for n, p in s["posterior"].items():
        lap = gm["laplace_sd_log10MBH_by_kappa"].get(str(p["kappa"]))
        label = f"{n}={p['kappa']:.4g}"
        m, g = p["MBH_q16_q50_q84_marg"], p["MBH_q16_q50_q84_gpmean"]
        lines.append(
            f"{label:>16} {m[0]:8.0f} {m[1]:8.0f} {m[2]:8.0f}   "
            f"{g[0]:7.0f} {g[1]:7.0f} {g[2]:7.0f} {p['median_per_draw_ess']:8.1f} "
            f"{p['extrapolation']['mass_beyond_nn_thr']:5.2f} "
            f"{(10**lap if lap is not None else float('nan')):10.3f}"
            + ("  SURROGATE-LIMITED" if p["surrogate_limited"] else "")
            + ("  CANDIDATE-RESOLUTION-LIMITED" if p["candidate_resolution_limited"] else "")
        )
    return "\n".join(lines)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default=GRID_CONFIG, help="DYNAMITE config (parameter space, triaxial validity)")
    ap.add_argument("--tables", nargs="+", default=[GRID_TABLE], help="all_models tables to merge (grid + lowmbh)")
    ap.add_argument(
        "--min-iter",
        type=int,
        default=6,
        help="drop rows with which_iter below this (default 6: turbo-era only; 0 = all)",
    )
    ap.add_argument("--sigma-mc", type=float, default=None, help="orbit-library noise of kinchi2 (chi2 units)")
    ap.add_argument("--rerun-tables", nargs="*", default=[], help="seed-replica all_models tables -> pooled sigma_mc")
    ap.add_argument("--kappa", type=float, default=None, help="measured global kappa")
    ap.add_argument("--kappa-json", default=None, help="glob of ab_scorecard JSONs, e.g. posterior_scale_kappa_*.json")
    ap.add_argument("--nll-key", default="nll_exact_shape", choices=["nll_exact_shape", "nll_exact_ext"])
    ap.add_argument("--kappa-vdb", type=float, default=KAPPA_VDB)
    ap.add_argument("--escape-mode", default="off", choices=["off", "prior", "hard"])
    ap.add_argument("--basin-cut", type=float, default=50_000.0)
    ap.add_argument("--n-cand", type=int, default=16384, help="mixture candidates (before feasibility/wall cuts)")
    ap.add_argument("--alpha-uniform", type=float, default=0.5, help="uniform share of the candidate mixture")
    ap.add_argument("--box-half-width", type=float, default=0.05, help="local box half-width (unit space)")
    ap.add_argument("--n-cand-max", type=int, default=3000)
    ap.add_argument("--n-draws", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1)
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    s = run(args)
    Path(args.out_dir, "posterior_kappa_summary.json").write_text(json.dumps(s, indent=1))
    txt = report(s)
    Path(args.out_dir, "posterior_kappa_report.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
