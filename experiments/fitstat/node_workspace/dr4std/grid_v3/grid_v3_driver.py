#!/usr/bin/env python3
"""Grid v3 3-Wave GP-Weighted Sobol Active-Infill Driver (252 models = 21 batches of 12).

Implements the user-approved 252-model Grid v3 design on the locked production stack
(DPRKN8 + fix1b + mf_wseqp + DYNAMITE_PM_FLOAT32=1 + pack_v2_gg_floor):
  - Wave 1 (N =   0 -> 120, 10 batches of 12): Global space-filling feasible scrambled Sobol
    across the full widened prior box (log10 M_BH [2,5], log10 mscale [-0.3,1.0],
    log10 rscale [-0.3,0.5], ml [2.1,3.4], q/p/u, optional alpha_seg [0,1.5]).
  - Wave 2 (N = 120 -> 180,  5 batches of 12): Batched GP-weighted Sobol active infill
    maximising a(theta) = p_GP(theta) * sigma_GP(theta) with exact Kriging-Believer Schur
    variance downdates targeting the 3-sigma credible region (T_wave2, default adaptive
    max(t_wave2, 0.75 * basin_sd) so the acquisition neither explodes nor collapses).
  - Wave 3 (N = 180 -> 240,  5 batches of 12): Tighter GP-weighted Sobol active infill
    concentrating inside the 3-sigma credible region (T_wave3) for high-precision pocoMC
    marginalisation and evidence (ln Z) accuracy (< 5-10% GP interpolation error).
  - Final Verify & Replica Batch (N = 240 -> 252, 1 batch of 12):
    6 pre-registered blind IID verification draws from p_GP(theta) + 6 ml-perturbed
    replicas (3 at best + 3 at #2 distinct basin model) to certify OOS z-scores and
    measure sigma_mc directly on Grid v3.

Key invariants:
  - Fixed model budget (252 models = 21 batches of 12); NO early stop gate.
  - NO escape cut in design (fast stars enter only as soft likelihood in run_grid_v3_pocomc.py).
  - Fixed-noise LinLog Matérn-5/2 ARD GP matching run_grid_v3_pocomc.py (sigma_mc measured from
    Wave-3 fix1b+mf_wseqp replicas; tiny under fix1b+mf_wseqp).
  - Resumable from all_models.ecsv; never touches production dr4std/grid/.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import faulthandler
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
faulthandler.enable()

import numpy as np  # noqa: E402
from astropy.table import Table  # noqa: E402
from scipy.stats import qmc  # noqa: E402

_SAVED_AFFINITY = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None


def _restore_affinity() -> None:
    if _SAVED_AFFINITY is not None and hasattr(os, "sched_setaffinity"):
        with contextlib.suppress(OSError):
            os.sched_setaffinity(0, _SAVED_AFFINITY)


import torch  # noqa: E402

torch.set_num_threads(min(4, os.cpu_count() or 4))
torch.set_num_interop_threads(1)
_restore_affinity()

from botorch.fit import fit_gpytorch_mll  # noqa: E402
from botorch.models import SingleTaskGP  # noqa: E402
from botorch.models.transforms.outcome import Standardize  # noqa: E402
from gpytorch.kernels import MaternKernel, ScaleKernel  # noqa: E402
from gpytorch.mlls import ExactMarginalLogLikelihood  # noqa: E402
from gpytorch.priors import GammaPrior  # noqa: E402

try:
    from threadpoolctl import threadpool_info

    for _info in threadpool_info():
        if _info.get("internal_api") == "mkl":
            _mkl = ctypes.CDLL(_info["filepath"])
            os.register_at_fork(
                after_in_child=lambda _m=_mkl: _m.MKL_Set_Num_Threads_Local(
                    int(os.environ.get("MKL_NUM_THREADS", "16"))
                )
            )
            break
except Exception:  # noqa: BLE001
    pass


class LinLogFixedNoiseGP:
    """Matérn-5/2 ARD GP on [0,1]^d with linlog warp and fixed observation noise sigma_mc."""

    def __init__(self, sigma_mc: float = 5.0, basin_cut: float = 2500.0) -> None:
        self.sigma_mc = float(sigma_mc)
        self.basin_cut = float(basin_cut)
        self.y_min = 0.0
        self.gp: SingleTaskGP | None = None
        self.lengthscales: np.ndarray | None = None

    def fwd(self, dy: np.ndarray) -> np.ndarray:
        c = self.basin_cut
        return np.where(dy <= c, dy, c + c * np.log1p(np.maximum(0.0, dy - c) / c))

    def fwd_deriv(self, dy: np.ndarray) -> np.ndarray:
        c = self.basin_cut
        return np.where(dy <= c, 1.0, c / (c + np.maximum(0.0, dy - c)))

    def inv(self, g: np.ndarray) -> np.ndarray:
        c = self.basin_cut
        return np.where(g <= c, g, c + c * np.expm1(np.clip((g - c) / c, 0.0, 20.0)))

    def fit(self, X_u: np.ndarray, y_raw: np.ndarray) -> None:
        self.y_min = float(np.min(y_raw))
        dy = np.asarray(y_raw, float) - self.y_min
        g = self.fwd(dy)
        sig_g = np.maximum(self.sigma_mc * self.fwd_deriv(dy), max(0.25 * self.sigma_mc, 0.25))
        x_t = torch.tensor(X_u, dtype=torch.double)
        g_t = torch.tensor(g[:, None], dtype=torch.double)
        var_t = torch.tensor((sig_g**2)[:, None], dtype=torch.double)
        cov = ScaleKernel(
            MaternKernel(nu=2.5, ard_num_dims=x_t.shape[1], lengthscale_prior=GammaPrior(3.0, 6.0)),
            outputscale_prior=GammaPrior(2.0, 0.15),
        )
        gp = SingleTaskGP(x_t, g_t, train_Yvar=var_t, covar_module=cov, outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        gp.eval()
        self.gp = gp
        self.lengthscales = gp.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel().copy()
        _restore_affinity()

    def predict_g(self, X_u: np.ndarray, *, full_cov: bool = False) -> tuple[np.ndarray, np.ndarray]:
        assert self.gp is not None
        with torch.no_grad():
            post = self.gp.posterior(torch.tensor(X_u, dtype=torch.double))
            mu = post.mean.cpu().numpy().ravel()
            if full_cov:
                cov = post.mvn.covariance_matrix.cpu().numpy()
                return mu, 0.5 * (cov + cov.T)
            sd = post.variance.clamp_min(1e-12).sqrt().cpu().numpy().ravel()
            return mu, sd


class ParAdapter:
    """Thin DYNAMITE ParameterSpace <-> unit-cube adapter (triaxiality check only, NO escape cut)."""

    def __init__(self, config) -> None:
        self.config = config
        self.parspace = config.parspace
        self.stars = config.system.get_unique_triaxial_visible_component()
        self.free_idx = [i for i, p in enumerate(self.parspace) if not p.fixed]
        self.free_params = [self.parspace[i] for i in self.free_idx]
        self.names = [p.name for p in self.free_params]
        self.lo = np.array([float(p.par_generator_settings["lo"]) for p in self.free_params])
        self.hi = np.array([float(p.par_generator_settings["hi"]) for p in self.free_params])
        self.log_mask = np.array([bool(p.logarithmic) for p in self.free_params])
        self.qobs = float(self.stars.qobs)
        self.qpu_idx = {
            p.name.split("-")[0]: j
            for j, p in enumerate(self.free_params)
            if p.name.split("-")[0] in ("q", "p", "u")
        }

    @property
    def dim(self) -> int:
        return len(self.free_params)

    def unit_to_raw(self, u: np.ndarray) -> np.ndarray:
        return self.lo + u * (self.hi - self.lo)

    def raw_to_phys(self, raw: np.ndarray) -> np.ndarray:
        return np.where(self.log_mask, 10.0**raw, raw)

    def table_to_xy(self, tbl: Table, which_chi2: str = "kinchi2") -> tuple[np.ndarray, np.ndarray]:
        # Use physical masses (sf**2 rescaled) whenever reuse_orblib_across_ml is active
        phys_tbl = self.config.all_models.get_physical_parameter_table() if tbl is self.config.all_models.table else tbl
        ok = np.asarray(phys_tbl["all_done"], bool) & np.isfinite(np.asarray(phys_tbl[which_chi2], float))
        rows = phys_tbl[ok]
        if len(rows) == 0:
            return np.empty((0, self.dim)), np.empty(0)
        xs = []
        for r in rows:
            raw = np.array(
                [np.log10(float(r[p.name])) if p.logarithmic else float(r[p.name]) for p in self.free_params]
            )
            xs.append(np.clip((raw - self.lo) / (self.hi - self.lo), 0.0, 1.0))
        return np.asarray(xs, float), np.asarray(rows[which_chi2], float)

    def feasible_mask(self, X_u: np.ndarray) -> np.ndarray:
        in_box = np.all((X_u >= 0.0) & (X_u <= 1.0), axis=1)
        if not self.qpu_idx:
            return in_box
        raw = self.unit_to_raw(X_u)
        q = raw[:, self.qpu_idx["q"]]
        p = raw[:, self.qpu_idx["p"]]
        u = raw[:, self.qpu_idx["u"]]
        tri = (q <= p) & (u >= np.maximum(q / self.qobs, p)) & (u <= np.minimum(p / self.qobs, 1.0))
        ok = in_box & tri
        for i in np.where(ok)[0]:
            if not self.stars.validate_parset({"q": float(q[i]), "p": float(p[i]), "u": float(u[i])}):
                ok[i] = False
        return ok

    def sample_sobol(self, n: int, seed: int) -> np.ndarray:
        eng = qmc.Sobol(d=self.dim, scramble=True, seed=seed)
        parts: list[np.ndarray] = []
        tot = 0
        while tot < n:
            u = eng.random(4096)
            ok = self.feasible_mask(u)
            if np.any(ok):
                parts.append(u[ok])
                tot += int(np.sum(ok))
        return np.vstack(parts)[:n]

    def unit_to_row(self, u_1d: np.ndarray, which_iter: int) -> dict:
        phys = self.raw_to_phys(self.unit_to_raw(u_1d))
        row = {p.name: float(p.par_value) for p in self.parspace}
        for name, val in zip(self.names, phys, strict=True):
            row[name] = float(val)
        row.update(
            {
                "which_iter": int(which_iter),
                "orblib_done": False,
                "weights_done": False,
                "all_done": False,
                "chi2": np.nan,
                "kinchi2": np.nan,
                "kinmapchi2": np.nan,
                "directory": "",
                "time_modified": "",
            }
        )
        return row


def build_candidate_pool(adapter: ParAdapter, X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> np.ndarray:
    """16k feasible Sobol + multi-scale local pool around top 16 models."""
    glob = adapter.sample_sobol(8000, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    top = X_tr[np.argsort(y_tr)[: min(16, len(y_tr))]]
    loc_parts: list[np.ndarray] = []
    got = 0
    while got < 8000:
        base = top[rng.integers(0, len(top), size=2000)]
        scale = rng.choice([0.04, 0.10, 0.22], size=(2000, 1))
        prop = np.clip(base + rng.normal(0.0, 1.0, size=base.shape) * scale, 0.0, 1.0)
        ok = adapter.feasible_mask(prop)
        if np.any(ok):
            loc_parts.append(prop[ok])
            got += int(np.sum(ok))
    return np.vstack([glob, np.vstack(loc_parts)[:8000]])


def select_gp_weighted_sobol_batch(
    gp: LinLogFixedNoiseGP,
    cand: np.ndarray,
    batch_size: int,
    temp: float,
) -> tuple[np.ndarray, float]:
    """Batched GP-weighted Sobol active infill: a(theta) = p_GP(theta) * sigma_GP(theta) with KB downdates."""
    mu_g, sd_g = gp.predict_g(cand, full_cov=False)
    mu_dy = gp.inv(mu_g)
    mu_shift = mu_dy - float(np.min(mu_dy))
    basin_sd = float(np.median(sd_g[np.argsort(mu_shift)[: min(400, len(mu_shift))]]))
    t_eff = max(float(temp), 0.75 * basin_sd)

    log_p0 = -0.5 * mu_shift / t_eff
    score0 = np.exp(np.clip(log_p0, -700.0, 0.0)) * sd_g
    top_idx = np.argsort(score0)[-min(3000, len(cand)) :]
    C = cand[top_idx]
    p_c = np.exp(np.clip(log_p0[top_idx], -700.0, 0.0))

    _, cov = gp.predict_g(C, full_cov=True)
    var = np.maximum(1e-12, np.diag(cov).copy())
    chosen = []
    used = np.zeros(len(C), dtype=bool)
    for _ in range(batch_size):
        sc = p_c * np.sqrt(var)
        sc[used] = -1.0
        j = int(np.argmax(sc))
        chosen.append(C[j])
        used[j] = True
        denom = var[j] + gp.sigma_mc**2
        col = cov[:, j].copy()
        cov -= np.outer(col, col) / denom
        var = np.maximum(1e-12, np.diag(cov).copy())
    return np.asarray(chosen), t_eff


def select_verify_and_replicas(
    gp: LinLogFixedNoiseGP,
    adapter: ParAdapter,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    out_dir: Path,
    temp_verify: float,
    seed: int,
) -> np.ndarray:
    """6 pre-registered blind IID verification draws from p_GP(theta) + 6 ml-perturbed noise replicas."""
    cand = build_candidate_pool(adapter, X_tr, y_tr, seed=seed)
    mu_g, sd_g = gp.predict_g(cand, full_cov=False)
    mu_dy = gp.inv(mu_g)
    lw = -0.5 * (mu_dy - np.min(mu_dy)) / max(temp_verify, 1.0)
    w = np.exp(lw - np.max(lw))
    w /= w.sum()
    rng = np.random.default_rng(seed + 99)
    idx_v = rng.choice(len(cand), size=6, replace=False, p=w)
    X_ver = cand[idx_v]
    prereg = {
        "n_train": int(len(y_tr)),
        "y_min_train": float(gp.y_min),
        "sigma_mc_assumed": float(gp.sigma_mc),
        "temp_verify": float(temp_verify),
        "verify_points_unit": X_ver.tolist(),
        "pred_dy": mu_dy[idx_v].tolist(),
        "pred_sd_lat": sd_g[idx_v].tolist(),
        "pred_sd_tot": np.sqrt(sd_g[idx_v] ** 2 + gp.sigma_mc**2).tolist(),
    }
    (out_dir / "preregister_verify.json").write_text(json.dumps(prereg, indent=2) + "\n")

    order = np.argsort(y_tr)
    p1 = X_tr[order[0]]
    p2 = p1
    for k in order[1:]:
        if float(np.linalg.norm(X_tr[k] - p1)) > 0.05:
            p2 = X_tr[k]
            break
    j_ml = adapter.names.index("ml")
    reps = []
    for base_p in (p1, p2):
        for eps in (1e-6, -1e-6, 2e-6):
            r = base_p.copy()
            r[j_ml] = float(np.clip(r[j_ml] + eps, 0.0, 1.0))
            reps.append(r)
    return np.vstack([X_ver, np.asarray(reps)])


def run_batch(dyn, config, adapter: ParAdapter, X_batch: np.ndarray, which_iter: int) -> None:
    for u in X_batch:
        config.all_models.table.add_row(adapter.unit_to_row(u, which_iter))
    config.all_models.save()

    class _NoOpGen:
        status = {"stop": False}

        def generate(self, current_models=None):
            return

    dyn.model_iterator.PooledModelIterator(config=config, par_generator=_NoOpGen(), do_dummy_run=False).run_iteration()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Grid v3 3-wave GP-weighted Sobol driver (252 models).")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--sigma-mc", type=float, default=5.0, help="Fixed basin library noise on pack_v2_gg_floor [chi2 units].")
    ap.add_argument("--basin-cut", type=float, default=2500.0, help="Linlog warp knee on pack_v2_gg_floor [chi2 units].")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--n-wave1", type=int, default=120, help="Wave 1 space-filling Sobol models (10x12).")
    ap.add_argument("--n-wave2", type=int, default=60, help="Wave 2 GP-weighted Sobol models (5x12).")
    ap.add_argument("--n-wave3", type=int, default=60, help="Wave 3 tight GP-weighted Sobol models (5x12).")
    ap.add_argument("--t-wave2", type=float, default=60.0, help="Floor temperature for Wave 2 p_GP * sigma_GP (floored chi2 scale).")
    ap.add_argument("--t-wave3", type=float, default=20.0, help="Floor temperature for Wave 3 p_GP * sigma_GP (floored chi2 scale).")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dry-run", action="store_true", help="Print schedule and exit without running models.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    # Guard against adelie/__init__.py setting OMP_PROC_BIND=TRUE / GOMP_SPINCOUNT=1000000 on import
    os.environ["OMP_PROC_BIND"] = "false"
    os.environ["GOMP_SPINCOUNT"] = "0"
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    os.environ["OMP_NUM_THREADS"] = "1"
    import dynamite as dyn  # noqa: PLC0415
    os.environ["OMP_PROC_BIND"] = "false"
    os.environ["GOMP_SPINCOUNT"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"

    config = dyn.config_reader.Configuration(
        str(args.config), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    out_dir = Path(config.settings.io_settings["output_directory"])
    assert "/dr4std/grid_v3/NGC5139_output" in str(out_dir), f"Refusing unsafe output_directory: {out_dir}"

    adapter = ParAdapter(config)
    n_target = args.n_wave1 + args.n_wave2 + args.n_wave3 + args.batch_size
    print(
        f"Grid v3 driver (3-wave GP-weighted Sobol): d={adapter.dim} ({adapter.names}), "
        f"budget={n_target} ({args.n_wave1} Sobol + {args.n_wave2} W2[T>={args.t_wave2:.0f}] + "
        f"{args.n_wave3} W3[T>={args.t_wave3:.0f}] + {args.batch_size} verify/rep), sigma_mc={args.sigma_mc}",
        flush=True,
    )
    if args.dry_run:
        return

    tbl = config.all_models.table
    if len(tbl) > 0 and not bool(np.all(np.asarray(tbl["all_done"], bool))):
        print("Resuming incomplete models in all_models.ecsv...", flush=True)
        run_batch(dyn, config, adapter, np.empty((0, adapter.dim)), which_iter=int(np.max(tbl["which_iter"])))

    while True:
        X_tr, y_tr = adapter.table_to_xy(config.all_models.table)
        n_done = len(y_tr)
        if n_done >= n_target:
            print(f"=== Grid v3 COMPLETE: {n_done}/{n_target} models, best kinchi2={np.min(y_tr):.2f} ===", flush=True)
            break

        which_iter = int(np.max(config.all_models.table["which_iter"])) + 1 if len(config.all_models.table) else 0
        t0 = time.perf_counter()
        if n_done < args.n_wave1:
            sobol_all = adapter.sample_sobol(args.n_wave1, seed=args.seed)
            batch = sobol_all[n_done : min(args.n_wave1, n_done + args.batch_size)]
            phase = "wave1_sobol"
        elif n_done < args.n_wave1 + args.n_wave2 + args.n_wave3:
            gp = LinLogFixedNoiseGP(sigma_mc=args.sigma_mc, basin_cut=args.basin_cut)
            gp.fit(X_tr, y_tr)
            t_floor = args.t_wave2 if n_done < args.n_wave1 + args.n_wave2 else args.t_wave3
            cand = build_candidate_pool(adapter, X_tr, y_tr, seed=args.seed + which_iter)
            batch, t_eff = select_gp_weighted_sobol_batch(gp, cand, args.batch_size, temp=t_floor)
            w_tag = "wave2" if n_done < args.n_wave1 + args.n_wave2 else "wave3"
            phase = f"{w_tag}_gp_sobol_T{int(t_eff)}"
            print(f"[iter {which_iter}] GP ls={np.round(gp.lengthscales, 3).tolist()} min={gp.y_min:.2f} T_eff={t_eff:.1f}", flush=True)
        else:
            gp = LinLogFixedNoiseGP(sigma_mc=args.sigma_mc, basin_cut=args.basin_cut)
            gp.fit(X_tr, y_tr)
            batch = select_verify_and_replicas(gp, adapter, X_tr, y_tr, out_dir, args.t_wave3, seed=args.seed + 500)
            phase = "phase_verify_replicas"

        print(f"[iter {which_iter}] Launching {len(batch)} models ({phase}, n_done={n_done}->{n_done + len(batch)})", flush=True)
        run_batch(dyn, config, adapter, batch, which_iter=which_iter)
        print(f"[iter {which_iter}] Finished in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
