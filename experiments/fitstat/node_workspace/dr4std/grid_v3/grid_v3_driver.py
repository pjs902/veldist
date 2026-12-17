#!/usr/bin/env python3
"""Grid v3 Fixed-Noise Basin-Targeted BAPE Driver (252 models = 21 batches of 12).

Replaces DYNAMITE's BayesOptGenerator and legacy active_gp_inference v1/v2 for Grid v3
(docs/handover-2026-12-16/15-gp-pocomc-audit.md & 26-optionb-gridv3-design.md):
  - NO escape cut in design (fast stars enter ONLY as soft likelihood in posterior_kappa.py).
  - NO pocoMC and NO early stop gate (fixed model budget: 252 models = 21 batches of 12).
  - FIXED observation noise sigma_mc (from Track-1 KL replica measurement, default 250.0)
    mapped cleanly through a linlog warp (linear for dy <= 30k, smooth log above so far-field
    walls stay informative without distorting the basin). Exact Matérn-5/2 ARD GP with BoTorch
    Gamma priors matching posterior_kappa.py inside the basin.
  - Schedule (all multiples of 12 -> 100% 64-core pool utilization):
      Phase 1  (N =   0 ->  48,  4 batches): feasible scrambled Sobol across full prior box
      Phase 2a (N =  48 -> 120,  6 batches): fixed-noise KB-BAPE at T_acq = 2000 (discovery)
      Phase 2b (N = 120 -> 240, 10 batches): fixed-noise KB-BAPE at T_acq = 1000 (densification)
      Phase 3  (N = 240 -> 252,  1 batch)  : 6 pre-registered blind IID basin verification points
                                             + 6 ml-perturbed noise replicas (3 at best + 3 at #2)
  - Resumable from all_models.ecsv; never touches production dr4std/grid/.
  - Uses $W/dynamite-prod via PooledModelIterator + _NoOpGen with CPU affinity & MKL guards.

Usage (always via run_grid_v3.sh / $W/launch.sh after check_grid_v3_gate.py passes):
  PYTHONPATH=$W/dynamite-prod ENV_mkl/bin/python -u grid_v3_driver.py --config config_draft.yaml --sigma-mc 250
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
from scipy.special import roots_hermitenorm  # noqa: E402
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

GH_X, GH_W = roots_hermitenorm(15)
GH_W = GH_W / np.sqrt(2.0 * np.pi)


class LinLogFixedNoiseGP:
    """Matérn-5/2 ARD GP on [0,1]^d with linlog warp and fixed observation noise sigma_mc."""

    def __init__(self, sigma_mc: float = 250.0, basin_cut: float = 30000.0) -> None:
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
        sig_g = np.maximum(self.sigma_mc * self.fwd_deriv(dy), 1.0)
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


def bape_sd(mu_dy: np.ndarray, sd: np.ndarray, temp: float) -> np.ndarray:
    arg = np.clip(-(mu_dy[:, None] + sd[:, None] * GH_X[None, :]) / (2.0 * temp), -700.0, 50.0)
    vals = np.exp(arg)
    m1 = vals @ GH_W
    m2 = (vals**2) @ GH_W
    return np.sqrt(np.maximum(0.0, m2 - m1**2))


class ParAdapter:
    """Thin DYNAMITE ParameterSpace <-> unit-cube adapter (triaxiality check only, NO escape cut)."""

    def __init__(self, config) -> None:
        self.parspace = config.parspace
        self.stars = config.system.get_unique_triaxial_visible_component()
        self.free_idx = [i for i, p in enumerate(self.parspace) if not p.fixed]
        self.free_params = [self.parspace[i] for i in self.free_idx]
        self.names = [p.name for p in self.free_params]
        self.lo = np.array([float(p.par_generator_settings["lo"]) for p in self.free_params])
        self.hi = np.array([float(p.par_generator_settings["hi"]) for p in self.free_params])
        self.log_mask = np.array([bool(p.logarithmic) for p in self.free_params])
        self.qobs = float(self.stars.qobs)
        self.qpu_idx = {p.name.split("-")[0]: j for j, p in enumerate(self.free_params) if p.name.split("-")[0] in ("q", "p", "u")}

    @property
    def dim(self) -> int:
        return len(self.free_params)

    def unit_to_raw(self, u: np.ndarray) -> np.ndarray:
        return self.lo + u * (self.hi - self.lo)

    def raw_to_phys(self, raw: np.ndarray) -> np.ndarray:
        return np.where(self.log_mask, 10.0**raw, raw)

    def table_to_xy(self, tbl: Table, which_chi2: str = "kinchi2") -> tuple[np.ndarray, np.ndarray]:
        ok = np.asarray(tbl["all_done"], bool) & np.isfinite(np.asarray(tbl[which_chi2], float))
        rows = tbl[ok]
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
        # Exact DYNAMITE validate_parset check on passing rows
        for i in np.where(ok)[0]:
            if not self.stars.validate_parset({"q": float(q[i]), "p": float(p[i]), "u": float(u[i])}):
                ok[i] = False
        return ok

    def sample_sobol(self, n: int, seed: int) -> np.ndarray:
        eng = qmc.Sobol(d=self.dim, scramble=True, seed=seed)
        parts: list[np.ndarray] = []
        tot = 0
        while tot < n:
            u = eng.random(2048)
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
    """Defensive 10k feasible candidate pool: 5k global Sobol + 5k multi-scale local around top 12."""
    glob = adapter.sample_sobol(5000, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    top = X_tr[np.argsort(y_tr)[: min(12, len(y_tr))]]
    loc_parts: list[np.ndarray] = []
    got = 0
    while got < 5000:
        base = top[rng.integers(0, len(top), size=1500)]
        scale = rng.choice([0.05, 0.12, 0.25], size=(1500, 1))
        prop = np.clip(base + rng.normal(0.0, 1.0, size=base.shape) * scale, 0.0, 1.0)
        ok = adapter.feasible_mask(prop)
        if np.any(ok):
            loc_parts.append(prop[ok])
            got += int(np.sum(ok))
    return np.vstack([glob, np.vstack(loc_parts)[:5000]])


def select_bape_kb_batch(gp: LinLogFixedNoiseGP, cand: np.ndarray, batch_size: int, temp: float) -> np.ndarray:
    """Select batch_size points via 15-pt GH BAPE with exact rank-1 Schur Kriging-Believer downdates."""
    mu_g, sd_g = gp.predict_g(cand, full_cov=False)
    mu_dy = gp.inv(mu_g)
    mu_shift = mu_dy - float(min(0.0, np.min(mu_dy)))
    sc0 = bape_sd(mu_shift, sd_g, temp)
    top_idx = np.argsort(sc0)[-min(3000, len(cand)) :]
    C = cand[top_idx]
    mu_c = mu_shift[top_idx]
    _, cov = gp.predict_g(C, full_cov=True)
    var = np.maximum(1e-12, np.diag(cov).copy())
    chosen = []
    used = np.zeros(len(C), dtype=bool)
    for _ in range(batch_size):
        sc = bape_sd(mu_c, np.sqrt(var), temp)
        sc[used] = -1.0
        j = int(np.argmax(sc))
        chosen.append(C[j])
        used[j] = True
        denom = var[j] + gp.sigma_mc**2
        col = cov[:, j].copy()
        cov -= np.outer(col, col) / denom
        var = np.maximum(1e-12, np.diag(cov).copy())
    return np.asarray(chosen)


def select_phase3_verify_and_replicas(
    gp: LinLogFixedNoiseGP,
    adapter: ParAdapter,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    out_dir: Path,
    seed: int,
) -> np.ndarray:
    """6 pre-registered blind IID basin verification points + 6 ml-perturbed noise replicas (3 best + 3 #2)."""
    cand = build_candidate_pool(adapter, X_tr, y_tr, seed=seed)
    mu_g, sd_g = gp.predict_g(cand, full_cov=False)
    mu_dy = gp.inv(mu_g)
    lw = -0.5 * (mu_dy - np.min(mu_dy)) / 1000.0
    w = np.exp(lw - np.max(lw))
    w /= w.sum()
    rng = np.random.default_rng(seed + 99)
    idx_v = rng.choice(len(cand), size=6, replace=False, p=w)
    X_ver = cand[idx_v]
    # Pre-register blind predictions before running
    prereg = {
        "n_train": int(len(y_tr)),
        "y_min_train": float(gp.y_min),
        "sigma_mc_assumed": float(gp.sigma_mc),
        "verify_points_unit": X_ver.tolist(),
        "pred_dy": mu_dy[idx_v].tolist(),
        "pred_sd_lat": sd_g[idx_v].tolist(),
        "pred_sd_tot": np.sqrt(sd_g[idx_v] ** 2 + gp.sigma_mc**2).tolist(),
    }
    (out_dir / "preregister_verify.json").write_text(json.dumps(prereg, indent=2) + "\n")

    # 6 ml-perturbed replicas: 3 at best model, 3 at second-best distinct model (|dx| > 0.05)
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
    ap = argparse.ArgumentParser(description="Grid v3 fixed-noise basin-targeted BAPE driver (252 models).")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--sigma-mc", type=float, default=250.0, help="Fixed basin library noise [chi2 units].")
    ap.add_argument("--basin-cut", type=float, default=30000.0, help="Linlog warp knee [chi2 units].")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--n-sobol", type=int, default=48, help="Phase 1 space-filling Sobol models (4x12).")
    ap.add_argument("--n-discover", type=int, default=72, help="Phase 2a BAPE discovery models at T=2000 (6x12).")
    ap.add_argument("--n-refine", type=int, default=120, help="Phase 2b BAPE densification models at T=1000 (10x12).")
    ap.add_argument("--t-discover", type=float, default=2000.0)
    ap.add_argument("--t-refine", type=float, default=1000.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dry-run", action="store_true", help="Print schedule and exit without running models.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    import dynamite as dyn  # noqa: PLC0415

    config = dyn.config_reader.Configuration(
        str(args.config), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    out_dir = Path(config.settings.io_settings["output_directory"])
    assert "/dr4std/grid_v3/NGC5139_output" in str(out_dir), f"Refusing unsafe output_directory: {out_dir}"

    adapter = ParAdapter(config)
    n_target = args.n_sobol + args.n_discover + args.n_refine + args.batch_size
    print(
        f"Grid v3 driver: d={adapter.dim} ({adapter.names}), budget={n_target} models "
        f"({args.n_sobol} Sobol + {args.n_discover} T={args.t_discover:.0f} + "
        f"{args.n_refine} T={args.t_refine:.0f} + {args.batch_size} verify/rep), sigma_mc={args.sigma_mc}",
        flush=True,
    )
    if args.dry_run:
        return

    # Resume any incomplete models first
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
        if n_done < args.n_sobol:
            sobol_all = adapter.sample_sobol(args.n_sobol, seed=args.seed)
            batch = sobol_all[n_done : min(args.n_sobol, n_done + args.batch_size)]
            phase = "phase1_sobol"
        elif n_done < args.n_sobol + args.n_discover + args.n_refine:
            gp = LinLogFixedNoiseGP(sigma_mc=args.sigma_mc, basin_cut=args.basin_cut)
            gp.fit(X_tr, y_tr)
            temp = args.t_discover if n_done < args.n_sobol + args.n_discover else args.t_refine
            cand = build_candidate_pool(adapter, X_tr, y_tr, seed=args.seed + which_iter)
            batch = select_bape_kb_batch(gp, cand, args.batch_size, temp=temp)
            phase = f"phase2_bape_T{int(temp)}"
            print(f"[iter {which_iter}] GP ls={np.round(gp.lengthscales, 3).tolist()} min={gp.y_min:.2f}", flush=True)
        else:
            gp = LinLogFixedNoiseGP(sigma_mc=args.sigma_mc, basin_cut=args.basin_cut)
            gp.fit(X_tr, y_tr)
            batch = select_phase3_verify_and_replicas(gp, adapter, X_tr, y_tr, out_dir, seed=args.seed + 500)
            phase = "phase3_verify_replicas"

        print(f"[iter {which_iter}] Launching {len(batch)} models ({phase}, n_done={n_done}->{n_done + len(batch)})", flush=True)
        run_batch(dyn, config, adapter, batch, which_iter=which_iter)
        print(f"[iter {which_iter}] Finished in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
