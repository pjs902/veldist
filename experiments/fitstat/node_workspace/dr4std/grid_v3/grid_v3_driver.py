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
import sys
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
with contextlib.suppress(RuntimeError):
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
            p.name.split("-")[0]: j for j, p in enumerate(self.free_params) if p.name.split("-")[0] in ("q", "p", "u")
        }

    @property
    def dim(self) -> int:
        return len(self.free_params)

    @property
    def gp_feature_names(self) -> list[str]:
        other_names = []
        qpu_vals = set(self.qpu_idx.values()) if len(self.qpu_idx) == 3 else set()
        for j in range(self.dim):
            if j in qpu_vals:
                continue
            other_names.append("m-bh-lin" if self.names[j] == "m-bh" else self.names[j])
        if len(self.qpu_idx) != 3:
            return other_names
        return [
            *other_names,
            "theta/90",
            self.names[self.qpu_idx["q"]],
            self.names[self.qpu_idx["p"]],
            "phi/90",
            "(psi-90)/45",
        ]

    def unit_to_raw(self, u: np.ndarray) -> np.ndarray:
        return self.lo + u * (self.hi - self.lo)

    def raw_to_phys(self, raw: np.ndarray) -> np.ndarray:
        return np.where(self.log_mask, 10.0**raw, raw)

    def to_gp_features(self, X_u: np.ndarray) -> np.ndarray:
        """Map unit-cube parameters to non-degenerate geometric GP features.

        - Maps log10(M_BH) -> linear normalized M_BH in [0, 1] (eliminates log-space Runge
          oscillation and the hallucinated M_BH=10^5 downturn; cuts iter-17 LOO MedAE 6.6x).
        - Replaces raw (q, p, u) with [theta/90, q_u, p_u, (psi-90)/45] so the GP kernel
          aligns with inclination (theta) and misalignment (psi-90) without colliding along
          the axisymmetric/principal-plane u = p crease.
        """
        X_arr = np.atleast_2d(np.asarray(X_u, dtype=float))
        raw = self.unit_to_raw(X_arr)
        qpu_vals = set(self.qpu_idx.values()) if len(self.qpu_idx) == 3 else set()
        cols = []
        for j in range(self.dim):
            if j in qpu_vals:
                continue
            if self.names[j] == "m-bh" and self.log_mask[j]:
                mbh_lo = 10.0 ** self.lo[j]
                mbh_hi = 10.0 ** self.hi[j]
                cols.append((10.0 ** raw[:, j] - mbh_lo) / (mbh_hi - mbh_lo))
            else:
                cols.append(X_arr[:, j])
        if len(self.qpu_idx) != 3:
            return np.column_stack(cols)
        iq, ip, iu = self.qpu_idx["q"], self.qpu_idx["p"], self.qpu_idx["u"]
        q, p, u = raw[:, iq], raw[:, ip], raw[:, iu]
        o2 = self.qobs * self.qobs
        q2, p2, u2 = q * q, p * p, u * u
        w1 = np.clip((u2 - q2) * (o2 * u2 - q2) / np.maximum((1.0 - q2) * (p2 - q2), 1e-18), 0.0, 1.0)
        # 1/w3 vanishes smoothly at u == p so psi_off = 0 with zero division-by-zero
        inv_w3 = np.maximum(
            (1.0 - u2) * (u2 - p2) * (o2 * u2 - q2) / np.maximum((1.0 - o2 * u2) * (p2 - o2 * u2) * (u2 - q2), 1e-18),
            0.0,
        )
        theta_norm = np.degrees(np.arccos(np.sqrt(w1))) / 90.0
        # Singularity-free phi in [0, 90] deg via arctan2: 0 at u=p, 90 at u=1 (prevents u=p <-> u=1 collision!)
        num_w2 = np.maximum((u2 - p2) * (p2 - o2 * u2) * (1.0 - q2), 0.0)
        den_w2 = np.maximum((1.0 - u2) * (1.0 - o2 * u2) * (p2 - q2), 0.0)
        phi_norm = np.degrees(np.arctan2(np.sqrt(num_w2), np.sqrt(den_w2))) / 90.0
        psi_off_norm = np.degrees(np.arctan(np.sqrt(inv_w3))) / 45.0
        return np.column_stack([*cols, theta_norm, X_arr[:, iq], X_arr[:, ip], phi_norm, psi_off_norm])

    def table_to_xy(self, tbl: Table, which_chi2: str = "kinchi2") -> tuple[np.ndarray, np.ndarray]:
        # Use physical masses (sf**2 rescaled) whenever reuse_orblib_across_ml is active
        if tbl is self.config.all_models.table:
            phys_tbl = self.config.all_models.get_physical_parameter_table()
        else:
            reuse_ml = bool(self.config.settings.parameter_space_settings.get("reuse_orblib_across_ml", False))
            if reuse_ml:
                msg = "Pass config.all_models.table directly when reuse_orblib_across_ml is True"
                raise ValueError(msg)
            phys_tbl = tbl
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
    """22k feasible pool: 8k global Sobol + 8k local top-16 + 6k ridge-aware global-M_BH."""
    glob = adapter.sample_sobol(8000, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    top = X_tr[np.argsort(y_tr)[: min(16, len(y_tr))]]
    loc_parts: list[np.ndarray] = []
    got = 0
    for _ in range(200):
        if got >= 8000:
            break
        base = top[rng.integers(0, len(top), size=2000)]
        scale = rng.choice([0.04, 0.10, 0.22], size=(2000, 1))
        prop = np.clip(base + rng.normal(0.0, 1.0, size=base.shape) * scale, 0.0, 1.0)
        ok = adapter.feasible_mask(prop)
        if np.any(ok):
            loc_parts.append(prop[ok])
            got += int(np.sum(ok))
    parts = [glob]
    if loc_parts:
        parts.append(np.vstack(loc_parts)[:8000])

    # Ridge-aware candidates: uniformly span log10(M_BH) along the u ~ p (psi ~ 90 deg) canyon
    # so GP active infill never locks onto a single M_BH value due to the narrow (~1% volume) ridge.
    if len(adapter.qpu_idx) == 3 and "m-bh" in adapter.names:
        j_mbh = adapter.names.index("m-bh")
        ip, iu = adapter.qpu_idx["p"], adapter.qpu_idx["u"]
        ridge_parts: list[np.ndarray] = []
        got_r = 0
        span_u = adapter.hi[iu] - adapter.lo[iu]
        for _ in range(200):
            if got_r >= 6000:
                break
            n_try = 3000
            n_half = n_try // 2
            base_loc = top[rng.integers(0, len(top), size=n_half)]
            scale_r = rng.choice([0.06, 0.16, 0.35], size=(n_half, 1))
            prop_loc = np.clip(base_loc + rng.normal(0.0, 1.0, size=base_loc.shape) * scale_r, 0.0, 1.0)
            prop_glob = rng.uniform(0.0, 1.0, size=(n_try - n_half, adapter.dim))
            prop = np.vstack([prop_loc, prop_glob])
            prop[:, j_mbh] = rng.uniform(0.0, 1.0, size=n_try)
            p_raw = adapter.lo[ip] + prop[:, ip] * (adapter.hi[ip] - adapter.lo[ip])
            du = 10.0 ** rng.uniform(-5.0, -2.0, size=n_try)
            u_raw = np.clip(p_raw + du, adapter.lo[iu], adapter.hi[iu])
            prop[:, iu] = (u_raw - adapter.lo[iu]) / span_u
            ok = adapter.feasible_mask(prop)
            if np.any(ok):
                ridge_parts.append(prop[ok])
                got_r += int(np.sum(ok))
        if ridge_parts:
            parts.append(np.vstack(ridge_parts)[:6000])

    return np.vstack(parts)


def needs_mbh_ridge_probe(adapter: ParAdapter, X_tr: np.ndarray) -> bool:
    """True when the u ~ p ridge still lacks high-M_BH coverage (idempotent one-shot guard)."""
    if len(adapter.qpu_idx) != 3 or "m-bh" not in adapter.names or len(X_tr) == 0:
        return False
    raw = adapter.unit_to_raw(X_tr)
    phys = adapter.raw_to_phys(raw)
    j_mbh = adapter.names.index("m-bh")
    ip, iu = adapter.qpu_idx["p"], adapter.qpu_idx["u"]
    on_ridge_high_mbh = (phys[:, j_mbh] >= 2000.0) & ((raw[:, iu] - raw[:, ip]) <= 0.002)
    return int(np.sum(on_ridge_high_mbh)) < 8


def select_mbh_ridge_probe_batch(adapter: ParAdapter, X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    """12-model diagnostic batch probing M_BH in [500, 80,000] M_sun on the exact u ~ p ridge.

    6 points fix sBH & ml at the best ridge model (pure M_BH profile) and 6 points trade
    sBH mass down & ml slightly up as M_BH rises (mapping the M_BH <-> sBH degeneracy).
    """
    best_u = X_tr[int(np.argmin(y_tr))].copy()
    best_raw = adapter.unit_to_raw(best_u).copy()
    j_mbh = adapter.names.index("m-bh")
    j_ms = adapter.names.index("mscale-sbh")
    j_ml = adapter.names.index("ml")
    ip, iu = adapter.qpu_idx["p"], adapter.qpu_idx["u"]

    # Anchor strictly on the u ~ p ridge (preserving exact best model geometry if already on ridge)
    iq = adapter.qpu_idx["q"]
    if best_raw[iu] - best_raw[ip] > 5e-4:
        u_min_feas = max(best_raw[ip] + 1e-4, best_raw[iq] / adapter.qobs + 1e-4)
        best_raw[iu] = min(adapter.hi[iu], u_min_feas)

    ms_best_phys = float(10.0 ** best_raw[j_ms] if adapter.log_mask[j_ms] else best_raw[j_ms])
    ml_best = float(best_raw[j_ml])

    specs: list[tuple[float, float, float]] = [
        # 6 fixed-sBH pure-M_BH probe points
        (500.0, 1.00, 0.00),
        (2000.0, 1.00, 0.00),
        (5000.0, 1.00, 0.00),
        (10000.0, 1.00, 0.00),
        (20000.0, 1.00, 0.00),
        (45000.0, 1.00, 0.00),
        # 6 M_BH <-> sBH <-> ml degeneracy tradeoff points
        (5000.0, 0.85, +0.02),
        (10000.0, 0.72, +0.04),
        (16000.0, 0.60, +0.06),
        (25000.0, 0.45, +0.09),
        (45000.0, 0.30, +0.13),
        (80000.0, 0.18, +0.18),
    ]
    rows_u = []
    span = adapter.hi - adapter.lo
    for mbh_val, ms_mult, dml in specs:
        r = best_raw.copy()
        r[j_mbh] = np.log10(mbh_val) if adapter.log_mask[j_mbh] else mbh_val
        ms_new = ms_best_phys * ms_mult
        r[j_ms] = np.log10(ms_new) if adapter.log_mask[j_ms] else ms_new
        r[j_ml] = ml_best + dml
        r = np.clip(r, adapter.lo, adapter.hi)
        rows_u.append(np.clip((r - adapter.lo) / span, 0.0, 1.0))
    batch = np.asarray(rows_u, dtype=float)
    ok = adapter.feasible_mask(batch)
    if not bool(np.all(ok)):
        msg = f"M_BH ridge probe generated infeasible models: {np.where(~ok)[0].tolist()}"
        raise RuntimeError(msg)
    return batch


def _mge_enclosed_mass(
    r_arcsec: float, I_arr: np.ndarray, sig_arcsec: np.ndarray, q_arr: np.ndarray, d_pc: float
) -> float:
    """Exact sphericalized 3D enclosed mass M(<r) [M_sun] of a multi-Gaussian expansion."""
    from scipy.special import erf  # noqa: PLC0415

    a2pc = d_pc / 206264.806247
    sig_pc = sig_arcsec * a2pc
    sig_eff = sig_arcsec * np.sqrt(q_arr)
    m_tot = 2.0 * np.pi * I_arr * q_arr * (sig_pc**2)
    x = r_arcsec / (np.sqrt(2.0) * sig_eff)
    frac = erf(x) - np.sqrt(2.0 / np.pi) * (r_arcsec / sig_eff) * np.exp(-0.5 * (r_arcsec / sig_eff) ** 2)
    return float(np.sum(m_tot * frac))


def needs_audit_followup(adapter: ParAdapter, X_tr: np.ndarray) -> bool:
    """True if the unexplored strictly oblate regime (p >= 0.995 on ridge) has < 3 models."""
    if len(adapter.qpu_idx) != 3 or len(X_tr) == 0:
        return False
    raw = adapter.unit_to_raw(X_tr)
    ip, iu = adapter.qpu_idx["p"], adapter.qpu_idx["u"]
    oblate_ridge = (raw[:, ip] >= 0.995) & ((raw[:, iu] - raw[:, ip]) <= 0.002)
    return int(np.sum(oblate_ridge)) < 3


def select_audit_followup_batch(adapter: ParAdapter, config, X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    """12-model audit follow-up batch: 8 mass-matched free-rscale IMBH models + 4 strictly oblate models.

    1. 8 IMBH models (M_BH in [8k, 70k] M_sun, rscale-sbh in [1.65, 2.80]) solving the exact
       2x2 linear system for (mscale-sbh, ml) so M(<100") and M(<300") match the best model
       while evacuating sBH mass inside 10" to accommodate the IMBH.
    2. 4 strictly oblate models (p = 0.9985, u = 0.9992, q in [0.42, 0.52] -> theta ~ 45-51 deg)
       probing the unexplored oblate limit (p > 0.985).
    """
    best_u = X_tr[int(np.argmin(y_tr))].copy()
    best_raw = adapter.unit_to_raw(best_u).copy()
    j_mbh = adapter.names.index("m-bh")
    j_ms = adapter.names.index("mscale-sbh")
    j_rs = adapter.names.index("rscale-sbh")
    j_ml = adapter.names.index("ml")
    iq, ip, iu = adapter.qpu_idx["q"], adapter.qpu_idx["p"], adapter.qpu_idx["u"]

    d_pc = float(config.system.distMPc) * 1.0e6
    stars = config.system.get_unique_triaxial_visible_component()
    I_s = np.asarray(stars.mge_pot.data["I"], float)
    s_s = np.asarray(stars.mge_pot.data["sigma"], float)
    q_s = np.asarray(stars.mge_pot.data["q"], float)
    sbh = next(c for c in config.system.cmp_list if getattr(c, "name", "") == "sbh")
    I_b = np.asarray(sbh.mge_pot.data["I"], float)
    s_b = np.asarray(sbh.mge_pot.data["sigma"], float)
    q_b = np.asarray(sbh.mge_pot.data["q"], float)

    mbh0 = float(10.0 ** best_raw[j_mbh] if adapter.log_mask[j_mbh] else best_raw[j_mbh])
    ms0 = float(10.0 ** best_raw[j_ms] if adapter.log_mask[j_ms] else best_raw[j_ms])
    rs0 = float(10.0 ** best_raw[j_rs] if adapter.log_mask[j_rs] else best_raw[j_rs])
    ml0 = float(best_raw[j_ml])

    m_star_100 = _mge_enclosed_mass(100.0, I_s, s_s, q_s, d_pc)
    m_star_300 = _mge_enclosed_mass(300.0, I_s, s_s, q_s, d_pc)
    m_best_100 = mbh0 + ml0 * m_star_100 + ms0 * _mge_enclosed_mass(100.0, I_b / (rs0**2), s_b * rs0, q_b, d_pc)
    m_best_300 = mbh0 + ml0 * m_star_300 + ms0 * _mge_enclosed_mass(300.0, I_b / (rs0**2), s_b * rs0, q_b, d_pc)

    rows_u = []
    span = adapter.hi - adapter.lo
    imbh_specs = [
        (8000.0, 1.65),
        (12000.0, 1.85),
        (16000.0, 2.05),
        (20000.0, 2.25),
        (25000.0, 2.50),
        (35000.0, 2.80),
        (50000.0, 2.80),
        (70000.0, 2.80),
    ]
    for mbh_val, rs_val in imbh_specs:
        m_sbh_100 = _mge_enclosed_mass(100.0, I_b / (rs_val**2), s_b * rs_val, q_b, d_pc)
        m_sbh_300 = _mge_enclosed_mass(300.0, I_b / (rs_val**2), s_b * rs_val, q_b, d_pc)
        A = np.array([[m_sbh_100, m_star_100], [m_sbh_300, m_star_300]], dtype=float)
        rhs = np.array([m_best_100 - mbh_val, m_best_300 - mbh_val], dtype=float)
        ms_sol, ml_sol = np.linalg.solve(A, rhs)
        ms_sol = float(
            np.clip(
                ms_sol,
                10.0 ** adapter.lo[j_ms] if adapter.log_mask[j_ms] else adapter.lo[j_ms],
                10.0 ** adapter.hi[j_ms] if adapter.log_mask[j_ms] else adapter.hi[j_ms],
            )
        )
        ml_sol = float(np.clip(ml_sol, adapter.lo[j_ml], adapter.hi[j_ml]))
        r = best_raw.copy()
        r[j_mbh] = np.log10(mbh_val) if adapter.log_mask[j_mbh] else mbh_val
        r[j_ms] = np.log10(ms_sol) if adapter.log_mask[j_ms] else ms_sol
        r[j_rs] = np.log10(rs_val) if adapter.log_mask[j_rs] else rs_val
        r[j_ml] = ml_sol
        r = np.clip(r, adapter.lo, adapter.hi)
        rows_u.append(np.clip((r - adapter.lo) / span, 0.0, 1.0))

    # 4 strictly oblate models (p=0.9985, u=0.9992 -> psi~90.2 deg, theta ~ 45-51 deg)
    for q_val in (0.42, 0.45, 0.48, 0.52):
        r = best_raw.copy()
        r[iq] = q_val
        r[ip] = 0.9985
        r[iu] = 0.9992
        r = np.clip(r, adapter.lo, adapter.hi)
        rows_u.append(np.clip((r - adapter.lo) / span, 0.0, 1.0))

    batch = np.asarray(rows_u, dtype=float)
    ok = adapter.feasible_mask(batch)
    if not bool(np.all(ok)):
        msg = f"Audit follow-up batch generated infeasible models: {np.where(~ok)[0].tolist()}"
        raise RuntimeError(msg)
    return batch


def select_joint_escape_batch(
    gp: LinLogFixedNoiseGP,
    adapter: ParAdapter,
    config,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    batch_size: int,
    kappa_escape: float,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Batched joint-likelihood active infill targeting the --escape-soft fast-star posterior."""
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    from run_grid_v3_pocomc import build_escape_fn  # noqa: PLC0415

    fast_stars = Path(
        "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inference/fast_stars_goold26.ecsv"
    )
    escape_fn = build_escape_fn(config, adapter, fast_stars, r_t_arcsec=2904.0)
    _restore_affinity()
    cand = build_candidate_pool(adapter, X_tr, y_tr, seed=seed)
    cand_f = adapter.to_gp_features(cand)
    mu_g, sd_g = gp.predict_g(cand_f, full_cov=False)
    mu_dy = gp.inv(mu_g)
    log_p_esc = escape_fn(adapter.unit_to_raw(cand))
    log_joint = -0.5 * mu_dy / max(float(kappa_escape), 1.0) + log_p_esc
    log_joint -= float(np.max(log_joint))
    # Temper slightly so both AvdM10 and Goold+26 / multi-kappa IMBH regions get dense coverage
    t_scale = 2.0
    score0 = np.exp(np.clip(log_joint / t_scale, -700.0, 0.0)) * sd_g
    top_idx = np.argsort(score0)[-min(3000, len(cand)) :]
    C = cand[top_idx]
    C_f = cand_f[top_idx]
    p_c = np.exp(np.clip(log_joint[top_idx] / t_scale, -700.0, 0.0))

    _, cov = gp.predict_g(C_f, full_cov=True)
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
    return np.asarray(chosen), float(np.median(sd_g[top_idx[-200:]]))


def select_rscale1_p99_verify_batch(
    gp: LinLogFixedNoiseGP,
    adapter: ParAdapter,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
) -> np.ndarray:
    """12-model controlled verification batch: 6 fixed rscale=1.0 IMBH models + 6 p~0.984-0.9985 peak probes.

    Models 0-5 sit at the exact (q, p, u) geometry of the best Grid v3 model (apple-to-apple with
    iter 20's free-rscale scan) with rscale-sbh=1.0 fixed and GP-optimal (mscale-sbh, ml) across
    M_BH = 8k, 12k, 16k, 20k, 25k, 35k M_sun.
    Models 6-11 directly probe the p in [0.984, 0.9985], rscale~1.0-1.14, ml~2.43-2.445 basin
    identified by the 9-D GP pocoMC posteriors (both kin-only and Goold+26 12k M_sun peaks).
    """
    best_u = X_tr[int(np.argmin(y_tr))].copy()
    best_raw = adapter.unit_to_raw(best_u)
    span = adapter.hi - adapter.lo
    j_mbh = adapter.names.index("m-bh")
    j_ms = adapter.names.index("mscale-sbh")
    j_rs = adapter.names.index("rscale-sbh")
    j_ml = adapter.names.index("ml")
    iq, ip, iu = adapter.qpu_idx["q"], adapter.qpu_idx["p"], adapter.qpu_idx["u"]

    def _to_raw_val(j: int, phys_val: float) -> float:
        return float(np.log10(phys_val)) if adapter.log_mask[j] else float(phys_val)

    rows_u: list[np.ndarray] = []
    ms_grid = np.linspace(1.5, 7.5, 61)
    ml_grid = np.linspace(2.35, 2.58, 47)
    ms_mesh, ml_mesh = np.meshgrid(ms_grid, ml_grid, indexing="ij")
    ms_flat = ms_mesh.ravel()
    ml_flat = ml_mesh.ravel()

    # Models 0-5: Controlled rscale=1.0 fixed IMBH scan at best_raw's exact (q, p, u)
    for mbh_val in (8000.0, 12000.0, 16000.0, 20000.0, 25000.0, 35000.0):
        cand_raw = np.repeat(best_raw[None, :], len(ms_flat), axis=0)
        cand_raw[:, j_mbh] = _to_raw_val(j_mbh, mbh_val)
        cand_raw[:, j_rs] = _to_raw_val(j_rs, 1.0)
        cand_raw[:, j_ms] = np.log10(ms_flat) if adapter.log_mask[j_ms] else ms_flat
        cand_raw[:, j_ml] = ml_flat
        cand_raw = np.clip(cand_raw, adapter.lo, adapter.hi)
        cand_u = np.clip((cand_raw - adapter.lo) / span, 0.0, 1.0)
        mu_g, _ = gp.predict_g(adapter.to_gp_features(cand_u), full_cov=False)
        rows_u.append(cand_u[int(np.argmin(mu_g))])

    # Models 6-11: Direct p in [0.984, 0.9985] posterior-peak & Goold+26 12k probes (exact u - p ~ 1.5e-5 ridge)
    p99_specs = [
        # (M_BH, mscale, rscale, ml, q, p, u)
        (650.0, 5.35, 1.04, 2.433, 0.412, 0.9902, 0.990215),
        (650.0, 5.35, 1.04, 2.430, 0.412, 0.9960, 0.996015),
        (500.0, 5.35, 1.00, 2.430, 0.415, 0.9985, 0.998515),
        (500.0, 5.35, 1.00, 2.435, 0.412, 0.9840, 0.984015),
        (11835.0, 5.42, 1.14, 2.441, 0.453, 0.9904, 0.990415),
        (11835.0, 5.10, 1.00, 2.445, 0.453, 0.9904, 0.990415),
    ]
    for mbh_val, ms_val, rs_val, ml_val, q_val, p_val, u_val in p99_specs:
        r = best_raw.copy()
        r[j_mbh] = _to_raw_val(j_mbh, mbh_val)
        r[j_ms] = _to_raw_val(j_ms, ms_val)
        r[j_rs] = _to_raw_val(j_rs, rs_val)
        r[j_ml] = ml_val
        r[iq] = q_val
        r[ip] = p_val
        r[iu] = u_val
        r = np.clip(r, adapter.lo, adapter.hi)
        rows_u.append(np.clip((r - adapter.lo) / span, 0.0, 1.0))

    batch = np.asarray(rows_u, dtype=float)
    ok = adapter.feasible_mask(batch)
    if not bool(np.all(ok)):
        msg = f"rscale1_p99_verify batch generated infeasible models: {np.where(~ok)[0].tolist()}"
        raise RuntimeError(msg)
    return batch


def select_gp_weighted_sobol_batch(
    gp: LinLogFixedNoiseGP,
    adapter: ParAdapter,
    cand: np.ndarray,
    batch_size: int,
    temp: float,
) -> tuple[np.ndarray, float]:
    """Batched GP-weighted Sobol active infill: a(theta) = p_GP(theta) * sigma_GP(theta) with KB downdates."""
    cand_f = adapter.to_gp_features(cand)
    mu_g, sd_g = gp.predict_g(cand_f, full_cov=False)
    mu_dy = gp.inv(mu_g)
    mu_shift = mu_dy - float(np.min(mu_dy))
    basin_sd = float(np.median(sd_g[np.argsort(mu_shift)[: min(400, len(mu_shift))]]))
    t_eff = max(float(temp), 0.75 * basin_sd)

    log_p0 = -0.5 * mu_shift / t_eff
    score0 = np.exp(np.clip(log_p0, -700.0, 0.0)) * sd_g
    top_idx = np.argsort(score0)[-min(3000, len(cand)) :]
    C = cand[top_idx]
    C_f = cand_f[top_idx]
    p_c = np.exp(np.clip(log_p0[top_idx], -700.0, 0.0))

    _, cov = gp.predict_g(C_f, full_cov=True)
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
    mu_g, sd_g = gp.predict_g(adapter.to_gp_features(cand), full_cov=False)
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
    existing_phys = adapter.raw_to_phys(adapter.unit_to_raw(X_tr))
    reps = []
    # Perturbations >= 6e-5 in unit cube (|dml| >= 7.8e-5 > DYNAMITE is_new_orblib rtol=1e-5 * 3.4)
    # guaranteeing fresh orbit integrations and zero directory/weight-cache collisions.
    for base_p in (p1, p2):
        for eps in (6e-5, -6e-5, 1.2e-4):
            r = base_p.copy()
            r[j_ml] = float(np.clip(r[j_ml] + eps, 0.0, 1.0))
            r_phys = adapter.raw_to_phys(adapter.unit_to_raw(r))
            if np.any(np.all(np.isclose(existing_phys, r_phys, rtol=1e-5, atol=1e-8), axis=1)):
                msg = f"Replica collides with existing model under DYNAMITE rtol=1e-5: {r_phys}"
                raise RuntimeError(msg)
            for prev in reps:
                prev_phys = adapter.raw_to_phys(adapter.unit_to_raw(prev))
                if bool(np.all(np.isclose(prev_phys, r_phys, rtol=1e-5, atol=1e-8))):
                    msg = f"Replica collides with sibling replica under DYNAMITE rtol=1e-5: {r_phys}"
                    raise RuntimeError(msg)
            reps.append(r)
    return np.vstack([X_ver, np.asarray(reps)])


class _NoOpGen:
    status = {"stop": False}

    def generate(self, current_models=None):
        return


def run_batch(dyn, config, adapter: ParAdapter, X_batch: np.ndarray, which_iter: int) -> None:
    for u in X_batch:
        config.all_models.table.add_row(adapter.unit_to_row(u, which_iter))
    config.all_models.save()

    dyn.model_iterator.PooledModelIterator(config=config, par_generator=_NoOpGen(), do_dummy_run=False).run_iteration()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Grid v3 3-wave GP-weighted Sobol driver (252 models).")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument(
        "--sigma-mc", type=float, default=5.0, help="Fixed basin library noise on pack_v2_gg_floor [chi2 units]."
    )
    ap.add_argument(
        "--basin-cut", type=float, default=2500.0, help="Linlog warp knee on pack_v2_gg_floor [chi2 units]."
    )
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--n-wave1", type=int, default=120, help="Wave 1 space-filling Sobol models (10x12).")
    ap.add_argument("--n-wave2", type=int, default=60, help="Wave 2 GP-weighted Sobol models (5x12).")
    ap.add_argument("--n-wave3", type=int, default=60, help="Wave 3 tight GP-weighted Sobol models (5x12).")
    ap.add_argument(
        "--t-wave2", type=float, default=60.0, help="Floor temperature for Wave 2 p_GP * sigma_GP (floored chi2 scale)."
    )
    ap.add_argument(
        "--t-wave3", type=float, default=20.0, help="Floor temperature for Wave 3 p_GP * sigma_GP (floored chi2 scale)."
    )
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--mbh-ridge-probe",
        action="store_true",
        help="Inject one idempotent 12-model M_BH ridge probe ([500, 80k] M_sun at u~p) if ridge lacks M_BH>=2k.",
    )
    ap.add_argument(
        "--audit-followup",
        action="store_true",
        help="Inject one idempotent 12-model audit batch (8 mass-matched free-rscale IMBH + 4 strictly oblate p=0.9985).",
    )
    ap.add_argument(
        "--joint-escape-infill",
        action="store_true",
        help="Inject one idempotent 12-model joint --escape-soft active-infill batch before Verify/Replicas.",
    )
    ap.add_argument("--kappa-escape", type=float, default=6.0, help="Reference kappa for --joint-escape-infill.")
    ap.add_argument(
        "--rscale1-p99-verify",
        action="store_true",
        help="Run one idempotent 12-model verification batch (6 fixed rscale=1.0 IMBH + 6 p~0.984-0.9985 probes).",
    )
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
    n_audit = args.batch_size if args.audit_followup else 0
    n_jesc = args.batch_size if args.joint_escape_infill else 0
    n_rs1 = args.batch_size if args.rscale1_p99_verify else 0
    n_infill_end = args.n_wave1 + args.n_wave2 + args.n_wave3
    n_target = n_infill_end + n_audit + n_jesc + args.batch_size + n_rs1
    print(
        f"Grid v3 driver (3-wave GP-weighted Sobol): d={adapter.dim} ({adapter.names}), "
        f"budget={n_target} ({args.n_wave1} Sobol + {args.n_wave2} W2[T>={args.t_wave2:.0f}] + "
        f"{args.n_wave3} W3[T>={args.t_wave3:.0f}] + {n_audit} audit + {n_jesc} jesc + "
        f"{args.batch_size} verify/rep + {n_rs1} rs1/p99), sigma_mc={args.sigma_mc}",
        flush=True,
    )
    if args.dry_run:
        return

    tbl = config.all_models.table
    if len(tbl) > 0 and not bool(np.all(np.asarray(tbl["all_done"], bool))):
        print("Resuming incomplete models in all_models.ecsv...", flush=True)
        run_batch(dyn, config, adapter, np.empty((0, adapter.dim)), which_iter=int(np.max(tbl["which_iter"])))

    jesc_marker = out_dir / "joint_escape_infill_done.json"
    rs1_marker = out_dir / "rscale1_p99_verify_done.json"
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
        elif args.mbh_ridge_probe and needs_mbh_ridge_probe(adapter, X_tr):
            batch = select_mbh_ridge_probe_batch(adapter, X_tr, y_tr)
            phase = "mbh_ridge_probe"
            phys_b = adapter.raw_to_phys(adapter.unit_to_raw(batch))
            j_mbh = adapter.names.index("m-bh")
            j_ms = adapter.names.index("mscale-sbh")
            print(
                f"[iter {which_iter}] Injecting 12-model M_BH ridge probe: "
                f"M_BH={np.round(phys_b[:, j_mbh], 0).astype(int).tolist()} "
                f"mscale={np.round(phys_b[:, j_ms], 2).tolist()}",
                flush=True,
            )
        elif args.audit_followup and needs_audit_followup(adapter, X_tr):
            batch = select_audit_followup_batch(adapter, config, X_tr, y_tr)
            phase = "audit_followup_imbh_oblate"
            phys_b = adapter.raw_to_phys(adapter.unit_to_raw(batch))
            j_mbh, j_ms, j_rs, j_ml = (
                adapter.names.index("m-bh"),
                adapter.names.index("mscale-sbh"),
                adapter.names.index("rscale-sbh"),
                adapter.names.index("ml"),
            )
            print(
                f"[iter {which_iter}] Injecting 12-model audit follow-up (8 mass-matched free-rscale IMBH + 4 oblate): "
                f"M_BH={np.round(phys_b[:, j_mbh], 0).astype(int).tolist()} "
                f"rs={np.round(phys_b[:, j_rs], 2).tolist()} ms={np.round(phys_b[:, j_ms], 2).tolist()} "
                f"ml={np.round(phys_b[:, j_ml], 3).tolist()}",
                flush=True,
            )
        elif n_done < n_infill_end + n_audit:
            gp = LinLogFixedNoiseGP(sigma_mc=args.sigma_mc, basin_cut=args.basin_cut)
            gp.fit(adapter.to_gp_features(X_tr), y_tr)
            t_floor = args.t_wave2 if n_done < args.n_wave1 + args.n_wave2 else args.t_wave3
            cand = build_candidate_pool(adapter, X_tr, y_tr, seed=args.seed + which_iter)
            batch, t_eff = select_gp_weighted_sobol_batch(gp, adapter, cand, args.batch_size, temp=t_floor)
            w_tag = "wave2" if n_done < args.n_wave1 + args.n_wave2 else "wave3"
            phase = f"{w_tag}_gp_sobol_T{int(t_eff)}"
            ls_map = dict(zip(adapter.gp_feature_names, np.round(gp.lengthscales, 3).tolist(), strict=True))
            print(f"[iter {which_iter}] GP ls={ls_map} min={gp.y_min:.2f} T_eff={t_eff:.1f}", flush=True)
        elif args.joint_escape_infill and not jesc_marker.exists():
            gp = LinLogFixedNoiseGP(sigma_mc=args.sigma_mc, basin_cut=args.basin_cut)
            gp.fit(adapter.to_gp_features(X_tr), y_tr)
            batch, sd_med = select_joint_escape_batch(
                gp, adapter, config, X_tr, y_tr, args.batch_size, args.kappa_escape, seed=args.seed + which_iter + 777
            )
            phase = f"joint_escape_infill_k{int(args.kappa_escape)}"
            phys_b = adapter.raw_to_phys(adapter.unit_to_raw(batch))
            j_mbh = adapter.names.index("m-bh")
            print(
                f"[iter {which_iter}] Joint-escape GP infill (med sd_g={sd_med:.1f}): "
                f"M_BH={np.round(phys_b[:, j_mbh], 0).astype(int).tolist()}",
                flush=True,
            )
        elif (
            args.rscale1_p99_verify
            and n_done >= n_infill_end + n_audit + n_jesc + args.batch_size
            and not rs1_marker.exists()
        ):
            gp = LinLogFixedNoiseGP(sigma_mc=args.sigma_mc, basin_cut=args.basin_cut)
            gp.fit(adapter.to_gp_features(X_tr), y_tr)
            batch = select_rscale1_p99_verify_batch(gp, adapter, X_tr, y_tr)
            phase = "rscale1_p99_verify"
            phys_b = adapter.raw_to_phys(adapter.unit_to_raw(batch))
            j_mbh, j_ms, j_rs, j_ml = (
                adapter.names.index("m-bh"),
                adapter.names.index("mscale-sbh"),
                adapter.names.index("rscale-sbh"),
                adapter.names.index("ml"),
            )
            ip = adapter.qpu_idx["p"]
            print(
                f"[iter {which_iter}] Injecting 12-model rscale=1.0 + p~0.99 verify batch: "
                f"M_BH={np.round(phys_b[:, j_mbh], 0).astype(int).tolist()} "
                f"rs={np.round(phys_b[:, j_rs], 2).tolist()} ms={np.round(phys_b[:, j_ms], 2).tolist()} "
                f"ml={np.round(phys_b[:, j_ml], 3).tolist()} p={np.round(phys_b[:, ip], 4).tolist()}",
                flush=True,
            )
        else:
            gp = LinLogFixedNoiseGP(sigma_mc=args.sigma_mc, basin_cut=args.basin_cut)
            gp.fit(adapter.to_gp_features(X_tr), y_tr)
            batch = select_verify_and_replicas(gp, adapter, X_tr, y_tr, out_dir, args.t_wave3, seed=args.seed + 500)
            phase = "phase_verify_replicas"

        print(
            f"[iter {which_iter}] Launching {len(batch)} models ({phase}, n_done={n_done}->{n_done + len(batch)})",
            flush=True,
        )
        run_batch(dyn, config, adapter, batch, which_iter=which_iter)
        if phase.startswith("joint_escape_infill"):
            jesc_marker.write_text(json.dumps({"which_iter": which_iter, "n_models": len(batch)}) + "\n")
        if phase == "rscale1_p99_verify":
            rs1_marker.write_text(json.dumps({"which_iter": which_iter, "n_models": len(batch)}) + "\n")
        print(f"[iter {which_iter}] Finished in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.modules.setdefault("grid_v3_driver", sys.modules[__name__])
    main()
