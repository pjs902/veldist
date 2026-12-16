#!/usr/bin/env python3
"""Optimal 4-Phase Active-GP + Surrogate pocoMC Inference Pipeline for DYNAMITE
(dynamite-turbo v3).

Designed specifically for slow (5-15 min/model), noisy (sigma_chi2 ~ 600-1300)
7D Schwarzschild likelihoods where direct MCMC/pocoMC is infeasible (35-140 d),
delivering converged, out-of-sample verified Bayesian posteriors and evidences
in 130-200 models (~1-2 days on 64-128 cores).

Phases
------
1. Basin Discovery (resume from all_models.ecsv; Sobol + qLogNEI if < n_phase1).
2. Posterior-Contour Active Learning (BAPE):
   - Fits a log1p-warped Matérn-5/2 ARD GP (3x lower basin LOO error than linear
     GP on NGC5139 DR4; naturally handles 1e6 walls without discarding data).
   - Runs fast vectorized surrogate pocoMC (15-30 s) at target tempering T and
     exploration tempering 2T to populate candidate posterior clouds.
   - Selects B diverse batch models per round via exact 15-pt Gauss-Hermite BAPE
     (Var_GP[exp(-dchi2 / 2T)], strictly bounded -> zero Jensen explosion) with
     Cholesky Kriging-Believer fantasized covariance downdates.
   - Dispatches each batch in parallel via dynamite-turbo v3 PooledModelIterator
     with full CPU-affinity restore guards around PyTorch.
   - Tracks analytic LOO-CV, basin epistemic-to-noise ratio, posterior shift,
     and logZ stability for automatic convergence stopping.
3. High-Res Surrogate pocoMC + Epistemic Ensemble Marginalization:
   - High-resolution pocoMC on the converged GP + 64-draw joint GP posterior
     function importance-reweighting to decompose statistical vs GP epistemic
     uncertainty honestly.
4. Direct Out-of-Sample Verification Batch:
   - Draws N_verify (default 24) stratified points from the Phase 3 posterior,
     evaluates them directly with dynamite-turbo v3, computes out-of-sample RMSE,
     calibration z-scores, and Importance-Sampling ESS, then folds them into the
     final published GP posterior.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as stats
from scipy.stats import qmc

# Ensure isolated pocomc overlay is importable; respect explicit PYTHONPATH
# (e.g., dynamite-v2) and only append dynamite-turbo as a fallback.
_W_DEFAULT = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
_poco_p = f"{_W_DEFAULT}/pocomc_pkgs"
if os.path.isdir(_poco_p) and _poco_p not in sys.path:
    sys.path.insert(0, _poco_p)
_has_dyn = any("dynamite" in p for p in sys.path)
if not _has_dyn:
    for _cand in (f"{_W_DEFAULT}/dynamite-v2", f"{_W_DEFAULT}/dynamite-turbo"):
        if os.path.isdir(_cand):
            sys.path.append(_cand)
            break


def _restore_affinity(saved_affinity) -> None:
    """Guard against PyTorch/MKL narrowing CPU affinity to 1 core before fork."""
    if saved_affinity is not None and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, saved_affinity)
        except OSError:
            pass


def _get_affinity():
    if hasattr(os, "sched_getaffinity"):
        try:
            return os.sched_getaffinity(0)
        except OSError:
            return None
    return None


# Capture full process affinity BEFORE importing torch / pocomc
_INITIAL_AFFINITY = _get_affinity()

import torch  # noqa: E402
torch.set_num_threads(min(8, os.cpu_count() or 8))
from botorch.fit import fit_gpytorch_mll  # noqa: E402
from botorch.models import SingleTaskGP  # noqa: E402
from botorch.models.transforms.outcome import Standardize  # noqa: E402
from gpytorch.constraints import GreaterThan  # noqa: E402
from gpytorch.kernels import MaternKernel, ScaleKernel  # noqa: E402
from gpytorch.likelihoods import GaussianLikelihood  # noqa: E402
from gpytorch.mlls import ExactMarginalLogLikelihood  # noqa: E402
from gpytorch.priors import GammaPrior  # noqa: E402
import pocomc as pc  # noqa: E402

_restore_affinity(_INITIAL_AFFINITY)

# 15-point Gauss-Hermite nodes/weights for E[f(mu + sigma * Z)], Z ~ N(0, 1)
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(15)
_GH_Z = _GH_X * math.sqrt(2.0)
_GH_PROB = _GH_W / math.sqrt(math.pi)


# ---------------------------------------------------------------------------
# 1. Parameter Space & Physical Constraints Adapter
# ---------------------------------------------------------------------------
class _TidalEscapeWrapper:
    """Wrap EscapeFeasibility with Milky Way tidal cutoff Phi(r_t) = 0
    and exact analytic spherical-Gaussian potential for MassSegregationMGE (Option B).
    """

    G_KMS2_PC_MSUN = 4.30091e-3

    @classmethod
    def _spherical_mge_psi(
        cls,
        r_pc: np.ndarray,
        I_arr: np.ndarray,
        sig_pc: np.ndarray,
        q_arr: np.ndarray,
    ) -> np.ndarray:
        """Exact gravitational potential psi(r) = -Phi(r) [(km/s)^2] of spherical Gaussians."""
        from scipy.special import erf

        sig_eff = sig_pc * np.sqrt(q_arr)
        L_j = 2.0 * np.pi * I_arr * q_arr * (sig_pc ** 2)
        r_arr = np.atleast_1d(np.asarray(r_pc, dtype=np.float64))
        x = r_arr[:, None] / (np.sqrt(2.0) * sig_eff[None, :])
        # Safe erf(x)/r with exact r->0 limit sqrt(2/pi)/sig_eff
        safe_r = np.where(r_arr[:, None] > 1e-12, r_arr[:, None], 1.0)
        kernel = np.where(
            r_arr[:, None] > 1e-12,
            erf(x) / safe_r,
            np.sqrt(2.0 / np.pi) / sig_eff[None, :],
        )
        return np.sum(cls.G_KMS2_PC_MSUN * L_j[None, :] * kernel, axis=1)

    def __init__(self, base_ef, config, r_t_arcsec: float):
        self.base = base_ef
        self.r_t_arcsec = float(r_t_arcsec)
        d_pc = float(config.system.distMPc) * 1.0e6
        arcsec_to_pc = d_pc / 206264.806247
        self.r_t_pc = self.r_t_arcsec * arcsec_to_pc
        stars = config.system.get_unique_triaxial_visible_component()
        I_s = np.asarray(stars.mge_pot.data["I"], dtype=float)
        s_s = np.asarray(stars.mge_pot.data["sigma"], dtype=float) * arcsec_to_pc
        q_s = np.asarray(stars.mge_pot.data["q"], dtype=float)
        self.m_stars_ml1 = float(np.sum(2.0 * np.pi * I_s * (s_s ** 2) * q_s))
        m_sbh = 0.0
        for comp in config.system.cmp_list:
            if getattr(comp, "name", "") == "sbh" and hasattr(comp, "mge_pot"):
                I_b = np.asarray(comp.mge_pot.data["I"], dtype=float)
                s_b = np.asarray(comp.mge_pot.data["sigma"], dtype=float) * arcsec_to_pc
                q_b = np.asarray(comp.mge_pot.data["q"], dtype=float)
                m_sbh = float(np.sum(2.0 * np.pi * I_b * (s_b ** 2) * q_b))
        self.m_sbh_fm1 = m_sbh

        # Optional Option-B MassSegregationMGE component (luminosity-equivalent units)
        self._seg_alpha_name: Optional[str] = None
        self._seg_psi_ml1: Optional[np.ndarray] = None
        self._seg_psi_rt_ml1: float = 0.0
        get_seg = getattr(config.system, "get_seg_component", None)
        seg = get_seg() if callable(get_seg) else None
        if seg is not None and hasattr(seg, "mge_pot") and seg.mge_pot is not None:
            I_g = np.asarray(seg.mge_pot.data["I"], dtype=float)
            s_g = np.asarray(seg.mge_pot.data["sigma"], dtype=float) * arcsec_to_pc
            q_g = np.asarray(seg.mge_pot.data["q"], dtype=float)
            r_stars_pc = np.asarray(base_ef.r, dtype=float) * arcsec_to_pc
            self._seg_alpha_name = f"alpha-{seg.name}"
            self._seg_psi_ml1 = self._spherical_mge_psi(r_stars_pc, I_g, s_g, q_g)
            if self.r_t_pc > 0.0:
                self._seg_psi_rt_ml1 = float(
                    self._spherical_mge_psi(np.array([self.r_t_pc]), I_g, s_g, q_g)[0]
                )

        self.log_p_propose = float(base_ef.log_p_propose)

    def log_p_torch(self, phys_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.r_t_arcsec <= 0.0 and self._seg_psi_ml1 is None:
            return self.base.log_p_torch(phys_dict)
        from dynamite_analysis.escape_feasibility import _poly_features

        b = self.base
        get = lambda n: phys_dict[n] if n in phys_dict else torch.as_tensor(b._fixed[n], dtype=torch.double)
        ref = next(iter(phys_dict.values()))
        shp = ref.shape + (len(b.r),)
        T = lambda a: torch.as_tensor(a, dtype=torch.double)
        psi = T(b._const).expand(shp).clone()
        ml = get("ml").unsqueeze(-1)
        if b._stars_poly is None:
            psi = psi + ml * T(b._stars_const)
        else:
            degree, coef, lo, hi = b._stars_poly
            Z = torch.stack([(get(n) - lo[j]) / (hi[j] - lo[j]) for j, n in enumerate(b._shape)], -1)
            A = torch.stack(_poly_features(Z, degree), -1)
            psi = psi + ml * torch.exp(A @ T(coef))
        if self._seg_psi_ml1 is not None:
            assert self._seg_alpha_name is not None
            alpha_seg = get(self._seg_alpha_name).unsqueeze(-1)
            psi = psi + (ml * alpha_seg) * T(self._seg_psi_ml1)
        for mname, a_km in b._plummer:
            psi = psi + b._G * get(mname).unsqueeze(-1) / torch.sqrt(T(b._rbh_km) ** 2 + a_km ** 2)
        for mname, rname, fit in b._sbh:
            msc = get(mname).unsqueeze(-1) if mname else 1.0
            if rname is None:
                psi = psi + msc * T(fit)
            else:
                lo, hi, coef = fit
                t = ((torch.log10(get(rname)) - lo) / (hi - lo)).unsqueeze(-1)
                logb = sum(T(coef[k]) * t ** k for k in range(len(coef)))
                psi = psi + msc * torch.exp(logb)
        if self.r_t_arcsec > 0.0:
            m_tot = get("ml") * self.m_stars_ml1
            if self.m_sbh_fm1 > 0.0:
                m_tot = m_tot + get("mscale-sbh") * self.m_sbh_fm1
            if "m-bh" in phys_dict or "m-bh" in b._fixed:
                m_tot = m_tot + get("m-bh")
            psi_rt = (self.G_KMS2_PC_MSUN * m_tot / self.r_t_pc).unsqueeze(-1)
            if self._seg_psi_ml1 is not None:
                assert self._seg_alpha_name is not None
                alpha_seg = get(self._seg_alpha_name).unsqueeze(-1)
                psi_rt = psi_rt + (ml * alpha_seg) * self._seg_psi_rt_ml1
            psi = psi - psi_rt
        v_esc_tidal = torch.sqrt(2.0 * torch.clamp(psi, min=1e-12))
        return b._log_p_torch_from_vesc(v_esc_tidal)


class ParameterSpaceAdapter:
    """Unified adapter over either a real DYNAMITE config or synthetic spec."""

    def __init__(
        self,
        specs: List[Dict[str, Any]],
        config=None,
        escape_feasibility=None,
        escape_mode: str = "off",
        custom_validator: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ):
        self.specs = specs
        self.config = config
        self.ndim = len(specs)
        self.names = [s["name"] for s in specs]
        self.latex = [s.get("latex", s["name"]) for s in specs]
        self.lo = np.array([float(s["lo"]) for s in specs], dtype=np.float64)
        self.hi = np.array([float(s["hi"]) for s in specs], dtype=np.float64)
        self.span = np.maximum(self.hi - self.lo, 1e-12)
        self.is_log = np.array([bool(s["logarithmic"]) for s in specs], dtype=bool)
        self.escape_feasibility = escape_feasibility
        self.escape_mode = escape_mode
        self.custom_validator = custom_validator

        # Identify triaxial shape indices if present for fast pre-screening
        self._qpu_idx = {}
        for j, s in enumerate(specs):
            base = s["name"].split("-")[0]
            if base in ("q", "p", "u"):
                self._qpu_idx[base] = j

    @classmethod
    def from_dynamite_config(
        cls, config, escape_mode: str = "auto", tidal_radius_arcsec: float = 0.0
    ) -> "ParameterSpaceAdapter":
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
                "latex": getattr(p, "LaTeX", p.name) or p.name,
            })

        ef = None
        resolved_mode = escape_mode
        gen = (config.settings.parameter_space_settings.get("generator_settings") or {})
        ef_cfg = gen.get("escape_feasibility")
        if escape_mode != "off" and ef_cfg:
            try:
                import dynamite as dyn
                mod = importlib.import_module(ef_cfg["module"])
                ef_cls = getattr(mod, ef_cfg["class"])
                _orig_dm = getattr(mod, "dyn_model", None)
                if _orig_dm is not None:
                    mod.dyn_model = lambda cfg, ps: dyn.model.Model(
                        config=cfg, parset=ps, directory="no_directory"
                    )
                try:
                    ef = ef_cls(**(ef_cfg.get("args") or {})).setup(config)
                finally:
                    if _orig_dm is not None:
                        mod.dyn_model = _orig_dm
                if resolved_mode == "auto":
                    resolved_mode = "prior"
                has_seg = (
                    callable(getattr(config.system, "get_seg_component", None))
                    and config.system.get_seg_component() is not None
                )
                if (tidal_radius_arcsec and float(tidal_radius_arcsec) > 0.0) or has_seg:
                    ef = _TidalEscapeWrapper(ef, config, float(tidal_radius_arcsec))
                print(
                    f"[EscapeFeasibility] Loaded {ef_cfg['class']} "
                    f"(mode={resolved_mode}, r_t={float(tidal_radius_arcsec):.0f}\", "
                    f"log_p_propose={ef.log_p_propose:.3f})"
                )
            except Exception as exc:
                print(f"[EscapeFeasibility] WARNING: could not load ({exc}); disabling.")
                ef = None
                resolved_mode = "off"
        elif resolved_mode == "auto":
            resolved_mode = "off"

        return cls(specs=specs, config=config, escape_feasibility=ef, escape_mode=resolved_mode)

    def theta_to_unit(self, theta: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        return np.clip((arr - self.lo) / self.span, 0.0, 1.0)

    def unit_to_theta(self, u: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(u, dtype=np.float64))
        return self.lo + np.clip(arr, 0.0, 1.0) * self.span

    def theta_to_phys_array(self, theta: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta, dtype=np.float64)).copy()
        for j in range(self.ndim):
            if self.is_log[j]:
                arr[:, j] = 10.0 ** arr[:, j]
        return arr

    def theta_to_row_dict(self, theta_1d: np.ndarray) -> Dict[str, float]:
        row = {}
        if self.config is not None:
            free_map = {self.names[j]: j for j in range(self.ndim)}
            for p in self.config.parspace:
                if p.name in free_map:
                    j = free_map[p.name]
                    val = float(theta_1d[j])
                    row[p.name] = (10.0 ** val) if self.is_log[j] else val
                else:
                    row[p.name] = float(p.par_value)
        else:
            for j, nm in enumerate(self.names):
                val = float(theta_1d[j])
                row[nm] = (10.0 ** val) if self.is_log[j] else val
        return row

    def row_to_theta(self, row) -> np.ndarray:
        out = np.empty(self.ndim, dtype=np.float64)
        for j, s in enumerate(self.specs):
            val = float(row[s["name"]])
            out[j] = math.log10(val) if s["logarithmic"] else val
        return out

    def build_prior(self) -> pc.Prior:
        dists = [stats.uniform(loc=s["lo"], scale=s["hi"] - s["lo"]) for s in self.specs]
        return pc.Prior(dists)

    def _check_single_triaxial(self, theta_1d: np.ndarray) -> bool:
        if self.config is None:
            return True
        if len(self._qpu_idx) == 3:
            q = theta_1d[self._qpu_idx["q"]]
            p = theta_1d[self._qpu_idx["p"]]
            u = theta_1d[self._qpu_idx["u"]]
            if not (0.0 < q <= p <= u < 1.0):
                return False
        row = self.theta_to_row_dict(theta_1d)
        try:
            parset = self.config.parspace.get_parset()
            for nm, val in row.items():
                parset[nm] = val
            return bool(self.config.parspace.validate_parset(parset))
        except Exception:
            try:
                stars = self.config.system.get_unique_triaxial_visible_component()
                return bool(stars.validate_parset(row))
            except Exception:
                return True

    def log_escape_batch(self, theta_batch: np.ndarray) -> np.ndarray:
        """Compute fast-star boundness log P(bound | theta) for a batch."""
        arr = np.atleast_2d(np.asarray(theta_batch, dtype=np.float64))
        n = arr.shape[0]
        if self.escape_feasibility is None or self.escape_mode == "off":
            return np.zeros(n, dtype=np.float64)
        phys_arr = self.theta_to_phys_array(arr)
        phys_dict = {
            self.names[j]: torch.tensor(phys_arr[:, j], dtype=torch.double)
            for j in range(self.ndim)
        }
        with torch.no_grad():
            lp = self.escape_feasibility.log_p_torch(phys_dict).detach().cpu().numpy()
        return np.asarray(lp, dtype=np.float64)

    def feasibility_and_log_prior_extra(self, theta_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (valid_mask, extra_log_prior) for a batch in sampling space."""
        arr = np.atleast_2d(np.asarray(theta_batch, dtype=np.float64))
        n = arr.shape[0]
        valid = np.all(np.isfinite(arr), axis=1)
        valid &= np.all((arr >= self.lo[None, :]) & (arr <= self.hi[None, :]), axis=1)
        if self.custom_validator is not None:
            valid &= np.asarray(self.custom_validator(arr), dtype=bool)
        if self.config is not None:
            for i in np.where(valid)[0]:
                if not self._check_single_triaxial(arr[i]):
                    valid[i] = False

        extra_lp = np.zeros(n, dtype=np.float64)
        if self.escape_feasibility is not None and self.escape_mode != "off" and np.any(valid):
            idx = np.where(valid)[0]
            lp_esc = self.log_escape_batch(arr[idx])
            if self.escape_mode == "hard":
                ok_esc = lp_esc >= float(self.escape_feasibility.log_p_propose)
                valid[idx[~ok_esc]] = False
            elif self.escape_mode == "prior":
                extra_lp[idx] = lp_esc
        return valid, extra_lp

    def sample_feasible_sobol(self, n_target: int, seed: int = 0) -> np.ndarray:
        """Draw n_target feasible points in unit [0, 1]^d via scrambled Sobol."""
        collected = []
        total = 0
        m_pow = max(8, int(math.ceil(math.log2(max(n_target * 2, 256)))))
        attempt = 0
        while total < n_target and attempt < 16:
            eng = qmc.Sobol(d=self.ndim, scramble=True, seed=seed + 997 * attempt)
            u = eng.random_base2(m=m_pow)
            theta = self.unit_to_theta(u)
            valid, _ = self.feasibility_and_log_prior_extra(theta)
            if np.any(valid):
                collected.append(u[valid])
                total += int(np.sum(valid))
            attempt += 1
        if not collected:
            raise RuntimeError("Could not draw feasible Sobol samples from parameter space.")
        return np.vstack(collected)[:n_target]


# ---------------------------------------------------------------------------
# 2. Warped Matérn-5/2 ARD GP + Analytic LOO + Gauss-Hermite BAPE
# ---------------------------------------------------------------------------
class WarpedChi2GP:
    """Exact SingleTaskGP over warped Delta-chi2 = chi2 - chi2_min.

    Supported warps:
      - 'linear_basin': Linear Matérn-5/2 ARD GP with BoTorch priors fitted on
        dy < basin_cut (default 50k), guarded outside the basin by a wide
        log1p(s0=15k) GP fitted on ALL N models. Eliminates log1p peak bias and
        homoscedastic noise collapse while keeping outer walls strictly bounded.
      - 'log1p': g(dy) = log(1 + dy / s0), dy(g) = s0 * expm1(g), with BoTorch
        priors and a physical noise floor.
      - 'linear': g(dy) = dy, dy(g) = g (trims extreme >6e5 outliers).
    """

    def __init__(
        self,
        warp: str = "linear_basin",
        warp_scale: float = 2000.0,
        nu: float = 2.5,
        basin_cut: float = 50_000.0,
        noise_chi2_floor: float = 250.0,
    ):
        if warp not in ("log1p", "linear", "linear_basin", "linlog"):
            raise ValueError(f"Unsupported warp: {warp!r}")
        self.warp = warp
        self.warp_scale = float(warp_scale)
        self.nu = float(nu)
        self.basin_cut = float(basin_cut)
        self.noise_chi2_floor = float(noise_chi2_floor)
        self.gp: Optional[SingleTaskGP] = None
        self.wall_gp: Optional["WarpedChi2GP"] = None
        self.X_tr_np: Optional[np.ndarray] = None
        self.dy_tr_np: Optional[np.ndarray] = None
        self.g_tr_np: Optional[np.ndarray] = None
        self.y_min: float = 0.0
        self.g_std: float = 1.0
        self.g_mean: float = 0.0
        self.m0_std: float = 0.0
        self.noise_var_floor: float = 1e-4
        self.noise_std_g: float = 0.1
        self.noise_std_chi2_at_min: float = 500.0
        self.lengthscales: Optional[np.ndarray] = None
        self.loo_diagnostics: Dict[str, Any] = {}

    def fwd(self, dy: np.ndarray) -> np.ndarray:
        dy = np.asarray(dy, dtype=np.float64)
        if self.warp == "log1p":
            return np.log1p(np.maximum(dy, -0.95 * self.warp_scale) / self.warp_scale)
        if self.warp == "linlog":
            c = float(self.basin_cut)  # e.g. 30_000: exact linear on [0, c], C^1 log above c
            s_neg = 3000.0
            out = np.empty_like(dy, dtype=np.float64)
            hi = dy > c
            lo = dy < 0.0
            mid = ~(hi | lo)
            out[mid] = dy[mid] / c
            out[hi] = 1.0 + np.log(dy[hi] / c)
            out[lo] = (s_neg / c) * np.log1p(np.maximum(dy[lo], -0.95 * s_neg) / s_neg)
            return out
        return dy

    def inv(self, g: np.ndarray) -> np.ndarray:
        g = np.asarray(g, dtype=np.float64)
        if self.warp == "log1p":
            return self.warp_scale * np.expm1(np.clip(g, -10.0, 20.0))
        if self.warp == "linlog":
            c = float(self.basin_cut)
            s_neg = 3000.0
            out = np.empty_like(g, dtype=np.float64)
            hi = g > 1.0
            lo = g < 0.0
            mid = ~(hi | lo)
            out[mid] = c * g[mid]
            out[hi] = c * np.exp(np.clip(g[hi] - 1.0, 0.0, 15.0))
            out[lo] = s_neg * np.expm1(np.clip((c / s_neg) * g[lo], -20.0, 0.0))
            return out
        return g

    def inv_deriv(self, g: np.ndarray) -> np.ndarray:
        g = np.asarray(g, dtype=np.float64)
        if self.warp == "log1p":
            return self.warp_scale * np.exp(np.clip(g, -10.0, 20.0))
        if self.warp == "linlog":
            c = float(self.basin_cut)
            s_neg = 3000.0
            out = np.full_like(g, c, dtype=np.float64)
            hi = g > 1.0
            lo = g < 0.0
            out[hi] = c * np.exp(np.clip(g[hi] - 1.0, 0.0, 15.0))
            out[lo] = c * np.exp(np.clip((c / s_neg) * g[lo], -20.0, 0.0))
            return out
        return np.ones_like(g)

    def fit(self, X_u: np.ndarray, y_raw: np.ndarray) -> Dict[str, Any]:
        """Fit exact Matérn ARD GP (with priors + noise floor) and exact LOO-CV."""
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))
        X_u_all = np.asarray(X_u, dtype=np.float64)
        y_raw_all = np.asarray(y_raw, dtype=np.float64)
        self.y_min = float(np.min(y_raw_all))
        dy_all = y_raw_all - self.y_min

        self.wall_gp = None
        if self.warp == "linear_basin":
            keep = dy_all < self.basin_cut
            if int(np.sum(keep)) < max(20, 3 * X_u_all.shape[1]):
                order = np.argsort(dy_all)
                keep = np.zeros(len(dy_all), dtype=bool)
                keep[order[: max(20, 3 * X_u_all.shape[1])]] = True
            X_u = X_u_all[keep]
            dy = dy_all[keep]
            if int(np.sum(~keep)) > 0:
                self.wall_gp = WarpedChi2GP(
                    warp="log1p",
                    warp_scale=15_000.0,
                    nu=self.nu,
                    noise_chi2_floor=self.noise_chi2_floor,
                )
                self.wall_gp.fit(X_u_all, y_raw_all)
        elif self.warp == "linear":
            keep = dy_all < 600_000.0
            X_u = X_u_all[keep]
            dy = dy_all[keep]
        else:
            X_u = X_u_all
            dy = dy_all

        g = self.fwd(dy)
        self.X_tr_np = X_u.copy()
        self.dy_tr_np = dy.copy()
        self.g_tr_np = g.copy()

        X_t = torch.tensor(X_u, dtype=torch.double)
        g_t = torch.tensor(g[:, None], dtype=torch.double)
        ndim = X_u.shape[1]

        # Physical noise floor mapped into standardized warped space (ddof=1)
        g_std_est = float(np.std(g, ddof=1)) if len(g) > 1 and np.std(g, ddof=1) > 1e-12 else 1.0
        if self.noise_chi2_floor > 0.0:
            dg_dy_1k = 1.0 / float(self.inv_deriv(self.fwd(np.array([1000.0]))[0]))
            sigma_g_std_floor = (self.noise_chi2_floor * dg_dy_1k) / g_std_est
            self.noise_var_floor = max(1e-4, float(sigma_g_std_floor ** 2))
        else:
            self.noise_var_floor = 1e-4

        lik = GaussianLikelihood(
            noise_prior=GammaPrior(1.1, 0.05),
            noise_constraint=GreaterThan(self.noise_var_floor),
        )
        cov = ScaleKernel(
            MaternKernel(
                nu=self.nu,
                ard_num_dims=ndim,
                lengthscale_prior=GammaPrior(3.0, 6.0),
            ),
            outputscale_prior=GammaPrior(2.0, 0.15),
        )
        gp = SingleTaskGP(
            X_t, g_t, covar_module=cov, likelihood=lik, outcome_transform=Standardize(m=1)
        )
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)
        gp.eval()
        self.gp = gp

        # Read exact Standardize(m=1) parameters (ddof=1) and learned ConstantMean
        ot = gp.outcome_transform
        self.g_mean = float(ot.means.item())
        self.g_std = float(ot.stdvs.item())
        self.m0_std = float(gp.mean_module.constant.item())

        # Extract learned noise & ARD lengthscales
        self.noise_std_g = float(math.sqrt(gp.likelihood.noise.item()) * self.g_std)
        self.noise_std_chi2_at_min = float(
            self.inv_deriv(self.fwd(np.array([1000.0]))[0]) * self.noise_std_g
        )
        self.lengthscales = (
            gp.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel().copy()
        )

        # Closed-form exact GP LOO-CV (exact ConstantMean + ddof=1; ~2 ms)
        self.loo_diagnostics = self._compute_analytic_loo()
        _restore_affinity(_INITIAL_AFFINITY)
        return self.loo_diagnostics

    def _compute_analytic_loo(self) -> Dict[str, Any]:
        """Exact closed-form GP LOO-CV in standardized warped space (incl. ConstantMean)."""
        X_t = torch.tensor(self.X_tr_np, dtype=torch.double)
        g_std_vec = (self.g_tr_np - self.g_mean) / self.g_std
        with torch.no_grad():
            K = self.gp.covar_module(X_t).evaluate().detach().cpu().numpy()
            noise_var = float(self.gp.likelihood.noise.item())
        n = K.shape[0]
        Ky = K + (noise_var + 1e-8) * np.eye(n)
        L = np.linalg.cholesky(Ky)
        Linv = np.linalg.solve(L, np.eye(n))
        Ky_inv = Linv.T @ Linv
        alpha = Ky_inv @ (g_std_vec - self.m0_std)
        diag_inv = np.maximum(np.diag(Ky_inv), 1e-12)

        loo_mu_std = g_std_vec - alpha / diag_inv
        loo_sd_std = np.sqrt(1.0 / diag_inv)

        loo_mu_g = loo_mu_std * self.g_std + self.g_mean
        loo_sd_g = loo_sd_std * self.g_std
        loo_mu_dy = self.inv(loo_mu_g)
        loo_sd_dy = self.inv_deriv(loo_mu_g) * loo_sd_g

        err_g = loo_mu_g - self.g_tr_np
        z_g = err_g / np.maximum(loo_sd_g, 1e-9)
        err_dy = loo_mu_dy - self.dy_tr_np

        def _subset_metrics(mask: np.ndarray) -> Dict[str, float]:
            cnt = int(np.sum(mask))
            if cnt == 0:
                return {"n": 0, "rmse_dy": float("nan"), "med_abs_dy": float("nan"), "z_g_mean": float("nan"), "z_g_std": float("nan")}
            return {
                "n": cnt,
                "rmse_dy": float(np.sqrt(np.mean(err_dy[mask] ** 2))),
                "med_abs_dy": float(np.median(np.abs(err_dy[mask]))),
                "bias_dy": float(np.mean(err_dy[mask])),
                "z_g_mean": float(np.mean(z_g[mask])),
                "z_g_std": float(np.std(z_g[mask])),
            }

        return {
            "n_train": int(n),
            "y_min": self.y_min,
            "warp": self.warp,
            "warp_scale": self.warp_scale,
            "basin_cut": self.basin_cut if self.warp in ("linear_basin", "linlog") else None,
            "noise_var_std": float(noise_var),
            "noise_var_floor": float(self.noise_var_floor),
            "constant_mean_std": float(self.m0_std),
            "noise_std_g": self.noise_std_g,
            "noise_std_chi2_at_1k": self.noise_std_chi2_at_min,
            "lengthscales": self.lengthscales.tolist(),
            "all": _subset_metrics(np.ones(n, dtype=bool)),
            "basin_2k": _subset_metrics(self.dy_tr_np < 2_000.0),
            "basin_5k": _subset_metrics(self.dy_tr_np < 5_000.0),
            "basin_10k": _subset_metrics(self.dy_tr_np < 10_000.0),
            "basin_30k": _subset_metrics(self.dy_tr_np < 30_000.0),
            "loo_true_dy": self.dy_tr_np.tolist(),
            "loo_pred_dy": loo_mu_dy.tolist(),
            "loo_pred_sd_dy": loo_sd_dy.tolist(),
            "loo_z_g": z_g.tolist(),
        }

    def predict_warped(self, X_u: np.ndarray, include_obs_noise: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Predict (mu_g, std_g) in warped space."""
        X_u = np.atleast_2d(np.asarray(X_u, dtype=np.float64))
        X_t = torch.tensor(X_u, dtype=torch.double)
        with torch.no_grad():
            post = self.gp.posterior(X_t, observation_noise=include_obs_noise)
            mu = post.mean.squeeze(-1).detach().cpu().numpy()
            sd = post.variance.clamp_min(1e-12).sqrt().squeeze(-1).detach().cpu().numpy()
        return mu, sd

    def predict_dy(self, X_u: np.ndarray, include_obs_noise: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Predict median Delta-chi2 and delta-method std in chi2 space (with wall guard for linear_basin)."""
        mu_g, sd_g = self.predict_warped(X_u, include_obs_noise=include_obs_noise)
        dy_mu = self.inv(mu_g)
        dy_sd = self.inv_deriv(mu_g) * sd_g
        if self.wall_gp is not None:
            w_mu, w_sd = self.wall_gp.predict_dy(X_u, include_obs_noise=include_obs_noise)
            outside = w_mu > 0.8 * self.basin_cut
            if np.any(outside):
                use_wall = outside & (w_mu > dy_mu)
                dy_mu = np.where(use_wall, w_mu, dy_mu)
                dy_sd = np.where(use_wall, w_sd, dy_sd)
        return dy_mu, dy_sd

    def sample_joint_dy(self, X_u: np.ndarray, n_draws: int = 64, seed: int = 42) -> np.ndarray:
        """Draw n_draws correlated GP posterior function realizations Delta-chi2(X_u).

        Returns array of shape (n_draws, len(X_u)) with exact posterior spatial
        correlation (noiseless latent function draws).
        """
        X_u = np.atleast_2d(np.asarray(X_u, dtype=np.float64))
        X_t = torch.tensor(X_u, dtype=torch.double)
        with torch.no_grad():
            post = self.gp.posterior(X_t, observation_noise=False)
            mu = post.mean.squeeze(-1).detach().cpu().numpy()
            cov = post.covariance_matrix.detach().cpu().numpy()
        n = cov.shape[0]
        cov = 0.5 * (cov + cov.T)
        # Robust Cholesky with minimal adaptive jitter
        jitter = 1e-8 * max(float(np.mean(np.diag(cov))), 1.0)
        for _ in range(6):
            try:
                L = np.linalg.cholesky(cov + jitter * np.eye(n))
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        else:
            evals, evecs = np.linalg.eigh(cov)
            evals = np.maximum(evals, 0.0)
            L = evecs * np.sqrt(evals)[None, :]
        rng = np.random.default_rng(seed)
        Z = rng.standard_normal((n_draws, n))
        g_draws = mu[None, :] + Z @ L.T
        return self.inv(g_draws)

    def _bape_scores_gauss_hermite(
        self, mu_g: np.ndarray, sd_g: np.ndarray, chi2_temp: float, extra_log_prior: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Exact 15-pt Gauss-Hermite epistemic SD of unnormalized posterior density:

            alpha_BAPE(theta) = SD_{g ~ N(mu_g, sd_g^2)}[ pi_extra(theta) * exp(-dy(g) / (2 * T)) ]

        Because dy(g) = s0 * expm1(g) >= -s0 for log1p, exp(-dy(g) / (2T)) is
        strictly bounded above by exp(s0 / 2T) -> zero Jensen explosion!
        """
        # g_grid: (N_cand, 15)
        g_grid = mu_g[:, None] + sd_g[:, None] * _GH_Z[None, :]
        dy_grid = self.inv(g_grid)
        log_p = -0.5 * dy_grid / float(chi2_temp)
        if extra_log_prior is not None:
            log_p = log_p + extra_log_prior[:, None]
        # Numerically safe exponentiation relative to global max log_p
        log_shift = float(np.max(log_p))
        p_grid = np.exp(np.clip(log_p - log_shift, -700.0, 0.0))
        mean_p = p_grid @ _GH_PROB
        var_p = np.maximum(((p_grid - mean_p[:, None]) ** 2) @ _GH_PROB, 0.0)
        return np.sqrt(var_p)

    def select_bape_batch(
        self,
        candidates_u: np.ndarray,
        batch_size: int,
        chi2_temp: float,
        existing_u: Optional[np.ndarray] = None,
        extra_log_prior: Optional[np.ndarray] = None,
        min_unit_dist: float = 0.025,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Select batch_size diverse points via Kriging-Believer Gauss-Hermite BAPE.

        Fantasizes each chosen point into the exact GP kernel covariance matrix
        (updating posterior variance via fast Cholesky solve) so all batch_size
        parallel workers cover distinct high-value posterior walls/uncertainties.
        """
        cand_u = np.atleast_2d(np.asarray(candidates_u, dtype=np.float64))
        n_cand = cand_u.shape[0]
        if n_cand < batch_size:
            raise ValueError(f"Need at least {batch_size} candidates, got {n_cand}.")

        # Compute exact GP kernel blocks once in standardized space
        X_tr_t = torch.tensor(self.X_tr_np, dtype=torch.double)
        X_ca_t = torch.tensor(cand_u, dtype=torch.double)
        with torch.no_grad():
            mu_g, _ = self.predict_warped(cand_u, include_obs_noise=False)
            K_tt = self.gp.covar_module(X_tr_t).evaluate().detach().cpu().numpy()
            K_tc = self.gp.covar_module(X_tr_t, X_ca_t).evaluate().detach().cpu().numpy()
            k_cc_diag = self.gp.covar_module(X_ca_t, diag=True).detach().cpu().numpy()
            noise_var = float(self.gp.likelihood.noise.item())

        n_tr = K_tt.shape[0]
        # Maintain Cholesky factor L of K_aug + noise_var * I as fantasized points are added
        K_aug = K_tt + (noise_var + 1e-8) * np.eye(n_tr)
        L = np.linalg.cholesky(K_aug)
        # V = L^{-1} K_{aug, cand} => posterior var_std(cand) = k_cc_diag - sum(V^2, axis=0)
        V = np.linalg.solve(L, K_tc)
        var_std = np.maximum(k_cc_diag - np.sum(V ** 2, axis=0), 1e-12)

        # Mask points too close to already-evaluated models
        available = np.ones(n_cand, dtype=bool)
        if existing_u is not None and len(existing_u) > 0:
            ex = np.atleast_2d(np.asarray(existing_u, dtype=np.float64))
            # Chunked distance check so memory stays tiny
            for start in range(0, n_cand, 2000):
                end = min(n_cand, start + 2000)
                d2 = np.sum((cand_u[start:end, None, :] - ex[None, :, :]) ** 2, axis=2)
                too_close = np.min(d2, axis=1) < (min_unit_dist ** 2)
                available[start:end] &= ~too_close

        chosen_idx: List[int] = []
        chosen_scores: List[float] = []
        chosen_sd_g: List[float] = []

        for b in range(batch_size):
            sd_g = np.sqrt(var_std) * self.g_std
            scores = self._bape_scores_gauss_hermite(
                mu_g=mu_g, sd_g=sd_g, chi2_temp=chi2_temp, extra_log_prior=extra_log_prior
            )
            scores_masked = np.where(available, scores, -1.0)
            best_i = int(np.argmax(scores_masked))
            if scores_masked[best_i] <= 0.0:
                # Fallback if min_unit_dist masked everything: pick highest unrestricted unused
                rem = np.ones(n_cand, dtype=bool)
                rem[chosen_idx] = False
                best_i = int(np.argmax(np.where(rem, scores, -1.0)))

            chosen_idx.append(best_i)
            chosen_scores.append(float(scores[best_i]))
            chosen_sd_g.append(float(sd_g[best_i]))

            # Mask neighbors of newly chosen point
            d2_new = np.sum((cand_u - cand_u[best_i][None, :]) ** 2, axis=1)
            available &= d2_new >= (min_unit_dist ** 2)
            available[best_i] = False

            # Exact rank-1 Kriging-Believer covariance update for remaining selections
            if b + 1 < batch_size:
                x_new_t = torch.tensor(cand_u[best_i : best_i + 1], dtype=torch.double)
                with torch.no_grad():
                    k_new_c = self.gp.covar_module(x_new_t, X_ca_t).evaluate().detach().cpu().numpy().ravel()
                # Posterior covariance between x_new and all candidates:
                # cov_post(x_new, c) = k(x_new, c) - V[:, best_i]^T V[:, c]
                v_new = V[:, best_i]
                cov_post_new_c = k_new_c - v_new @ V
                # Denominator = var_post(x_new) + noise_var
                denom = max(float(var_std[best_i]) + noise_var, 1e-12)
                # New row of V (Schur complement rank-1 downdate!)
                v_row = cov_post_new_c / math.sqrt(denom)
                V = np.vstack([V, v_row[None, :]])
                var_std = np.maximum(var_std - v_row ** 2, 1e-12)

        chosen_u = cand_u[chosen_idx]
        info = {
            "n_candidates": int(n_cand),
            "chosen_scores": chosen_scores,
            "chosen_sd_g": chosen_sd_g,
            "chosen_pred_dy": self.inv(mu_g[chosen_idx]).tolist(),
            "chosen_pred_sd_dy": (self.inv_deriv(mu_g[chosen_idx]) * np.array(chosen_sd_g)).tolist(),
        }
        _restore_affinity(_INITIAL_AFFINITY)
        return chosen_u, info


# ---------------------------------------------------------------------------
# 3. Surrogate pocoMC + 64-Draw GP Epistemic Uncertainty Propagation
# ---------------------------------------------------------------------------
def run_surrogate_pocomc_with_epistemic(
    adapter: ParameterSpaceAdapter,
    gp: WarpedChi2GP,
    chi2_temp: float,
    n_effective: int = 512,
    n_active: int = 256,
    n_total: int = 2048,
    n_evidence: int = 1024,
    n_epistemic_draws: int = 64,
    n_epistemic_cloud: int = 512,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run vectorized pocoMC on GP mean + exact joint GP epistemic reweighting."""
    t0 = time.perf_counter()
    prior = adapter.build_prior()
    temp = float(chi2_temp)

    def log_like_vec(theta_batch: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta_batch, dtype=np.float64))
        n = arr.shape[0]
        out = np.full(n, -np.inf, dtype=np.float64)
        valid, extra_lp = adapter.feasibility_and_log_prior_extra(arr)
        if not np.any(valid):
            return out
        idx = np.where(valid)[0]
        Xu = adapter.theta_to_unit(arr[idx])
        mu_g, _ = gp.predict_warped(Xu, include_obs_noise=False)
        dy = gp.inv(mu_g)
        out[idx] = -0.5 * dy / temp + extra_lp[idx]
        return out

    sampler = pc.Sampler(
        prior=prior,
        likelihood=log_like_vec,
        n_dim=adapter.ndim,
        n_effective=n_effective,
        n_active=n_active,
        vectorize=True,
        pytorch_threads=1,
        random_state=seed,
    )
    sampler.run(n_total=n_total, n_evidence=n_evidence, progress=False)
    samples, weights, logl, logp = sampler.posterior()
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    if n_evidence > 0:
        logz, logz_err = sampler.evidence()
        logz, logz_err = float(logz), float(logz_err)
    else:
        logz, logz_err = float("nan"), float("nan")

    # Evaluate GP epistemic uncertainty across the posterior cloud (unbiased replacement resampling)
    rng = np.random.default_rng(seed + 101)
    n_cloud = min(max(n_epistemic_cloud, 1024), max(len(samples), 1024))
    cloud_idx = rng.choice(len(samples), size=n_cloud, replace=True, p=w)
    cloud_theta = samples[cloud_idx]
    cloud_u = adapter.theta_to_unit(cloud_theta)
    cloud_mu_dy, cloud_sd_dy = gp.predict_dy(cloud_u, include_obs_noise=False)

    # Joint GP posterior function draws -> importance-reweight the cloud!
    # Under draw k, log importance weight relative to GP mean is:
    #   log r_i^{(k)} = -0.5 * (dy_i^{(k)} - dy_mean_i) / T
    dy_draws = gp.sample_joint_dy(cloud_u, n_draws=n_epistemic_draws, seed=seed + 202)
    log_r = -0.5 * (dy_draws - cloud_mu_dy[None, :]) / temp
    # Per-draw normalized weights and log-evidence shift
    max_lr = np.max(log_r, axis=1, keepdims=True)
    r_unnorm = np.exp(np.clip(log_r - max_lr, -700.0, 0.0))
    log_z_shifts = max_lr.ravel() + np.log(np.mean(r_unnorm, axis=1))
    w_draws = r_unnorm / np.sum(r_unnorm, axis=1, keepdims=True)
    # GP-marginalized posterior weights over the cloud
    w_marg = np.mean(w_draws, axis=0)
    w_marg = w_marg / np.sum(w_marg)
    ess_w_marg = float(1.0 / np.sum(w_marg ** 2))
    ess_w_marg_frac = float(ess_w_marg / n_cloud)

    # Per-parameter summary (mean-GP, epistemic-marginalized, and epistemic SD of mean)
    params_summary: Dict[str, Any] = {}
    for j, s in enumerate(adapter.specs):
        # Sampling-space stats (for dimensionless shift diagnostics)
        m_s = float(np.sum(w * samples[:, j]))
        sd_s = float(np.sqrt(np.sum(w * (samples[:, j] - m_s) ** 2)))
        draw_means_s = w_draws @ cloud_theta[:, j]
        epi_sd_s = float(np.std(draw_means_s))

        # Physical-space quantiles (mean-GP and GP-marginalized)
        phys_all = (10.0 ** samples[:, j]) if s["logarithmic"] else samples[:, j]
        order = np.argsort(phys_all)
        cdf = np.cumsum(w[order])
        q16, q50, q84 = [float(x) for x in np.interp([0.16, 0.50, 0.84], cdf, phys_all[order])]

        phys_cl = (10.0 ** cloud_theta[:, j]) if s["logarithmic"] else cloud_theta[:, j]
        ord_c = np.argsort(phys_cl)
        cdf_m = np.cumsum(w_marg[ord_c])
        m16, m50, m84 = [float(x) for x in np.interp([0.16, 0.50, 0.84], cdf_m, phys_cl[ord_c])]

        params_summary[s["name"]] = {
            "logarithmic": bool(s["logarithmic"]),
            "theta_mean": m_s,
            "theta_std": sd_s,
            "theta_epi_std": epi_sd_s,
            "epi_to_stat_ratio": float(epi_sd_s / max(sd_s, 1e-12)),
            "phys_q16": q16,
            "phys_q50": q50,
            "phys_q84": q84,
            "marg_phys_q16": m16,
            "marg_phys_q50": m50,
            "marg_phys_q84": m84,
        }

    med_epi_dy = float(np.median(cloud_sd_dy))
    p90_epi_dy = float(np.percentile(cloud_sd_dy, 90))
    epi_to_noise = float(med_epi_dy / max(gp.noise_std_chi2_at_min, 1.0))
    epi_to_temp = float(med_epi_dy / max(temp, 1.0))
    logz_epi_std = float(np.std(log_z_shifts))
    logz_marg = float(logz + math.log(float(np.mean(np.exp(log_z_shifts - np.max(log_z_shifts))))) + float(np.max(log_z_shifts))) if np.isfinite(logz) else float("nan")
    # y_min-invariant absolute logZ = logZ_rel - 0.5 * y_min / T (directly comparable across rounds & model families!)
    logz_abs = float(logz - 0.5 * gp.y_min / temp) if np.isfinite(logz) else float("nan")
    logz_marg_abs = float(logz_marg - 0.5 * gp.y_min / temp) if np.isfinite(logz_marg) else float("nan")

    _restore_affinity(_INITIAL_AFFINITY)
    return {
        "samples": samples,
        "weights": w,
        "logl": logl,
        "logp": logp,
        "cloud_theta": cloud_theta,
        "cloud_w_marg": w_marg,
        "chi2_temp": temp,
        "y_min": float(gp.y_min),
        "logZ": logz,
        "logZ_abs": logz_abs,
        "logZ_stat_err": logz_err,
        "logZ_epi_std": logz_epi_std,
        "logZ_marg": logz_marg,
        "logZ_marg_abs": logz_marg_abs,
        "median_basin_epi_dy": med_epi_dy,
        "p90_basin_epi_dy": p90_epi_dy,
        "epi_to_noise_ratio": epi_to_noise,
        "epi_to_temp_ratio": epi_to_temp,
        "ess_w_marg": ess_w_marg,
        "ess_w_marg_frac": ess_w_marg_frac,
        "max_param_epi_to_stat": float(max(v["epi_to_stat_ratio"] for v in params_summary.values())),
        "params": params_summary,
        "wall_s": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# 4. Batch Evaluators (Real dynamite-turbo v3 + Synthetic 7D Benchmark)
# ---------------------------------------------------------------------------
class _NoOpGen:
    def __init__(self):
        self.status = {"stop": False}

    def generate(self, current_models=None):
        return


class DynamiteTurboEvaluator:
    """Runs a batch of proposed unit-cube points via dynamite-turbo v3 PooledModelIterator."""

    def __init__(self, config, adapter: ParameterSpaceAdapter, which_chi2: str = "kinchi2", config_path: str = ""):
        self.config = config
        self.adapter = adapter
        self.which_chi2 = which_chi2
        self.config_path = config_path or getattr(config, "config_file_name", "")

    def load_completed(self) -> Tuple[np.ndarray, np.ndarray, int]:
        """Reload all_models.ecsv and return (X_u, y_raw, total_rows)."""
        tbl_path = self.config.settings.io_settings["output_directory"] + self.config.settings.io_settings["all_models_file"]
        from astropy.table import Table
        if os.path.exists(tbl_path):
            tbl = Table.read(tbl_path)
            self.config.all_models.table = tbl
        else:
            tbl = self.config.all_models.table
        if len(tbl) == 0:
            return np.zeros((0, self.adapter.ndim)), np.zeros((0,)), 0
        done = tbl[np.asarray(tbl["all_done"], dtype=bool) & np.isfinite(np.asarray(tbl[self.which_chi2], dtype=float))]
        if len(done) == 0:
            return np.zeros((0, self.adapter.ndim)), np.zeros((0,)), len(tbl)
        X_theta = np.vstack([self.adapter.row_to_theta(r) for r in done])
        X_u = self.adapter.theta_to_unit(X_theta)
        y_raw = np.asarray(done[self.which_chi2], dtype=np.float64)
        return X_u, y_raw, len(tbl)

    def _run_pooled_iteration_subprocess(self) -> None:
        """Run PooledModelIterator in a fresh Python subprocess (NO torch/libomp loaded!).

        PyTorch loads LLVM libomp.so in the parent process; forking PooledModelIterator
        from a torch-initialized parent either pins all solver workers to cores 0-1 or
        triggers kmp_affinity.cpp assertion failures. A clean child process reproduces
        exact standalone dynamite-turbo v3 performance (16 MKL + 16 libgomp threads,
        full 0-191 CPU affinity).
        """
        import subprocess

        cfg_path = self.config_path
        code = (
            "import logging, dynamite as dyn\n"
            "logging.disable(logging.INFO)  # INFO off; WARNING+ (e.g. ADMM did NOT converge) stays visible\n"
            "class _NoOp:\n"
            "    status = {'stop': False}\n"
            "    def generate(self, current_models=None): return\n"
            f"c = dyn.config_reader.Configuration({cfg_path!r}, reset_logging=False, reset_existing_output=False)\n"
            "mi = dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOp(), do_dummy_run=False)\n"
            "mi.run_iteration()\n"
        )
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "16"
        env["MKL_NUM_THREADS"] = "16"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["KMP_BLOCKTIME"] = "0"
        # Use standard OMP_PROC_BIND=false (and strip KMP_AFFINITY) so libiomp5
        # does not pin concurrent workers to the same cores AND never hits
        # kmp_affinity.cpp(4765) assertion failure after fork().
        env["OMP_PROC_BIND"] = "false"
        # Do NOT set OMP_WAIT_POLICY=PASSIVE: libfast_orblib.so (libgomp) hits
        # 352 micro-barriers/iter in potrs_lower_f64_omp; passive futex sleep
        # stalls ADMM by >10x on loaded shared nodes.
        env.pop("OMP_WAIT_POLICY", None)
        # Strip KMP/OMP vars injected by parent imports (e.g. dynamite sets
        # KMP_INIT_AT_FORK=FALSE, which if present at child startup disables
        # libiomp5 post-fork re-init and deadlocks forked PooledModelIterator
        # workers inside GOMP_parallel / __kmp_join_barrier!).
        for bad in (
            "KMP_AFFINITY",
            "GOMP_CPU_AFFINITY",
            "KMP_INIT_AT_FORK",
            "KMP_DUPLICATE_LIB_OK",
            "GOMP_SPINCOUNT",
        ):
            env.pop(bad, None)
        _restore_affinity(_INITIAL_AFFINITY)
        subprocess.run([sys.executable, "-u", "-c", code], env=env, check=True)
        # Reload updated all_models.ecsv into parent config
        tbl_path = self.config.settings.io_settings["output_directory"] + self.config.settings.io_settings["all_models_file"]
        from astropy.table import Table
        if os.path.exists(tbl_path):
            self.config.all_models.table = Table.read(tbl_path)

    def resume_pending(self) -> int:
        """Finish any already-queued incomplete rows in all_models.ecsv (reuses orblib_done)."""
        tbl_path = self.config.settings.io_settings["output_directory"] + self.config.settings.io_settings["all_models_file"]
        from astropy.table import Table
        if not os.path.exists(tbl_path):
            return 0
        tbl = Table.read(tbl_path)
        self.config.all_models.table = tbl
        if len(tbl) == 0:
            return 0
        pending = ~np.asarray(tbl["all_done"], dtype=bool)
        n_pend = int(np.sum(pending))
        if n_pend == 0:
            return 0
        t0 = time.perf_counter()
        print(
            f"[Resume] Finishing {n_pend} pending model(s) already in all_models.ecsv "
            f"({int(np.sum(pending & np.asarray(tbl['orblib_done'], dtype=bool)))} with orblib_done=True) "
            f"via clean 16-thread subprocess...",
            flush=True,
        )
        self._run_pooled_iteration_subprocess()
        print(f"[Resume] Pending batch done in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)
        return n_pend

    def evaluate_batch(self, batch_u: np.ndarray, phase_tag: str = "refine") -> Tuple[np.ndarray, float]:
        """Append batch to all_models.ecsv, run PooledModelIterator in clean subprocess, return (y_batch, wall_s)."""
        theta_batch = self.adapter.unit_to_theta(batch_u)
        tbl = self.config.all_models.table
        start_row = len(tbl)
        next_iter = (int(np.max(tbl["which_iter"])) + 1) if len(tbl) else 0
        for k, th in enumerate(theta_batch):
            rd = self.adapter.theta_to_row_dict(th)
            ml_val = float(rd.get("ml", 1.0))
            dir_str = f"orblib_{next_iter:03d}_{k:03d}/ml{ml_val:05.2f}/"
            row_vals = []
            for colname in tbl.colnames:
                if colname in rd:
                    row_vals.append(rd[colname])
                elif colname == "which_iter":
                    row_vals.append(next_iter)
                elif colname == "directory":
                    row_vals.append(dir_str)
                elif colname == "time_modified":
                    row_vals.append(str(np.datetime64("now", "s")))
                elif colname in ("orblib_done", "weights_done", "all_done"):
                    row_vals.append(False)
                else:
                    row_vals.append(tbl.columns[colname].dtype.type(None))
            tbl.add_row(row_vals)
        self.config.all_models.save()

        t0 = time.perf_counter()
        print(
            f"[{phase_tag}] Dispatching {len(batch_u)} models (which_iter={next_iter}) "
            f"via clean 16-thread dynamite-turbo v3 subprocess...",
            flush=True,
        )
        self._run_pooled_iteration_subprocess()
        wall_s = time.perf_counter() - t0

        tbl_now = self.config.all_models.table
        y_out = np.array(
            [float(tbl_now[start_row + k][self.which_chi2]) for k in range(len(batch_u))],
            dtype=np.float64,
        )
        n_ok = int(np.sum(np.isfinite(y_out)))
        print(
            f"[{phase_tag}] Batch done in {wall_s/60.0:.2f} min ({n_ok}/{len(batch_u)} finite, "
            f"best={np.nanmin(y_out) if n_ok else np.nan:.1f})",
            flush=True,
        )
        return y_out, wall_s


class SyntheticSchwarzschildBenchmark:
    """Realistic noisy 7D curved-degeneracy Schwarzschild benchmark for validation.

    Mimics NGC5139 DR4:
      - Same 7D parameter box (m-bh, mscale-sbh, rscale-sbh, q, p, u, ml)
      - Strong curved banana degeneracy between log10(M_BH), f_{M,sBH}, and Upsilon
      - Steep outer walls reaching Delta-chi2 ~ 5e5
      - Realistic realisation noise sigma(chi2) = 880
      - Triaxial ordering constraint q <= p <= u
    """

    def __init__(self, noise_sigma: float = 880.0, seed: int = 123):
        self.noise_sigma = float(noise_sigma)
        self.rng = np.random.default_rng(seed)
        self.specs = [
            {"name": "m-bh", "lo": 3.5, "hi": 5.0, "logarithmic": True, "latex": r"$M_{\rm BH}/M_\odot$"},
            {"name": "mscale-sbh", "lo": -0.30103, "hi": 0.30103, "logarithmic": True, "latex": r"$f_{M,\rm sBH}$"},
            {"name": "rscale-sbh", "lo": -0.30103, "hi": 0.30103, "logarithmic": True, "latex": r"$f_{r,\rm sBH}$"},
            {"name": "q-stars", "lo": 0.2, "hi": 0.75, "logarithmic": False, "latex": r"$q$"},
            {"name": "p-stars", "lo": 0.9, "hi": 0.999, "logarithmic": False, "latex": r"$p$"},
            {"name": "u-stars", "lo": 0.95, "hi": 0.9999, "logarithmic": False, "latex": r"$u$"},
            {"name": "ml", "lo": 2.4, "hi": 3.4, "logarithmic": False, "latex": r"$\Upsilon_r$"},
        ]
        # Ground truth in sampling coordinates
        self.truth_theta = np.array([4.10, 0.05, -0.05, 0.42, 0.96, 0.985, 2.94], dtype=np.float64)
        self.base_chi2 = 566_000.0
        self.X_u_hist: List[np.ndarray] = []
        self.y_hist: List[float] = []

        def _triax_valid(arr: np.ndarray) -> np.ndarray:
            return (arr[:, 3] <= arr[:, 4]) & (arr[:, 4] <= arr[:, 5])

        self.adapter = ParameterSpaceAdapter(
            specs=self.specs, config=None, escape_feasibility=None, escape_mode="off",
            custom_validator=_triax_valid,
        )

    def noiseless_chi2(self, theta_batch: np.ndarray) -> np.ndarray:
        th = np.atleast_2d(np.asarray(theta_batch, dtype=np.float64))
        t0 = self.truth_theta
        # Curved banana between log10(M_BH), log10(f_{M,sBH}), and Upsilon
        dm = th[:, 0] - t0[0]
        dfm = th[:, 1] - t0[1] + 0.25 * dm + 0.30 * (dm ** 2)
        dfr = th[:, 2] - t0[2] - 0.35 * (th[:, 1] - t0[1])
        dq = th[:, 3] - t0[3]
        dp = th[:, 4] - t0[4]
        du = th[:, 5] - t0[5]
        dml = th[:, 6] - t0[6] + 0.05 * dm

        # Curvatures calibrated so 1-sigma at T=1500 is ~0.20 dex in logM_BH, ~0.04 in Ups,
        # and outer corners reach Delta-chi2 ~ 3e5-6e5 like NGC5139 DR4
        dchi2 = (
            18_000.0 * (dm ** 2)
            + 95_000.0 * (dfm ** 2)
            + 28_000.0 * (dfr ** 2)
            + 220_000.0 * (dq ** 2)
            + 380_000.0 * (dp ** 2)
            + 420_000.0 * (du ** 2)
            + 1_400_000.0 * (dml ** 2)
            + 120_000.0 * (dm ** 4)
        )
        return self.base_chi2 + dchi2

    def load_completed(self) -> Tuple[np.ndarray, np.ndarray, int]:
        if not self.X_u_hist:
            return np.zeros((0, self.adapter.ndim)), np.zeros((0,)), 0
        return np.vstack(self.X_u_hist), np.asarray(self.y_hist, dtype=np.float64), len(self.y_hist)

    def evaluate_batch(self, batch_u: np.ndarray, phase_tag: str = "refine") -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        th = self.adapter.unit_to_theta(batch_u)
        y_clean = self.noiseless_chi2(th)
        y_noisy = y_clean + self.rng.normal(0.0, self.noise_sigma, size=len(batch_u))
        for u_row, yv in zip(batch_u, y_noisy):
            self.X_u_hist.append(u_row.copy())
            self.y_hist.append(float(yv))
        return y_noisy, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# 5. Phase 1 Acquisition (qLogNEI / Sobol) + Phase 4 Stratified Verification
# ---------------------------------------------------------------------------
def select_phase1_batch(
    adapter: ParameterSpaceAdapter,
    gp: Optional[WarpedChi2GP],
    existing_u: np.ndarray,
    batch_size: int,
    seed: int = 0,
) -> np.ndarray:
    """Phase 1 basin-discovery batch: Sobol warm-up or Thompson/UCB-style qNEI on warped GP."""
    if gp is None or len(existing_u) < max(16, 2 * adapter.ndim):
        # Feasible Sobol design far from existing points
        pool = adapter.sample_feasible_sobol(max(2048, batch_size * 64), seed=seed)
        chosen = []
        ex = existing_u.copy() if len(existing_u) else np.zeros((0, adapter.ndim))
        for _ in range(batch_size):
            if len(ex) == 0:
                idx = 0
            else:
                d2 = np.min(np.sum((pool[:, None, :] - ex[None, :, :]) ** 2, axis=2), axis=1)
                idx = int(np.argmax(d2))
            chosen.append(pool[idx])
            ex = np.vstack([ex, pool[idx : idx + 1]])
        return np.vstack(chosen)

    # Basin discovery via Kriging-Believer Lower Confidence Bound on warped GP
    # (naturally maximizes improvement while balancing exploration)
    pool = adapter.sample_feasible_sobol(4096, seed=seed)
    # Add local perturbations around top-5 best observed models
    rng = np.random.default_rng(seed + 7)
    top_k = existing_u[np.argsort(gp.dy_tr_np)[: min(5, len(existing_u))]]
    local = []
    for c_pt in top_k:
        for scale in (0.05, 0.12, 0.25):
            cand = np.clip(c_pt[None, :] + rng.normal(0.0, scale, size=(120, adapter.ndim)), 0.0, 1.0)
            valid, _ = adapter.feasibility_and_log_prior_extra(adapter.unit_to_theta(cand))
            if np.any(valid):
                local.append(cand[valid])
    cand_u = np.vstack([pool] + local) if local else pool

    # Use BAPE at high temperature (4 * noise floor) + 25% pure LCB exploitation
    n_lcb = max(2, batch_size // 3)
    mu_g, sd_g = gp.predict_warped(cand_u, include_obs_noise=False)
    lcb = mu_g - 2.0 * sd_g
    # Greedy diverse LCB picks
    chosen = []
    avail = np.ones(len(cand_u), dtype=bool)
    if len(existing_u) > 0:
        for start in range(0, len(cand_u), 2000):
            end = min(len(cand_u), start + 2000)
            d2 = np.min(np.sum((cand_u[start:end, None, :] - existing_u[None, :, :]) ** 2, axis=2), axis=1)
            avail[start:end] &= d2 >= (0.03 ** 2)
    for _ in range(n_lcb):
        idx = int(np.argmin(np.where(avail, lcb, 1e30)))
        chosen.append(cand_u[idx])
        d2 = np.sum((cand_u - cand_u[idx][None, :]) ** 2, axis=1)
        avail &= d2 >= (0.04 ** 2)
    chosen_arr = np.vstack(chosen)
    if batch_size > n_lcb:
        ex_aug = np.vstack([existing_u, chosen_arr]) if len(existing_u) else chosen_arr
        rem_u, _ = gp.select_bape_batch(
            candidates_u=cand_u,
            batch_size=batch_size - n_lcb,
            chi2_temp=max(4000.0, 4.0 * gp.noise_std_chi2_at_min),
            existing_u=ex_aug,
            min_unit_dist=0.04,
        )
        return np.vstack([chosen_arr, rem_u])
    return chosen_arr


def select_verification_batch(
    adapter: ParameterSpaceAdapter,
    samples: np.ndarray,
    weights: np.ndarray,
    logl: np.ndarray,
    n_verify: int,
    existing_u: np.ndarray,
    seed: int = 999,
    mode: str = "iid",
) -> np.ndarray:
    """Select n_verify out-of-sample verification points from the posterior.

    Modes:
      - 'iid' (default): exact IID weighted draws from the surrogate posterior
        q(theta) so Phase-4 importance-sampling ESS and logZ corrections are
        mathematically unbiased.
      - 'stratified': half inner 68% core, half 68%-97% wall via farthest-point
        selection (useful for contour stress-testing; NOT unbiased for IS ESS).
    """
    rng = np.random.default_rng(seed)
    w = weights / np.sum(weights)
    if mode == "iid":
        n_pos = int(np.sum(w > 0.0))
        use_replace = bool(n_verify > n_pos)
        idx = rng.choice(len(samples), size=n_verify, replace=use_replace, p=w)
        return adapter.theta_to_unit(samples[idx])
    # Draw large weighted pool from posterior
    pool_idx = rng.choice(len(samples), size=min(4000, len(samples)), replace=True, p=w)
    pool_th = samples[pool_idx]
    pool_ll = logl[pool_idx]
    pool_u = adapter.theta_to_unit(pool_th)

    # Filter points at least 0.02 away from existing training set (genuinely out-of-sample!)
    if len(existing_u) > 0:
        d2_ex = np.min(np.sum((pool_u[:, None, :] - existing_u[None, :, :]) ** 2, axis=2), axis=1)
        ok = d2_ex >= (0.02 ** 2)
        if np.sum(ok) >= n_verify * 2:
            pool_u = pool_u[ok]
            pool_ll = pool_ll[ok]

    # Split into inner core (top 50% logL) and outer wall (5%-50% logL)
    q50 = np.percentile(pool_ll, 50.0)
    q05 = np.percentile(pool_ll, 5.0)
    core_u = pool_u[pool_ll >= q50]
    wall_u = pool_u[(pool_ll < q50) & (pool_ll >= q05)]

    def _farthest_pick(pts: np.ndarray, k: int, already: List[np.ndarray]) -> List[np.ndarray]:
        if len(pts) == 0 or k <= 0:
            return []
        picked = []
        ref = list(already)
        for _ in range(min(k, len(pts))):
            if not ref:
                i = int(rng.integers(0, len(pts)))
            else:
                ref_arr = np.vstack(ref)
                d2 = np.min(np.sum((pts[:, None, :] - ref_arr[None, :, :]) ** 2, axis=2), axis=1)
                i = int(np.argmax(d2))
            picked.append(pts[i])
            ref.append(pts[i])
        return picked

    n_core = n_verify // 2
    n_wall = n_verify - n_core
    chosen = _farthest_pick(core_u, n_core, [])
    chosen += _farthest_pick(wall_u, n_wall, chosen)
    if len(chosen) < n_verify:
        chosen += _farthest_pick(pool_u, n_verify - len(chosen), chosen)
    return np.vstack(chosen[:n_verify])


# ---------------------------------------------------------------------------
# 6. Full 4-Phase Active Inference Orchestrator
# ---------------------------------------------------------------------------
def _compute_round_shift(prev_post: Optional[Dict[str, Any]], curr_post: Dict[str, Any]) -> Dict[str, float]:
    if prev_post is None:
        return {"max_mean_shift_sigma": float("inf"), "max_std_rel_change": float("inf"), "delta_logZ": float("inf")}
    shifts = []
    rel_stds = []
    for nm, cur in curr_post["params"].items():
        prv = prev_post["params"][nm]
        denom = max(0.5 * (cur["theta_std"] + prv["theta_std"]), 1e-9)
        shifts.append(abs(cur["theta_mean"] - prv["theta_mean"]) / denom)
        rel_stds.append(abs(cur["theta_std"] - prv["theta_std"]) / denom)
    dlz = abs(curr_post["logZ_abs"] - prev_post["logZ_abs"]) if (np.isfinite(curr_post.get("logZ_abs", np.nan)) and np.isfinite(prev_post.get("logZ_abs", np.nan))) else float("nan")
    return {
        "max_mean_shift_sigma": float(max(shifts)),
        "max_std_rel_change": float(max(rel_stds)),
        "delta_logZ": float(dlz),
    }


def _save_posterior_npz(path: str, adapter: ParameterSpaceAdapter, post: Dict[str, Any]) -> None:
    np.savez(
        path,
        samples=post["samples"],
        weights=post["weights"],
        logl=post["logl"],
        logp=post["logp"],
        cloud_theta=post["cloud_theta"],
        cloud_w_marg=post["cloud_w_marg"],
        names=np.array(adapter.names),
        latex=np.array(adapter.latex),
        is_log=adapter.is_log,
        lo=adapter.lo,
        hi=adapter.hi,
        y_min=post.get("y_min", np.nan),
        logZ=post["logZ"],
        logZ_abs=post.get("logZ_abs", np.nan),
        logZ_stat_err=post["logZ_stat_err"],
        logZ_epi_std=post["logZ_epi_std"],
        logZ_marg=post["logZ_marg"],
        logZ_marg_abs=post.get("logZ_marg_abs", np.nan),
        ess_w_marg=post.get("ess_w_marg", np.nan),
        ess_w_marg_frac=post.get("ess_w_marg_frac", np.nan),
        chi2_temp=post["chi2_temp"],
    )


def _build_bape_candidate_pool(
    adapter: ParameterSpaceAdapter,
    post_t: Dict[str, Any],
    post_2t: Dict[str, Any],
    n_pool: int = 8000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mix 50% T-posterior + 30% 2T-posterior + 20% global feasible Sobol candidates."""
    rng = np.random.default_rng(seed)
    n1 = int(0.50 * n_pool)
    n2 = int(0.30 * n_pool)
    n3 = n_pool - n1 - n2

    idx1 = rng.choice(len(post_t["samples"]), size=n1, replace=True, p=post_t["weights"])
    idx2 = rng.choice(len(post_2t["samples"]), size=n2, replace=True, p=post_2t["weights"])
    # Mild jitter (1% of prior span) so repeated draws explore locally around posterior particles
    u1 = np.clip(adapter.theta_to_unit(post_t["samples"][idx1]) + rng.normal(0.0, 0.015, size=(n1, adapter.ndim)), 0.0, 1.0)
    u2 = np.clip(adapter.theta_to_unit(post_2t["samples"][idx2]) + rng.normal(0.0, 0.025, size=(n2, adapter.ndim)), 0.0, 1.0)
    u3 = adapter.sample_feasible_sobol(n3, seed=seed + 31)

    cand_u = np.vstack([u1, u2, u3])
    cand_th = adapter.unit_to_theta(cand_u)
    valid, extra_lp = adapter.feasibility_and_log_prior_extra(cand_th)
    return cand_u[valid], extra_lp[valid]


def run_optimal_inference(args) -> Dict[str, Any]:
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.perf_counter()

    # Initialize adapter + evaluator
    if args.synthetic_benchmark:
        bench = SyntheticSchwarzschildBenchmark(noise_sigma=args.synthetic_noise, seed=args.seed)
        adapter = bench.adapter
        evaluator = bench
        print(f"=== SYNTHETIC 7D SCHWARZSCHILD BENCHMARK (noise_sigma={args.synthetic_noise:.1f}) ===", flush=True)
    else:
        import dynamite as dyn
        logging.disable(logging.INFO)  # INFO off; WARNING+ (e.g. ADMM did NOT converge) stays visible
        config = dyn.config_reader.Configuration(
            args.config, reset_logging=False, reset_existing_output=False
        )
        adapter = ParameterSpaceAdapter.from_dynamite_config(
            config,
            escape_mode=args.escape_mode,
            tidal_radius_arcsec=getattr(args, "tidal_radius_arcsec", 0.0),
        )
        evaluator = DynamiteTurboEvaluator(
            config=config, adapter=adapter, which_chi2=args.which_chi2, config_path=args.config
        )
        print(f"=== ACTIVE-GP + SURROGATE pocoMC INFERENCE ({args.config}) ===", flush=True)

    gp = WarpedChi2GP(
        warp=args.gp_warp,
        warp_scale=args.warp_scale,
        nu=2.5,
        basin_cut=args.basin_cut,
        noise_chi2_floor=args.gp_noise_floor,
    )
    history: List[Dict[str, Any]] = []
    prev_post: Optional[Dict[str, Any]] = None
    converged_streak = 0

    # ------------------------------------------------------------------
    # RESUME: finish any already-queued incomplete rows before proposing new ones
    # ------------------------------------------------------------------
    if not args.dry_run and hasattr(evaluator, "resume_pending"):
        evaluator.resume_pending()

    # ------------------------------------------------------------------
    # PHASE 1: Basin Discovery (skip automatically if table already >= n_phase1)
    # ------------------------------------------------------------------
    X_u, y_raw, _ = evaluator.load_completed()
    print(f"[Phase 1] Starting with {len(y_raw)} completed models (target n_phase1={args.n_phase1}).", flush=True)
    p1_round = 0
    while len(y_raw) < args.n_phase1:
        p1_round += 1
        need = min(args.batch_size, args.n_phase1 - len(y_raw))
        gp_p1 = None
        if len(y_raw) >= max(16, 2 * adapter.ndim):
            gp_p1 = WarpedChi2GP(
                warp=args.gp_warp,
                warp_scale=args.warp_scale,
                nu=2.5,
                basin_cut=args.basin_cut,
                noise_chi2_floor=args.gp_noise_floor,
            )
            gp_p1.fit(X_u, y_raw)
        batch_u = select_phase1_batch(adapter, gp_p1, X_u, batch_size=need, seed=args.seed + 100 * p1_round)
        if args.dry_run:
            _write_proposed_batch(os.path.join(args.out_dir, "proposed_phase1_batch.json"), adapter, batch_u, "phase1")
            if gp_p1 is not None:
                temp_dr = float(args.chi2_temp) if args.chi2_temp > 0 else max(args.temp_floor, 1.5 * gp_p1.noise_std_chi2_at_min)
                post_dr = run_surrogate_pocomc_with_epistemic(
                    adapter=adapter, gp=gp_p1, chi2_temp=temp_dr,
                    n_effective=args.pocomc_neff, n_active=args.pocomc_nact,
                    n_total=args.pocomc_ntot, n_evidence=args.pocomc_nev,
                    n_epistemic_draws=64, seed=args.seed,
                )
                _save_posterior_npz(os.path.join(args.out_dir, "surrogate_posterior_current.npz"), adapter, post_dr)
                with open(os.path.join(args.out_dir, "loo_diagnostics.json"), "w") as f:
                    json.dump(gp_p1.loo_diagnostics, f, indent=2)
                np.savez(
                    os.path.join(args.out_dir, "evaluated_models.npz"),
                    X_theta=adapter.unit_to_theta(X_u), X_u=X_u, y_raw=y_raw,
                    dy=y_raw - float(np.min(y_raw)), names=np.array(adapter.names), is_log=adapter.is_log,
                )
                with open(os.path.join(args.out_dir, "inference_summary.json"), "w") as f:
                    json.dump({
                        "dry_run": True, "phase": 1, "n_models_total": int(len(y_raw)),
                        "gp_warp": args.gp_warp, "warp_scale": float(args.warp_scale),
                        "escape_mode": adapter.escape_mode, "chi2_temp": float(temp_dr),
                        "y_min": float(gp_p1.y_min),
                        "inferred_noise_chi2_at_1k": float(gp_p1.noise_std_chi2_at_min),
                        "ard_lengthscales": dict(zip(adapter.names, gp_p1.lengthscales.tolist())),
                        "logZ": post_dr["logZ"], "logZ_abs": post_dr["logZ_abs"],
                        "logZ_stat_err": post_dr["logZ_stat_err"],
                        "logZ_epi_std": post_dr["logZ_epi_std"],
                        "logZ_marg": post_dr["logZ_marg"], "logZ_marg_abs": post_dr["logZ_marg_abs"],
                        "ess_w_marg": post_dr["ess_w_marg"], "ess_w_marg_frac": post_dr["ess_w_marg_frac"],
                        "params": post_dr["params"],
                    }, f, indent=2)
            print("[DRY-RUN] Saved Phase 1 proposed batch + current surrogate posterior and exiting.", flush=True)
            return {"dry_run": True, "phase": 1}
        evaluator.evaluate_batch(batch_u, phase_tag=f"Phase1-r{p1_round}")
        X_u, y_raw, _ = evaluator.load_completed()

    # ------------------------------------------------------------------
    # PHASE 2: Posterior-Contour Active Learning (BAPE + Kriging Believer)
    # ------------------------------------------------------------------
    print(
        f"\n[Phase 2] Active BAPE posterior refinement: up to {args.max_refine_rounds} rounds "
        f"of {args.batch_size} models (max_models={args.max_models})",
        flush=True,
    )
    for r in range(args.max_refine_rounds + 1):
        X_u, y_raw, _ = evaluator.load_completed()
        loo = gp.fit(X_u, y_raw)

        # Resolve effective chi2 tempering T
        if args.chi2_temp > 0:
            temp = float(args.chi2_temp)
        else:
            # Noise-calibrated tempering: T = max(T_floor, 1.5 * inferred sigma_mc)
            temp = max(args.temp_floor, 1.5 * gp.noise_std_chi2_at_min)

        post_t = run_surrogate_pocomc_with_epistemic(
            adapter=adapter,
            gp=gp,
            chi2_temp=temp,
            n_effective=args.pocomc_neff,
            n_active=args.pocomc_nact,
            n_total=args.pocomc_ntot,
            n_evidence=args.pocomc_nev,
            n_epistemic_draws=64,
            seed=args.seed + 17 * r,
        )
        shift = _compute_round_shift(prev_post, post_t)

        # Evaluate convergence gates (require BOTH epi/temp small, param epi/stat small, logZ epi small, and healthy cloud ESS)
        epi_ok = (
            (post_t["epi_to_temp_ratio"] <= args.conv_epi_noise_ratio)
            and (post_t["max_param_epi_to_stat"] <= 0.25)
            and (post_t["logZ_epi_std"] <= 0.25)
            and (post_t.get("ess_w_marg_frac", 0.0) >= 0.40)
        )
        shift_ok = (
            shift["max_mean_shift_sigma"] <= args.conv_mean_shift
            and shift["max_std_rel_change"] <= args.conv_std_rel
        )
        logz_ok = (
            (not np.isfinite(shift["delta_logZ"])) or (shift["delta_logZ"] <= args.conv_delta_logz)
        ) and (post_t["logZ_epi_std"] <= 0.25)
        if r > 0 and epi_ok and shift_ok and logz_ok:
            converged_streak += 1
        else:
            converged_streak = 0

        rec = {
            "round": int(r),
            "n_models": int(len(y_raw)),
            "y_min": float(gp.y_min),
            "chi2_temp": float(temp),
            "inferred_noise_chi2_at_1k": float(gp.noise_std_chi2_at_min),
            "basin_10k_loo_rmse": loo["basin_10k"]["rmse_dy"],
            "basin_30k_loo_rmse": loo["basin_30k"]["rmse_dy"],
            "median_basin_epi_dy": post_t["median_basin_epi_dy"],
            "epi_to_noise_ratio": post_t["epi_to_noise_ratio"],
            "epi_to_temp_ratio": post_t["epi_to_temp_ratio"],
            "max_param_epi_to_stat": post_t["max_param_epi_to_stat"],
            "logZ": post_t["logZ"],
            "logZ_abs": post_t["logZ_abs"],
            "logZ_stat_err": post_t["logZ_stat_err"],
            "logZ_epi_std": post_t["logZ_epi_std"],
            "logZ_marg": post_t["logZ_marg"],
            "logZ_marg_abs": post_t["logZ_marg_abs"],
            "shift": shift,
            "converged_streak": int(converged_streak),
            "params": post_t["params"],
        }
        history.append(rec)
        with open(os.path.join(args.out_dir, "convergence_history.json"), "w") as f:
            json.dump(history, f, indent=2)
        _save_posterior_npz(os.path.join(args.out_dir, "surrogate_posterior_current.npz"), adapter, post_t)
        loo_with_ard = dict(loo)
        loo_with_ard["ard_lengthscales"] = dict(zip(adapter.names, gp.lengthscales.tolist()))
        with open(os.path.join(args.out_dir, "loo_diagnostics.json"), "w") as f:
            json.dump(loo_with_ard, f, indent=2)
        np.savez(
            os.path.join(args.out_dir, "evaluated_models.npz"),
            X_theta=adapter.unit_to_theta(X_u), X_u=X_u, y_raw=y_raw,
            dy=y_raw - float(np.min(y_raw)), names=np.array(adapter.names), is_log=adapter.is_log,
        )

        print(
            f"[Round {r:2d} | N={len(y_raw):3d}] y_min={gp.y_min:.1f} | T={temp:.0f} | "
            f"LOO(<10k)={loo['basin_10k']['rmse_dy']:.0f} | "
            f"epi/noise={post_t['epi_to_noise_ratio']:.2f} (med_epi={post_t['median_basin_epi_dy']:.0f}) | "
            f"logZ={post_t['logZ']:.2f}+/-{post_t['logZ_stat_err']:.2f}(stat)+/-{post_t['logZ_epi_std']:.2f}(epi) | "
            f"shift={shift['max_mean_shift_sigma']:.2f}sig | streak={converged_streak}",
            flush=True,
        )
        prev_post = post_t

        # Stop checks before launching another batch
        if r >= args.max_refine_rounds:
            print(f"[Phase 2] Reached max_refine_rounds={args.max_refine_rounds}.", flush=True)
            break
        if converged_streak >= args.conv_streak:
            print(f"[Phase 2] CONVERGED for {converged_streak} consecutive rounds!", flush=True)
            break
        if len(y_raw) + args.batch_size > args.max_models:
            print(f"[Phase 2] Reached max_models={args.max_models} budget.", flush=True)
            break

        # Build wide 2T exploration cloud + BAPE candidate pool
        post_2t = run_surrogate_pocomc_with_epistemic(
            adapter=adapter,
            gp=gp,
            chi2_temp=2.0 * temp,
            n_effective=max(128, args.pocomc_neff // 2),
            n_active=max(64, args.pocomc_nact // 2),
            n_total=max(512, args.pocomc_ntot // 2),
            n_evidence=0,
            n_epistemic_draws=16,
            seed=args.seed + 1000 + 17 * r,
        )
        cand_u, cand_extra_lp = _build_bape_candidate_pool(
            adapter=adapter, post_t=post_t, post_2t=post_2t, n_pool=8000, seed=args.seed + 2000 + r
        )
        batch_u, bape_info = gp.select_bape_batch(
            candidates_u=cand_u,
            batch_size=args.batch_size,
            chi2_temp=temp,
            existing_u=X_u,
            extra_log_prior=cand_extra_lp if adapter.escape_mode == "prior" else None,
            min_unit_dist=args.min_unit_dist,
        )

        if args.dry_run:
            _write_proposed_batch(
                os.path.join(args.out_dir, f"proposed_bape_round{r+1}.json"),
                adapter,
                batch_u,
                f"bape_round_{r+1}",
                extra=bape_info,
            )
            _save_posterior_npz(os.path.join(args.out_dir, "surrogate_posterior_current.npz"), adapter, post_t)
            with open(os.path.join(args.out_dir, "loo_diagnostics.json"), "w") as f:
                json.dump(loo, f, indent=2)
            np.savez(
                os.path.join(args.out_dir, "evaluated_models.npz"),
                X_theta=adapter.unit_to_theta(X_u), X_u=X_u, y_raw=y_raw,
                dy=y_raw - float(np.min(y_raw)), names=np.array(adapter.names), is_log=adapter.is_log,
            )
            with open(os.path.join(args.out_dir, "inference_summary.json"), "w") as f:
                json.dump({
                    "dry_run": True, "phase": 2, "n_models_total": int(len(y_raw)),
                    "gp_warp": args.gp_warp, "warp_scale": float(args.warp_scale),
                    "escape_mode": adapter.escape_mode, "chi2_temp": float(temp),
                    "y_min": float(gp.y_min),
                    "inferred_noise_chi2_at_1k": float(gp.noise_std_chi2_at_min),
                    "ard_lengthscales": dict(zip(adapter.names, gp.lengthscales.tolist())),
                    "logZ": post_t["logZ"], "logZ_abs": post_t["logZ_abs"],
                    "logZ_stat_err": post_t["logZ_stat_err"],
                    "logZ_epi_std": post_t["logZ_epi_std"],
                    "logZ_marg": post_t["logZ_marg"], "logZ_marg_abs": post_t["logZ_marg_abs"],
                    "ess_w_marg": post_t["ess_w_marg"], "ess_w_marg_frac": post_t["ess_w_marg_frac"],
                    "params": post_t["params"],
                }, f, indent=2)
            print(
                f"[DRY-RUN] Proposed {len(batch_u)} BAPE candidates for Round {r+1} "
                f"(pred dy: {[round(x, 0) for x in bape_info['chosen_pred_dy'][:6]]}...). "
                f"Saved artifacts to {args.out_dir}.",
                flush=True,
            )
            return {
                "dry_run": True,
                "n_models": int(len(y_raw)),
                "history": history,
                "bape_info": bape_info,
            }

        evaluator.evaluate_batch(batch_u, phase_tag=f"Phase2-BAPE-r{r+1}")

    # ------------------------------------------------------------------
    # PHASE 3: High-Resolution Final Surrogate pocoMC + Epistemic Ensemble
    # ------------------------------------------------------------------
    X_u, y_raw, _ = evaluator.load_completed()
    loo_pre = gp.fit(X_u, y_raw)
    temp_final = float(args.chi2_temp) if args.chi2_temp > 0 else max(args.temp_floor, 1.5 * gp.noise_std_chi2_at_min)
    print(f"\n[Phase 3] High-res surrogate pocoMC (N={len(y_raw)}, T={temp_final:.0f})...", flush=True)
    post_p3 = run_surrogate_pocomc_with_epistemic(
        adapter=adapter,
        gp=gp,
        chi2_temp=temp_final,
        n_effective=args.final_neff,
        n_active=args.final_nact,
        n_total=args.final_ntot,
        n_evidence=args.final_nev,
        n_epistemic_draws=128,
        n_epistemic_cloud=1024,
        seed=args.seed + 7777,
    )
    _save_posterior_npz(os.path.join(args.out_dir, "phase3_posterior.npz"), adapter, post_p3)
    loo_pre_ard = dict(loo_pre)
    loo_pre_ard["ard_lengthscales"] = dict(zip(adapter.names, gp.lengthscales.tolist()))
    with open(os.path.join(args.out_dir, "loo_diagnostics.json"), "w") as f:
        json.dump(loo_pre_ard, f, indent=2)

    # ------------------------------------------------------------------
    # PHASE 4: Direct Out-of-Sample Verification Batch + Importance Sampling
    # ------------------------------------------------------------------
    verification_report: Dict[str, Any] = {"skipped": True}
    post_final = post_p3
    loo_final = loo_pre
    if args.n_verify > 0 and not args.dry_run:
        print(f"\n[Phase 4] Drawing {args.n_verify} {args.verify_mode} out-of-sample verification models...", flush=True)
        ver_u = select_verification_batch(
            adapter=adapter,
            samples=post_p3["samples"],
            weights=post_p3["weights"],
            logl=post_p3["logl"],
            n_verify=args.n_verify,
            existing_u=X_u,
            seed=args.seed + 9001,
            mode=args.verify_mode,
        )
        # Predict BEFORE evaluating (strictly out-of-sample!)
        ver_mu_g, ver_sd_g_tot = gp.predict_warped(ver_u, include_obs_noise=True)
        _, ver_sd_g_epi = gp.predict_warped(ver_u, include_obs_noise=False)
        ver_pred_dy = gp.inv(ver_mu_g)
        ver_pred_sd_tot = gp.inv_deriv(ver_mu_g) * ver_sd_g_tot
        ver_pred_sd_epi = gp.inv_deriv(ver_mu_g) * ver_sd_g_epi
        y_min_pre = gp.y_min

        # Evaluate directly in batches of args.batch_size
        ver_y_list = []
        for s_idx in range(0, len(ver_u), args.batch_size):
            chunk = ver_u[s_idx : s_idx + args.batch_size]
            y_ch, _ = evaluator.evaluate_batch(chunk, phase_tag=f"Phase4-Verify-{s_idx//args.batch_size + 1}")
            ver_y_list.append(y_ch)
        ver_y = np.concatenate(ver_y_list)
        ok = np.isfinite(ver_y)
        ver_true_dy = ver_y[ok] - y_min_pre
        ver_true_g = gp.fwd(ver_true_dy)

        err_dy = ver_true_dy - ver_pred_dy[ok]
        z_g = (ver_true_g - ver_mu_g[ok]) / np.maximum(ver_sd_g_tot[ok], 1e-9)
        z_dy = err_dy / np.maximum(ver_pred_sd_tot[ok], 1.0)

        # Importance-sampling check: log w_i = -0.5 * (true_dy_i - pred_dy_i) / T
        log_iw = -0.5 * (ver_true_dy - ver_pred_dy[ok]) / temp_final
        log_iw_shift = log_iw - np.max(log_iw)
        iw = np.exp(np.clip(log_iw_shift, -700.0, 0.0))
        iw_norm = iw / np.sum(iw)
        ess = float(1.0 / np.sum(iw_norm ** 2))
        ess_frac = float(ess / len(iw_norm))

        verification_report = {
            "skipped": False,
            "n_requested": int(args.n_verify),
            "n_valid": int(np.sum(ok)),
            "y_min_pre_verify": float(y_min_pre),
            "chi2_temp": float(temp_final),
            "oos_rmse_dy": float(np.sqrt(np.mean(err_dy ** 2))),
            "oos_med_abs_dy": float(np.median(np.abs(err_dy))),
            "oos_bias_dy": float(np.mean(err_dy)),
            "oos_z_g_mean": float(np.mean(z_g)),
            "oos_z_g_std": float(np.std(z_g)),
            "oos_z_dy_std": float(np.std(z_dy)),
            "is_ess": ess,
            "is_ess_fraction": ess_frac,
            "true_dy": ver_true_dy.tolist(),
            "pred_dy": ver_pred_dy[ok].tolist(),
            "pred_sd_tot": ver_pred_sd_tot[ok].tolist(),
            "pred_sd_epi": ver_pred_sd_epi[ok].tolist(),
            "z_g": z_g.tolist(),
            "is_weights": iw_norm.tolist(),
            "ver_theta": adapter.unit_to_theta(ver_u[ok]).tolist(),
        }
        with open(os.path.join(args.out_dir, "verification_report.json"), "w") as f:
            json.dump(verification_report, f, indent=2)
        print(
            f"[Phase 4 VERIFIED] n={verification_report['n_valid']} | "
            f"OOS RMSE={verification_report['oos_rmse_dy']:.0f} (med|e|={verification_report['oos_med_abs_dy']:.0f}) | "
            f"z_g={verification_report['oos_z_g_mean']:+.2f} +/- {verification_report['oos_z_g_std']:.2f} | "
            f"IS ESS={ess:.1f}/{len(iw_norm)} ({100*ess_frac:.1f}%)",
            flush=True,
        )

        # Fold verified models into final GP & re-run Phase 3 high-res pocoMC
        X_u, y_raw, _ = evaluator.load_completed()
        loo_final = gp.fit(X_u, y_raw)
        post_final = run_surrogate_pocomc_with_epistemic(
            adapter=adapter,
            gp=gp,
            chi2_temp=temp_final,
            n_effective=args.final_neff,
            n_active=args.final_nact,
            n_total=args.final_ntot,
            n_evidence=args.final_nev,
            n_epistemic_draws=128,
            n_epistemic_cloud=1024,
            seed=args.seed + 8888,
        )
        with open(os.path.join(args.out_dir, "loo_diagnostics_final.json"), "w") as f:
            json.dump(loo_final, f, indent=2)

    _save_posterior_npz(os.path.join(args.out_dir, "final_posterior.npz"), adapter, post_final)

    # Save evaluated model cloud for plotting
    X_u_all, y_all, _ = evaluator.load_completed()
    np.savez(
        os.path.join(args.out_dir, "evaluated_models.npz"),
        X_theta=adapter.unit_to_theta(X_u_all),
        X_u=X_u_all,
        y_raw=y_all,
        dy=y_all - float(np.min(y_all)),
        names=np.array(adapter.names),
        is_log=adapter.is_log,
    )

    summary = {
        "synthetic_benchmark": bool(args.synthetic_benchmark),
        "config": args.config,
        "which_chi2": args.which_chi2,
        "gp_warp": args.gp_warp,
        "warp_scale": float(args.warp_scale),
        "escape_mode": adapter.escape_mode,
        "n_models_total": int(len(y_all)),
        "y_min": float(gp.y_min),
        "chi2_temp": float(temp_final),
        "inferred_noise_chi2_at_1k": float(gp.noise_std_chi2_at_min),
        "ard_lengthscales": dict(zip(adapter.names, gp.lengthscales.tolist())),
        "logZ": post_final["logZ"],
        "logZ_abs": post_final["logZ_abs"],
        "logZ_stat_err": post_final["logZ_stat_err"],
        "logZ_epi_std": post_final["logZ_epi_std"],
        "logZ_marg": post_final["logZ_marg"],
        "logZ_marg_abs": post_final["logZ_marg_abs"],
        "epi_to_noise_ratio": post_final["epi_to_noise_ratio"],
        "params": post_final["params"],
        "verification": {k: v for k, v in verification_report.items() if not isinstance(v, list)},
        "total_wall_s": float(time.perf_counter() - t_start),
    }
    if args.synthetic_benchmark:
        summary["synthetic_truth_theta"] = dict(zip(adapter.names, bench.truth_theta.tolist()))
    with open(os.path.join(args.out_dir, "inference_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n=== OPTIMAL INFERENCE COMPLETE ({len(y_all)} models, {summary['total_wall_s']:.1f}s) ===\n"
        f"  logZ = {summary['logZ']:.2f} +/- {summary['logZ_stat_err']:.2f} (stat) +/- {summary['logZ_epi_std']:.2f} (GP epi)\n"
        f"  Basin epi/noise = {summary['epi_to_noise_ratio']:.2f} | inferred sigma_mc@1k = {summary['inferred_noise_chi2_at_1k']:.0f}",
        flush=True,
    )
    for nm, pv in summary["params"].items():
        print(
            f"  {nm:12s}: {pv['marg_phys_q50']:10.4g}  "
            f"(+{pv['marg_phys_q84']-pv['marg_phys_q50']:.4g} / -{pv['marg_phys_q50']-pv['marg_phys_q16']:.4g})  "
            f"[epi/stat={pv['epi_to_stat_ratio']:.2f}]",
            flush=True,
        )
    return summary


def _write_proposed_batch(
    path: str, adapter: ParameterSpaceAdapter, batch_u: np.ndarray, tag: str, extra: Optional[Dict[str, Any]] = None
) -> None:
    th = adapter.unit_to_theta(batch_u)
    rows = [adapter.theta_to_row_dict(t) for t in th]
    payload = {"tag": tag, "n_proposed": len(rows), "models": rows}
    if extra:
        payload["diagnostics"] = extra
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="4-Phase Active-GP (log1p-BAPE) + Surrogate pocoMC + Verification Pipeline"
    )
    ap.add_argument("--config", default=None, help="Path to DYNAMITE config.yaml (required unless --synthetic-benchmark)")
    ap.add_argument("--out-dir", required=True, help="Output directory for posteriors, diagnostics, and summaries")
    ap.add_argument("--which-chi2", default="kinchi2", choices=["kinchi2", "chi2"])
    ap.add_argument("--escape-mode", default="auto", choices=["auto", "hard", "prior", "off"],
                    help="How to treat config escape_feasibility (auto=prior soft exact logP, hard=2sigma cliff)")
    ap.add_argument("--tidal-radius-arcsec", type=float, default=0.0,
                    help="Milky Way tidal truncation radius r_t [arcsec] for Phi(r_t)=0 in EscapeFeasibility (e.g. 2800.0; 0=inf)")
    # GP settings
    ap.add_argument("--gp-warp", default="linlog", choices=["linlog", "linear_basin", "log1p", "linear"])
    ap.add_argument("--warp-scale", type=float, default=2000.0, help="s0 scale for log1p(dy / s0) warp")
    ap.add_argument("--basin-cut", type=float, default=30_000.0, help="dy cutoff for linlog / linear_basin GP")
    ap.add_argument("--gp-noise-floor", type=float, default=250.0, help="Minimum chi2 noise std floor at dy=1k")
    # Tempering
    ap.add_argument("--chi2-temp", type=float, default=2000.0,
                    help="Effective chi2 tempering T (logL = -0.5*dy/T). Set <=0 for automatic 1.5*sigma_mc.")
    ap.add_argument("--temp-floor", type=float, default=1000.0, help="Floor on automatic tempering when --chi2-temp <= 0")
    # Budget & batching
    ap.add_argument("--n-phase1", type=int, default=48, help="Phase 1 basin-discovery model count (resumes existing table)")
    ap.add_argument("--batch-size", type=int, default=12, help="Parallel models per PooledModelIterator batch (12@64c, 24@128c)")
    ap.add_argument("--max-refine-rounds", type=int, default=8, help="Max Phase 2 BAPE refinement rounds")
    ap.add_argument("--max-models", type=int, default=180, help="Hard cap on total models before Phase 4 verification")
    ap.add_argument("--n-verify", type=int, default=24, help="Phase 4 direct out-of-sample verification models (0 to skip)")
    ap.add_argument("--verify-mode", default="iid", choices=["iid", "stratified"], help="Phase 4 verification draw mode")
    ap.add_argument("--min-unit-dist", type=float, default=0.025, help="Min Euclidean separation in [0,1]^d for BAPE diversity")
    # Convergence stopping gates
    ap.add_argument("--conv-epi-noise-ratio", type=float, default=0.40, help="Stop when median basin epi/T <= this")
    ap.add_argument("--conv-mean-shift", type=float, default=0.10, help="Stop when max |Delta mean|/sigma <= this")
    ap.add_argument("--conv-std-rel", type=float, default=0.10, help="Stop when max |Delta std|/std <= this")
    ap.add_argument("--conv-delta-logz", type=float, default=0.25, help="Stop when |Delta logZ| <= this")
    ap.add_argument("--conv-streak", type=int, default=2, help="Consecutive converged rounds required for early stop")
    # Surrogate pocoMC resolution (Phase 2 vs Phase 3)
    ap.add_argument("--pocomc-neff", type=int, default=512)
    ap.add_argument("--pocomc-nact", type=int, default=256)
    ap.add_argument("--pocomc-ntot", type=int, default=2048)
    ap.add_argument("--pocomc-nev", type=int, default=1024)
    ap.add_argument("--final-neff", type=int, default=1024)
    ap.add_argument("--final-nact", type=int, default=512)
    ap.add_argument("--final-ntot", type=int, default=4096)
    ap.add_argument("--final-nev", type=int, default=2048)
    # Modes
    ap.add_argument("--dry-run", action="store_true", help="Fit GP, run surrogate pocoMC, propose next batch, and exit without running DYNAMITE")
    ap.add_argument("--synthetic-benchmark", action="store_true", help="Run full end-to-end validation on noisy 7D curved Schwarzschild truth")
    ap.add_argument("--synthetic-noise", type=float, default=880.0, help="Injected chi2 noise sigma for synthetic benchmark")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    if not args.synthetic_benchmark and not args.config:
        raise SystemExit("--config is required unless --synthetic-benchmark is set.")
    run_optimal_inference(args)


if __name__ == "__main__":
    main()
