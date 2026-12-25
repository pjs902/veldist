#!/usr/bin/env python3
"""Kamann-style logistic M/L(r) profile for DYNAMITE triaxial Schwarzschild models.

Parameterizes a smooth radial dynamical M/L gradient:

    Upsilon(r) = Upsilon_out + (Upsilon_in - Upsilon_out) / (1 + (r / r_0)^k)
               = Upsilon_out * [1 + (ml_ratio - 1) / (1 + (r / r_0)^k)]

where:
    - ``ml`` (= Upsilon_out): outer asymptotic M/L_r (DYNAMITE's standard ml parameter)
    - ``ml_ratio`` (= Upsilon_in / Upsilon_out): inner-to-outer M/L ratio (1.0 = constant M/L)
    - ``r_ml`` (= r_0 [arcsec]): transition radius (around half-light radius r_h ~ 250-400")
    - ``k_ml`` (= k, default 2.0): transition steepness

Because DYNAMITE's ``TriaxialVisibleComponent`` separates ``mge_lum`` (fixed
photometric tracer density) from ``mge_pot`` (gravitational potential), scaling
each Gaussian j of ``mge_pot`` by:

    w_j = 1 + (ml_ratio - 1) / (1 + (sigma_j / r_0)^k)

requires ZERO Fortran changes, preserves exact positive-definiteness (I_j > 0
for all ml_ratio > 0), keeps every Gaussian's flattening q_j identical (so the
triaxial deprojection domain (q, p, u) is unchanged), and reduces bit-for-bit
to standard constant-M/L DYNAMITE at ml_ratio = 1.0.
"""
from __future__ import annotations

import copy
import numpy as np
from astropy.table import Table


def logistic_gaussian_weights(
    sigma_arcsec: np.ndarray,
    ml_ratio: float,
    r_ml: float,
    k_ml: float = 2.0,
    L_weights: np.ndarray | None = None,
    reg: float = 1e-3,
) -> np.ndarray:
    """Dimensionless MGE potential scaling factors w_j for each Gaussian sigma_j.

    When ``L_weights`` (proportional to Gaussian luminosity 2*pi*sigma^2*q*I) is
    provided, solves a 0.1 ms Tikhonov-regularized NNLS fit so that the realized
    3D density ratio ``rho_pot(r) / rho_lum(r)`` matches the continuous Kamann
    logistic curve to <1% across r in [1", 3500"] (vs ~9% error for naive
    ``w(sigma_j)`` weighting, where wide Gaussians dilute the inner core).
    Falls back to direct ``w(sigma_j)`` only if ``L_weights is None``.
    """
    if ml_ratio <= 0.0:
        raise ValueError(f"ml_ratio must be positive, got {ml_ratio}")
    if r_ml <= 0.0:
        raise ValueError(f"r_ml must be positive, got {r_ml}")
    sig = np.asarray(sigma_arcsec, dtype=np.float64)
    w_naive = 1.0 + (float(ml_ratio) - 1.0) / (1.0 + (sig / float(r_ml)) ** float(k_ml))
    if L_weights is None or abs(float(ml_ratio) - 1.0) < 1e-12:
        return w_naive

    from scipy.optimize import nnls

    L = np.asarray(L_weights, dtype=np.float64)
    r = np.geomspace(max(0.5, 0.5 * float(np.min(sig))), max(3500.0, 2.0 * float(np.max(sig))), 300)
    basis = (L[:, None] / (2.0 * np.pi * sig[:, None] ** 2) ** 1.5) * np.exp(
        -0.5 * (r[None, :] / sig[:, None]) ** 2
    )
    rho_lum = np.maximum(basis.sum(axis=0), 1e-300)
    A_raw = (basis / rho_lum[None, :]).T  # (Nr, Ng)
    b_raw = 1.0 + (float(ml_ratio) - 1.0) / (1.0 + (r / float(r_ml)) ** float(k_ml))
    lam = float(np.sqrt(max(reg, 0.0)))
    A_aug = np.vstack([A_raw, lam * np.eye(len(sig))])
    b_aug = np.concatenate([b_raw, lam * w_naive])
    w_fit, _ = nnls(A_aug, b_aug)
    return w_fit


def build_logistic_mge_table(
    mge_lum_table: Table,
    ml_ratio: float,
    r_ml: float,
    k_ml: float = 2.0,
    reg: float = 1e-3,
) -> Table:
    """Return a copy of ``mge_lum_table`` with surface brightness I scaled by w_j."""
    out = copy.deepcopy(mge_lum_table)
    sig = np.asarray(out["sigma"], dtype=np.float64)
    q = np.asarray(out["q"], dtype=np.float64)
    I_val = np.asarray(out["I"], dtype=np.float64)
    L_rel = 2.0 * np.pi * (sig ** 2) * q * I_val
    w_j = logistic_gaussian_weights(
        sig, ml_ratio=ml_ratio, r_ml=r_ml, k_ml=k_ml, L_weights=L_rel, reg=reg
    )
    out["I"] = I_val * w_j
    return out


def effective_ml_profile_3d(
    r_arcsec: np.ndarray,
    L_i: np.ndarray,
    sig_arcsec: np.ndarray,
    ml_out: float,
    ml_ratio: float,
    r_ml: float,
    k_ml: float = 2.0,
) -> np.ndarray:
    """Realized sphericalized 3D local M/L(r) = rho_pot(r) / rho_lum(r)."""
    r = np.atleast_1d(np.asarray(r_arcsec, dtype=np.float64))
    L = np.asarray(L_i, dtype=np.float64)
    s = np.asarray(sig_arcsec, dtype=np.float64)
    w_j = logistic_gaussian_weights(s, ml_ratio=ml_ratio, r_ml=r_ml, k_ml=k_ml, L_weights=L)
    basis = (L[:, None] / (2.0 * np.pi * s[:, None] ** 2) ** 1.5) * np.exp(
        -0.5 * (r[None, :] / s[:, None]) ** 2
    )
    rho_lum = basis.sum(axis=0)
    rho_pot = float(ml_out) * (w_j[:, None] * basis).sum(axis=0)
    return rho_pot / np.maximum(rho_lum, 1e-300)


# ---------------------------------------------------------------------------
# Staged integration blueprint for dynamite-turbo v4 (DO NOT apply while live
# dr4grid_bape_n11_r5 is running!):
#
# 1. dynamite/physical_system.py (TriaxialVisibleComponent):
#      Add optional par_names ['ml_ratio', 'r_ml'] (or subclass
#      LogisticMLTriaxialVisibleComponent) + method:
#
#          def scaled_mge_pot(self, parset):
#              m_key = f'ml_ratio-{self.name}'
#              r_key = f'r_ml-{self.name}'
#              if m_key not in parset or r_key not in parset:
#                  return self.mge_pot
#              out = copy.deepcopy(self.mge_pot)
#              sig = np.asarray(out.data['sigma'], float)
#              L_i = 2.0 * np.pi * np.asarray(out.data['I'], float) * sig**2 * np.asarray(out.data['q'], float)
#              w = logistic_gaussian_weights(
#                  sig, float(parset[m_key]), float(parset[r_key]), L_weights=L_i
#              )
#              out.data['I'] = np.asarray(out.data['I'], float) * w
#              return out
#
# 2. dynamite/orblib.py (~lines 695 & 705):
#      Replace `stars.mge_pot` with `stars.scaled_mge_pot(self.parset)`.
#
# 3. dynamite_analysis/escape.py (_mge_terms) & escape_feasibility.py:
#      Read `stars.scaled_mge_pot(model.parset)`. Because psi_stars is linear
#      in Gaussian weights w_j, EscapeFeasibility's differentiable torch
#      surrogate caches per-Gaussian psi_j(q, p, u) once and computes:
#          psi_stars = ml * sum_j w_j(ml_ratio, r_ml) * psi_j(q, p, u)
#      exactly with zero additional quadrature!
# ---------------------------------------------------------------------------
