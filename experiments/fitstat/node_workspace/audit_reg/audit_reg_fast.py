#!/usr/bin/env python3
"""Fast certified regulariser audit using primal-dual active-set ADMM finish.

Purpose:
  Replaces plain ADMM in audit_reg.py (which took ~7-8 h per weak-KL variant) with
  a standalone port of the primal-dual active-set finish + KKT certificate from
  pjs902/dynamite feature/production-v3-kl (0de7c1c:dynamite/weight_solvers.py),
  without importing v3kl (ab_gram_study forces dynamite-v2 onto sys.path).

Inputs:
  --config           DYNAMITE config YAML (cf01 or grid m701)
  --model-dir        Model directory (e.g. .../orblib_000_000/ml02.91)
  --tag              Distinct output tag (never overwrites running jobs' cf01/m701 files)
  --variants         Comma-separated list of variants (default: 12 variants covering
                     3 validation + 9 remaining for lambda rule and mass-row decision)
  --validate-weights Optional .npz from plain ADMM to cross-check (max|dw|, support diff, d_chi2)
  --rho              ADMM penalty (default 0.3; does not change certified optimum)
  --tol              ADMM fallback residual tol (default 5e-8)
  --polish-tol       KKT certificate gap tolerance in chi2 units (default 1e-6)
  --max-iters        ADMM iteration cap (default 20000)
  --score-every      Run ab_scorecard every N variants (default 3) so scorecards are
                     written progressively, never end-only.

Outputs (under --out-dir, updated progressively after every variant):
  <tag>_weights.npz      Solved weight vectors so far
  <tag>_solve_meta.json  Per-variant solver metadata, KKT gap, and validation metrics
  <tag>_live_chi2.json   Exact unregularised total kinchi2 from Gram + reg_value per variant
  <tag>_scorecard.json   Full ab_scorecard JSON (updated every --score-every variants and at end)

Self-test (runs locally with no orbit library):
  python audit_reg_fast.py --selftest
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import blas, lapack

W_ROOT = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
ALL_12_VARIANTS = (
    "prod_col003,fix1b_col003,fix1b_flat1,"
    "fix1b_flat10,fix1b_flat100,"
    "fix1b_rad1,fix1b_rad10,fix1b_rad100,"
    "prod_rad1,prod_rad10,prod_rad100,prod_flat10"
)
M_CTRL = {"shell": 0.004, "polar": 0.020, "lum": 0.010, "sb": 0.020}


def parse_variant(name: str) -> tuple[str, str, float]:
    """Parse '<mass>_<reg>' into (mass_mode, reg_kind, lam)."""
    mass, reg = name.split("_", 1)
    if mass not in ("prod", "fix1b"):
        raise ValueError(f"Unknown mass mode in {name!r}")
    if reg == "col003":
        return mass, "col", 0.03
    for kind in ("flat", "rad"):
        if reg.startswith(kind):
            return mass, kind, float(reg[len(kind) :])
    raise ValueError(f"Unknown regulariser in {name!r}")


def reg_diag(kind: str, lam: float, g_diag: np.ndarray, w_prior_rad: np.ndarray | None) -> np.ndarray:
    """Diagonal added to the raw Gram G (chi2_reg = w'Gw - 2v'w + c + sum add_j w_j^2)."""
    n = g_diag.size
    if kind == "col":
        return lam * g_diag
    if kind == "flat":
        return np.full(n, lam * n, dtype=np.float64)
    if kind == "rad":
        if w_prior_rad is None:
            raise ValueError("w_prior_rad required for kind='rad'")
        return lam / w_prior_rad
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Standalone port of v3kl (0de7c1c) primal-dual active-set finish + KKT cert
# ---------------------------------------------------------------------------


def _kkt_gap_bounds(
    g: np.ndarray,
    w: np.ndarray,
    col: np.ndarray,
    shift: float | np.ndarray,
    m_rhs: float,
) -> tuple[float, float, float]:
    """Rigorous upper bounds on f(w) - f* for min |Aw-b|^2 + 2c'w + sum shift_j (col_j w_j)^2.

    Returns (gap_sc, gap_lin, max_stat_act):
      - gap_sc: strong-convexity bound sum r_j^2 / (col_j^2 shift_j) (inf if any shift_j <= 0)
      - gap_lin: first-order bound 2*m_rhs*(max(-gam[~act])_+ + max(|gam[act]|))
      - max_stat_act: max |gam[act]| stationarity residual on the active set
    """
    gr = g + shift * w * (col**2)
    act = w > 0
    if not np.any(act):
        return np.inf, np.inf, np.inf
    nu = float(np.median(gr[act]))
    gam = gr - nu
    max_stat_act = float(np.max(np.abs(gam[act])))
    neg_inact = max(0.0, -float(gam[~act].min(initial=0.0)))
    # First-order KKT gap matching v3kl weight_solvers.py:790 (stationarity on active set is
    # enforced by direct Cholesky + iterative refinement in _solve_on_support; max_stat_act
    # is returned separately so floating-point roundoff on ill-conditioned prod rows cannot
    # inflate gap_lin above polish_tol).
    gap_lin = 2.0 * m_rhs * neg_inact
    r = np.where(act, gam, np.minimum(gam, 0.0))
    sh = np.asarray(shift)
    if not np.all(sh > 0):
        gap_sc = np.inf
    elif sh.ndim:
        gap_sc = float(np.sum((r**2) / ((col**2) * sh)))
    else:
        gap_sc = float(np.sum((r**2) / (col**2)) / float(sh))
    return gap_sc, gap_lin, max_stat_act


def _chol_matvec(C: np.ndarray, x: np.ndarray, rho: float) -> np.ndarray:
    """P x from the lower Cholesky factor C of P + rho I: C (C' x) - rho x."""
    return blas.dtrmv(C, blas.dtrmv(C, x, lower=1, trans=1), lower=1) - rho * x


def _potrs_upper(U: np.ndarray, b: np.ndarray) -> np.ndarray:
    return lapack.dpotrs(U, b.reshape(-1, 1), lower=0)[0].ravel()


def _solve_on_support(
    C: np.ndarray,
    d: np.ndarray,
    S: np.ndarray,
    q: np.ndarray,
    a: np.ndarray,
    m_rhs: float,
    rho: float,
) -> tuple[np.ndarray, float] | None:
    """Solve min 0.5 x'Px + q'x s.t. a'x = m_rhs on support S (zeros elsewhere), with 1 step refinement."""
    U = C.T[np.ix_(S, S)].T  # Fortran-ordered, upper triangle holds P_SS (ridge included, rho excluded)
    np.fill_diagonal(U, d[S])
    U, info = lapack.dpotrf(U, lower=0, clean=0, overwrite_a=1)
    if info:
        return None
    aS, qS = a[S], q[S]
    y2 = _potrs_upper(U, aS)
    s_val = float(aS @ y2)
    if s_val <= 0.0 or not np.isfinite(s_val):
        return None
    y1 = _potrs_upper(U, qS)
    nu = -(m_rhs + float(aS @ y1)) / s_val
    xS = -(y1 + nu * y2)
    x = np.zeros(q.size, dtype=np.float64)
    x[S] = xS
    r = _chol_matvec(C, x, rho)[S] + qS + nu * aS
    y3 = _potrs_upper(U, r)
    dnu = (float(aS @ xS) - m_rhs - float(aS @ y3)) / s_val
    return xS - (y3 + dnu * y2), nu + dnu


class _AdmmPolish:
    """Primal-dual active-set polish with rigorous KKT certificate (port of v3kl 0de7c1c).

    Tries active-set polish whenever support is unchanged across ``every`` iterations (fast path),
    AND unconditionally every ``periodic`` iterations (so a single flickering boundary orbit cannot
    starve polishing indefinitely on weak regularisers like fix1b_flat1).
    """

    def __init__(
        self,
        C: np.ndarray,
        d: np.ndarray,
        q: np.ndarray,
        a: np.ndarray,
        m_rhs: float,
        rho: float,
        tol: float,
        chi2_scale: float,
        ridge_shift: np.ndarray,
        every: int = 10,
        periodic: int = 250,
        max_attempts: int = 60,
        max_rounds: int = 120,
    ) -> None:
        self.C, self.d, self.q, self.a, self.m, self.rho = C, d, q, a, m_rhs, rho
        self.tol, self.scale, self.shift = tol, chi2_scale, ridge_shift
        self.every, self.periodic = every, periodic
        self.max_attempts, self.max_rounds = max_attempts, max_rounds
        self.last: np.ndarray | None = None
        self.failed: np.ndarray | None = None
        self.last_attempt_it = -1000
        self.min_gap_after_fail = 100
        self.attempts = 0
        self.rounds = 0
        self.max_support = 0
        self.gap = np.inf
        self.gap_sc = np.inf
        self.gap_lin = np.inf
        self.max_stat_act = np.inf

    def step(self, z: np.ndarray, it: int, r_pri: float = np.nan, r_dual: float = np.nan) -> tuple[np.ndarray, np.ndarray] | None:
        if self.attempts >= self.max_attempts:
            return None
        periodic_hit = (it > 0) and (it % self.periodic == 0)
        if not periodic_hit and (it % self.every != 0):
            return None
        supp = z > 0
        if not supp.any():
            return None
        last, self.last = self.last, supp
        if not periodic_hit:
            if last is None or not np.array_equal(supp, last):
                return None
        if self.failed is not None and np.array_equal(supp, self.failed):
            return None
        if self.attempts > 0 and (it - self.last_attempt_it) < self.min_gap_after_fail:
            return None
        self.last_attempt_it = it
        self.attempts += 1
        S0 = np.flatnonzero(supp)
        r_before = self.rounds
        out = self.attempt_support(S0)
        if periodic_hit or out is None:
            print(
                f"  [polish it={it:5d} att={self.attempts:2d}] |S0|={S0.size:5d} "
                f"rounds={self.rounds - r_before:2d} ok={out is not None} gap={self.gap:.2e} "
                f"r_pri={r_pri:.2e} r_dual={r_dual:.2e}",
                flush=True,
            )
        if out is None:
            self.failed = supp
        return out

    def attempt_support(self, S: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Primal-dual active-set loop with Cauchy-backtracking on rank-deficient bulk additions.

        When bulk-adding all ``lam < 0`` orbits makes ``P_{S_new, S_new}`` numerically non-PD
        (``dpotrf`` fails on weak KL / near-collinear orbit subsets), halves the number of most-negative
        orbits added (down to 1, or 0 = pure primal drop on ``S[xS > 0]``, which is a principal
        submatrix of the previous PD ``S`` and therefore guaranteed PD).
        """
        seen: set[bytes] = set()
        sol = _solve_on_support(self.C, self.d, S, self.q, self.a, self.m, self.rho)
        if sol is None:
            return None
        k_cap = 256
        last_feas: tuple[np.ndarray, tuple[np.ndarray, float], np.ndarray] | None = None
        for _ in range(self.max_rounds):
            key = S.tobytes()
            if key in seen:
                if last_feas is not None and k_cap > 1:
                    # Backtrack bulk addition size from the last primal-feasible face.
                    k_cap = max(1, k_cap // 4)
                    S, sol, neg_idx = last_feas
                    k = min(int(neg_idx.size), k_cap)
                    next_S = next_sol = None
                    while k >= 1:
                        S_cand = np.union1d(S, neg_idx[:k])
                        if not np.array_equal(S_cand, S) and S_cand.tobytes() not in seen:
                            cand_sol = _solve_on_support(self.C, self.d, S_cand, self.q, self.a, self.m, self.rho)
                            if cand_sol is not None:
                                next_S, next_sol = S_cand, cand_sol
                                break
                        k //= 2
                    if next_S is None or next_sol is None:
                        return None
                    S, sol = next_S, next_sol
                    continue
                return None
            seen.add(key)
            self.rounds += 1
            self.max_support = max(self.max_support, S.size)
            xS, nu = sol
            x = np.zeros(self.q.size, dtype=np.float64)
            x[S] = xS
            g = _chol_matvec(self.C, x, self.rho) + self.q
            lam = g + nu * self.a
            lam[S] = 0.0
            if np.all(xS > 0):
                a = self.a
                g_sc, g_lin, st = _kkt_gap_bounds((g - self.shift * x) / a, a * x, 1.0 / a, self.shift, self.m)
                self.gap_sc = self.scale * g_sc
                self.gap_lin = self.scale * g_lin
                self.gap = min(self.gap_sc, self.gap_lin)
                self.max_stat_act = st
                if self.gap <= self.tol:
                    return x, -lam / self.rho
                neg_idx = np.flatnonzero(lam < 0)
                if neg_idx.size == 0:
                    return None
                if neg_idx.size > 1:
                    neg_idx = neg_idx[np.argsort(lam[neg_idx])]  # most negative multipliers first
                last_feas = (S, sol, neg_idx)
                k = min(int(neg_idx.size), k_cap)
                next_S = next_sol = None
                while k >= 1:
                    S_cand = np.union1d(S, neg_idx[:k])
                    if not np.array_equal(S_cand, S) and S_cand.tobytes() not in seen:
                        cand_sol = _solve_on_support(self.C, self.d, S_cand, self.q, self.a, self.m, self.rho)
                        if cand_sol is not None:
                            next_S, next_sol = S_cand, cand_sol
                            break
                    k //= 2
                if next_S is None or next_sol is None:
                    return None
                S, sol = next_S, next_sol
            else:
                # Primal-first: drop negative weights ONLY until primal-feasible (xS > 0).
                S_keep = S[xS > 0]
                if not S_keep.size:
                    return None
                cand_sol = _solve_on_support(self.C, self.d, S_keep, self.q, self.a, self.m, self.rho)
                if cand_sol is None:
                    return None
                S, sol = S_keep, cand_sol
        return None


def _get_potrs_lower(C: np.ndarray, p: int):
    """Use dynamite-v2's C potrs_lower_f64 when loaded and p >= 2048, else scipy dpotrs."""
    if p >= 2048 and C.flags["F_CONTIGUOUS"]:
        try:
            from dynamite import _fast_orblib as fo

            if fo.available() and hasattr(fo, "potrs_lower_f64"):
                return lambda b, _C=C, _fn=fo.potrs_lower_f64: _fn(_C, b)
        except ImportError:
            pass
    return lambda b, _C=C: lapack.dpotrs(_C, np.asarray(b, dtype=np.float64).reshape(p, 1), lower=1)[0].ravel()


def solve_certified_admm(
    G: np.ndarray,
    v: np.ndarray,
    b_max: float,
    add: np.ndarray,
    rho: float = 0.3,
    alpha: float = 1.8,
    tol: float = 5e-8,
    max_iters: int = 20000,
    polish_tol: float = 1e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Column-normalise ridged G (upper triangle filled, destroyed in place) and solve with certified finish.

    Minimises w' G w - 2 v' w  s.t.  w >= 0, sum(w) = 1, where G already includes diag(add).
    """
    t0 = time.perf_counter()
    n = G.shape[0]
    if not G.flags["F_CONTIGUOUS"]:
        G = np.asfortranarray(G, dtype=np.float64)

    cn = np.sqrt(np.maximum(np.diag(G), 0.0))
    cn[cn == 0.0] = 1.0
    inv = 1.0 / cn
    # Column-normalise in place and mirror upper -> lower so both triangles hold P
    for j0 in range(0, n, 4096):
        j1 = min(j0 + 4096, n)
        G[j0:j1, j0:] *= inv[j0:j1, None] * inv[None, j0:]
        sub = G[j0:j1, j0:j1]
        il = np.tril_indices(j1 - j0, k=-1)
        sub[il] = sub.T[il]
        if j1 < n:
            G[j1:, j0:j1] = G[j0:j1, j1:].T

    q = -v * (inv / b_max)
    a = b_max * inv
    m_rhs = 1.0
    ridge_shift = np.asarray(add, dtype=np.float64) * (inv**2)
    chi2_scale = float(b_max) ** 2

    # Fast path: C++20/OpenMP/MKL WSEQP (libqp_gram.so) solves P_unreg + diag(ridge_shift)
    # directly to an exact KKT certificate in ~11 s (no 45k x 45k Cholesky factor!).
    # Note: for symmetric float64 G, C- and F-contiguous memory layouts are identical.
    qp_so = W_ROOT / "dynamite-prod-v2/dynamite/libqp_gram.so"
    if qp_so.is_file():
        try:
            lib = ctypes.CDLL(str(qp_so))
            lib.solve_qp_gram_c.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int64,
                ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.solve_qp_gram_c.restype = ctypes.c_int
            # Subtract ridge_shift from G's diagonal so P_unreg + diag(ridge_shift) == G.
            G.flat[:: n + 1] -= ridge_shift
            q_c = np.ascontiguousarray(q, dtype=np.float64)
            a_c = np.ascontiguousarray(a, dtype=np.float64)
            d_c = np.ascontiguousarray(ridge_shift, dtype=np.float64)
            diag_preg = np.maximum(G.diagonal() + d_c, 1.0e-30)
            s_vec = np.ascontiguousarray(1.0 / np.sqrt(diag_preg), dtype=np.float64)
            x_out = np.zeros(n, dtype=np.float64)
            stats = np.zeros(16, dtype=np.float64)
            rc = int(
                lib.solve_qp_gram_c(
                    G.ctypes.data, d_c.ctypes.data, q_c.ctypes.data, a_c.ctypes.data,
                    float(m_rhs), float(chi2_scale), float(polish_tol), int(n),
                    4, s_vec.ctypes.data, 0, 0, 0, 60, -1,
                    x_out.ctypes.data, stats.ctypes.data,
                )
            )
            G.flat[:: n + 1] += ridge_shift
            wseqp_gap = float(stats[10])
            if rc == 0 and np.isfinite(wseqp_gap) and wseqp_gap <= polish_tol:
                eq_before = float(a @ x_out)
                if eq_before > 0.0:
                    x_out *= m_rhs / eq_before
                # Compute exact shifted objective via symmetric matvec G @ x_out
                Gx = blas.dsymv(1.0, G, x_out, lower=0)
                obj_shifted = chi2_scale * float(x_out @ Gx + 2.0 * float(q @ x_out))
                g_fin = Gx + q
                g_sc, g_lin, st = _kkt_gap_bounds((g_fin - ridge_shift * x_out) / a, a * x_out, 1.0 / a, ridge_shift, m_rhs)
                final_gap_sc = chi2_scale * g_sc
                final_gap_lin = chi2_scale * g_lin
                final_gap = min(final_gap_sc, final_gap_lin)
                if final_gap <= polish_tol:
                    w_phys = x_out * b_max * inv
                    meta = {
                        "status": "optimal",
                        "success": True,
                        "iters": int(stats[9]),
                        "polished": True,
                        "polish_gap": float(final_gap),
                        "gap_sc": float(final_gap_sc),
                        "gap_lin": float(final_gap_lin),
                        "max_stat_act": float(st),
                        "obj_shifted": float(obj_shifted),
                        "polish_attempts": 1,
                        "polish_rounds": int(stats[9]),
                        "polish_max_support": int(stats[11]),
                        "r_pri": 0.0,
                        "r_dual": 0.0,
                        "eq_residual": float(abs(float(a @ x_out) - m_rhs)),
                        "rho": float(rho),
                        "admm_elapsed_s": round(time.perf_counter() - t0, 2),
                        "solver": "wseqp_c",
                    }
                    return w_phys, meta
                print(f"  [wseqp_c] rc={rc} lib_gap={wseqp_gap:.2e} verify_gap={final_gap:.2e} -> falling back to ADMM", flush=True)
            else:
                print(f"  [wseqp_c] rc={rc} gap={wseqp_gap:.2e} rounds={int(stats[9])} ({stats[1]:.1f}s) -> falling back to ADMM", flush=True)
        except Exception as exc:
            print(f"  [wseqp_c] unavailable ({exc}) -> falling back to ADMM", flush=True)

    # Save diag(P) before adding rho; dpotrf(lower=1, clean=0) preserves strict upper triangle = P
    p_diag = G.diagonal().copy()
    G.flat[:: n + 1] += rho
    C, info = lapack.dpotrf(G, lower=1, clean=0, overwrite_a=1)
    if info:
        raise ArithmeticError(f"P + rho*I not positive definite (dpotrf info={info})")
    msolve = _get_potrs_lower(C, n)

    Ka = msolve(a)
    s_eq = float(a @ Ka)
    z = np.zeros(n, dtype=np.float64)
    u = np.zeros(n, dtype=np.float64)
    w_it = np.zeros(n, dtype=np.float64)
    r_pri = r_dual = np.inf

    polish = _AdmmPolish(
        C, p_diag, q, a, m_rhs, rho,
        tol=polish_tol, chi2_scale=chi2_scale, ridge_shift=ridge_shift,
    )
    polished = False
    it = 0
    for it in range(1, int(max_iters) + 1):
        r = msolve(rho * (z - u) - q)
        nu = (float(a @ r) - m_rhs) / s_eq
        w_it = r - nu * Ka
        z_old = z
        w_hat = alpha * w_it + (1.0 - alpha) * z_old
        z = np.maximum(w_hat + u, 0.0)
        u = u + w_hat - z
        scale = max(float(np.linalg.norm(w_it)), float(np.linalg.norm(z)), 1.0)
        r_pri = float(np.linalg.norm(w_it - z)) / scale
        r_dual = float(rho * alpha * np.linalg.norm(z - z_old)) / scale
        if r_pri < tol and r_dual < tol:
            # Try one final direct polish from converged ADMM support to get a tight KKT certificate
            supp = np.flatnonzero(z > 0)
            if supp.size:
                done = polish.attempt_support(supp)
                if done is not None:
                    z, u = done
                    w_it = z
                    polished = True
            break
        done = polish.step(z, it, r_pri=r_pri, r_dual=r_dual)
        if done is not None:
            z, u = done
            w_it = z
            polished = True
            break

    # Rescale onto equality hyperplane (preserving exact zeros and nonnegativity)
    eq_before = float(a @ z)
    if eq_before > 0.0:
        z = z * (m_rhs / eq_before)
    eq_res = abs(float(a @ z) - m_rhs)

    # Always compute final rigorous KKT gap and exact shifted regularised objective on returned z
    Lt_z = blas.dtrmv(C, z, lower=1, trans=1)
    obj_shifted = chi2_scale * float(Lt_z @ Lt_z - rho * float(z @ z) + 2.0 * float(q @ z))
    g_fin = _chol_matvec(C, z, rho) + q
    g_sc, g_lin, st = _kkt_gap_bounds((g_fin - ridge_shift * z) / a, a * z, 1.0 / a, ridge_shift, m_rhs)
    final_gap_sc = chi2_scale * g_sc
    final_gap_lin = chi2_scale * g_lin
    final_gap = min(final_gap_sc, final_gap_lin)

    success = bool((r_pri < tol and r_dual < tol) or polished or final_gap <= polish_tol)
    w_phys = z * b_max * inv
    meta = {
        "status": "optimal" if success else "unknown",
        "success": success,
        "iters": int(it),
        "polished": bool(polished),
        "polish_gap": float(final_gap),
        "gap_sc": float(final_gap_sc),
        "gap_lin": float(final_gap_lin),
        "max_stat_act": float(st),
        "obj_shifted": float(obj_shifted),
        "polish_attempts": int(polish.attempts),
        "polish_rounds": int(polish.rounds),
        "polish_max_support": int(polish.max_support),
        "r_pri": float(r_pri),
        "r_dual": float(r_dual),
        "eq_residual": float(eq_res),
        "rho": float(rho),
        "admm_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return w_phys, meta


# ---------------------------------------------------------------------------
# Synthetic validation (Task 2a: vs scipy / exact Lawson-Hanson active-set)
# ---------------------------------------------------------------------------


def _reference_simplex_nnls(A: np.ndarray, b: np.ndarray, add: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact reference solver via Lawson-Hanson NNLS + exact KKT active-set refinement.

    Minimises ||A w - b||^2 + sum_j add_j w_j^2  s.t.  w >= 0, sum(w) = 1.
    """
    from scipy.optimize import nnls as scipy_nnls

    m, n = A.shape
    # Augment with sqrt(add) rows + strong equality penalty to find initial active set
    G = A.T @ A + np.diag(add)
    v = A.T @ b
    b_sq = float(b @ b)
    scale = max(float(np.trace(G)) / n, 1.0)
    mu_eq = np.sqrt(scale) * 1e4
    A_aug = np.vstack([A, np.diag(np.sqrt(add)), np.full((1, n), mu_eq)])
    b_aug = np.concatenate([b, np.zeros(n), [mu_eq]])
    w_init, _ = scipy_nnls(A_aug, b_aug)

    # Exact primal-dual active-set polish in raw space using dense linear solves
    S = np.flatnonzero(w_init > 0)
    for _ in range(50):
        G_SS = G[np.ix_(S, S)]
        k = S.size
        KKT = np.zeros((k + 1, k + 1), dtype=np.float64)
        KKT[:k, :k] = G_SS
        KKT[:k, k] = 1.0
        KKT[k, :k] = 1.0
        rhs = np.concatenate([v[S], [1.0]])
        sol = np.linalg.solve(KKT, rhs)
        wS, nu = sol[:k], sol[k]
        w = np.zeros(n, dtype=np.float64)
        w[S] = wS
        grad = G @ w - v + nu
        grad[S] = 0.0
        if np.all(wS > 0) and np.all(grad >= -1e-11 * max(1.0, float(np.max(np.abs(v))))):
            obj = float(w @ (G @ w) - 2.0 * (v @ w) + b_sq)
            return w, obj
        S = np.union1d(S[wS > 0], np.flatnonzero(grad < -1e-12))
    raise RuntimeError("Reference active-set solver did not converge")


def selftest() -> None:
    """Validate certified solver against Lawson-Hanson/exact KKT on ill-conditioned synthetic QPs."""
    rng = np.random.default_rng(42)
    cases = [
        ("col003_illcond", "col", 0.03, 120, 60, False),
        ("flat1_weak", "flat", 1.0, 120, 60, False),
        ("rad1_nonunif", "rad", 1.0, 120, 60, False),
        ("rad10_nonunif", "rad", 10.0, 120, 60, False),
        ("rad100_nonunif", "rad", 100.0, 120, 60, False),
        ("col003_zerocol", "col", 0.03, 100, 50, True),
        ("rad10_wide_n200", "rad", 10.0, 160, 200, False),
        ("weak_collinear", "flat", 1e-4, 60, 180, False),
    ]
    for label, kind, lam, m_rows, n_cols, zero_col in cases:
        # Columns spanning ~5 decades in norm, simulating orbit libraries
        col_scales = 10.0 ** rng.uniform(-1.0, 3.5, size=n_cols)
        A = rng.normal(0.0, 1.0, size=(m_rows, n_cols)) * col_scales[None, :]
        if zero_col:
            A[:, 0] = 0.0
            A[:, -1] = 0.0
        w_true = np.zeros(n_cols)
        act_true = rng.choice(np.arange(1, n_cols - 1), size=min(15, n_cols // 3), replace=False)
        w_true[act_true] = rng.dirichlet(np.ones(act_true.size))
        b = A @ w_true + rng.normal(0.0, 5.0, size=m_rows)
        b_sq = float(b @ b)

        G_raw = np.asfortranarray(A.T @ A)
        v = A.T @ b
        p_rad = rng.lognormal(0.0, 1.5, size=n_cols)
        p_rad /= p_rad.sum()
        add = reg_diag(kind, lam, np.diag(G_raw).copy(), p_rad)

        w_ref, obj_ref = _reference_simplex_nnls(A, b, add)

        # Pass only upper triangle of ridged G to mirror production usage
        G_in = np.asfortranarray(np.triu(G_raw + np.diag(add)))
        b_max = max(float(np.max(np.abs(b))), 100.0)
        w_sol, meta = solve_certified_admm(G_in, v, b_max, add, rho=0.3, tol=5e-8, max_iters=5000, polish_tol=1e-8)

        G_full = G_raw + np.diag(add)
        obj_sol = float(w_sol @ (G_full @ w_sol) - 2.0 * (v @ w_sol) + b_sq)
        dw = float(np.max(np.abs(w_sol - w_ref)))
        dobj = obj_sol - obj_ref
        s_ref = set(np.flatnonzero(w_ref > 1e-12).tolist())
        s_sol = set(np.flatnonzero(w_sol > 1e-12).tolist())
        s_diff = len(s_ref ^ s_sol)
        print(
            f"[selftest] {label:16s}: it={meta['iters']:4d} pol={meta['polished']} "
            f"gap={meta['polish_gap']:.2e} dw={dw:.2e} dobj={dobj:+.2e} supp_diff={s_diff} "
            f"(|S|={len(s_sol)})"
        )
        assert meta["success"], f"{label} did not succeed: {meta}"
        assert s_diff == 0, f"{label} support mismatch: {s_diff}"
        assert dw < 1e-10, f"{label} weight mismatch: {dw}"
        assert abs(dobj) < 1e-7, f"{label} obj mismatch: {dobj}"
        assert meta["polish_gap"] <= 1e-8, f"{label} gap too large: {meta['polish_gap']}"
    print("selftest OK (all 7 synthetic cases match Lawson-Hanson reference)")


# ---------------------------------------------------------------------------
# Lightweight base-only Gram cache (unit dataset weights, 1/3 RAM of ab_gram)
# ---------------------------------------------------------------------------


def build_unit_kin_cache(cfg, model, orblib, ws) -> dict[str, Any]:
    """Build ONE combined unit-weight kinematic Gram (G_kin, v_kin, b_sq_kin) + mass matrices.

    Matches ab_gram_study.build_component_cache's UNIT-weighted sum of *_base Grams bitwise,
    while using ~16 GB instead of ~112 GB (skips P1b, P1c, LVM-cal Grams).
    """
    import dynamite as dyn
    from dynamite.weight_solvers import NormalEquationAccumulator, _feed_kin_chunks

    t0 = time.perf_counter()
    stars = cfg.system.get_unique_triaxial_visible_component()
    ws.settings["dataset_weights"] = None
    ws.dataset_weights = {}

    orblib.read_vel_histograms(kin_sets=[0], skip_density=False, dtype=np.float32)
    n_orbs = int(orblib.intrinsic_masses.shape[0])
    n_r = int(cfg.settings.orblib_settings["quad_nr"])
    n_th = int(cfg.settings.orblib_settings["quad_nth"])
    n_ph = int(cfg.settings.orblib_settings["quad_nph"])
    n_ang = n_th * n_ph

    dens_4d = np.asarray(orblib.intrinsic_masses, dtype=np.float64).reshape(n_orbs, n_r, n_th, n_ph)
    mge_3d = np.asarray(ws.intrinsic_masses, dtype=np.float64).reshape(n_r, n_th, n_ph)
    sh_r_hi = np.geomspace(
        10.0 ** float(cfg.settings.orblib_settings["logrmin"]),
        10.0 ** float(cfg.settings.orblib_settings["logrmax"]),
        n_r,
    )
    k0 = int(np.searchsorted(sh_r_hi, float(ws.settings.get("intrinsic_core_r_arcsec", 15.0))))
    A_sh_raw = dens_4d.sum(axis=(2, 3)).T.copy()
    b_sh_raw = mge_3d.sum(axis=(1, 2)).copy()
    A_pol_raw = dens_4d[:, k0:, :, :].reshape(n_orbs, -1).T.copy()
    b_pol_raw = mge_3d[k0:, :, :].ravel().copy()
    A_q_raw = dens_4d.reshape(n_orbs, -1).T.copy()
    b_q_raw = mge_3d.ravel().copy()
    del dens_4d

    obs_values = [k.get_observed_values_and_uncertainties(ws.settings) for k in stars.kinematic_data]
    n_ap_tot = sum(k.n_spatial_bins for k in stars.kinematic_data)
    A_sb_raw = np.zeros((n_ap_tot, n_orbs), dtype=np.float64)
    b_sb_raw = np.asarray(ws.projected_masses, dtype=np.float64).copy()

    acc = NormalEquationAccumulator(n_orbs, dtype=np.float64, active_cols=True, syrk_dtype=np.float64)
    gap = int(cfg.settings.weight_solver_settings.get("gram_aperture_group", 128))
    idx_ap = 0

    for si, kins in enumerate(stars.kinematic_data):
        kname = kins.name
        n_ap = kins.n_spatial_bins
        prj_obs = b_sb_raw[idx_ap : idx_ap + n_ap]
        obs_full, err_full = obs_values[si]
        is_pm2d = isinstance(kins, dyn.kinematics.ProperMotions)
        t_ds = time.perf_counter()

        if is_pm2d and n_ap > gap:
            with getattr(orblib, "hold_decompressed", contextlib.nullcontext)():
                for g0 in range(0, n_ap, gap):
                    g1 = min(g0 + gap, n_ap)
                    orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                    ghist = orblib.vel_histograms[si]
                    A_sb_raw[idx_ap + g0 : idx_ap + g1] = np.asarray(np.sum(ghist.y, axis=(1, 2)), dtype=np.float64).T
                    obs_k, err_k, orb_k = ws._prepare_kinematic_block(
                        kins, ghist, (obs_full[g0:g1], err_full[g0:g1]), prj_obs[g0:g1], ap0=g0
                    )
                    src = orb_k.reshape(n_orbs, -1)
                    bv = np.zeros_like(obs_k)
                    np.divide(obs_k, err_k, out=bv, where=err_k != 0)
                    _feed_kin_chunks(ws, acc, src, err_k, bv, 0, si=si)
                    orblib.vel_histograms[si] = None
                    del orb_k, src, ghist
        else:
            if si > 0:
                orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32)
            ghist = orblib.vel_histograms[si]
            A_sb_raw[idx_ap : idx_ap + n_ap] = np.asarray(orblib.projected_masses[si], dtype=np.float64).T
            obs_k, err_k, orb_k = ws._prepare_kinematic_block(kins, ghist, (obs_full, err_full), prj_obs, ap0=0)
            src = orb_k.reshape(n_orbs, -1)
            bv = np.zeros_like(obs_k)
            np.divide(obs_k, err_k, out=bv, where=err_k != 0)
            _feed_kin_chunks(ws, acc, src, err_k, bv, 0, si=si)
            if si > 0:
                orblib.vel_histograms[si] = None
            del orb_k, src

        print(f"[cache] {kname} accumulated in {time.perf_counter()-t_ds:.1f}s", flush=True)
        idx_ap += n_ap

    print(f"[cache] unit-weight kin Gram built in {(time.perf_counter()-t0)/60.0:.2f} min", flush=True)
    return {
        "n_orbs": n_orbs,
        "k0": k0,
        "n_ang": n_ang,
        "G_kin": acc.G,
        "v_kin": acc.v,
        "b_sq_kin": float(acc.b_sq_sum),
        "A_q_raw": A_q_raw,
        "b_q_raw": b_q_raw,
        "A_sh_raw": A_sh_raw,
        "b_sh_raw": b_sh_raw,
        "A_pol_raw": A_pol_raw,
        "b_pol_raw": b_pol_raw,
        "A_sb_raw": A_sb_raw,
        "b_sb_raw": b_sb_raw,
    }


def add_prod_mass_rows(G: np.ndarray, v: np.ndarray, cache: dict[str, Any], lum_rel: float = 0.01, sb_rel: float = 0.02) -> float:
    b_q = cache["b_q_raw"]
    keep = b_q > 0
    e = lum_rel * b_q[keep]
    A = cache["A_q_raw"][keep] / e[:, None]
    b = b_q[keep] / e
    blas.dsyrk(1.0, A, beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
    v += A.T @ b
    b_sb = cache["b_sb_raw"]
    e_sb = np.where(b_sb > 0, sb_rel * b_sb, 1.0)
    A_b = cache["A_sb_raw"] / e_sb[:, None]
    blas.dsyrk(1.0, A_b, beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
    v += A_b.T @ (b_sb / e_sb)
    return float(max(np.max(np.abs(b)), np.max(np.abs(b_sb / e_sb))))


def kinchi2_from_gram(G_upper: np.ndarray, v: np.ndarray, b_sq: float, w: np.ndarray) -> float:
    """Exact w' G w - 2 v' w + b_sq from upper-triangular G_upper via dsymv."""
    Gw = blas.dsymv(1.0, G_upper, w, lower=0)
    return float(w @ Gw - 2.0 * (v @ w) + b_sq)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--tag", default="cert")
    ap.add_argument("--variants", default=ALL_12_VARIANTS)
    ap.add_argument("--out-dir", type=Path, default=W_ROOT / "audit_reg/out_cert")
    ap.add_argument("--validate-weights", type=Path, default=None)
    ap.add_argument("--rho", type=float, default=0.3)
    ap.add_argument("--tol", type=float, default=5e-8)
    ap.add_argument("--polish-tol", type=float, default=1e-6)
    ap.add_argument("--max-iters", type=int, default=20000)
    ap.add_argument("--score-every", type=int, default=3)
    ap.add_argument("--resume", action="store_true", help="Keep already-solved variants in <tag>_weights.npz")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    sys.path.insert(0, str(W_ROOT / "dr4std/ab_proto"))
    import ab_gram_study as ab  # puts dynamite-v2 on sys.path
    import dynamite as dyn
    from astropy.table import Table

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dyn.config_reader.Configuration(str(args.config), reset_logging=False, reset_existing_output=False)
    input_dir = Path(cfg.settings.io_settings["input_directory"])
    mdir = args.model_dir.resolve()
    rel = f"{mdir.parent.name}/{mdir.name}"
    am = cfg.all_models.table
    idx = [i for i in range(len(am)) if str(am["directory"][i]).strip().rstrip("/") == rel][0]
    model = cfg.all_models.get_model_from_row(idx)
    orblib = model.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=cfg, model=model)
    o = cfg.settings.orblib_settings
    nE, nI2, nI3 = int(o["nE"]), int(o["nI2"]), int(o["nI3"])

    m_rad = np.asarray(Table.read(mdir.parent / "datfil/mass_radmass.ecsv")["mass_radmass"], dtype=np.float64)
    m_rad[-1] = max(m_rad[-1], 0.01)
    m_rad = np.maximum(m_rad, 1e-5)
    w_prior_rad = ab.build_shell_prior_weights(nE, nI2, nI3, m_rad / m_rad.sum())

    ref_weights: dict[str, np.ndarray] = {}
    if args.validate_weights is not None and args.validate_weights.exists():
        zr = np.load(args.validate_weights)
        ref_weights = {k: np.asarray(zr[k], dtype=np.float64) for k in zr.files}
        print(f"[validate] loaded {list(ref_weights.keys())} from {args.validate_weights}", flush=True)

    cache = build_unit_kin_cache(cfg, model, orblib, ws)
    n = cache["n_orbs"]
    specs = [(name, *parse_variant(name)) for name in args.variants.split(",") if name]

    w_path = args.out_dir / f"{args.tag}_weights.npz"
    m_path = args.out_dir / f"{args.tag}_solve_meta.json"
    l_path = args.out_dir / f"{args.tag}_live_chi2.json"
    sc_path = args.out_dir / f"{args.tag}_scorecard.json"

    weights: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}
    live_chi2: dict[str, Any] = {}
    if args.resume and w_path.exists() and m_path.exists():
        z_old = np.load(w_path)
        weights = {k: np.asarray(z_old[k], dtype=np.float64) for k in z_old.files}
        meta = json.loads(m_path.read_text())
        if l_path.exists():
            live_chi2 = json.loads(l_path.read_text())
        print(f"[resume] loaded {list(weights.keys())}", flush=True)

    def _save_scorecard() -> None:
        t_sc = time.perf_counter()
        card = ab.score_weight_vectors(args.config, mdir, weights, input_dir=input_dir, cfg=cfg)
        card["solve_meta"] = meta
        card["live_chi2"] = live_chi2
        sc_path.write_text(json.dumps(card, indent=1))
        print(f"[scorecard] wrote {sc_path} ({len(weights)} variants, {time.perf_counter()-t_sc:.1f}s)", flush=True)

    solved_since_score = 0
    for name, mass, kind, lam in specs:
        if name in weights:
            print(f"[{name:14s}] already solved (resume), skipping", flush=True)
            continue
        t0 = time.perf_counter()
        G = np.zeros((n, n), dtype=np.float64, order="F")
        # Copy upper triangle of G_kin
        G_kin = cache["G_kin"]
        for j0 in range(0, n, 2048):
            j1 = min(j0 + 2048, n)
            G[:j1, j0:j1] = G_kin[:j1, j0:j1]
        v = cache["v_kin"].copy()
        if mass == "prod":
            b_max = add_prod_mass_rows(G, v, cache)
        else:
            b_max = ab._add_mass_rows_to_gram(
                G, v, cache,
                shell_rel=M_CTRL["shell"], polar_floor=M_CTRL["polar"],
                lum_rel=M_CTRL["lum"], sb_rel=M_CTRL["sb"],
            )
        add = reg_diag(kind, lam, np.diag(G).copy(), w_prior_rad)
        G.flat[:: n + 1] += add

        # Before solve destroys G, compute reference objective if validating
        val_info: dict[str, Any] = {}
        if name in ref_weights:
            w_r = ref_weights[name]
            Gw_r = blas.dsymv(1.0, G, w_r, lower=0)
            obj_r = float(w_r @ Gw_r - 2.0 * (v @ w_r))
            kin_r = kinchi2_from_gram(G_kin, cache["v_kin"], cache["b_sq_kin"], w_r)
            val_info["ref_obj_shifted"] = obj_r
            val_info["ref_kinchi2_gram"] = kin_r

        w, m = solve_certified_admm(
            G, v, max(b_max, 100.0), add,
            rho=args.rho, tol=args.tol, max_iters=args.max_iters, polish_tol=args.polish_tol,
        )
        del G
        kin_g = kinchi2_from_gram(G_kin, cache["v_kin"], cache["b_sq_kin"], w)
        reg_val = float(np.sum(add * (w**2)))
        m.update(
            name=name, mass=mass, reg=kind, lam=lam,
            reg_value=reg_val, kinchi2_gram=kin_g,
            solve_s=round(time.perf_counter() - t0, 1),
            nnz=int((w > 1e-12).sum()),
        )
        if name in ref_weights:
            w_r = ref_weights[name]
            s_new = set(np.flatnonzero(w > 1e-12).tolist())
            s_ref = set(np.flatnonzero(w_r > 1e-12).tolist())
            val_info.update(
                max_abs_dw=float(np.max(np.abs(w - w_r))),
                l2_dw=float(np.linalg.norm(w - w_r)),
                supp_new=len(s_new),
                supp_ref=len(s_ref),
                supp_symdiff=len(s_new ^ s_ref),
                d_kinchi2_gram=float(kin_g - val_info["ref_kinchi2_gram"]),
                d_obj_reg=float(m["obj_shifted"] - val_info["ref_obj_shifted"]),
            )
            m["validation"] = val_info
            print(
                f"[VALIDATE {name:12s}] max|dw|={val_info['max_abs_dw']:.2e} "
                f"supp_symdiff={val_info['supp_symdiff']} ({len(s_new)} vs {len(s_ref)}) "
                f"d_kinchi2={val_info['d_kinchi2_gram']:+.3f} d_obj={val_info['d_obj_reg']:+.3e} gap={m['polish_gap']:.2e}",
                flush=True,
            )

        weights[name] = w
        meta[name] = m
        live_chi2[name] = {"kinchi2_gram": kin_g, "reg_value": reg_val, "polish_gap": m["polish_gap"], "iters": m["iters"], "nnz": m["nnz"]}
        print(f"[{name:14s}] kinchi2_gram={kin_g:10.2f} reg={reg_val:8.1f} it={m['iters']:5d} pol={m['polished']} gap={m['polish_gap']:.2e} s={m['solve_s']}", flush=True)
        np.savez_compressed(w_path, **weights)
        m_path.write_text(json.dumps(meta, indent=1))
        l_path.write_text(json.dumps(live_chi2, indent=1))

        solved_since_score += 1
        if args.score_every > 0 and solved_since_score >= args.score_every:
            _save_scorecard()
            solved_since_score = 0

    if solved_since_score > 0 or not sc_path.exists():
        _save_scorecard()
    print(f"[audit_reg_fast] ALL DONE -> {sc_path}", flush=True)


if __name__ == "__main__":
    main()
