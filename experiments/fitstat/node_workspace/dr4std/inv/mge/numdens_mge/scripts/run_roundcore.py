"""Machinery of the FINAL Refit (run_final.py imports this module; no command line): the objective `make_fun` (radial + shape residuals of run_direct, outer_pen, mono_pen,
q(sigma) smoothness prior tau 0.2 outside the core range, anchor of the 0.5-30'' circular-mean profile to the pre-innerfree Refit's within 3%), the start ladder `make_starts`,
the spawn-pool runner `run` (NPROC workers, foreground, no leftovers) and the b/a / point-residual helpers.  Built on run_direct.py (same data, same chi2, `--corrected`).
Every Gaussian has q >= cos(40 deg) = 0.766 (deprojects at i >= 40); K = `nextra` extra free Gaussians at sigma 30-200''.  The round-core scans, diagnose and the old K1 fit CLI
(2026-10-27) are in _archive/scripts/run_roundcore_legacy_modes.py.
"""
import sys, json, multiprocessing as mp
import os
import numpy as np
from scipy.optimize import least_squares

import run_direct as RD
from run_direct import isoq, circ, NIN, PREV

NPROC = 10
QMIN = float(np.cos(np.radians(float(os.environ.get("MGE_IMIN_DEG", "40.0")))))   # inclination floor; env override for the DR4 relaxed-floor tests (default 40 deg)            # 0.766
CORE_HI = 300.0
HST_R = np.array([70., 90., 120.])
ARGS = sys.argv


def opt(k, d=None):
    return ARGS[ARGS.index(k) + 1] if k in ARGS else d


D = RD.load_data(corrected=True)
DF = RD.load_data(corrected=True, core97="--core97" in ARGS)   # data the fit sees (core97 adds pseudo-data); chi2 is always reported on D
BASE = np.load(PREV / "pre_roundcore/mge_direct_refit_sol.npy")               # old (pre-roundcore) Refit, start point, (3, 14): L, sigma, q, inner block first
_R, _Q, _E = D["shape"]["oMEGACat HST"]
HST_TARGET = np.interp(HST_R, _R, _Q)                          # pooled 70/90/120'' are the first three rows
ANCHOR_REF = circ(np.load(PREV / "pre_innerfree/fit_direct_R2.npz")["comp"], RD.R_ANCHOR * 0.99, RD.R_ANCHOR * 1.01)
FAMILIES = RD.RADIAL + RD.SHAPE


def x_of(comp):
    return np.r_[np.log(comp[0]), np.log(comp[1]), comp[2]]


def bounds(nextra):
    nn = 14 + nextra
    ls = np.r_[np.log(np.maximum(RD.INNER[1] / 1.4, 0.5)), np.full(6, np.log(30.0)), np.full(nextra, np.log(30.0))]
    hs = np.r_[np.log(np.minimum(RD.INNER[1] * 1.4, 30.0)), np.full(6, np.log(6000.0)), np.full(nextra, np.log(200.0))]
    return np.r_[np.full(nn, -30.0), ls, np.full(nn, QMIN)], np.r_[np.full(nn, 30.0), hs, np.ones(nn)]


def make_fun(cfg):
    nn = 14 + cfg["nextra"]; tau, tc, tol = cfg.get("tau", 0.2), cfg["tau_core"], cfg["anchor_tol"]

    def fun(x):
        c = RD.comp_of(x, nn)
        r = [np.concatenate(list(RD.residuals(c, DF, True).values())), RD.outer_pen(c, DF), RD.mono_pen(c)]
        sg = x[nn:2 * nn]; o = np.argsort(sg); s = np.exp(sg[o]); qs = x[2 * nn:][o]
        core = (s[:-1] >= 30) & (s[1:] <= CORE_HI)
        t = np.where(core, tc if tc is not None else np.inf, tau)
        r.append(np.diff(qs) / t)                               # t = inf -> 0 residual
        r.append(np.log(circ(c, RD.R_ANCHOR * 0.99, RD.R_ANCHOR * 1.01) / ANCHOR_REF) / tol)
        if cfg.get("hinge"):     # minimal push: each HST point within `hinge` sigma (zero cost inside)
            Rh, qh, eh = D["shape"]["oMEGACat HST"]; r.append(np.maximum(0, np.abs(isoq(c, Rh) - qh) / eh - cfg["hinge"]) / 0.01)
        if cfg.get("force"):
            r.append((isoq(c, HST_R) - HST_TARGET) / 0.0005)
        return np.concatenate(r)
    return fun


def honest(comp):
    t = RD.chi2_table(comp, D, True)
    return {k: t[k] for k in FAMILIES} | {"total": round(sum(t[k]["chi2"] for k in FAMILIES), 3), "omc_strict170": t["oMEGACat HST (plotted, 170'' strict)"]}


# ------------------------------------------------------------------ starts
def make_starts(cfg, nstart, seed):
    rng = np.random.default_rng(seed); K = cfg["nextra"]; out = []
    Ltot = BASE[0].sum(); rnd = RD.starts_all(6, 2 * nstart, seed + 5)

    def extras():
        return (np.log(Ltot * 10 ** rng.uniform(-2.5, -1, K)), np.log(np.exp(rng.uniform(np.log(30), np.log(200), K))), rng.uniform(0.85, 1.0, K))
    for k in range(nstart):
        if k < nstart // 2:     # frozen Refit (q of the 6 outer perturbed after the first few) + K extras
            lL, ls, q = np.log(BASE[0]), np.log(BASE[1]), BASE[2].copy()
            if k >= 2:
                q[NIN:] = np.clip(q[NIN:] + rng.normal(0, 0.03, 6), QMIN, 1)
            if k >= 4:
                q[:NIN] = np.clip(q[:NIN] + rng.normal(0, 0.03, NIN), QMIN, 1)
        else:                   # random outer ladder (RD.starts), v5 inner ladder
            x = rnd[k]
            lL, ls, q = x[:14], x[14:28], np.clip(x[28:], QMIN, 1)
        eL, es, eq = extras()
        out.append(np.r_[lL, eL, ls, es, q, eq])
    return out


_FUN = {}


def _work(arg):
    cfg, x0 = arg; nn = 14 + cfg["nextra"]; key = json.dumps(cfg, sort_keys=True)
    if key not in _FUN:
        _FUN[key] = make_fun(cfg)
    lo, hi = bounds(cfg["nextra"])
    f = least_squares(_FUN[key], np.clip(x0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), x_scale=np.r_[np.ones(2 * nn), np.full(nn, 0.05)], max_nfev=800)
    return 2 * f.cost, f.x, f.nfev


def run(cfg, nstart=24, seed=0, verbose=True):
    nn = 14 + cfg["nextra"]
    with mp.get_context("spawn").Pool(NPROC) as p:        # fork deadlocks here (Accelerate threads), spawn re-imports this module in each worker
        res = p.map(_work, [(cfg, x0) for x0 in make_starts(cfg, nstart, seed)], chunksize=1)
    res.sort(key=lambda t: t[0])
    chi = np.array([r[0] for r in res]); xs = np.array([r[1] for r in res])
    comp = RD.comp_of(xs[0], nn)
    if verbose:
        print("  starts (cost = chi2 incl. priors/penalties):", np.round(chi - chi[0], 2).tolist(), flush=True)
    return comp, xs, chi


def ba_row(comp, R=(30, 50, 70, 90, 120, 150, 170, 210, 250, 400, 800, 1300, 2000)):
    return {int(r): round(float(v), 4) for r, v in zip(R, isoq(comp, np.array(R, float)))}


def point_resid(comp):
    """model - data (sigma) at the HST points, DECam+WFI points, Gaia members points."""
    out = {}
    for k in ("oMEGACat HST", "DECam + WFI", "Gaia members"):
        R, q, e = D["shape"][k]
        out[k] = [(round(float(r), 0), round(float(q_), 3), round(float(e_), 3), round(float(m), 3), round(float((m - q_) / e_), 2)) for r, q_, e_, m in zip(R, q, e, isoq(comp, R))]
    return out
