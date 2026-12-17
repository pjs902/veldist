#!/usr/bin/env python3
"""Regulariser audit: does the M_BH discriminator depend on the orbit-weight regulariser?

One model per run. Builds the raw Gram matrices once (ab_gram_study.build_component_cache),
then solves the variants below with UNIT dataset weights and ONE tight ADMM setting, and
scores each weight vector with ab_scorecard (unweighted per-dataset chi2).

Mass rows:  prod  = production 1% per-cell 3D qgrid + 2% projected SB (Grid v1 form)
            fix1b = 40 shell rows + outer polar cells + 2% SB (ab_gram_study m_ctrl)
Regulariser (all in chi2 units, w = physical weights, sum w = 1):
            col003 = 0.03 * sum_j G_jj w_j^2   (production ridge_lambda 0.03 on column-normalised P)
            flatL  = L * sum_j w_j^2 / (1/N)   (quadratic KL to a flat prior)
            radL   = L * sum_j w_j^2 / p_j     (quadratic KL to M_rad(E) spread evenly over a shell)
Discriminator: chi2_kin(low M_BH) - chi2_kin(high M_BH) from summarise.py, unregularised.

Do NOT launch from here; see run_audit_reg.sh. Self-check: python audit_reg.py --selftest
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

W_ROOT = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
DEFAULT_VARIANTS = ("prod_col003,fix1b_col003,fix1b_flat1,fix1b_flat10,fix1b_flat100,"
                    "fix1b_rad1,fix1b_rad10,fix1b_rad100,prod_flat10,prod_rad10")
UNIT = {"hst_base": 1.0, "gaia_base": 1.0, "veldist_base": 1.0, "lvm_base": 1.0, "rvs_base": 1.0}
M_CTRL = {"shell": 0.004, "polar": 0.020, "lum": 0.010, "sb": 0.020}


def parse_variant(name: str) -> tuple[str, str, float]:
    mass, reg = name.split("_", 1)
    assert mass in ("prod", "fix1b"), name
    if reg == "col003":
        return mass, "col", 0.03
    for kind in ("flat", "rad"):
        if reg.startswith(kind):
            return mass, kind, float(reg[len(kind):])
    raise ValueError(name)


def reg_diag(kind: str, lam: float, g_diag: np.ndarray, w_prior_rad: np.ndarray) -> np.ndarray:
    """Diagonal added to the raw Gram G (chi2 = w'Gw - 2v'w + c)."""
    n = g_diag.size
    if kind == "col":
        return lam * g_diag  # == production: P(normalised) += lam * mean(diag P) = lam
    if kind == "flat":
        return np.full(n, lam * n)
    if kind == "rad":
        return lam / w_prior_rad
    raise ValueError(kind)


def add_prod_mass_rows(G, v, A_q, b_q, cache, lum_rel=0.01, sb_rel=0.02) -> float:
    from scipy.linalg import blas
    keep = b_q > 0
    e = lum_rel * b_q[keep]
    A = A_q[keep] / e[:, None]
    b = b_q[keep] / e
    blas.dsyrk(1.0, A, beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
    v += A.T @ b
    b_sb = cache["b_sb_raw"]
    e_sb = np.where(b_sb > 0, sb_rel * b_sb, 1.0)
    A_b = cache["A_sb_raw"] / e_sb[:, None]
    blas.dsyrk(1.0, A_b, beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
    v += A_b.T @ (b_sb / e_sb)
    return float(max(np.max(np.abs(b)), np.max(np.abs(b_sb / e_sb))))


def solve(G, v, b_max, rho, tol, max_iters):
    """Column-normalise (upper triangle filled) and solve with AdmmNonNegSolver; G destroyed."""
    from dynamite.weight_solvers import AdmmNonNegSolver
    n = G.shape[0]
    cn = np.sqrt(np.maximum(np.diag(G), 0.0))
    cn[cn == 0.0] = 1.0
    inv = 1.0 / cn
    for j0 in range(0, n, 4096):
        j1 = min(j0 + 4096, n)
        G[j0:j1, j0:] *= inv[j0:j1, None] * inv[None, j0:]
        sub = G[j0:j1, j0:j1]
        il = np.tril_indices(j1 - j0, k=-1)
        sub[il] = sub.T[il]
        if j1 < n:
            G[j1:, j0:j1] = G[j0:j1, j1:].T
    s = AdmmNonNegSolver(G, -v * (inv / b_max), eq_coeff=b_max * inv, eq_rhs=1.0, rho=rho, alpha=1.8,
                         max_iters=max_iters, tol=tol, factor_in_place=True, precision="float64")
    return s.beta * b_max * inv, {"status": str(s.status), "success": bool(s.success),
                                  "iters": int(s.iterations)}


def selftest() -> None:
    """col003 in raw space == production lam*I on the column-normalised P; KL forms refinement-invariant."""
    rng = np.random.default_rng(0)
    A = rng.random((60, 12)) * rng.lognormal(0, 2, 12)
    G = A.T @ A
    c = np.sqrt(np.diag(G))
    w = rng.random(12)
    x = c * w  # b_max = 1
    P = G / np.outer(c, c)
    pen_prod = x @ (P + 0.03 * np.eye(12)) @ x - x @ P @ x
    pen_raw = w @ np.diag(reg_diag("col", 0.03, np.diag(G), None)) @ w
    assert np.isclose(pen_prod, pen_raw), (pen_prod, pen_raw)
    p = rng.random(12); p /= p.sum(); w /= w.sum()
    split = lambda a: np.repeat(a / 2, 2)  # split every orbit in two halves
    assert np.isclose(np.sum(w**2 / p), np.sum(split(w)**2 / split(p)))  # quadratic KL: invariant
    assert np.isclose(np.sum((split(w) / split(p))**2), 2 * np.sum((w / p)**2))  # sum (w/p)^2 is not invariant
    n = 12  # flat prior p = 1/N: lam*N*sum w^2 is invariant, a fixed mu*sum w^2 halves on splitting
    assert np.isclose(n * np.sum(w**2), 2 * n * np.sum(split(w)**2))
    q = p * (1 + 0.01 * rng.standard_normal(12)); q /= q.sum()
    kl = np.sum(q * np.log(q / p)); pear = 0.5 * (np.sum(q**2 / p) - 1)
    assert abs(kl - pear) < 1e-2 * pear, (kl, pear)  # 2nd-order agreement near the prior
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--tag")
    ap.add_argument("--out-dir", type=Path, default=W_ROOT / "audit_reg/out")
    ap.add_argument("--variants", default=DEFAULT_VARIANTS)
    ap.add_argument("--rho", type=float, default=0.1)  # saved bench setting
    ap.add_argument("--tol", type=float, default=5e-8)
    ap.add_argument("--max-iters", type=int, default=20000)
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
    row = [i for i in range(len(am)) if str(am["directory"][i]).strip().rstrip("/") == rel][0]
    model = cfg.all_models.get_model_from_row(row)
    orblib = model.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=cfg, model=model)
    o = cfg.settings.orblib_settings
    nE, nI2, nI3 = int(o["nE"]), int(o["nI2"]), int(o["nI3"])

    m_rad = np.asarray(Table.read(mdir.parent / "datfil/mass_radmass.ecsv")["mass_radmass"], dtype=np.float64)
    m_rad[-1] = max(m_rad[-1], 0.01)  # same tail cap and floor as ab_gram_study, for comparability
    m_rad = np.maximum(m_rad, 1e-5)
    w_prior_rad = ab.build_shell_prior_weights(nE, nI2, nI3, m_rad / m_rad.sum())

    specs = [(name, *parse_variant(name)) for name in args.variants.split(",")]
    A_q = b_q = None
    if any(s[1] == "prod" for s in specs):
        orblib.read_vel_histograms(kin_sets=[0], skip_density=False, dtype=np.float32)
        n = int(orblib.intrinsic_masses.shape[0])
        A_q = np.asarray(orblib.intrinsic_masses, dtype=np.float64).reshape(n, -1).T.copy()
        b_q = np.asarray(ws.intrinsic_masses, dtype=np.float64).ravel().copy()
    cache = ab.build_component_cache(cfg, model, orblib, ws, input_dir, W_ROOT / "dr4std/ab_proto/ncorr_godambe.json")
    for k in list(cache["grams"]):
        if k not in UNIT:
            del cache["grams"][k]  # P1b/P1c/LVM-cal Grams are not needed here

    weights, meta = {}, {}
    n = cache["n_orbs"]
    for name, mass, kind, lam in specs:
        t0 = time.perf_counter()
        G = np.zeros((n, n), dtype=np.float64, order="F")
        v = np.zeros(n)
        for key, wd in UNIT.items():
            Gd, vd, _ = cache["grams"][key]
            for j0 in range(0, n, 2048):
                j1 = min(j0 + 2048, n)
                G[:j1, j0:j1] += wd * Gd[:j1, j0:j1]
            v += wd * vd
        if mass == "prod":
            b_max = add_prod_mass_rows(G, v, A_q, b_q, cache)
        else:
            b_max = ab._add_mass_rows_to_gram(G, v, cache, shell_rel=M_CTRL["shell"], polar_floor=M_CTRL["polar"],
                                              lum_rel=M_CTRL["lum"], sb_rel=M_CTRL["sb"])
        add = reg_diag(kind, lam, np.diag(G).copy(), w_prior_rad)
        G.flat[:: n + 1] += add
        w, m = solve(G, v, max(b_max, 100.0), args.rho, args.tol, args.max_iters)
        del G
        m.update(name=name, mass=mass, reg=kind, lam=lam, reg_value=float(np.sum(add * w**2)),
                 solve_s=round(time.perf_counter() - t0, 1), nnz=int((w > 1e-12).sum()))
        weights[name], meta[name] = w, m
        print(f"[{name:14s}] {m}", flush=True)
        np.savez_compressed(args.out_dir / f"{args.tag}_weights.npz", **weights)
        (args.out_dir / f"{args.tag}_solve_meta.json").write_text(json.dumps(meta, indent=1))
    del cache, A_q
    card = ab.score_weight_vectors(args.config, mdir, weights, input_dir=input_dir, cfg=cfg)
    card["solve_meta"] = meta
    (args.out_dir / f"{args.tag}_scorecard.json").write_text(json.dumps(card, indent=1))
    print(f"[audit_reg] done -> {args.out_dir / (args.tag + '_scorecard.json')}", flush=True)


if __name__ == "__main__":
    main()
