#!/usr/bin/env python3
"""Does the smoothing prior cause the lean against the IMBH? Re-solves the saved full-covariance problems of mock
G_imbh_s0 (linked_refit/gram, written by resolve_linked.py wseqp) with the KL ridge scaled by f; f = 1 is production
(lambda = 0.5) and must reproduce the stored chi2. Total chi2 only (kinematic + mass, no prior penalty).
  kl_<f>      production kind: sum w^2/p, p = luminous M_rad prior, strength f x production
  flat_1      same strength, but every orbit has the same prior mass
  neigh_<f>   smoothness instead of shrinkage: sum p (w_j/p_j - w_k/p_k)^2 over neighbours in E, I2 and I3 (first differences,
              within one orbit family), strength f x 0.5, plus kl_0.01 for the certificate
Usage: lambda_scan.py | lambda_scan.py kinds
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "dynamite-prod"))
from dynamite import _qp_gram as Q  # noqa: E402

KINDS = sys.argv[1:] == ["kinds"]
FACTORS = ("kl_0.01", "kl_0.001", "flat_1", "neigh_1", "neigh_10", "neigh_100") if KINDS else (0.1, 0.3, 1.0, 3.0, 10.0)
NE, NA2, NA3 = 30, 25, 20
G = HERE / "linked_refit"
out = {}


def families(a):
    """Index [family, E, I2, I3]: tubes (two senses of rotation) then boxes. The tube order is read off the column norms,
    which are equal for an orbit and its counter-rotating twin."""
    t, n = np.arange(NE * NA2 * NA3 * 2), NA2 * NA3
    pair = {"interleaved": t.reshape(NE, n, 2).transpose(2, 0, 1), "blocks": t.reshape(NE, 2, n).transpose(1, 0, 2)}
    rough = {k: float(np.median(np.abs(np.log(a[v[0]] / a[v[1]])))) for k, v in pair.items()}
    k = min(rough, key=rough.get)
    print("tube order", k, rough, flush=True)
    return np.concatenate([pair[k], (len(t) + np.arange(NE * n)).reshape(1, NE, n)]).reshape(3, NE, NA2, NA3)


def neighbour(P, a, p, s, lam):
    """P + lam/s * a a' (D' diag(pbar) D) / (p p'), D = neighbour differences."""
    P, ix = P.copy(), families(a)
    for ax in (1, 2, 3):
        i, j = (np.take(ix, range(*r), axis=ax).ravel() for r in ((0, ix.shape[ax] - 1), (1, ix.shape[ax])))
        pb = lam / s * np.sqrt(p[i] * p[j])
        ui, uj = a[i] / p[i], a[j] / p[j]
        np.add.at(P, (i, i), pb * ui**2)
        np.add.at(P, (j, j), pb * uj**2)
        np.add.at(P, (i, j), -pb * ui * uj)
        np.add.at(P, (j, i), -pb * ui * uj)
    return P


for model in ("imbh", "null"):
    k = G / "gram" / f"G_imbh_s0_{model}"
    P, z, x1 = np.load(f"{k}.P.npy"), np.load(f"{k}.npz"), np.load(f"{k}.x.npy")
    s = float(z["scale"])

    def f(x):
        return s * float(x @ (P @ x) + 2 * z["q"] @ x)  # noqa: B023

    const = json.loads((G / f"wseqp_G_imbh_s0_{model}.json").read_text())["solved"]["chi2"] - f(x1)
    p = 0.5 * z["a"] ** 2 / (s * z["ridge"])  # prior mass per orbit
    for c in FACTORS:
        kind, fac = c.split("_") if KINDS else ("kl", c)
        fac = float(fac)
        PP = neighbour(P, z["a"], p, s, 0.5 * fac) if kind == "neigh" else P
        ridge = z["ridge"] * (0.01 if kind == "neigh" else fac)
        if kind == "flat":
            ridge = 0.5 * fac * z["a"] ** 2 / (s * p.sum() / len(p))
        r = Q.solve_gram_wseqp(
            Q.WseqpProblem(P=PP, q=z["q"], d_reg=ridge, eq_coeff=z["a"], eq_rhs=float(z["m"]), chi2_scale=s),
            Q.WseqpConfig(tol=1e-6, max_rounds=200),
        )
        out[f"{model}_{c}"] = {"chi2": f(r.x) + const, "certified": bool(r.certified), "gap": r.gap, "nnz": r.nnz}
        print("scan", model, c, out[f"{model}_{c}"], flush=True)
for c in FACTORS:
    print(f"scan factor {c}: IMBH-null total chi2 {out[f'imbh_{c}']['chi2'] - out[f'null_{c}']['chi2']:+.2f}", flush=True)
(G / ("lambda_kinds.json" if KINDS else "lambda_scan.json")).write_text(json.dumps(out, indent=1))
