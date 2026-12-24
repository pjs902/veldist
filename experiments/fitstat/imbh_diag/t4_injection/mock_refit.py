#!/usr/bin/env python3
"""Doc 25, R3-6: what D does a known truth give after refits? HST stars drawn from a refitted model of another start grid, refitted with HST alone.

truth  n: a5_lib39:0 (CMC shape, no black hole), b: a5_lib44:2 (3e4, 80" core); both second start grid. Fitted with a5_lib35:1 and a5_lib41:6.
draw   true velocities from the density smooth inside the cells, faint stars faster by eta_0 + D_TRUE at R < 30"; "fit" adds the listed errors
       of the corrected motions, the scorer adds those of the raw motions.
Usage: mock_refit.py draw n03 | terms n03 | drop n03 (removes the 6 GB of terms of this mock) | read n00 n01 ... b00 ...
"""
import sys

import numpy as np
from scipy.interpolate import CubicSpline

import eta_groups as E
from score import CENTRES, CUTS, K, d_table, load, ring_stars, star_lnl

TRUTH = {"n": "a5_lib39:0", "b": "a5_lib44:2"}
FITTED = ("a5_lib35:1", "a5_lib41:6")
D_TRUE, SUB = -0.10, 6


def rng(tag, use):
    return np.random.default_rng([use, ord(tag[0]), int(tag[1:])])


def draw(tag):
    st, members, _, r, eta, lnm = E.star_table()
    e = ring_stars()[-1]
    fine = np.linspace(e[0], e[-1], SUB * K + 1)
    basis = CubicSpline(e, np.vstack([np.zeros(K), np.tril(np.ones((K, K)))]), bc_type="clamped")
    b = np.diff(basis(fine), axis=0)  # [fine cell, cell]
    h, g, v = np.maximum(load(TRUTH[tag[0]])[0], 0).reshape(-1, K, K), rng(tag, 1), np.zeros((len(r), 2))
    for a, i in enumerate(members):
        if len(i):
            p = np.maximum(b @ h[a] @ b.T, 0).ravel()
            j = np.stack(np.unravel_index(g.choice(len(p), len(i), p=p / p.sum()), (SUB * K,) * 2), 1)
            v[i] = fine[j] + g.random((len(i), 2)) * (fine[1] - fine[0])
    v *= E.factors(eta, lnm, np.where(r < E.R_CORE, D_TRUE, 0.0))[:, None]
    L = np.linalg.cholesky(st["cov"] * [[1, -1], [-1, 1]])
    np.savez(E.OUT / f"mock_{tag}.npz", true=v, fit=v + np.einsum("sij,sj->si", L, g.standard_normal(v.shape)))
    print(f"mock {tag}: {len(v)} stars drawn, rms {v.std(0)}", flush=True)


def read(tags):
    res = {}
    for tag in tags:
        true = np.load(E.OUT / f"mock_{tag}.npz")["true"]
        v, cov, *rest = ring_stars(velocity=true)
        v = v + np.einsum("sij,sj->si", np.linalg.cholesky(cov), rng(tag, 2).standard_normal(v.shape))
        lnl = star_lnl((v, cov, *rest), [load(f"{m}@mock_{tag}real")[0] for m in FITTED])
        res[tag] = [d_table(lnl, rest[1] < cut, c, 2)[0][1] for cut in CUTS for c in CENTRES]
        print(f"mock {tag}: D(3e4) " + "  ".join(f"{x:+.1f}" for x in res[tag]), flush=True)
    for t in TRUTH:
        x = np.array([y for k, y in res.items() if k[0] == t])
        if len(x) > 1:
            print(f"truth {t} ({TRUTH[t]}), {len(x)} mocks: mean " + "  ".join(f"{a:+.1f}" for a in x.mean(0)) + "  scatter " + "  ".join(f"{a:.1f}" for a in x.std(0, ddof=1)), flush=True)


if __name__ == "__main__":
    what, tags = sys.argv[1], sys.argv[2:]
    if what == "drop":
        for g in range(len(E.GROUPS)):
            (E.OUT / f"eta_terms_mock_{tags[0]}_{g}.npz").unlink()
    else:
        {"draw": lambda t: draw(t[0]), "terms": lambda t: E.build(f"mock_{t[0]}"), "read": read}[what](tags)
