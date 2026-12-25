#!/usr/bin/env python3
"""Doc 25, R3-2a: velocity scale s = observed / model width of the HST stars per ring, for refitted models.

plain       s^2 = sum(v^2 - error^2) / sum(f^2 m2): m2 = second moment about 0 of the model histogram. Cells hold mass, so sum(mass c^2) is
            too large by h^2 / 12 for a smooth density (Sheppard) and this is taken off. Printed also without that correction.
likelihood  s of the largest smooth-density likelihood of score.py.
statistic   s at the minimum of the quadratic form the fits use (eta_groups.Terms), and the exact likelihood of the same corrected stars.
Usage: run_relinked.sh trend LIB:ROW ... | trend check | trend statistic LIB:ROW ...
"""
import sys

import numpy as np
from scipy.interpolate import CubicSpline

import eta_groups as E
import t4
from score import K, load, log_density, ring_stars

RINGS = (0, 10, 30, 60, 100, 150, 200, 400)
S = np.linspace(0.94, 1.06, 7)


def plain(v, cov, f, ap, h, e):
    """(s, error, s without the cell correction) of one model; h [aperture, K, K] with sum 1."""
    c, w = (e[1:] + e[:-1]) / 2, e[1] - e[0]
    m2 = np.stack([h.sum(2) @ c**2, h.sum(1) @ c**2], 1)[ap]
    y = (v**2 - cov[:, [0, 1], [0, 1]]).sum(1)
    x = f**2 * (m2 - w**2 / 12).sum(1)
    q = y.sum() / x.sum()
    err = np.sqrt(((y - q * x) ** 2).sum()) / x.sum()
    return q**0.5, err / (2 * q**0.5), (y.sum() / (f**2 * m2.sum(1)).sum()) ** 0.5


def by_likelihood(v, cov, f, ap, h, e):
    y = np.zeros(len(S))
    for a in np.unique(ap):
        i = ap == a
        y += [log_density(v[i], cov[i], f[i] * s, h[a][None], e).sum() for s in S]
    a, b, _ = np.polyfit(S - 1, y, 2)
    assert a < 0, f"by_likelihood: expected concave log-likelihood parabola (a < 0), got a={a:.3e}"
    return 1 - b / (2 * a), (-2 * a) ** -0.5


def show(names):
    hs, info = zip(*map(load, names))
    hs = [np.maximum(x, 0).reshape(-1, K, K) for x in hs]
    hs = [x / np.maximum(x.sum((1, 2), keepdims=True), 1e-300) for x in hs]
    for raw in (True, False):
        for r0, r1 in zip(RINGS, RINGS[1:]):
            v, cov, ap, _, eta, lnm, e = ring_stars(raw, r0, r1, 18.5)
            ok = (np.abs(v) < e[-1]).all(1)
            v, cov, ap, eta, lnm = (x[ok] for x in (v, cov, ap, eta, lnm))
            f = E.factors(eta, lnm, 0.0)
            print(f"{'raw' if raw else 'corrected'} {r0}-{r1} arcsec: {len(v)} stars, rms error {cov[:, [0, 1], [0, 1]].mean() ** 0.5:.2f} km/s, mean factor {f.mean():.4f}")
            for n, y, h in zip(names, info, hs):
                a, b = plain(v, cov, f, ap, h, e), by_likelihood(v, cov, f, ap, h, e)
                print(f"  {n:12s} {y[0]:.2f} {y[1]:6.0f}: plain {100 * (a[0] - 1):+.2f} +- {100 * a[1]:.2f} %, no cell correction {100 * (a[2] - 1):+.2f}, likelihood {100 * (b[0] - 1):+.2f} +- {100 * b[1]:.2f}", flush=True)


def stretch(e, s):
    """[j, i]: share of cell i in cell j when velocities are multiplied by s (spline through the cumulative histogram)."""
    basis = CubicSpline(e, np.vstack([np.zeros(K), np.tril(np.ones((K, K)))]), bc_type="clamped")
    return np.diff(basis(np.clip(e / s, e[0], e[-1])), axis=0)


def statistic(names):
    T = E.Terms("real")
    with np.load(t4.PROD_PACK / "hst_veldist_pm_2dhist.npz") as z:
        r = np.hypot(z["xbin"], z["ybin"])
    w = [np.kron(x, x) for x in (stretch(T.e, s) for s in S)]
    for n in names:
        h = np.maximum(load(n)[0], 0).reshape(len(r), -1)
        h /= np.maximum(h.sum(1, keepdims=True), 1e-300)
        for r0, r1 in zip(RINGS, RINGS[1:]):
            q = np.zeros(len(S))
            for a in np.flatnonzero((r >= r0) & (r < r1)):
                if 0 in T.groups(a):  # F814W < 18.5
                    t, m = T.g[0], T.matrix(0, a, 0.0)
                    for k, x in enumerate(w):
                        hx = x @ h[a]
                        hx = hx / np.maximum(hx.sum(), 1e-300)
                        y = m @ hx - t["y"][a]
                        q[k] += y @ t["F"][a] @ y + 2 * t["g"][a] @ y
            a, b, _ = np.polyfit(S - 1, q, 2)
            assert a > 0, f"statistic: expected convex Q parabola (a > 0), got a={a:.3e}"
            v, cov, ap, _, eta, lnm, e = ring_stars(raw=False, r0=r0, r1=r1, cut=18.5)
            ok = (np.abs(v) < e[-1]).all(1)
            v, cov, ap, eta, lnm = (x[ok] for x in (v, cov, ap, eta, lnm))
            c = by_likelihood(v, cov, E.factors(eta, lnm, 0.0), ap, h.reshape(-1, K, K), e)
            print(f"{n:12s} {r0}-{r1}: statistic of the fits {-50 * b / a:+.2f} %, exact likelihood {100 * (c[0] - 1):+.2f} +- {100 * c[1]:.2f} %", flush=True)


def check():
    """Gaussian stars 2% wider than the model must give s = 1.02."""
    from scipy.special import ndtr

    e, rng, n = np.linspace(-82.8, 82.8, K + 1), np.random.default_rng(0), 200000
    for sig in (17.0, 11.0):
        p = np.diff(ndtr(e / sig))
        v = rng.normal(0, np.hypot(1.02 * sig, 1.5), (n, 2))
        cov, ap, h = np.tile(np.eye(2) * 1.5**2, (n, 1, 1)), np.zeros(n, int), np.outer(p, p)[None] / p.sum() ** 2
        a, b = plain(v, cov, np.ones(n), ap, h, e), by_likelihood(v, cov, np.ones(n), ap, h, e)
        print(f"check sigma {sig}: plain {a[0]:.4f} +- {a[1]:.4f} (no cell correction {a[2]:.4f}), likelihood {b[0]:.4f} +- {b[1]:.4f}, must be 1.02")
        assert abs(a[0] - 1.02) < 0.004 and abs(b[0] - 1.02) < 0.004


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else statistic(sys.argv[2:]) if sys.argv[1] == "statistic" else show(sys.argv[1:])
