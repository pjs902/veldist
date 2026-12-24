#!/usr/bin/env python3
"""Doc 24, test B8: is the midpoint offset of the four noisy mocks star noise, and do the B7 mass ranges cover the truth?

New star samples at HST R < 30" (velocities drawn from the truth histograms, faint stars sped up as in eta_groups, a fraction = floor of the stars
replaced by flat stray stars as the likelihood assumes, errors added), scored with the exact likelihood of the six masses of B7, weights fixed. No fits. The four old samples are scored as well and must repeat eta_groups.exact.
Usage: run_relinked.sh mockscan   all blocks, then the readout
       run_relinked.sh mockread read | refit   (readout again | B10, after run_a8.sh eta)
       mock_scan.py BLOCK | read | refit
"""
import sys

import numpy as np

import asimov
import t4
from equip_scan import ETA_SD, stretch
from eta_groups import D_TRUE, K, OUT, R_CORE, factors, star_table
from mass_scan import CUTS, DS, FLOORS, models

BLOCKS, PATH, PER = 8, 25, 125  # per truth: BLOCKS * PATH samples drawn as in t4.draw, BLOCKS * PER drawn here
OLD = {"imbh": (-8.8, -6.9), "null": (28.4, 45.4)}  # eta_groups.exact, F814W < 19.5, floor 1e-4


def draw_as_t4(t, seed, st, members, e):
    """True velocities and errors of all stars as in t4.draw (x-West frame)."""
    rng = np.random.default_rng([seed, t4.TRUTH[t]])
    h = np.load(t4.HERE / f"truth/truth_{t}.npz")["h_hst_pm"].reshape(-1, K, K)[:, :, ::-1]
    true = np.full((len(st["x"]), 2), np.nan)
    for a, idx in enumerate(members):
        if len(idx):
            true[idx] = t4._draw_cells(rng, h[a], len(idx), [e, e])
    return true, np.einsum("nij,nj->ni", np.linalg.cholesky(st["cov"]), rng.standard_normal(true.shape))


def score(t, block, h=None):
    """-2 ln L [floor, sample, cut (cumulative), model, d] and the masses; samples: two old ones (block 0), PATH, PER. With h {name: histograms}: old ones only."""
    from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

    h_given = h is not None
    st, members, mag, r, eta, lnm = star_table()
    cov = st["cov"] * np.array([[1, -1], [-1, 1]])
    with np.load(asimov.OUT / f"packs/A_{t}_prod/hst_veldist_pm_2dhist.npz") as z:
        core, half = np.flatnonzero(np.hypot(z["xbin"], z["ybin"]) < R_CORE), float(z["vxrange"])
    grid, e = setup_grid_2d((0.0, 0.0), (2 * half, 2 * half), (K, K)), np.linspace(-half, half, K + 1)
    truth, h = np.load(t4.HERE / f"truth/truth_{t}.npz")["h_hst_pm"], h or models(t)
    old, path, per = [], *((0, 0) if h_given else (PATH, PER))
    for s in (0, 1) if block == 0 else ():
        with np.load(t4.vdir(t, s) / "mock_stars.npz") as z:
            old.append((z["hst_true"], z["hst_obs"] - z["hst_true"]))
    n_old = len(old)
    if n_old:
        v, u = draw_as_t4(t, 0, st, members, e)
        print(f"B8 check {t}: t4.draw repeats old sample 0: {np.array_equal(v, old[0][0])}, errors {np.allclose(u, old[0][1])}", flush=True)
    old += [draw_as_t4(t, 1000 + PATH * block + s, st, members, e) for s in range(path)]
    ll = np.zeros((len(FLOORS), len(old) + per, len(CUTS), len(h), len(DS)))
    lo = (-np.inf, *CUTS[:-1])
    for a in core:
        for g, cut in enumerate(CUTS):
            i = members[a][(mag[members[a]] >= lo[g]) & (mag[members[a]] < cut)]
            n = len(i)
            if not n:
                continue
            f = factors(eta[i], lnm[i], np.where(r[i] < R_CORE, D_TRUE, 0.0))[:, None]
            rng = np.random.default_rng([8, len(t), t == "imbh", block, a, g])
            new = [(v[i] * f * [1, -1], u[i] * [1, -1]) for v, u in old]
            chol = np.linalg.cholesky(cov[i])
            for _ in range(per):
                new.append((t4._draw_cells(rng, truth[a].reshape(K, K), n, [e, e]) * f, np.einsum("nij,nj->ni", chol, rng.standard_normal((n, 2)))))
            v, u = (np.stack(x) for x in zip(*new, strict=True))  # sample, star, component
            pick, flat = rng.uniform(size=v.shape[:2]), rng.uniform(-half, half, v.shape)
            pick[:n_old] = 1.0
            ms = [precompute_design_matrix_2d(*(np.where(pick[..., None] < c, flat, v) + u).reshape(-1, 2).T, np.tile(cov[i], (len(v), 1, 1)), grid) for c in FLOORS]
            for l, d in enumerate(DS):
                fs = np.sort(factors(eta[i], lnm[i], d))
                w = sum(len(p) * np.kron(*[stretch(e, p.mean())] * 2) for p in np.array_split(fs, min(8, n))) / n
                x = np.stack([w @ y[a] for y in h.values()])
                x /= x.sum(1, keepdims=True)
                for k, c in enumerate(FLOORS):
                    p = ms[k] @ ((1 - c) * x + c / K**2).T
                    ll[k, :, g, :, l] -= 2 * np.log(np.maximum(p, 1e-300)).reshape(len(v), n, -1).sum(1)
    return np.cumsum(ll, 2), np.array(list(h))


def profile(ll, ds=DS):
    """Minimum over d with the prior, parabola through the three lowest points."""
    q = ll + (ds / ETA_SD) ** 2
    i = np.clip(q.argmin(-1), 1, len(ds) - 2)[..., None]
    a, b, c = (np.take_along_axis(q, i + s, -1)[..., 0] for s in (-1, 0, 1))
    u = np.clip((a - c) / (2 * (a - 2 * b + c)), -1, 1)
    return b + u * (c - a) / 2 + u**2 * (a - 2 * b + c) / 2


def readout():
    import json

    from scipy.interpolate import CubicSpline

    b7, mean = json.loads((OUT / "b7.json").read_text()), {}
    for t in asimov.PAIR:
        z = [np.load(OUT / f"mockscan_{t}_{b}.npz") for b in range(BLOCKS)]
        ll = np.concatenate([z[0]["ll"][:, :2], *(x["ll"][:, -PER:] for x in z)], 1)
        path, m = np.concatenate([x["ll"][:, -PER - PATH : -PER] for x in z], 1), z[0]["m"]
        j0, j1 = int(np.argmin(np.abs(m - 165.0))), int(np.argmin(np.abs(m - 38649.4)))
        true, fine = j1 if t == "imbh" else j0, np.linspace(m[0], m[-1], 400)
        raw = (ll[0, :2, 1] + (DS / ETA_SD) ** 2).min(-1)
        got = raw[:, j1] - raw[:, j0]
        print(f"B8 check {t}: old samples {got.round(1)}, must be {OLD[t]}: {'ok' if np.allclose(got, OLD[t], atol=0.1) else 'FAILED'}", flush=True)
        for k, c in enumerate(FLOORS):
            for g, cut in enumerate(CUTS):
                q = profile(ll[k, :, g])
                delta, exp = q[:, j1] - q[:, j0], b7[f"{t} {cut} {c}"]["D"]
                y = CubicSpline(m, q, axis=1)(fine)
                rise, best = q[:, true] - np.minimum(y.min(1), q.min(1)), fine[y.argmin(1)]
                new = slice(2, None)
                p = profile(path[k, :, g])
                p = p[:, j1] - p[:, j0]
                print(f"B8 path {t} F814W < {cut} floor {c}: Delta drawn as in t4 {p.mean():+.1f} +- {p.std() / np.sqrt(len(p)):.1f}, scatter {p.std():.1f}", flush=True)
                mean[t, cut, c] = (delta[new].mean(), delta[new].std() / np.sqrt(len(delta) - 2), exp[j1] - exp[j0])
                print(f"B8 {t} F814W < {cut} floor {c}: Delta mean {mean[t, cut, c][0]:+.1f} +- {mean[t, cut, c][1]:.1f}, expected {mean[t, cut, c][2]:+.1f}, scatter {delta[new].std():.1f}; "
                      f"truth inside Delta < 4: {np.mean(rise[new] < 4):.3f}, < 9: {np.mean(rise[new] < 9):.3f}; best mass 16/50/84% {np.percentile(best[new], [16, 50, 84]).round(-2)}; "
                      f"rise of the true mass 68/95.4/99.7% {np.percentile(rise[new], [68.3, 95.4, 99.7]).round(2)}; rejected at Delta > 4 / 9: zero {np.mean(q[new, j0] - y.min(1)[new] > 4):.3f} / {np.mean(q[new, j0] - y.min(1)[new] > 9):.3f}, "
                      f"2.7e4 {np.mean(q[new, 2] - y.min(1)[new] > 4):.3f} / {np.mean(q[new, 2] - y.min(1)[new] > 9):.3f}; old samples Delta {delta[:2].round(1)}, best {best[:2].round(-2)}, share of new below {[round(float(np.mean(delta[new] < x)), 3) for x in delta[:2]]}", flush=True)
    for cut in CUTS:
        for c in FLOORS:
            i, n = mean["imbh", cut, c], mean["null", cut, c]
            print(f"B8 midpoint F814W < {cut} floor {c}: {(i[0] + n[0]) / 2:+.2f} +- {np.hypot(i[1], n[1]) / 2:.2f}, noise-free {(i[2] + n[2]) / 2:+.2f}", flush=True)


def refit_shift():
    """Test B10: exact Delta of the same old samples with refitted weights (etaownB) minus that with the weights fixed at the truths (asiownB)."""
    from astropy.table import Table

    res = []
    for t in asimov.PAIR:
        fixed = profile(score(t, 0, {m: x for m, x in models(t).items() if m < 1e3 or abs(m - 38649.4) < 1})[0])  # floor, sample, cut, model (null, IMBH)
        for s in (0, 1):
            h = {float(Table.read(f.parent / "NGC5139_output/all_models.ecsv")["m-bh"][0]): np.maximum(np.load(f), 0) for f in (OUT / f"resolve/etaownB_G_{t}_s{s}").glob("*/hst_h.npy")}
            assert len(h) == fixed.shape[-1] == 2, (list(h), fixed.shape)
            new = profile(score(t, 0, dict(sorted(h.items())))[0])[:, s]
            res.append((new, fixed[:, s]))
            d = [x[..., 1] - x[..., 0] for x in res[-1]]
            print(f"B10 G_{t}_s{s}: Delta [floor][cut] refitted {d[0].round(1).tolist()}, weights fixed {d[1].round(1).tolist()}; -2 ln L gained by the refit, null {(res[-1][1] - new)[..., 0].round(1).tolist()}, IMBH {(res[-1][1] - new)[..., 1].round(1).tolist()}", flush=True)
    new, old = (np.array([r[j][..., 1] - r[j][..., 0] for r in res]) for j in (0, 1))
    for k, c in enumerate(FLOORS):
        for g, cut in enumerate(CUTS):
            x = (new - old)[:, k, g]
            print(f"B10 F814W < {cut} floor {c}: shift {x.round(1)}, mean {x.mean():+.1f} +- {x.std(ddof=1) / 2:.1f}; half separation refitted {(new[2:, k, g].mean() - new[:2, k, g].mean()) / 2:.1f}, fixed {(old[2:, k, g].mean() - old[:2, k, g].mean()) / 2:.1f}", flush=True)


if __name__ == "__main__":
    x = np.linspace(-0.15, 0.15, 7)
    assert np.isclose(profile(3 * (x - 0.02) ** 2 / 0.05**2 - (x / ETA_SD) ** 2), 0)
    if sys.argv[1] == "read":
        readout()
    elif sys.argv[1] == "refit":
        refit_shift()
    else:
        for t in asimov.PAIR:
            ll, m = score(t, int(sys.argv[1]))
            np.savez(OUT / f"mockscan_{t}_{sys.argv[1]}.npz", ll=ll, m=m)
            print(f"block {sys.argv[1]} {t} done", flush=True)
