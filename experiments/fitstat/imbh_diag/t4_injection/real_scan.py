#!/usr/bin/env python3
"""Doc 24, test B16: the observed HST stars at R < 30" scored with the exact likelihood of every model refitted by resolve_linked.py real.

As mock_scan.score: faint stars faster by eta_0 + d, d fitted with its prior; a flat share (FLOORS) of stray stars; -2 ln L, weights fixed at the refit.
Usage: run_relinked.sh realscan check | terms | read
  check  the scorer must repeat mock_scan.OLD on the four noisy mocks; frame and velocity range of the observed stars
  terms  builds the solver terms of the observed stars (needed once before resolve_linked.py real)
"""
import json
import sys

import numpy as np

import asimov
import eta_groups as E
import t4
from equip_scan import ETA_SD, stretch
from mass_scan import CUTS, FLOORS, models

K, OUT = E.K, E.OUT
DS = np.linspace(-0.30, 0.15, 10)  # step of mass_scan.DS, wider: heavy models of the observed stars reached -0.15


def score(obs, sharp, hs):
    """-2 ln L [floor, cut (cumulative), model, d] of the stars obs (x-East) at R < 30"."""
    from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

    st, members, mag, _, eta, lnm = E.star_table()
    cov = st["cov"] * np.array([[1, -1], [-1, 1]])
    with np.load(t4.PROD_PACK / "hst_veldist_pm_2dhist.npz") as z:
        core, half = np.flatnonzero(np.hypot(z["xbin"], z["ybin"]) < E.R_CORE), float(z["vxrange"])
    grid, e = setup_grid_2d((0.0, 0.0), (2 * half, 2 * half), (K, K)), np.linspace(-half, half, K + 1)
    ll, n = np.zeros((len(FLOORS), len(CUTS), len(hs), len(DS))), np.zeros(len(CUTS), int)
    n_bad = np.zeros(len(CUTS), int)
    for a in core:
        for g, (lo, cut) in enumerate(zip((-np.inf, *CUTS[:-1]), CUTS, strict=True)):
            i = members[a][(mag[members[a]] >= lo) & (mag[members[a]] < cut)]
            if not len(i):
                continue
            n[g] += len(i)
            m = precompute_design_matrix_2d(*obs[i].T, cov[i], grid).astype(float)
            ms, p = m if sharp is None else m @ sharp, []  # negative entries belong to the correction (row_test.py)
            for d in DS:
                f = np.sort(E.factors(eta[i], lnm[i], d))
                w = sum(len(p) * np.kron(*[stretch(e, p.mean())] * 2) for p in np.array_split(f, min(8, len(f)))) / len(f)
                x = np.stack([w @ np.maximum(h[a], 0) for h in hs])
                x /= x.sum(1, keepdims=True)
                p.append([[r @ ((1 - c) * x + c / K**2).T for c in FLOORS] for r in (m, ms)])
            p = np.array(p)  # d, plain or corrected row, floor, star, model
            bad = (p[:, 1] < 0.5 * p[:, 0]).any((0, 1, 3))  # the second-order correction fails for some model: plain row for this star in all models
            n_bad[g] += bad.sum()
            ll[:, g] -= 2 * np.log(np.maximum(np.where(bad[:, None], p[:, 0], p[:, 1]), 1e-300)).sum(2).transpose(1, 2, 0)
    print("stars per cut", np.cumsum(n), "with the plain row", np.cumsum(n_bad), flush=True)
    assert n_bad.sum() <= 0.01 * n.sum(), "slope correction fails for more than 1% of the stars"
    return np.cumsum(ll, 1)


def check():
    from mock_scan import OLD

    st, members, _, r, eta, lnm = E.star_table()
    for t in asimov.PAIR:
        h = {m: x for m, x in models(t).items() if m < 1e3 or abs(m - 38649.4) < 1}
        for s in (0, 1):
            ll = score(E.mock_obs(f"G_{t}_s{s}", r, eta, lnm), None, list(h.values()))[0, 1]
            q = (ll + (DS / ETA_SD) ** 2).min(-1)
            assert np.all((best(ll)[0] <= q + 1e-9) & (best(ll)[0] > q - 1)), "best() must add the prior once"
            print(f"check G_{t}_s{s}: Delta {q[1] - q[0]:+.2f}, must be {OLD[t][s]}", flush=True)
            assert abs(q[1] - q[0] - OLD[t][s]) < 0.1
    obs = E.real_stars(st)[0]
    with np.load(t4.PROD_PACK / "hst_veldist_pm_2dhist.npz") as z:
        half, h = float(z["vxrange"]), z["PM_lap_h0"].reshape(-1, K, K)
    c = (np.arange(K) + 0.5) * 2 * half / K - half
    n = np.array([len(i) for i in members])
    for j, ax in enumerate((2, 1)):
        a = np.array([obs[i, j].mean() for i in members])[n > 100]
        b = (h.sum(ax) @ c / h.sum((1, 2)))[n > 100]
        print(f"check component {j}: mean velocity of stars against the pack, slope {np.polyfit(b, a, 1)[0]:.3f}, correlation {np.corrcoef(a, b)[0, 1]:.4f}", flush=True)
        assert np.corrcoef(a, b)[0, 1] > 0.95
    print("check: observed stars outside the velocity grid, all and at R < 30 arcsec:", int((np.abs(obs) > half).any(1).sum()), int((np.abs(obs[r < 30]) > half).any(1).sum()), flush=True)
    print("=== REAL CHECK COMPLETE ===")


def best(ll, centre=0.0):
    """(-2 ln L + prior, d) at the best eta shift d; the prior is added here and nowhere else."""
    from mock_scan import profile

    ll = ll + ((DS - centre) ** 2 - DS**2) / ETA_SD**2  # profile adds the prior centred on 0
    return profile(ll, DS), DS[(ll + (DS / ETA_SD) ** 2).argmin(-1)]


# models of B16 (library, row); the lines hold one M/L per black hole mass, the cases several M/L of one potential
LINES = {"compact": [("a5_lib", 0), ("a5_lib", 1), *(("a5_lib8", i) for i in range(4))], "cored": [("a5_lib9", i) for i in range(6)],
         "60 arcsec + black hole, equal mass inside 100 arcsec": [("a5_lib15", 0), *(("a5_lib20", i) for i in range(3))],
         "40 arcsec + black hole, equal mass inside 100 arcsec": [("a5_lib17", 1), *(("a5_lib21", i) for i in range(3))],
         "second start grid: 40 arcsec + black hole": [("a5_lib24", i) for i in range(4)], "second start grid: null": [("a5_lib25", 0)],
         **{f"start grid {k}": [(f"a5_lib{k}", i) for i in range(3)] for k in range(27, 32)}}
CASES = {"null": [("a5_lib", 1), *(("a5_lib18", i) for i in range(3)), ("a5_lib22", 0), ("a5_lib26", 0)], "compact, 3.9e4": [("a5_lib", 0), *(("a5_lib19", i) for i in range(2)), *(("a5_lib23", i) for i in range(2))],
         "(i) CMC + 4.9e4": [*(("a5_lib13", i) for i in range(3)), ("a5_lib16", 0), ("a5_lib10", 2)], "(ii-a) 92 arcsec, 2.7e5": [("a5_lib11", 1), ("a5_lib11", 2), ("a5_lib14", 0)],
         "(ii-b) 60 arcsec, 4e5": [("a5_lib11", 3), ("a5_lib14", 1), ("a5_lib14", 2)], "(ii-c) 60 arcsec, 1.97e5": [("a5_lib14", 4), ("a5_lib14", 5), ("a5_lib15", 0), ("a5_lib15", 1)],
         "(ii-d) 40 arcsec, 1.5e5": [("a5_lib17", i) for i in range(3)]}


def chosen(ml, total):
    """Index of the lowest misfit to all data, and whether it lies inside the M/L range."""
    o = np.argsort(ml)
    k = int(np.argmin(np.asarray(total)[o]))
    return int(o[k]), 0 < k < len(o) - 1


def read():
    from enclosed import R, profile

    i20, rows, hs = list(R).index(20), {}, []
    for lib, i in dict.fromkeys(m for x in (*LINES.values(), *CASES.values()) for m in x):  # stops if a fit is missing or not converged
        out = json.loads((OUT / f"real_{lib}_{i}.json").read_text())
        (f,) = (OUT / f"resolve/real_{lib}").glob(f"orblib_000_{i:03d}_*/hst_h.npy")
        b, s, lum = profile(next((t4.HERE / lib / "part0/NGC5139_output/models").glob(f"orblib_000_{i:03d}/infil")))
        rows[lib, i] = {"model": f"{lib}:{i}", "ml": float(f.parts[-2].split("_ml")[1]), "m_bh": b, "m20": b + s[i20] + lum[i20], "m100": b + s[-1] + lum[-1],
                        "all": out["solved"]["kinchi2"], "chi2": out["solved"]["chi2"], "hst_q": out["decomp"]["hst_q"]}
        hs.append(np.load(f))
    ll = score(*E.real_stars(E.star_table()[0])[:2], hs)
    assert len(hs) == len(rows)
    for centre in (0.0, -0.075):  # 0 as registered; -0.075 from the measured inner eta (doc 25, R1-8): a different verdict means undecided
        print(f"B16 ===== prior on the eta shift centred on {centre} =====", flush=True)
        verdicts(rows, *best(ll, centre))
        (OUT / f"b16{'' if centre == 0 else '_centre'}.json").write_text(json.dumps([{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in x.items()} for x in rows.values()], indent=1))


def verdicts(rows, q, d):
    for j, x in enumerate(rows.values()):
        x["q"], x["d"] = q[:, :, j], d[:, :, j]
    pick = {n: chosen([rows[m]["ml"] for m in c], [rows[m]["all"] for m in c]) for n, c in CASES.items()}
    # reference: both lines and every case at its M/L; models at an M/L that all data exclude do not count
    low = np.min([rows[m]["q"] for x in LINES.values() for m in x] + [rows[c[pick[n][0]]]["q"] for n, c in CASES.items()], 0)
    top = min(x["all"] for x in rows.values())
    for n, c in {**LINES, **CASES}.items():
        for k, m in enumerate(c):
            x = rows[m]
            mark = f" <- M/L of all data, bracketed {pick[n][1]}" if n in pick and k == pick[n][0] else ""
            print(f"B16 {n} {x['model']} M_BH {x['m_bh']:.0f} M/L {x['ml']:.2f} inside 20 arcsec {x['m20']:.3g}, 100 {x['m100']:.4g}; all data {x['all'] - top:+.1f}; D "
                  + "  ".join(f"<{cut} floor {fl}: {x['q'][a, g] - low[a, g]:.1f} (eta {x['d'][a, g]:+.2f})" for g, cut in enumerate(CUTS) for a, fl in enumerate(FLOORS)) + mark, flush=True)
        if n in CASES:
            D = [float((rows[m]["q"][:, 1] - low[:, 1]).max()) for m in c]
            print(f"B16 VERDICT {n}: D (< 19.5, worst floor) {D[pick[n][0]]:.1f} at the M/L of all data, {min(D):.1f} at the M/L of the core", flush=True)
    print(f"B16 reference against the lowest of all models: {(low - q.min(-1)).round(1).tolist()}", flush=True)


if __name__ == "__main__":
    assert chosen([2.6, 2.4, 2.5], [5, 4, 1]) == (2, True) and chosen([2.4, 2.5], [1, 2]) == (0, False)
    {"check": check, "terms": lambda: E.build("real"), "read": read}[sys.argv[1]]()
