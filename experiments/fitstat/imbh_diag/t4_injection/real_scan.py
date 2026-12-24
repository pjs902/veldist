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
from mass_scan import CUTS, DS, FLOORS, models

K, OUT = E.K, E.OUT


def score(obs, sharp, hs):
    """-2 ln L [floor, cut (cumulative), model, d] of the stars obs (x-East) at R < 30"."""
    from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

    st, members, mag, _, eta, lnm = E.star_table()
    cov = st["cov"] * np.array([[1, -1], [-1, 1]])
    with np.load(t4.PROD_PACK / "hst_veldist_pm_2dhist.npz") as z:
        core, half = np.flatnonzero(np.hypot(z["xbin"], z["ybin"]) < E.R_CORE), float(z["vxrange"])
    grid, e = setup_grid_2d((0.0, 0.0), (2 * half, 2 * half), (K, K)), np.linspace(-half, half, K + 1)
    ll, n = np.zeros((len(FLOORS), len(CUTS), len(hs), len(DS))), np.zeros(len(CUTS), int)
    for a in core:
        for g, (lo, cut) in enumerate(zip((-np.inf, *CUTS[:-1]), CUTS, strict=True)):
            i = members[a][(mag[members[a]] >= lo) & (mag[members[a]] < cut)]
            if not len(i):
                continue
            n[g] += len(i)
            m = precompute_design_matrix_2d(*obs[i].T, cov[i], grid).astype(float)
            m = m if sharp is None else np.maximum(m @ sharp, 0)
            for l, d in enumerate(DS):
                f = np.sort(E.factors(eta[i], lnm[i], d))
                w = sum(len(p) * np.kron(*[stretch(e, p.mean())] * 2) for p in np.array_split(f, min(8, len(f)))) / len(f)
                x = np.stack([w @ np.maximum(h[a], 0) for h in hs])
                x /= x.sum(1, keepdims=True)
                for k, c in enumerate(FLOORS):
                    ll[k, g, :, l] -= 2 * np.log(np.maximum(m @ ((1 - c) * x + c / K**2).T, 1e-300)).sum(0)
    print("stars per cut", np.cumsum(n), flush=True)
    return np.cumsum(ll, 1)


def check():
    from mock_scan import OLD

    st, members, _, r, eta, lnm = E.star_table()
    for t in asimov.PAIR:
        h = {m: x for m, x in models(t).items() if m < 1e3 or abs(m - 38649.4) < 1}
        for s in (0, 1):
            q = (score(E.mock_obs(f"G_{t}_s{s}", r, eta, lnm), None, list(h.values()))[0, 1] + (DS / ETA_SD) ** 2).min(-1)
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


def read():
    from enclosed import R, profile

    rows = []
    for f in sorted((OUT / "resolve").glob("real_a5_lib*/*/hst_h.npy")):
        lib, i = f.parts[-3].removeprefix("real_"), int(f.parts[-2].split("_")[2])
        out = json.loads((OUT / f"real_{lib}_{i}.json").read_text())  # only converged fits have one
        b, s, lum = profile(next((t4.HERE / lib / "part0/NGC5139_output/models").glob(f"orblib_000_{i:03d}/infil")))
        i20 = list(R).index(20)
        rows.append({"lib": lib, "row": i, "ml": float(f.parts[-2].split("_ml")[1]), "m_bh": b, "m20": b + s[i20] + lum[i20], "m100": b + s[-1] + lum[-1],
                     "all": out["solved"]["kinchi2"], "chi2": out["solved"]["chi2"], "hst_q": out["decomp"]["hst_q"], "h": np.load(f)})
    ll = score(*E.real_stars(E.star_table()[0])[:2], [x.pop("h") for x in rows]) + (DS / ETA_SD) ** 2
    from mock_scan import profile as lowest

    q, d = lowest(ll), DS[ll.argmin(-1)]
    for j, x in enumerate(rows):
        x["q"], x["d"] = q[:, :, j].tolist(), d[:, :, j].tolist()
    (OUT / "b16.json").write_text(json.dumps(rows, indent=1))
    low, best = q.min(-1), min(x["all"] for x in rows)
    for j, x in sorted(enumerate(rows), key=lambda y: (y[1]["lib"], y[1]["ml"], y[1]["m_bh"])):
        print(f"B16 real {x['lib']}:{x['row']} M_BH {x['m_bh']:.0f} M/L {x['ml']:.2f} inside 20 arcsec {x['m20']:.3g}, 100 {x['m100']:.4g}; all data {x['all'] - best:+.1f}; D "
              + "  ".join(f"<{cut} floor {c}: {q[k, g, j] - low[k, g]:.1f} (eta {d[k, g, j]:+.2f})" for g, cut in enumerate(CUTS) for k, c in enumerate(FLOORS)), flush=True)


if __name__ == "__main__":
    {"check": check, "terms": lambda: E.build("real"), "read": read}[sys.argv[1]]()
