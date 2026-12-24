#!/usr/bin/env python3
"""Doc 25, test R1-5: does the lean against a black hole at HST R > 30" come from the quadratic form of the likelihood?

The eight etaownB refits (four noisy mocks, own masses), stars at R > 30", F814W < 18.5 as in the refits: exact likelihood, weights fixed, extra speed of
faint stars as assumed in the refits, beside the quadratic value stored by the refits. Delta = black hole minus none.
Usage: run_relinked.sh outerlean
"""
import json

import numpy as np
from astropy.table import Table

import asimov
import eta_groups as E
import t4
from equip_scan import stretch

K, FLOORS, RINGS = E.K, (1e-4, 3e-3), (30, 100, 300, 1e9)


def main():
    from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

    st, members, mag, r, eta, lnm = E.star_table()
    cov = st["cov"] * np.array([[1, -1], [-1, 1]])
    with np.load(t4.PROD_PACK / "hst_veldist_pm_2dhist.npz") as z:
        ra, half = np.hypot(z["xbin"], z["ybin"]), float(z["vxrange"])
    grid, e = setup_grid_2d((0.0, 0.0), (2 * half, 2 * half), (K, K)), np.linspace(-half, half, K + 1)
    tot = {}
    for t in asimov.PAIR:
        for s in (0, 1):
            by_mass = {"imbh" if float(Table.read(f.parent / "NGC5139_output/all_models.ecsv")["m-bh"][0]) > 1e3 else "null": np.maximum(np.load(f), 0)
                       for f in (E.OUT / f"resolve/etaownB_G_{t}_s{s}").glob("*/hst_h.npy")}
            assert len(by_mass) == 2, (t, s)
            obs, h, q = E.mock_obs(f"G_{t}_s{s}", r, eta, lnm), [], []
            for m in ("imbh", "null"):
                h.append(by_mass[m])
                d = json.loads((E.OUT / f"etaownB_G_{t}_s{s}_{m}.json").read_text())["decomp"]["hst_q"]
                q.append([d["30-100"], d["100-300"], d[">300"]])
            ll, n = np.zeros((len(FLOORS), 2, len(RINGS) - 1)), 0
            for a in np.flatnonzero(ra >= E.R_CORE):
                i = members[a][mag[members[a]] < 18.5]
                i = i[(np.abs(obs[i]) < half).all(1)]
                if not len(i):
                    continue
                n += len(i)
                f = np.sort(E.factors(eta[i], lnm[i], 0.0))
                w = sum(len(p) * np.kron(*[stretch(e, p.mean())] * 2) for p in np.array_split(f, min(8, len(f)))) / len(f)
                x = np.stack([w @ y[a] for y in h])
                x /= x.sum(1, keepdims=True)
                m = precompute_design_matrix_2d(*obs[i].T, cov[i], grid).astype(float)
                for k, c in enumerate(FLOORS):
                    ll[k, :, np.searchsorted(RINGS, ra[a], "right") - 1] -= 2 * np.log(np.maximum(m @ ((1 - c) * x + c / K**2).T, 1e-300)).sum(0)
            D, Q = ll[:, 0] - ll[:, 1], np.subtract(*np.array(q))
            tot[t, s] = (*D.sum(1), Q.sum())
            print(f"R1-5 G_{t}_s{s}: stars {n}; rings 30-100-300 arcsec: exact {D[0].round(1)} (floor 3e-3: {D[1].round(1)}), quadratic {Q.round(1)}; sum exact {D[0].sum():+.1f} ({D[1].sum():+.1f}), quadratic {Q.sum():+.1f}", flush=True)
    m = np.mean(list(tot.values()), 0)
    print(f"R1-5 midpoint: exact {m[0]:+.1f} (floor 3e-3 {m[1]:+.1f}), quadratic {m[2]:+.1f}")


if __name__ == "__main__":
    main()
