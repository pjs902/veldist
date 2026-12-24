#!/usr/bin/env python3
"""Doc 25: D of any refitted models (mode fullreal) for the observed stars at R < 30", as in real_scan.

Usage: run_relinked.sh densityread LIB:ROW ...     0 = best model of the list; compare only models of one start grid and library size.
R2-6 to R2-8 were read with the version of commit 559cf92, which held fixed lists.
"""
import json
import sys

import numpy as np

import eta_groups as E
import t4
from enclosed import R, profile
from mass_scan import CUTS
from real_scan import OUT, best, score


def load(lib, i):
    """HST histograms, and (name, M/L, black hole, dark mass inside 20", misfit to all data)."""
    (f,) = (OUT / f"resolve/fullreal_{lib}").glob(f"orblib_000_{i:03d}_*/hst_h.npy")
    b, s, _ = profile(next((t4.HERE / lib / "part0/NGC5139_output/models").glob(f"orblib_000_{i:03d}/infil")))
    chi = json.loads((OUT / f"fullreal_{lib}_{i}.json").read_text())["solved"]["kinchi2"]
    return np.load(f), (f"{lib}:{i}", float(f.parts[-2].split("_ml")[1]), b, b + s[list(R).index(20)], chi)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    hs, x = zip(*(load(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[1:]))
    low = min(y[4] for y in x)
    ll = score(*E.real_stars(E.star_table()[0])[:2], hs)
    for centre in (0.0, -0.075):
        q, d = best(ll, centre)
        for g, cut in enumerate(CUTS):
            v = q[:, g] - q[:, g].min(1, keepdims=True)
            print(f"centre {centre} F814W < {cut}: model, M/L, M_BH, dark < 20 arcsec, all data, D (two floors), eta")
            for j, (name, ml, b, dark, chi) in enumerate(x):
                print(f"  {name:11s} {ml:.2f} {b:6.0f} {dark:8.0f} {chi - low:+7.1f} {v[0, j]:6.1f} {v[1, j]:6.1f} {d[0, g, j]:+.2f}", flush=True)


if __name__ == "__main__":
    main()
