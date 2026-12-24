#!/usr/bin/env python3
"""Doc 25, test R2-6: the observed stars with the density refitted to the HST counts (a5_lib33) against the old density, both with full covariance.

D as in real_scan. Usage: run_relinked.sh densityread [heavy [parts]]     heavy: R2-7, cores of 1.8e5 and 2.1e5 (a5_lib34) added;
parts: R2-8, CMC remnants (a5_lib35), new potential with old tracer (a5_lib36), old potential with new tracer (a5_lib37) added
"""
import json
import sys

import numpy as np

import eta_groups as E
import t4
from enclosed import R, profile
from mass_scan import CUTS
from real_scan import OUT, best, score

HEAVY = "heavy" in sys.argv[1:]
NEW = [("a5_lib33", i) for i in range(9)] + [("a5_lib34", i) for i in range(8) if HEAVY]
NEW += [("a5_lib35", 0), ("a5_lib35", 1), ("a5_lib35", 2), ("a5_lib36", 0), ("a5_lib37", 0)] if "parts" in sys.argv[1:] else []
OLD = [("a5_lib17", 0), ("a5_lib17", 1), ("a5_lib17", 2), ("a5_lib21", 1), ("a5_lib21", 2), ("a5_lib26", 0), ("a5_lib22", 0), ("a5_lib18", 0)]


def main():
    hs, x = [], []
    for lib, i in NEW + OLD:
        r = json.loads((OUT / f"fullreal_{lib}_{i}.json").read_text())["solved"]
        (f,) = (OUT / f"resolve/fullreal_{lib}").glob(f"orblib_000_{i:03d}_*/hst_h.npy")
        b, s, lum = profile(next((t4.HERE / lib / "part0/NGC5139_output/models").glob(f"orblib_000_{i:03d}/infil")))
        k = list(R).index(20)
        x.append((f"{lib}:{i}", float(f.parts[-2].split("_ml")[1]), b, b + s[k], lum[k], r["kinchi2"], r["chi2"]))
        hs.append(np.load(f))
    chi = np.array([y[5] for y in x])
    n = len(NEW)
    for name, idx in (("new, core 1.5e5", [0, 1, 2]), ("new, core 1.0e5", [3, 4, 5]), ("old, core 1.5e5", [n, n + 1, n + 2])):
        ml = np.array([x[i][1] for i in idx])
        p = np.polyfit(ml - 2.4, chi[idx], 2)
        print(f"R2-6 {name}: M/L {ml.tolist()}, all data {(chi[idx] - chi[:].min()).round(1).tolist()}, minimum at {2.4 - p[1] / (2 * p[0]):.3f}", flush=True)
    print(f"R2-6 lowest total chi2, new minus old: {chi[:n].min() - chi[n : n + 3].min():+.1f} (40 arcsec core), {chi[:n].min() - chi[n:].min():+.1f} (all old models)", flush=True)
    ll = score(*E.real_stars(E.star_table()[0])[:2], hs)
    for centre in (0.0, -0.075):
        q, d = best(ll, centre)
        for g, cut in enumerate(CUTS):
            v = q[:, g] - q[:, g].min(1, keepdims=True)
            for j, y in enumerate(x):
                print(f"R2-6 centre {centre} F814W < {cut} {'new' if j < n else 'old'} {y[0]} M/L {y[1]:.2f} M_BH {y[2]:.0f} inside 20 arcsec dark {y[3]:.3g} stars {y[4]:.3g}; all data {y[5] - chi.min():+.1f}; "
                      f"D {v[0, j]:.1f} / {v[1, j]:.1f} (eta {d[0, g, j]:+.2f})", flush=True)
            for name, base, m in (("new", 1, (6, 7)), ("old", n + 1, (n + 3, n + 4)), *((("1.8e5 at 2.3", 9, (13, 15)), ("1.8e5 at 2.4", 10, (14, 16))) if HEAVY else ())):
                print(f"R2-6 centre {centre} F814W < {cut} {name}: D(2e4) - D(0) and D(3e4) - D(0): " + ", ".join(f"{v[0, j] - v[0, base]:+.1f} / {v[1, j] - v[1, base]:+.1f}" for j in m), flush=True)


if __name__ == "__main__":
    main()
