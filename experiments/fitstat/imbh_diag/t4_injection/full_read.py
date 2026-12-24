#!/usr/bin/env python3
"""Doc 25, test R2-5: do the full covariances of Gaia, MUSE and RVS change D (R < 30") or the M/L preferred by all data?

The refits real (independent cells for the three sets) and fullreal (full covariance) of the same models, scored as in real_scan.
Usage: run_relinked.sh fullread
"""
import json

import numpy as np

import eta_groups as E
from real_scan import OUT, best, score

CORE = {("a5_lib17", 0): '40" core', ("a5_lib17", 1): '40" core', ("a5_lib17", 2): '40" core', ("a5_lib21", 1): "2e4", ("a5_lib21", 2): "3e4"}
FITS = {**CORE, ("a5_lib26", 0): "CMC, none", ("a5_lib22", 0): "CMC, none", ("a5_lib18", 0): "CMC, none"}


def main():
    hs, ml, total, hst = [], [], [], []
    for mode in ("real", "fullreal"):
        for lib, i in FITS:
            r = json.loads((OUT / f"{mode}_{lib}_{i}.json").read_text())
            (f,) = (OUT / f"resolve/{mode}_{lib}").glob(f"orblib_000_{i:03d}_*/hst_h.npy")
            hs.append(np.load(f))
            ml.append(float(f.parts[-2].split("_ml")[1]))
            total.append(r["solved"]["kinchi2"])
            hst.append(sum(r["decomp"]["hst_q"].values()))
    n, names = len(FITS), list(FITS.values())
    ml, total, hst = np.array(ml[:n]), np.array(total).reshape(2, n), np.array(hst).reshape(2, n)
    total, other = total - total[:, [1]], (total - hst) - (total - hst)[:, [1]]
    for fam in ('40" core', "CMC, none"):
        k = [i for i, x in enumerate(names) if x == fam]
        m = []
        for t in total:
            p = np.polyfit(ml[k] - 2.4, t[k], 2)
            m.append(2.4 - p[1] / (2 * p[0]))
        print(f"R2-5 {fam}: M/L of all data {m[0]:.3f} independent, {m[1]:.3f} full, change {m[1] - m[0]:+.3f}", flush=True)
    ll = score(*E.real_stars(E.star_table()[0])[:2], hs)
    worst = 0.0
    for centre in (0.0, -0.075):
        q = best(ll, centre)[0][:, 1].reshape(-1, 2, n)  # floor, statistic, model; F814W < 19.5
        d = q - q[:, :, [1]]
        for j, x in enumerate(names):
            c = d[:, 1, j] - d[:, 0, j]
            worst = max(worst, np.abs(c).max())
            print(f"R2-5 centre {centre} {x} M/L {ml[j]:.2f}: D minus the 40 arcsec core at 2.5, independent {d[0, 0, j]:+.1f} / {d[1, 0, j]:+.1f}, full {d[0, 1, j]:+.1f} / {d[1, 1, j]:+.1f}, change {c[0]:+.1f} / {c[1]:+.1f}; "
                  f"all data {total[0, j]:+.1f} -> {total[1, j]:+.1f}, without HST {other[0, j]:+.1f} -> {other[1, j]:+.1f}", flush=True)
        print(f"R2-5 centre {centre}: the core at 2.5 itself, full minus independent {(q[:, 1, 1] - q[:, 0, 1]).round(1).tolist()}", flush=True)
    print(f"R2-5 largest change of D {worst:.1f}", flush=True)


if __name__ == "__main__":
    main()
