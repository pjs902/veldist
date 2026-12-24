#!/usr/bin/env python3
"""Doc 25, test R1-6: does the lowest misfit to all data return the right M/L? Noise-free truths fitted by run_ml.sh.

M/L from the parabola through the three lowest kinchi2; D as in mass_scan (exact likelihood, R < 30", eta fitted), relative to the lowest of the fits,
interpolated by a parabola in M/L. Usage: run_relinked.sh mlcheck
"""
import json

import numpy as np

from equip_scan import ETA_SD
from mass_scan import CUTS, DS, FLOORS, misfit
from resolve_linked import OUT

FITS = {"flat": [("a5_lib11", 1), ("a5_lib14", 0), ("a5_lib11", 2)], "null": [("a5_lib14", 3), ("a5_lib14", 4), ("a5_lib15", 0), ("a5_lib14", 5)]}
TRUE = {"flat": 2.45, "null": 2.447}


def main():
    for t, fits in FITS.items():
        ml, chi, h = [], [], {}
        for lib, i in fits:
            (f,) = (OUT / f"resolve/asiown_A_{t}_prod_{lib}").glob(f"orblib_000_{i:03d}_ml*/hst_h.npy")
            ml.append(float(f.parts[-2].split("_ml")[1]))
            h[ml[-1]] = np.maximum(np.load(f), 0)
            chi.append(json.loads((OUT / f"asiown_A_{t}_prod_{lib}_{i}.json").read_text())["solved"]["kinchi2"])
        ml, chi = np.array(ml), np.array(chi)
        k = np.sort(np.argsort(chi)[:3])
        p = np.polyfit(ml[k] - 2.45, chi[k], 2)
        best = 2.45 - p[1] / (2 * p[0])
        print(f"R1-6 {t}: M/L {ml.tolist()}, all data {(chi - chi.min()).round(1).tolist()} (lowest {chi.min():.1f}); minimum at {best:.3f}, true {TRUE[t]}, error {best - TRUE[t]:+.3f}, bracketed {ml.min() < best < ml.max()}", flush=True)
        q = (misfit(t, h) + (DS / ETA_SD) ** 2).min(-1)
        for g, cut in enumerate(CUTS):
            for a, c in enumerate(FLOORS):
                y = q[a, g]
                fit = np.polyfit(ml[k] - 2.45, y[k], 2)
                at = [np.polyval(fit, x - 2.45) for x in (best, TRUE[t])]
                print(f"R1-6 {t} F814W < {cut} floor {c}: D {y.round(1).tolist()}; at the M/L of all data {at[0]:.1f}, at the true one {at[1]:.1f}, change {at[0] - at[1]:+.1f}", flush=True)


if __name__ == "__main__":
    main()
