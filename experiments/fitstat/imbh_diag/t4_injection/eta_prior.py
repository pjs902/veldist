#!/usr/bin/env python3
"""Doc 25, test R1-8: does a prior centred on the measured inner eta repair the coverage of Delta < 4?

New star samples as in mock_scan (B8b), with the injected shift of eta varied. Usage: run_relinked.sh etaprior (blocks, then the readout)
       eta_prior.py BLOCK | read
"""
import sys

import numpy as np
from scipy.interpolate import CubicSpline

import asimov
import mock_scan as M

SHIFTS, CENTRES = (0.0, -0.05, -0.10), (0.0, -0.075)
M.PATH = 0  # only new samples


def path(t, block, d):
    return M.OUT / f"etaprior_{t}_{block}_{d:+.2f}.npz"


def read():
    for d in SHIFTS:
        for t in asimov.PAIR:
            z = [np.load(path(t, b, d)) for b in range(M.BLOCKS)]
            m, ll = z[0]["m"], np.concatenate([x["ll"][:, -M.PER :] for x in z], 1)
            j0, j1 = (int(np.argmin(np.abs(m - x))) for x in (165.0, 38649.4))
            true, fine = j1 if t == "imbh" else j0, np.linspace(m[0], m[-1], 400)
            for c0 in CENTRES:
                for k, c in enumerate(M.FLOORS):
                    for g, cut in enumerate(M.CUTS):
                        q = M.profile(ll[k, :, g] + ((M.DS - c0) ** 2 - M.DS**2) / M.ETA_SD**2)  # profile adds the prior centred on 0
                        y = CubicSpline(m, q, axis=1)(fine)
                        rise, best = q[:, true] - np.minimum(y.min(1), q.min(1)), fine[y.argmin(1)]
                        print(f"R1-8 injected {d:+.2f} prior centre {c0:+.3f} {t} F814W < {cut} floor {c}: Delta < 4 covers {np.mean(rise < 4):.3f}, < 5 {np.mean(rise < 5):.3f}; 95.4% at {np.percentile(rise, 95.4):.1f}; "
                              f"best mass 16/50/84% {np.percentile(best, [16, 50, 84]).round(-2)}; mean Delta (black hole - none) {(q[:, j1] - q[:, j0]).mean():+.1f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "read":
        read()
    else:
        for d in SHIFTS:
            M.D_TRUE = d
            for t in asimov.PAIR:
                ll, m = M.score(t, int(sys.argv[1]))
                np.savez(path(t, int(sys.argv[1]), d), ll=ll, m=m)
                print(f"block {sys.argv[1]} {t} {d:+.2f} done", flush=True)
