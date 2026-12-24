#!/usr/bin/env python3
"""Doc 25, test R1-9: does the density of all stars, used for the bright ones, hide part of the central mass?

Noise-free truth brimbh (off_line.py): potential of the imbh model, tracer = density of the stars at F814W < 18.5. Fitted with the old density
(mode asi) along the line of black hole masses; the control is the same potential with the old density as truth (asiownB / asiownH fits).
D as in mass_scan (exact likelihood, R < 30", eta fitted). Usage: run_relinked.sh brighttruth [low]
low: the line at M/L 2.3, near the value that all data prefer with the wrong density.
"""
import json
import sys

import numpy as np
from scipy.interpolate import CubicSpline

import t4
from enclosed import R, profile
from equip_scan import ETA_SD
from mass_scan import CUTS, DS, FLOORS, misfit, models
from resolve_linked import OUT

LINE = [("a5_lib32", i) for i in range(5)] if sys.argv[1:] == ["low"] else [("a5_lib", 1), *(("a5_lib8", i) for i in range(4)), ("a5_lib", 0)]
ML = [("a5_lib23", 1), ("a5_lib19", 0), ("a5_lib", 0), ("a5_lib19", 1)]  # the true masses at other M/L
ML = [("a5_lib32", 5), ("a5_lib32", 3), ("a5_lib23", 0), *ML] if sys.argv[1:] == ["low"] else ML
FITS = list(dict.fromkeys(LINE + ML))


def main():
    h, chi, mass, ml = {}, {}, {}, {}
    for lib, i in FITS:
        (f,) = (OUT / f"resolve/asi_A_brimbh_prod_{lib}").glob(f"orblib_000_{i:03d}_ml*/hst_h.npy")
        chi[lib, i] = json.loads((OUT / f"asi_A_brimbh_prod_{lib}_{i}.json").read_text())["solved"]["kinchi2"]
        h[lib, i], ml[lib, i] = np.maximum(np.load(f), 0), float(f.parts[-2].split("_ml")[1])
        bh, dark, _ = profile(t4.HERE / lib / f"part0/NGC5139_output/models/orblib_000_{i:03d}/infil")
        mass[lib, i] = bh, bh + dark[list(R).index(20)]
    line = sorted(LINE, key=lambda k: mass[k][0])
    m, dark = np.array([mass[k] for k in line]).T
    assert np.all(np.diff(dark) > 0), dark
    own = models("imbh")
    mo = np.array(list(own))
    old = {round(profile(p)[0]): sum(profile(p)[i] if i == 0 else profile(p)[1][list(R).index(20)] for i in (0, 1))
           for lib in ("a5_lib", "a5_lib8") for p in (t4.HERE / lib / "part0/NGC5139_output/models").glob("*/infil")}
    do = np.array([old[round(x)] for x in mo])
    true = do[np.abs(mo - 38649).argmin()]
    x, y = np.array([ml[k] for k in ML]), np.array([chi[k] for k in ML])
    k = np.sort(np.argsort(y)[:3])
    p = np.polyfit(x[k] - 2.5, y[k], 2)
    best = 2.5 - p[1] / (2 * p[0])
    print(f"R1-9 all data at the true masses: M/L {x.tolist()}, chi2 {(y - y.min()).round(1).tolist()}, minimum {best:.3f}, true 2.52, bracketed {x.min() < best < x.max()}", flush=True)
    print("R1-9 all data along the line " + "  ".join(f"{a / 1e4:.2f}e4: {chi[k] - min(chi[q] for q in line):.1f}" for a, k in zip(m, line, strict=True)), flush=True)
    got = {}
    kl = {"old density": (misfit("brimbh", {a: h[k] for a, k in zip(m, line, strict=True)}), m, dark), "control": (misfit("imbh", own), mo, do)}
    kml = (misfit("brimbh", {ml[k]: h[k] for k in ML}) + (DS / ETA_SD) ** 2).min(-1)
    for g, cut in enumerate(CUTS):
        for c, floor in enumerate(FLOORS):
            for name, (v, m, dark) in kl.items():
                fine = np.linspace(m[0], m[-1], 4000)
                q = (v[c, g] + (DS / ETA_SD) ** 2).min(1)
                s = CubicSpline(m, q)(fine)
                ok, lost = fine[s - s.min() < 5], s[np.abs(fine - 38649).argmin()] - s.min()
                e = np.interp([fine[s.argmin()], ok[0], ok[-1]], m, dark)
                got[name] = e[0]
                print(f"R1-9 {name} F814W < {cut} floor {floor}: misfit {q.round(1).tolist()}; best M_BH {fine[s.argmin()]:.0f} ({ok[0]:.0f} - {ok[-1]:.0f}), D at the true mass {lost:.1f}; "
                      f"dark mass inside 20 arcsec {e[0]:.0f} ({e[1]:.0f} - {e[2]:.0f}), true {true:.0f}", flush=True)
            print(f"R1-9 F814W < {cut} floor {floor}: change by the wrong density {got['old density'] - got['control']:+.0f} Msun; misfit against M/L {x.tolist()} {kml[c, g].round(1).tolist()}", flush=True)


if __name__ == "__main__":
    main()
