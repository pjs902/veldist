#!/usr/bin/env python3
"""Doc 24, tests B11 and B13 (no new fits).

mass     B11: at which radius do the binned stars return the true enclosed mass, for the two truths of B9 that lie off the line of models?
         Mass inside r = stars x M/L + remnants + black hole, Gaussians taken as spherical.
survive  B13: relaxation and evaporation times of the dark clusters that bind the seven fast stars (masses of A11), and what the remnant models hold there.
Usage: run_relinked.sh enclosed mass | survive
"""
import sys

import numpy as np
from scipy.special import erf

R = np.array([1.0, 2, 3, 5, 7.5, 10, 15, 20, 30, 50])
PC = 5494 * np.pi / 648000  # pc per arcsec
AGE = 12e3  # Myr


def profile(infil):
    """M_BH, remnants(<R), stars(<R) in Msun from parameters_pot.in (surface density / M/L, sigma arcsec, q)."""
    x = [ln.split() for ln in (infil / "parameters_pot.in").read_text().splitlines()]
    n = int(x[0][0])
    g, pc, ml = np.array(x[1 : n + 1], float)[:, :3], float(x[n + 1][0]) * 1e6 * np.pi / 648000, float(x[n + 3][0])
    u = R[:, None] / g[:, 1]
    m = 2 * np.pi * g[:, 0] * (g[:, 1] * pc) ** 2 * g[:, 2] * ml * (erf(u / np.sqrt(2)) - np.sqrt(2 / np.pi) * u * np.exp(-(u**2) / 2))
    return float(x[n + 4][0]), m[:, n - 11 :].sum(1), m[:, : n - 11].sum(1)


def mass():
    from scipy.interpolate import CubicSpline

    import off_line as O
    from mass_scan import CUTS, DS, ETA_SD, FLOORS, misfit, models

    truth = {k: profile(O.G3 / "models" / d.split("/")[0] / "infil") for k, d in O.TRUTHS.items()}
    line = sorted((profile(p) for lib in ("a5_lib", "a5_lib8") for p in (O.t4.HERE / lib / "part0/NGC5139_output/models").glob("*/infil")), key=lambda x: x[0])
    bh = np.array([x[0] for x in line])
    old, new = O.dark()[0], {k: v[0] + v[1][list(R).index(O.R_IN)] for k, v in truth.items()}
    assert all(abs(sum(old[k]) - new[k]) < 1 for k in new), (old, new)
    fine = np.linspace(bh[0], bh[-1], 4000)
    for k, (mt, st, lum) in truth.items():
        h = models(k)
        kl = misfit(k, h)
        for what, tr, ln in (("dark", mt + st, [x[0] + x[1] for x in line]), ("total", mt + st + lum, [x[0] + x[1] + x[2] for x in line])):
            ln = np.array(ln)
            for g, cut in enumerate(CUTS):
                for c, floor in enumerate(FLOORS):
                    y = CubicSpline(np.array(list(h)), (kl[c, g] + (DS / ETA_SD) ** 2).min(1))(fine)
                    for i, r in enumerate(R):
                        e = np.interp(fine, bh, ln[:, i])
                        mono = np.all(np.diff(ln[:, i]) > 0)
                        ok, inside = y - y.min() < 5, e[0] <= tr[i] <= e[-1]
                        rise = y[np.abs(e - tr[i]).argmin()] - y.min()
                        print(f'B11 {k} {what} < {cut} floor {floor} R {r:g}": true {tr[i]:.3g} best {e[y.argmin()]:.3g} range {e[ok].min():.3g} - {e[ok].max():.3g} rise {rise:.1f}'
                              + ("" if mono else " NOT MONOTONIC") + ("" if inside else " OUTSIDE THE LINE"), flush=True)


def t_relax(m, a, obj):
    """Half-mass relaxation time in Myr (Spitzer): cluster mass m, Plummer radius a arcsec, one object mass."""
    n, rh = m / obj, 1.305 * a * PC
    return 0.138 * np.sqrt(n) * rh**1.5 / np.sqrt(obj * 4.301e-3) / np.log(0.11 * n) * 0.9778


def survive():
    assert abs(t_relax(1e5, 1 / (1.305 * PC), 1.0) - 0.138 * 1e5**0.5 / 4.301e-3**0.5 / np.log(1.1e4) * 0.9778) < 1e-9
    # A11, all seven stars, both centres and test potentials: added mass inside 10 arcsec
    for a, lo, hi in ((1.0, 3.2e4, 4.1e4), (2.0, 5.8e4, 6.6e4), (7.5, 11.7e4, 12.5e4)):
        for m10 in (lo, hi):
            m = m10 * (1 + a * a / 100) ** 1.5
            enc = "  ".join(f'<{r:g}": {m * (r * r / (r * r + a * a)) ** 1.5:.3g}' for r in (1, 2, 3, 5, 10))
            t = "  ".join(f"{o:g} Msun: t_rh {t_relax(m, a, o):.2g} Myr, 300 t_rh {300 * t_relax(m, a, o):.3g} Myr ({300 * t_relax(m, a, o) / AGE:.2g} ages)" for o in (0.6, 1.0, 1.4, 10.0, 20.0))
            rho = 3 * m / (4 * np.pi * (a * PC) ** 3)
            print(f'B13 a {a:g}" = {a * PC:.3f} pc, total {m:.3g} Msun, central density {rho:.2g} Msun/pc3, mass {enc};  {t}', flush=True)
    import off_line as O

    for lib in ("a5_lib", "a5_lib8"):
        for p in sorted((O.t4.HERE / lib / "part0/NGC5139_output/models").glob("*/infil")):
            b, s, lum = profile(p)
            print(f"B13 line M_BH {b:.0f}: remnants inside " + "  ".join(f'{r:g}": {x:.3g} (stars {y:.3g})' for r, x, y in zip(R, s, lum, strict=True)), flush=True)
    for k, d in O.TRUTHS.items():
        b, s, lum = profile(O.G3 / "models" / d.split("/")[0] / "infil")
        print(f"B13 {k} M_BH {b:.0f}: remnants inside " + "  ".join(f'{r:g}": {x:.3g} (stars {y:.3g})' for r, x, y in zip(R, s, lum, strict=True)), flush=True)


if __name__ == "__main__":
    {"mass": mass, "survive": survive}[sys.argv[1]]()
