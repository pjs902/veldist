#!/usr/bin/env python3
"""Doc 24, tests B11 and B13 (no new fits).

mass     B11: at which radius do the binned stars return the true enclosed mass, for the two truths of B9 that lie off the line of models?
         Mass inside r = stars x M/L + remnants + black hole, Gaussians taken as spherical.
survive  B13: relaxation and evaporation times of the dark clusters that bind the seven fast stars (masses of A11), and what the remnant models hold there.
Usage: run_relinked.sh enclosed mass [TRUTH ...] | survive | pick | cases | cored TRUTH ...
"""
import sys

import numpy as np
from scipy.special import erf

R = np.array([1.0, 2, 3, 5, 7.5, 10, 15, 20, 30, 50, 100])
PC = 5494 * np.pi / 648000  # pc per arcsec
AGE = 12e3  # Myr


def profile(infil):
    """M_BH, remnants(<R), stars(<R) in Msun from parameters_pot.in (surface density / M/L, sigma arcsec, q)."""
    x = [ln.split() for ln in (infil / "parameters_pot.in").read_text().splitlines()]
    n = int(x[0][0])
    g, pc, ml = np.array(x[1 : n + 1], float)[:, :3], float(x[n + 1][0]) * 1e6 * np.pi / 648000, float(x[n + 3][0])
    u = R[:, None] / g[:, 1]
    m = 2 * np.pi * g[:, 0] * (g[:, 1] * pc) ** 2 * g[:, 2] * ml * (erf(u / np.sqrt(2)) - np.sqrt(2 / np.pi) * u * np.exp(-(u**2) / 2))
    k = int(g[:, 1].argmax()) + 1  # stars first, in order of size; their last Gaussian (1773") is the largest of all
    assert k in (10, 14), k
    return float(x[n + 4][0]), m[:, k:].sum(1), m[:, :k].sum(1)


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
    for k in sys.argv[2:] or ("offlo", "offhi"):
        mt, st, lum = truth[k]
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


def cored():
    """B15: truths with compact remnants, fitted with the compact line (CMC) and with cored remnants plus a black hole."""
    from scipy.interpolate import CubicSpline

    import off_line as O
    from mass_scan import CUTS, DS, ETA_SD, FLOORS, misfit, models

    fam = {"compact": (("asiownB", "asiownH"), ("a5_lib", "a5_lib8")), "cored": (("asiownJ",), ("a5_lib9",))}
    prof = {k: sorted((profile(p) for lib in libs for p in (O.t4.HERE / lib / "part0/NGC5139_output/models").glob("*/infil")), key=lambda x: x[0]) for k, (_, libs) in fam.items()}
    show = [list(R).index(r) for r in (3, 10, 20, 30)]
    for t in sys.argv[2:]:
        kl = {k: (h := models(t, modes), misfit(t, h)) for k, (modes, _) in fam.items()}
        true = profile(O.t4.HERE / O.OWN[t][0] / "part0/NGC5139_output/models" / O.OWN[t][1].split("/")[0] / "infil") if t in O.OWN else None
        i20 = list(R).index(20)
        for g, cut in enumerate(CUTS):
            for c, floor in enumerate(FLOORS):
                low, at = {}, {}
                for k, (h, x) in kl.items():
                    m, q = np.array(list(h)), (x[c, g] + (DS / ETA_SD) ** 2).min(1)
                    assert len(m) == 6 and np.allclose(m, [p[0] for p in prof[k]], rtol=1e-3), m
                    fine = np.linspace(m[0], m[-1], 4000)
                    y = CubicSpline(m, q)(fine)
                    b, ok, low[k] = fine[y.argmin()], fine[y - y.min() < 5], y.min()
                    if true:  # B16: misfit of the family at the true mass inside 20 arcsec
                        e, m20 = np.interp(fine, m, [p[0] + p[1][i20] + p[2][i20] for p in prof[k]]), true[0] + true[1][i20] + true[2][i20]
                        at[k] = y[np.abs(e - m20).argmin()]
                        print(f'B16 {t} < {cut} floor {floor} {k}: true mass inside 20" {m20:.3g}, misfit there {at[k]:.1f}, Delta < 5: {e[y - y.min() < 5].min():.3g} - {e[y - y.min() < 5].max():.3g}' + ("" if e.min() <= m20 <= e.max() else " OUTSIDE THE LINE"), flush=True)
                    enc = "  ".join(f'{R[i]:g}": {np.interp(b, m, [p[0] + p[1][i] + p[2][i] for p in prof[k]]):.3g}' for i in show)
                    print(f"B15 {t} < {cut} floor {floor} {k}: misfit " + "  ".join(f"{v / 1e4:.2f}e4: {z:.1f}" for v, z in zip(m, q, strict=True)) + f"; best {b:.0f}, Delta < 5: {ok[0]:.0f} - {ok[-1]:.0f}, total mass inside {enc}", flush=True)
                print(f"B15 {t} < {cut} floor {floor}: best cored - best compact {low['cored'] - low['compact']:+.1f}", flush=True)
                if true:
                    print(f"B16 {t} < {cut} floor {floor}: rise at the true mass (cored family against the lowest of all) {at['cored'] - min(low.values()):.1f}", flush=True)


def pick():
    """Candidates for the confirmation of B11: mass inside 20 arcsec of all Grid v3 models with kinchi2 within 60 of the best of their class."""
    import off_line as O
    from astropy.table import Table

    t = Table.read(O.G3 / "all_models.ecsv")
    bh, chi = np.array(t["m-bh"], float), np.array(t["kinchi2"], float)
    i20, line = list(R).index(20), [profile(p) for lib in ("a5_lib", "a5_lib8") for p in (O.t4.HERE / lib / "part0/NGC5139_output/models").glob("*/infil")]
    print("B14 line inside 20 arcsec: " + "  ".join(f"{b:.0f}: {b + s[i20] + m[i20]:.3g}" for b, s, m in sorted(line, key=lambda x: x[0])), flush=True)
    for lo, hi in ((0, 1e3), (1e3, 1e4), (1e4, 2e4), (2e4, 3e4), (3e4, 6e4)):
        k = np.flatnonzero((bh >= lo) & (bh < hi) & np.isfinite(chi))
        out = []
        for j in k[chi[k] < chi[k].min() + 60] if len(k) else []:
            d = str(t["directory"][j]).strip()
            b, s, m = profile(O.G3 / "models" / d.split("/")[0] / "infil")
            out.append((b + s[i20] + m[i20], d, b, s[i20], chi[j]))
        for x in sorted(out)[:3] + sorted(out)[-3:]:
            print(f"B14 class {lo:g}-{hi:g} ({len(out)}): inside 20 arcsec {x[0]:.3g}, {x[1]}, M_BH {x[2]:.0f}, remnants {x[3]:.3g}, kinchi2 {x[4]:.1f}", flush=True)


def cases():
    """B12: enclosed mass, escape velocity and isotropic projected dispersion for a black hole and for dark clusters that bind the fast stars."""
    import json

    import off_line as O

    p = next(q for q in (O.t4.HERE / "a5_lib/part0/NGC5139_output/models").glob("*/infil") if profile(q)[0] < 1e3)
    x = [ln.split() for ln in (p / "parameters_pot.in").read_text().splitlines()]
    n = int(x[0][0])
    g, ml, G = np.array(x[1 : n + 1], float)[:, :3], float(x[n + 3][0]), 4.301e-3
    pc = float(x[n + 1][0]) * 1e6 * np.pi / 648000
    s, m = g[:, 1] * pc, 2 * np.pi * g[:, 0] * (g[:, 1] * pc) ** 2 * g[:, 2] * ml
    r = np.logspace(-3, 2.5, 3000)  # pc
    u = r[:, None] / s
    ein = (m * (erf(u / np.sqrt(2)) - np.sqrt(2 / np.pi) * u * np.exp(-(u**2) / 2))).sum(1)
    phi = G * (m * erf(u / np.sqrt(2)) / r[:, None]).sum(1)
    lum = slice(0, n - 11)
    nu = (m[lum] / (2 * np.pi * s[lum] ** 2) ** 1.5 * np.exp(-(u[:, lum] ** 2) / 2)).sum(1)
    out = {"r_arcsec": (r / pc).tolist(), "cases": {}}
    # added mass (total) and Plummer radius: midpoints of A11, AvdM10 centre, all seven stars
    for name, (add, a) in {"none": (0, 1e-9), "point": (2.7e4, 1e-9), "1": (4.06e4, 1.0), "2": (6.8e4, 2.0), "7.5": (2.37e5, 7.5)}.items():
        a = a * pc
        mr, ph = ein + add * (r**2 / (r**2 + a**2)) ** 1.5, phi + G * add / np.hypot(r, a)
        f = nu * G * mr / r**2
        c = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(r))])
        p2 = c[-1] - c  # nu sigma^2
        big = np.logspace(np.log10(0.25), np.log10(60), 60)
        th = np.linspace(0, np.arccosh(3000), 4000)
        sig = [np.sqrt(np.trapz(np.interp(b * np.cosh(th), r, p2, right=0) * np.cosh(th), th) / np.trapz(np.interp(b * np.cosh(th), r, nu, right=0) * np.cosh(th), th)) for b in big * pc]
        out["cases"][name] = {"m": mr.tolist(), "vesc": np.sqrt(2 * ph).tolist(), "R": big.tolist(), "sigma": np.array(sig).tolist()}
        q = np.array([1.0, 3, 5, 10, 20])
        print(f"B12 {name}: " + "  ".join(f'{b:g}": M {np.interp(b * pc, r, mr):.3g} vesc {np.interp(b * pc, r, np.sqrt(2 * ph)):.0f} sigma {np.interp(b, big, sig):.1f}' for b in q), flush=True)
    (O.t4.HERE / "linked_refit/b12.json").write_text(json.dumps(out))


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
    {"cases": cases, "cored": cored, "mass": mass, "pick": pick, "survive": survive}[sys.argv[1]]()
