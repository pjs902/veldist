#!/usr/bin/env python3
"""Doc 24, test B9: does the line of models of B7 return the right black hole mass when the truth lies off that line?

Truths: two solved Grid v3 models, chosen by rule: kinchi2 within 60 of the best model of their class (M_BH < 1e3; 2-3e4), and central remnant
density (mscale / rscale^3) farthest from the line at the same M_BH. offlo: concentrated remnants, no black hole. offhi: spread-out remnants, 2e4.
Usage (run_relinked.sh off STEP): masses (dark mass inside 10 arcsec) | build (truth histograms, own masses, noise-free packs) | read
"""
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.special import erf

import asimov
import t4

TRUTHS = {"offlo": "orblib_026_010/ml02.44/", "offhi": "orblib_020_003/ml02.39/",
          "offmid": "orblib_026_000/ml02.46/", "offbig": "orblib_024_005/ml02.52/"}  # last two: B14, confirmation of B11
G3 = t4.W / "dr4std/grid_v3/NGC5139_output"
BTR = t4.HERE.parent / "bright_tracer/resolve/cut18.5_btr"
OWN = {"flat": (t4.HERE / "a5_lib12/part0", "orblib_000_000/ml02.45/"),  # B16: truth integrated by a5_library.py (flat core, no black hole)
       "brimbh": (BTR / "orblib_025_011_ml02.52", "orblib_025_011/ml02.52/")}  # doc 25, R1-9: the imbh model with the density of the stars at F814W < 18.5
R_IN = 10.0


def remnants(infil, r=R_IN):
    """Remnant mass inside r arcsec: Gaussians 15-25 of parameters_pot.in (surface density / M/L, sigma, q), taken as spherical."""
    x = [ln.split() for ln in (infil / "parameters_pot.in").read_text().splitlines()]
    g, pc = np.array(x[15:26], float), float(x[26][0]) * 1e6 * np.pi / 648000
    m, u = 2 * np.pi * g[:, 0] * (g[:, 1] * pc) ** 2 * g[:, 2] * float(x[28][0]), r / g[:, 1]
    return float((m * (erf(u / np.sqrt(2)) - np.sqrt(2 / np.pi) * u * np.exp(-(u**2) / 2))).sum()), float(x[29][0])


def dark():
    """{name: (M_BH, remnants inside R_IN)} of the truths, and the same as arrays along the line."""
    truth = {k: remnants(G3 / "models" / d.split("/")[0] / "infil")[::-1] for k, d in TRUTHS.items()}
    line = sorted(remnants(p)[::-1] for lib in ("a5_lib", "a5_lib8") for p in (t4.HERE / lib / "part0/NGC5139_output/models").glob("*/infil"))
    return truth, np.array(line)


def masses():
    truth, line = dark()
    for m, s in line:
        print(f"B9 line: M_BH {m:.0f}, remnants inside {R_IN:.0f} arcsec {s:.0f}, sum {m + s:.0f}", flush=True)
    for k, (m, s) in truth.items():
        i = np.interp(m + s, line.sum(1), line[:, 0])
        print(f"B9 truth {k}: M_BH {m:.0f}, remnants {s:.0f}, sum {m + s:.0f}; the line has this sum at M_BH {i:.0f}", flush=True)


def build():
    sys.path[:0] = [str(t4.W / "dynamite_analysis-prod"), str(t4.W / "dynamite-prod")]
    import resolve_linked as L
    import resolve_t3 as R

    k = sys.argv[2]
    truths, out = TRUTHS, G3
    if k in OWN:
        import yaml

        part = OWN[k][0]
        truths, out = {k: OWN[k][1]}, part / "NGC5139_output"
        R.G3_OUT, R.G3_CFG = out, part / "config.yaml"
        R.PACKS["prod"] = Path(yaml.safe_load(R.G3_CFG.read_text())["io_settings"]["input_directory"])
        for d in ("gaia", "hst"):  # the velocity grid must be that of the pack the histograms are written into
            a, b = (np.load(p / f"{d}_veldist_pm_2dhist.npz") for p in (R.PACKS["prod"], asimov.SRC["prod"]))
            assert a["PM_2dhist"].shape == b["PM_2dhist"].shape and np.isclose(a["vxrange"], b["vxrange"]) and np.allclose(a["xbin"], b["xbin"]), d
    t = Table.read(out / "all_models.ecsv")
    t["grid_v3_row"] = np.arange(len(t))
    dirs = [str(d).strip() for d in t["directory"]]
    R.load_table = lambda: t
    asimov.PAIR = {k: d.rstrip("/").replace("/", "_") for k, d in truths.items()}
    t4.TRUTH = {k: dirs.index(d) for k, d in truths.items()}
    c = t4.truth(k)
    assert abs(c["kinchi2_from_h"] - c["grid_kinchi2"]) < 0.05, c
    print(f"B9 check {k}: kinchi2 of the captured histograms {c['kinchi2_from_h']:.2f}, Grid v3 {c['grid_kinchi2']:.2f}", flush=True)
    L.true_masses(k)
    asimov.VARIANTS = [f"A_{k}_prod"]
    asimov.build()
    f = "mge_plummer_a92_unit1e5.ecsv"  # the cored libraries read it from the pack
    (asimov.OUT / f"packs/A_{k}_prod" / f).write_bytes((t4.HERE / f).read_bytes())


def read():
    from scipy.interpolate import CubicSpline

    from mass_scan import CUTS, DS, ETA_SD, FLOORS, misfit, models

    truth, line = dark()
    for t in sys.argv[2:] or ("offlo", "offhi"):
        mt, st = truth[t]
        h = models(t)
        m, fine = np.array(list(h)), np.linspace(165, 7.5e4, 2000)
        assert len(m) == 6, m
        kl = misfit(t, h)
        for k, c in enumerate(FLOORS):
            for g, cut in enumerate(CUTS):
                q = (kl[k, g] + (DS / ETA_SD) ** 2).min(1)
                y = CubicSpline(m, q)
                low = min(q.min(), y(fine).min())
                best, ok = fine[y(fine).argmin()], fine[y(fine) - low < 5]
                s = np.interp([best, ok[0], ok[-1]], line[:, 0], line.sum(1))
                print(f"B9 {t} F814W < {cut} floor {c}: misfit " + "  ".join(f"{x / 1e4:.2f}e4: {v:.1f}" for x, v in zip(m, q, strict=True))
                      + f";  true M_BH {mt:.0f}, best {best:.0f}, Delta < 5: {ok[0]:.0f} - {ok[-1]:.0f}, rise at the true mass {float(y(max(mt, 165))) - low:.1f};  "
                      f"dark mass inside {R_IN:.0f} arcsec: true {mt + st:.0f}, best {s[0]:.0f}, range {s[1]:.0f} - {s[2]:.0f}", flush=True)


if __name__ == "__main__":
    {"masses": masses, "build": build, "read": read}[sys.argv[1]]()
