#!/usr/bin/env python3
"""Doc 24, tests A5/A6: independent orbit libraries for the two truth models (same potential, different start grid).

nE x nI2 x nI3 = 33 x 23 x 20 (15180 orbits) instead of 30 x 25 x 20 (15000), new random seed: every energy shell (except the two end
points) and every angle moves; mass grid, prior definition and all other Grid v3 settings stay. The iterator also solves the weights on
the real data, so kinchi2 against Grid v3 measures library noise directly.
A5B=3 (test A10): the IMBH model with its point mass widened to a Plummer sphere of 2" and 7.5" (same total mass), grid and seed of a5_lib, tree a5_lib4.
A5B=4 (test A12): rival dark clusters that bind the fast stars (faststar_size.py swap), with fewer remnants, tree a5_lib5.
A5B=5, 6 (test B6): both models with the fine central set of doc 11 added (hst_core), grid and seed of a5_lib / of Grid v3, trees a5_lib6, a5_lib7.
A5B=7 (test B7): black holes of 1.5, 2.7, 5.5 and 7.5e4 Msun on the straight line through the null and the IMBH model (remnants, shape, M/L), grid and seed of a5_lib, tree a5_lib8.
A5B=8 (test B15): flat-cored remnants (Plummer, 92") and six black hole masses; stars, shape and M/L of the null model, same dark mass inside 100" as the null model, tree a5_lib9.
A5B=9, 10 (test B16): the CMC remnants at their own mass with their own black hole / flat cores without one, three M/L each, trees a5_lib10, a5_lib11.
A5B=13 (test B16): flat cores near their best M/L, and the 60" core with the null model's dark mass inside 100", tree a5_lib14.
A5B=12 (test B16): the CMC case at higher M/L, tree a5_lib13.
A5B=14, 15 (test B16): the lighter 60" core at M/L 2.5 and 2.65 / the CMC case at M/L 2.75, trees a5_lib15, a5_lib16.
A5B=16 (test B16): 40" core of 1.5e5, the size and mass of published models without a black hole, tree a5_lib17.
A5B=17, 18 (doc 25, R1-2): the null and the IMBH model at other M/L, trees a5_lib18, a5_lib19. A5B=19 (R1-3): 60" core with a black hole, same mass inside 100" and 300" as without one, tree a5_lib20.
A5B=20 (doc 25, R2-2): the 40" core with a black hole, same mass inside 100", tree a5_lib21. A5B=21, 22: M/L scans of the null and the IMBH model extended down, trees a5_lib22, a5_lib23.
A5B=23, 24 (R2-3): the 40" core with 0 to 3e4 of black hole and the null, start grid and seed of Grid v3, trees a5_lib24, a5_lib25. A5B=25: null at M/L 2.3, tree a5_lib26.
A5B=26 to 30 (R2-4): the 40" core with 0, 2e4 and 3e4 of black hole on five more start grids, three of them with twice the orbits, trees a5_lib27 to a5_lib31.
A5B=31 (R1-9): the black hole line of A5B=7 at M/L 2.3, and the true masses at 2.2, tree a5_lib32.
A5B=32 (R2-6): stars with the density refitted to the HST counts, tracer of the stars at F814W < 18.5, tree a5_lib33.
A5B=33 (R2-7): the same with heavier cores, tree a5_lib34.
A5B=34 to 36 (R2-8): CMC remnants with the new density / new potential, old tracer / old potential, new tracer, trees a5_lib35 to a5_lib37.
A5B=37 (R2-9): black holes in the CMC remnants and in a 1.5 times wider profile, new density, tree a5_lib38. A5B=38, 39: the CMC case and the 40" core on a second start grid, trees a5_lib39, a5_lib40.
A5B=40 (R3-1): black holes in flat cores with the reference mass inside 20 and 100 arcsec, tree a5_lib41. A5B=41: the innermost Gaussian of the CMC profile replaced by a black hole, tree a5_lib42.
A5B=42 (R3-1): finer M/L of A5B=40, tree a5_lib43. A5B=43, 44 / 45, 46, 47: flat cores, CMC with a black hole as centre (and the CMC case) on two more start grids, trees a5_lib44 to a5_lib48.
A5B=48 (R3-2d): the CMC case with other remnant masses, tree a5_lib49.
A5B=49, 50 (R3-2e): black holes with less remnant mass, flat cores / CMC with a black hole as centre, trees a5_lib50, a5_lib51.
A5B=51 to 54 (R3-5, R3-7, R3-8a): heavier black holes in a 100" core and other cluster shapes, flat cores / CMC case; tracer without the 11" Gaussian, flat core / CMC case, trees a5_lib52 to a5_lib55.
A5B=55, 56 (R3-9): nearly axisymmetric cluster, flat cores / CMC case; A5B=57, 58 the same on the second start grid, trees a5_lib56 to a5_lib59. A5B=59: 4e4 and 5e4 on the second grid, tree a5_lib60. A5B=60: 1.0e4, 1.63e4, 2.0e4 lower-shoulder anchors on the second grid (nearly axisymmetric, rebuilt unified stack), tree a5_lib61.
A5B=11 (test B16): truth of the mock, another flat core without a black hole, start grid and seed of Grid v3, tree a5_lib12.
A5B=1 (test A5b): 42 x 32 x 23 = 30912 orbits, IMBH model only, tree a5_lib2. A5B=2 (test A4c): the same for the null model, tree a5_lib3.
Tree: a5_lib/part0. Usage (run_relinked.sh environment does not apply, see run_a5.sh): a5_library.py [setup | run]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

from potfile import R, inside, masses, profile, read_pot

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
HERE = W / "dr4std/imbh_diag/t4_injection"
G3 = W / "dr4std/grid_v3"
BIG = int(os.environ.get("A5B", "0"))  # 1: imbh, 2: null, 3: extended, 4: rivals, 5 and 6: fine central set, 7: more black hole masses, 8: cored remnants, 9 to 30: B16 and doc 25
TREE = "a5_lib" + (str(BIG + 1) if BIG else "")
PART = HERE / TREE / "part0"
GRID = {"nE": 42, "nI2": 32, "nI3": 23, "random_seed": 4244} if BIG in (1, 2) else {"nE": 33, "nI2": 23, "nI3": 20, "random_seed": 4243}
MODELS = ("orblib_025_011/ml02.52/", "orblib_026_006/ml02.45/")[max(BIG - 1, 0) : BIG or 2]  # imbh, null (asimov.PAIR order)
GRID = {26: {"nE": 31, "nI2": 24, "nI3": 21, "random_seed": 4245}, 27: {"nE": 34, "nI2": 22, "nI3": 20, "random_seed": 4246},
        28: {"nE": 42, "nI2": 32, "nI3": 23, "random_seed": 4247}, 29: {"nE": 40, "nI2": 33, "nI3": 24, "random_seed": 4248},
        30: {"nE": 44, "nI2": 30, "nI3": 23, "random_seed": 4249}}.get(26 if BIG in (38, 39, 43, 44, 57, 58, 59, 60) else 27 if BIG in (45, 46, 47) else BIG, GRID)  # R2-4: library size
A_BH = {3: (2.0, 7.5), 4: (2.0, 4.0)}.get(BIG, ())  # arcsec; 1 arcsec = 0.027 pc
RIVAL = ((6.9e4, 2.5), (1.44e5, 0.5)) if BIG == 4 else ()  # total mass, remnant scale (4.06 in the IMBH model)
MODELS = ("orblib_025_011/ml02.52/",) * 2 if A_BH else MODELS
CORE = W / "dr4std/imbh_diag/core_tail"  # doc 11
if BIG in (5, 6):
    MODELS = ("orblib_025_011/ml02.52/", "orblib_026_006/ml02.45/")
if BIG in (6, 11, 23, 24):
    GRID = {}  # as Grid v3
M_LINE = {7: (1.5e4, 2.7e4, 5.5e4, 7.5e4), 31: (165.0, 1.5e4, 2.7e4, 38649.4278, 5.5e4, 38649.4278)}.get(BIG, ())
M_LINE_ML = (2.3,) * 5 + (2.2,) if BIG == 31 else ()  # R1-9: the line at the M/L that all data prefer with the wrong density
MODELS = ("orblib_025_011/ml02.52/", "orblib_026_006/ml02.45/") if M_LINE else MODELS
M_CORED = (165.0, 1.5e4, 2.7e4, 3.86e4, 5.5e4, 7.5e4) if BIG == 8 else ()
MODELS = ("orblib_026_006/ml02.45/",) if M_CORED else MODELS
SHAPES = ((0.4477, 0.998, 0.999), (0.38, 0.97537, 0.97538), (0.4477, 0.97537, 0.988))  # R3-7: q, p, u of the stars
ROUND = [(q, 0.998, 0.999) for q in (0.4477, 0.42, 0.48)]  # R3-9
# B16: black hole, remnant mass and size in units of the template (CMC, or Plummer 92" of 1e5 Msun), M/L (None: null model), optional shape
B16 = {
    9: [(4.9e4, 1.0, 1.0, ml) for ml in (2.2, 2.35, 2.5)],
    10: [(165.0, m, a / 92, ml) for m, a in ((2.7, 92), (4.0, 60)) for ml in (2.2, 2.35, 2.5)],
    11: [(165.0, 2.6, 80 / 92, None)],
    13: [(165.0, 2.7, 1.0, 2.43), (165.0, 4.0, 60 / 92, 1.9), (165.0, 4.0, 60 / 92, 2.05), *((165.0, 1.97, 60 / 92, ml) for ml in (2.35, 2.45, 2.55))],
    12: [(4.9e4, 1.0, 1.0, ml) for ml in (2.65, 2.8, 2.95)],
    14: [(165.0, 1.97, 60 / 92, ml) for ml in (2.5, 2.65)],
    15: [(4.9e4, 1.0, 1.0, 2.75)],
    16: [(165.0, 1.5, 40 / 92, ml) for ml in (2.4, 2.5, 2.6)],
    17: [(165.0, None, None, ml) for ml in (2.4, 2.5, 2.55)],
    18: [(38649.4278, None, None, ml) for ml in (2.47, 2.57)],
    19: [(m, round(1.97 - m / 0.6305e5, 4), 60 / 92, ml) for m, ml in ((1.5e4, 2.52), (3e4, 2.54), (4.5e4, 2.56))],
    20: [(m, round(1.5 - m / 0.8004e5, 4), 40 / 92, 2.5) for m in (1e4, 2e4, 3e4)],
    21: [(165.0, None, None, 2.35)],
    23: [(m, round(1.5 - (m > 200) * m / 0.8004e5, 4), 40 / 92, 2.5) for m in (165.0, 1e4, 2e4, 3e4)],
    **{b: [(m, round(1.5 - (m > 200) * m / 0.8004e5, 4), 40 / 92, 2.5) for m in (165.0, 2e4, 3e4)] for b in range(26, 31)},
    24: [(165.0, None, None, 2.4)],
    25: [(165.0, None, None, 2.3)],
    22: [(38649.4278, None, None, ml) for ml in (2.37, 2.42)],
    32: [*((165.0, s, 40 / 92, ml) for s in (1.5, 1.0) for ml in (2.3, 2.4, 2.5)), *((m, round(1.5 - m / 0.8004e5, 4), 40 / 92, 2.4) for m in (2e4, 3e4)), (2e4, 0.7501, 40 / 92, 2.4)],
    33: [*((165.0, s, 40 / 92, ml) for s, ml in ((1.8, 2.3), (1.8, 2.4), (2.1, 2.2), (2.1, 2.3))), *((m, round(1.8 - m / 0.8004e5, 4), 40 / 92, ml) for m in (2e4, 3e4) for ml in (2.3, 2.4))],
    34: [(165.0, None, None, ml) for ml in (2.2, 2.3, 2.4)],
    35: [(165.0, 1.5, 40 / 92, 2.4)],
    36: [(165.0, 1.5, 40 / 92, 2.5)],
    # R2-9: null remnants 6.5231 x 1.4477, 1.23927e5 Msun inside 100 arcsec; 1.5 times wider: 1.34471e4 per unit
    37: [*((m, round(6.5231 * (1 - m / 1.23927e5), 4), None, ml) for m, ml in ((1e4, 2.3), (2e4, 2.3), (3e4, 2.3), (1e4, 2.2), (2e4, 2.2))),
         *((m, round((1.23927e5 - (m > 200) * m) / 1.34471e4, 4), 2.1716, 2.3) for m in (165.0, 1e4, 2e4))],
    38: [(165.0, None, None, 2.3), *((m, round(6.5231 * (1 - m / 1.23927e5), 4), None, 2.3) for m in (2e4, 3e4))],
    39: [(165.0, 1.5, 40 / 92, 2.4)],
    40: [(m, s, a / 92, ml) for m, s, a in ((1.63e4, 1.3754, 42), (2e4, 1.4724, 51), (3e4, 1.9761, 80)) for ml in (2.3, 2.4, 2.5)],
    41: [(1.63e4, None, None, ml) for ml in (2.2, 2.3, 2.4)],
    42: [(3e4, 1.9761, 80 / 92, 2.2), (1.63e4, 1.3754, 42 / 92, 2.35), (2e4, 1.4724, 51 / 92, 2.35)],
    **dict.fromkeys((43, 45), [(1.63e4, 1.3754, 42 / 92, 2.4), (2e4, 1.4724, 51 / 92, 2.4), (3e4, 1.9761, 80 / 92, 2.3)]),
    **dict.fromkeys((44, 46), [(1.63e4, None, None, 2.3)]),
    47: [(165.0, None, None, 2.3)],
    48: [(165.0, round(6.5231 * x, 4), None, ml) for x, ml in ((0.85, 2.35), (0.7, 2.35), (0.7, 2.4), (0.5, 2.4), (0.5, 2.45), (1.15, 2.25))],
    49: [*((3e4, round(1.9761 * x, 4), 80 / 92, ml) for x, ml in ((0.8, 2.3), (0.8, 2.35), (0.6, 2.4))), *((2e4, round(1.4724 * x, 4), 51 / 92, ml) for x, ml in ((0.8, 2.4), (0.8, 2.45), (0.6, 2.45)))],
    55: [*((3e4, 1.9761, 80 / 92, ml, ROUND[0]) for ml in (2.2, 2.4)), *((2e4, 1.4724, 51 / 92, ml, ROUND[0]) for ml in (2.3, 2.4)), (4e4, 2.3783, 100 / 92, 2.25, ROUND[0]), (5e4, 2.0955, 100 / 92, 2.28, ROUND[0]), (3e4, 1.9761, 80 / 92, 2.3, ROUND[1])],
    56: [*((165.0, None, None, ml, ROUND[0]) for ml in (2.2, 2.4)), *((165.0, None, None, 2.3, x) for x in ROUND[1:])],
    57: [(3e4, 1.9761, 80 / 92, 2.3, ROUND[0])],
    58: [(165.0, None, None, 2.3, ROUND[0])],
    59: [(4e4, 2.3783, 100 / 92, 2.25, ROUND[0]), (5e4, 2.0955, 100 / 92, 2.28, ROUND[0])],
    60: [(1.0e4, 1.3481, 34.30 / 92, 2.35, ROUND[0]), (1.63e4, 1.3754, 42 / 92, 2.35, ROUND[0]), (2.0e4, 1.4724, 51 / 92, 2.35, ROUND[0])],
    51: [(3e4, 1.5809, 80 / 92, 2.4), *((m, s, 100 / 92, ml) for m, s in ((4e4, 2.3783), (5e4, 2.0955)) for ml in (2.2, 2.3)), *((3e4, 1.9761, 80 / 92, 2.3, x) for x in SHAPES)],
    52: [(165.0, None, None, 2.3, x) for x in SHAPES],
    53: [(3e4, 1.9761, 80 / 92, 2.3)],
    54: [(165.0, None, None, 2.3)],
    50: [(1.63e4, round(6.5231 * x, 4), None, ml) for x, ml in ((0.8, 2.35), (0.6, 2.4))],
}.get(BIG, [])
MODELS = ("orblib_025_011/ml02.52/",) if BIG in (18, 22) else ("orblib_026_006/ml02.45/",) if B16 else MODELS
NEW_POT, NEW_TRACER = "mge_refit_sea.ecsv", "mge_refit_seg_sea.ecsv"  # density refitted to the HST counts (doc 21, D3)
REFIT = {32: (NEW_POT, NEW_TRACER), 33: (NEW_POT, NEW_TRACER), 34: (NEW_POT, NEW_TRACER), 35: (NEW_POT, "mge.ecsv"), 36: ("mge.ecsv", NEW_TRACER), **dict.fromkeys((*range(37, 53), *range(55, 61)), (NEW_POT, NEW_TRACER)), 53: (NEW_POT, NEW_POT), 54: (NEW_POT, NEW_POT)}.get(BIG, ())
FLAT = BIG in (10, 11, 13, 14, 16, 19, 20, 23, *range(26, 31), 32, 33, 35, 36, 39, 40, 42, 43, 45, 49, 51, 53, 55, 57, 59, 60)  # flat remnant cores instead of the CMC profile
CORED = "mge_plummer_a92_unit1e5.ecsv"  # imbh_diag/dark_profiles, 1e5 Msun
HOLLOW = "mge_cmc_no_centre.ecsv" if BIG in (41, 44, 46, 50) else ""  # CMC profile without its innermost Gaussian
CORED_100 = 1e5 * (1 + 0.92**2) ** -1.5  # its mass inside 100 arcsec


def setup(cores=None):
    cores = int(os.environ.get("A5_CORES", "44")) if cores is None else int(cores)
    out = PART / "NGC5139_output"
    if out.exists():
        sys.exit(f"{out} exists: refusing to overwrite")
    PART.mkdir(parents=True)
    c = yaml.safe_load((G3 / "config_draft.yaml").read_text())
    c["orblib_settings"].update(GRID)
    c["io_settings"]["output_directory"] = str(out) + "/"
    mp = c["multiprocessing_settings"]
    mp["total_cores"] = mp["orblib_workers"] = cores
    mp["ncpus"], mp["ncpus_weights"] = 2, 2
    if BIG in (5, 6):
        kin = yaml.safe_load((CORE / "config_cmc.yaml").read_text())["system_components"]["stars"]["kinematics"]
        c["system_components"]["stars"]["kinematics"]["hst_core"] = kin["hst_core"]
        c["io_settings"]["input_directory"] = str(CORE / "work_avdm10/pack") + "/"
    if FLAT and BIG not in (10, 11, 13, 14, 19):
        c["system_components"]["sbh"]["parameters"]["rscale"]["par_generator_settings"]["lo"] = -0.5
    if BIG == 13:
        c["system_parameters"]["ml"]["par_generator_settings"]["lo"] = 1.5
    if M_CORED or FLAT or REFIT:
        src, inp = Path(c["io_settings"]["input_directory"]), PART / "input"
        inp.mkdir()
        for f in src.iterdir():
            (inp / f.name).symlink_to(f)
        c["io_settings"]["input_directory"] = str(inp) + "/"
        if M_CORED or FLAT:
            (inp / CORED).unlink(missing_ok=True)
            (inp / CORED).write_bytes((HERE / CORED).read_bytes())
            c["system_components"]["sbh"]["mge_pot"] = CORED
        if HOLLOW:
            g = Table.read(inp / "mge_sbh_cmc5e3.ecsv", format="ascii.ecsv")
            (inp / HOLLOW).unlink(missing_ok=True)
            g[g["sigma"] > g["sigma"].min()].write(inp / HOLLOW, format="ascii.ecsv")
            c["system_components"]["sbh"]["mge_pot"] = HOLLOW
        for f, use in zip(REFIT, ("mge_pot", "mge_lum")):
            if f != "mge.ecsv":
                (inp / f).unlink(missing_ok=True)
                (inp / f).write_bytes((HERE.parent / "bright_tracer/mge" / f).read_bytes())
            c["system_components"]["stars"][use] = f
    if RIVAL:  # outside the Grid v3 search ranges
        c["system_components"]["bh"]["parameters"]["m"]["par_generator_settings"]["hi"] = 6.0
        c["system_components"]["sbh"]["parameters"]["mscale"]["par_generator_settings"]["lo"] = -0.5
    (PART / "config.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    t = Table.read(W / "dr4std/imbh_diag/t3_pack_nomember/grid_v3_selected_rows.ecsv")
    dirs = [str(d).strip() for d in t["directory"]]
    recs = []
    for m in MODELS:
        r = t[dirs.index(m)]
        recs.append({"grid_v3_directory": m, "grid_v3_kinchi2": float(r["kinchi2"]), "params": {
            k: float(r[k]) for k in t.colnames if k not in ("directory", "time_modified", "grid_v3_row") and t[k].dtype.kind in "fiub"}})
    for rec, a in zip(recs, A_BH):
        rec["params"]["a-bh"] = a
    for rec, (m, s) in zip(recs, RIVAL):
        rec["params"].update({"m-bh": m, "mscale-sbh": s})
    if M_LINE:
        a, b = (rec["params"] for rec in recs)  # imbh, null
        recs = [{"grid_v3_directory": f"line {m:.0f}", "grid_v3_kinchi2": float("nan"), "params": {k: v + (m - b["m-bh"]) / (a["m-bh"] - b["m-bh"]) * (a[k] - v) for k, v in b.items()}} for m in M_LINE]
        for rec, ml in zip(recs, M_LINE_ML):
            rec["params"]["ml"] = ml
            rec["grid_v3_directory"] += f" {ml}"
    if M_CORED:
        b, s, _ = profile(G3 / "NGC5139_output/models" / MODELS[0].split("/")[0] / "infil")
        dark = b + s[list(R).index(100)]
        recs = [{"grid_v3_directory": f"cored {m:.0f}", "grid_v3_kinchi2": float("nan"), "params": {**recs[0]["params"], "m-bh": m, "mscale-sbh": (dark - m) / CORED_100, "rscale-sbh": 1.0}} for m in M_CORED]
    if B16:
        p = recs[0]["params"]
        recs = [
            {
                "grid_v3_directory": f"b16 {m:.0f} {s} {r} {ml}",
                "grid_v3_kinchi2": float("nan"),
                "params": {
                    **p,
                    "m-bh": m,
                    "mscale-sbh": p["mscale-sbh"] if s is None else s,
                    "rscale-sbh": p["rscale-sbh"] if r is None else r,
                    "ml": p["ml"] if ml is None else ml,
                    **dict(zip(("q-stars", "p-stars", "u-stars"), *(shape or [()]))),
                },
            }
            for m, s, r, ml, *shape in B16
        ]
    (PART / "rows.json").write_text(json.dumps(recs, indent=1))
    print(json.dumps(recs, indent=1), "\n=== A5 SETUP COMPLETE ===")


def check_same_potential(out, part, directory):
    """parameters_pot.in must equal the Grid v3 file of the same model except in the start-grid lines (and the size of the central mass, A5B=3)."""
    t = Table.read(out / "all_models.ecsv")
    i = [str(d).strip() for d in t["directory"]].index(directory.strip())
    if M_CORED or B16 or M_LINE:
        new, old = (read_pot(root / "models" / d.split("/")[0] / "infil") for root, d in ((out, directory.strip()), (G3 / "NGC5139_output", MODELS[0])))
        assert REFIT or np.array_equal(new.stars, old.stars)
    if M_CORED:  # same stars and M/L; black hole and remnants as asked
        m, m0 = (p.bh + inside(p.remnants, p, 100)[0] for p in (new, old))
        assert new.ml == old.ml and np.isclose(new.bh, M_CORED[i]) and abs(m / m0 - 1) < 0.03, (new.bh, M_CORED[i], m, m0)
        return
    if B16:  # same stars; black hole, M/L, remnant mass and sizes as asked
        p = json.loads((PART / "rows.json").read_text())[i]["params"]
        unit = Table.read(PART / "input" / HOLLOW if HOLLOW else HERE / CORED if FLAT else G3 / "input/mge_sbh_cmc5e3.ecsv", format="ascii.ecsv")
        got = masses(new.remnants, new).sum() / float(np.sum(2 * np.pi * unit["I"] * (unit["sigma"] * new.pc) ** 2 * unit["q"]))
        if REFIT:
            ref = Table.read(PART / "input" / REFIT[0], format="ascii.ecsv")
            assert len(ref) == len(new.stars) and np.allclose(new.stars[:, 0], ref["I"], atol=0.006) and np.allclose(new.stars[:, 1], ref["sigma"], atol=1e-4)
        assert np.isclose(new.bh, p["m-bh"]) and np.isclose(new.ml, p["ml"]), new
        assert np.allclose(np.sort(new.remnants[:, 1]), np.sort(unit["sigma"]) * p["rscale-sbh"], rtol=1e-3) and abs(got / p["mscale-sbh"] - 1) < 2e-3, (got, p)
        return
    if M_LINE:  # same stars; mass, M/L and remnants as asked
        p, p0 = (r["params"] for r in (json.loads((PART / "rows.json").read_text())[i], json.loads((HERE / "a5_lib/part0/rows.json").read_text())[0]))
        assert np.isclose(new.bh, p["m-bh"]) and np.isclose(new.ml, p["ml"]), new
        s, s0 = (masses(g.remnants, g).sum() for g in (new, old))
        assert abs(s / s0 / (p["mscale-sbh"] / p0["mscale-sbh"]) - 1) < 1e-3, (s, s0)
        return
    a, b = ((root / "models" / d.split("/")[0] / "infil/parameters_pot.in").read_text().splitlines()
            for root, d in ((out, directory.strip()), (G3 / "NGC5139_output", MODELS[i])))
    diff = [(x.split(), y.split()) for x, y in zip(a, b, strict=True) if x.split() != y.split()]
    want = [(str(GRID[k]), str(v)) for k, v in (("nE", 30), ("nI2", 25), ("nI3", 20)) if GRID.get(k, v) != v]
    want = [(str(A_BH[i]), "0.01"), *want] if A_BH else want
    if RIVAL:  # the remnant Gaussians (4 columns) may differ only by the mass scale
        m, s = RIVAL[i]
        g = [(x, y) for x, y in diff if len(x) == 4]
        assert len(g) == 11 and all(x[1:] == y[1:] and abs(float(x[0]) - float(y[0]) * s / 4.060726) < 0.01 + 1e-5 * float(x[0]) for x, y in g), g
        diff = [(x, y) for x, y in diff if len(x) != 4]
        assert float(diff[0][0][0]) == m and diff[0][1][0].startswith("38649.4"), diff[0]
        diff = diff[1:]
    assert [(x[0], y[0]) for x, y in diff] == want, diff


def run():
    sys.path.insert(0, str(W / "dr4std/imbh_diag/bright_tracer"))
    import d3_driver as D

    D.HERE, D.TREE, D.check_potential = HERE, TREE, check_same_potential
    D.main(0, check=False)
    t = Table.read(PART / "NGC5139_output/all_models.ecsv")
    k, k0 = np.asarray(t["kinchi2"], float), np.array([r["grid_v3_kinchi2"] for r in json.loads((PART / "rows.json").read_text())])
    print("real data kinchi2 new", k, "Grid v3", k0, "change", k - k0, flush=True)
    if not BIG:
        print("change of Delta(imbh - null)", (k - k0)[0] - (k - k0)[1], flush=True)


if __name__ == "__main__":
    {"setup": setup, "run": run}[sys.argv[1]]()
