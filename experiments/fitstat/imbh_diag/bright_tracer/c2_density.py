#!/usr/bin/env python3
"""Doc 24, tests C2 and C1: new stellar density (SEA refit) against the current one on real data, bright-star (cut18.5) pack.

The IMBH and the no-IMBH model of A8, each at three M/L, with both densities: 12 orbit libraries on the Grid v3 start grid. All other
parameters stay fixed. C2T=c2b adds M/L 2.10 and 2.20 (the first run had its best M/L at the lower edge); read combines both trees.
<tree>/part0 = new density, <tree>/part1 = current density; input/mge_refit.ecsv holds the density of that tree
(the fixed name d3_driver.py checks). Usage (run_c2.sh): c2_density.py setup | post K | read
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
HERE = W / "dr4std/imbh_diag/bright_tracer"
PACK = W / "dr4std/imbh_diag/t3_pack_nomember/cut18.5/pack"
MGE = (HERE / "mge/mge_refit_sea.ecsv", PACK / "mge.ecsv")
DENS = ("new", "current")
MODELS = {"imbh": "orblib_025_011/ml02.52/", "null": "orblib_026_006/ml02.45/"}
TREES = {"c2": (2.30, 2.40, 2.50), "c2b": (2.10, 2.20)}
TREE = os.environ.get("C2T", "c2")
ML = TREES[TREE]
SHELLS = ((0, 30), (30, 100), (100, 300), (300, 1e9))


def setup():
    t = Table.read(W / "dr4std/imbh_diag/t3_pack_nomember/grid_v3_selected_rows.ecsv")
    dirs = [str(d).strip() for d in t["directory"]]
    for k in range(2):
        part = HERE / f"{TREE}/part{k}"
        inp = part / "input"
        inp.mkdir(parents=True)  # fails if the tree exists
        for f in sorted(PACK.iterdir()):
            os.symlink(f.resolve(), inp / f.name)
        shutil.copy2(MGE[k], inp / "mge_refit.ecsv")
        c = yaml.safe_load(
            (HERE / "d3_sea/part0/config.yaml").read_text()
        )  # Grid v3 settings, density file mge_refit.ecsv
        assert c["parameter_space_settings"]["reuse_orblib_across_ml"] is False
        c["io_settings"]["input_directory"] = f"{inp}/"
        c["io_settings"]["output_directory"] = f"{part}/NGC5139_output/"
        (part / "config.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        recs = []
        for m in MODELS.values():
            r = t[dirs.index(m)]
            p = {
                q: float(r[q])
                for q in t.colnames
                if q not in ("directory", "time_modified", "grid_v3_row") and t[q].dtype.kind in "fiub"
            }
            recs += [{"grid_v3_directory": m, "params": {**p, "ml": ml}} for ml in ML]
        (part / "rows.json").write_text(json.dumps(recs, indent=1))
    print("=== C2 SETUP COMPLETE ===")


def post(k):
    sys.path[:0] = [str(HERE.parent / "t3_pack_nomember"), str(W / "dynamite_analysis-prod"), str(W / "dynamite-prod")]
    import resolve_t3 as RT

    part = HERE / f"{TREE}/part{k}"
    t = Table.read(part / "NGC5139_output/all_models.ecsv")
    assert len({str(d).split("/")[0] for d in t["directory"]}) == len(t), "two M/L share an orbit library"
    out = []
    for i, (m, ml) in enumerate((m, ml) for m in MODELS for ml in ML):
        assert np.isclose(t["ml"][i], ml)
        d = RT.decompose(part / "config.yaml", i)
        assert abs(d["kinchi2_diff"]) < 0.05
        out.append({"model": m, "ml": ml, "kinchi2": float(t["kinchi2"][i]), "chi2": float(t["chi2"][i]), "decomp": d})
    (part / "c2.json").write_text(json.dumps(out, default=float))
    print(f"=== C2 POST {k} COMPLETE ===")


def vertex(x, y):
    """Minimum of the parabola through the best point and its two nearest; the best point if the minimum is outside their range."""
    i = min(max(int(np.argmin(y)), 1), len(x) - 2)
    x, y = x[i - 1 : i + 2], y[i - 1 : i + 2]
    a, b, c = np.polyfit(x, y, 2)
    x0 = -b / (2 * a) if a > 0 else np.inf
    return (x0, c - b * b / (4 * a), "") if min(x) <= x0 <= max(x) else (x[int(np.argmin(y))], min(y), " AT EDGE")


def hst_shells(d):
    p = d["datasets"]["hst_pm"]["per_ap"]
    r, q = np.array(p["r"]), np.array(p["chi2_kin"])
    return np.array([q[(r >= a) & (r < b)].sum() for a, b in SHELLS])


def read():
    for k in range(2):
        recs, sh = [], {}
        for tree in TREES:
            f = HERE / f"{tree}/part{k}/c2.json"
            recs += json.loads(f.read_text()) if f.exists() else []
        recs.sort(key=lambda r: r["ml"])
        mls = sorted({r["ml"] for r in recs})
        for m in MODELS:
            rr = [r for r in recs if r["model"] == m]
            for r in rr:
                ds = {n: round(v["chi2_kin"], 1) for n, v in r["decomp"]["datasets"].items()}
                sh[m, r["ml"]] = hst_shells(r["decomp"])
                print(
                    f"{DENS[k]} {m} ml {r['ml']} kinchi2 {r['kinchi2']:.1f} chi2 {r['chi2']:.1f} {ds} HST {np.round(sh[m, r['ml']], 1)}"
                )
            for key in ("kinchi2", "chi2"):
                x, y, e = vertex(mls, [r[key] for r in rr])
                print(f"{DENS[k]} {m} best {key} {y:.1f} at ml {x:.3f}{e}")
        for ml in mls:
            print(
                f"{DENS[k]} ml {ml} HST imbh - null by shell {SHELLS[:3]}, >300: {np.round(sh['imbh', ml] - sh['null', ml], 1)}"
            )


if __name__ == "__main__":
    x0, y0, e = vertex((1.0, 2.0, 3.0), [(v - 2.2) ** 2 + 5 for v in (1.0, 2.0, 3.0)])
    assert np.isclose(x0, 2.2) and np.isclose(y0, 5) and not e
    {"setup": setup, "post": lambda: post(int(sys.argv[2])), "read": read}[sys.argv[1]]()
