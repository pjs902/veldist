#!/usr/bin/env python3
"""Test X reader: decoupled_sbh/read_decoupled.py on the Test X configs, then Delta(point - extended) side by side
with Test 2 (triaxial, decoupled_sbh/results.json).

Per model: kinchi2, per-dataset / per-HST-shell chi2, M(<r), beta(r) (intrinsic moments) -> test_X/results.json.
Then the comparison -> test_X/compare_x.json. Usage: python read_x.py [--workers 4] [--tags 1,0,1_t400,0_t400]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from astropy.table import Table

HERE = Path(__file__).resolve().parent
DEC = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag/decoupled_sbh")
PAIRS = [("fin0_mbh15000", "fin1_mbh100"), ("fin0_mbh30000", "fin1_mbh100"), ("fin1_mbh15000", "fin1_mbh100"),
         ("fin0_mbh15000", "fin1_mbh15000")]


def hst(v: dict) -> dict:
    return {s: d["chi2_kin"] for s, d in v["datasets"]["hst_pm"]["shells"].items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tags", default="1,0,1_t400,0_t400")
    a = ap.parse_args()
    # only tags with a finished model: the T400 configs have an empty all_models table until run_X.sh t400 is done
    tags = [t for t in a.tags.split(",") if (HERE / f"out_fin{t}/all_models.ecsv").exists()
            and any(bool(r["all_done"]) for r in Table.read(HERE / f"out_fin{t}/all_models.ecsv"))]
    print("reading tags:", tags, flush=True)
    sys.path.insert(0, str(DEC))
    import read_decoupled as rd

    rd.HERE = HERE  # configs + results.json of Test X
    sys.argv = [sys.argv[0], "--workers", str(a.workers), "--tags", ",".join(tags)]
    rd.main()
    x = json.loads((HERE / "results.json").read_text())
    t2 = json.loads((DEC / "results.json").read_text())
    out = {}
    print("\npair (point - extended)              | Test X axisym: dkin [d hst shells]  | Test 2 triaxial: dkin [d hst shells]")
    for suffix, label in (("", "axisym T200"), ("_t400", "triaxial T400")):
        for a_, b_ in PAIRS:
            ka, kb = a_.replace("_mbh", f"{suffix}_mbh"), b_.replace("_mbh", f"{suffix}_mbh")
            if ka not in x or kb not in x:
                continue
            dx = x[ka]["recon_kinchi2"] - x[kb]["recon_kinchi2"]
            d2 = t2[a_]["recon_kinchi2"] - t2[b_]["recon_kinchi2"]
            hx = {s: hst(x[ka])[s] - hst(x[kb])[s] for s in hst(x[ka])}
            h2 = {s: hst(t2[a_])[s] - hst(t2[b_])[s] for s in hst(t2[a_])}
            out[f"{label}: {a_} - {b_}"] = {"test_x": dx, "test2": d2, "hst_shells_x": hx, "hst_shells_t2": h2,
                                            "beta_x": {ka: x[ka]["beta"]["beta"], kb: x[kb]["beta"]["beta"]}}
            print(f"[{label}] {a_} - {b_}: {dx:+7.1f} " + " ".join(f"{v:+.1f}" for v in hx.values())
                  + f" | {d2:+7.1f} " + " ".join(f"{v:+.1f}" for v in h2.values()))
    (HERE / "compare_x.json").write_text(json.dumps(out, indent=1))
    print("wrote", HERE / "compare_x.json")


if __name__ == "__main__":
    main()
