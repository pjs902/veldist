#!/usr/bin/env python3
"""Extract per-dataset per-shell kinematic chi2 from IMBH-diagnosis results (read-only) -> shells_extract.json.

Sources (node, $W/dr4std/imbh_diag): t3_pack_nomember/results/{orig,prod,prod_fast,quality}/*.json,
t4_injection/results/{imbh,null}_s{0,1}/*.json, decoupled_sbh/results.json (Test 2), test_X/results.json,
test_L/results/*.json. Output: {source: {model: {"m_bh": .., "kin": .., "shells": {ds: {shell: chi2_kin}},
"n_stars": {ds: {shell: n}}}}}.
"""

import json
import sys
from pathlib import Path

D = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/imbh_diag")


def rec(dec: dict) -> dict:
    sh, ns = {}, {}
    for ds, v in dec["datasets"].items():
        sh[ds] = {k: s["chi2_kin"] for k, s in v["shells"].items()}
        ns[ds] = {k: s["n_stars"] for k, s in v["shells"].items()}
    return {
        "m_bh": dec["params"]["m_bh"],
        "kin": dec["table_kinchi2"],
        "params": dec["params"],
        "shells": sh,
        "n_stars": ns,
    }


out: dict = {}
for sub in [
    "t3_pack_nomember/results/orig",
    "t3_pack_nomember/results/prod",
    "t3_pack_nomember/results/prod_fast",
    "t3_pack_nomember/results/quality",
    "t4_injection/results/imbh_s0",
    "t4_injection/results/imbh_s1",
    "t4_injection/results/null_s0",
    "t4_injection/results/null_s1",
]:
    out[sub] = {}
    for f in sorted((D / sub).glob("*.json")):
        j = json.loads(f.read_text())
        dec = j.get("decomp", j)
        if "datasets" in dec:
            out[sub][f.stem] = rec(dec)
for name, path in [("test2", "decoupled_sbh/results.json"), ("testX", "test_X/results.json")]:
    j = json.loads((D / path).read_text())
    out[name] = {k: rec(v) for k, v in j.items() if isinstance(v, dict) and "datasets" in v}
out["test_L"] = {}
for f in sorted((D / "test_L/results").glob("*.json")):
    j = json.loads(f.read_text())
    dec = j.get("decomp", j)
    if "datasets" in dec:
        out["test_L"][f.stem] = rec(dec)
json.dump(out, sys.stdout, indent=1)
