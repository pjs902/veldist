#!/usr/bin/env python3
"""Read Test 3 results: Delta kinchi2 (best IMBH - best no-IMBH) per variant, per dataset and per radial shell.

Inputs: results/<variant>/*.json from resolve_t3.py (orig = original Grid v3 weights; prod = control re-solve).
Output: prints tables, writes compare_t3.json. Pure reading; runs anywhere with numpy.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DS = ("hst_pm", "gaia_pm", "veldist", "rvs")


def load(variant):
    return [json.loads(p.read_text()) for p in sorted((HERE / "results" / variant).glob("*.json"))]


def kin(rec, ds=None, shell=None):
    d = rec["decomp"]
    if ds is None:
        return d["recon_kinchi2"]
    if shell is None:
        return d["datasets"][ds]["chi2_kin"]
    return d["datasets"][ds]["shells"].get(shell, {}).get("chi2_kin", np.nan)


out = {}
orig = {r["directory"]: r for r in load("orig")}
for v in ("orig", "prod", "quality", "prod_fast", "bright18", "bright18_quality") + tuple(
        sorted(p.name for p in (HERE / "results").iterdir() if p.is_dir() and p.name.startswith(("cut", "faint", "nmatch", "rescale")))):
    recs = load(v)
    if not recs:
        continue
    im = [r for r in recs if r["params"]["m-bh"] >= 2e4]
    no = [r for r in recs if r["params"]["m-bh"] <= 1e3]
    if not im or not no:
        continue
    bi, bn = min(im, key=kin), min(no, key=kin)
    row = {"n_imbh": len(im), "n_noimbh": len(no), "best_imbh": bi["directory"], "best_noimbh": bn["directory"],
           "delta_kin_imbh_minus_noimbh": kin(bi) - kin(bn),
           "delta_by_dataset": {ds: kin(bi, ds) - kin(bn, ds) for ds in DS},
           "delta_hst_by_shell": {s: kin(bi, "hst_pm", s) - kin(bn, "hst_pm", s)
                                  for s in bi["decomp"]["datasets"]["hst_pm"]["shells"]},
           "per_model": [{"dir": r["directory"], "m_bh": round(r["params"]["m-bh"]), "kin": round(kin(r), 2),
                          "hst": round(kin(r, "hst_pm"), 2),
                          "d_kin_vs_orig": round(kin(r) - kin(orig[r["directory"]]), 2) if r["directory"] in orig else None,
                          "d_hst_vs_orig": round(kin(r, "hst_pm") - kin(orig[r["directory"]], "hst_pm"), 2)
                          if r["directory"] in orig else None,
                          "certified": r["solved"].get("meta", {}).get("certified")}
                         for r in sorted(recs, key=kin)]}
    out[v] = row
    print(f"\n== {v}: best IMBH {bi['directory']} - best no-IMBH {bn['directory']}: "
          f"Delta kin = {row['delta_kin_imbh_minus_noimbh']:+.2f}")
    print("   by dataset:", {k: round(x, 2) for k, x in row["delta_by_dataset"].items()})
    print("   HST by shell:", {k: round(x, 2) for k, x in row["delta_hst_by_shell"].items()})
if "prod" in out:
    dev = [m["d_kin_vs_orig"] for m in out["prod"]["per_model"] if m["d_kin_vs_orig"] is not None]
    print(f"\ncontrol (prod re-solve vs original): max |d kin| = {max(map(abs, dev)):.3f}  (should be ~0)")
(HERE / "compare_t3.json").write_text(json.dumps(out, indent=1))
