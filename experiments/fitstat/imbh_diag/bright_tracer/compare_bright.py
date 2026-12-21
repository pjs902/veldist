#!/usr/bin/env python3
"""Doc 21: bright-tracer re-solves (results/cut18.5_btr*) against the MGE-tracer cut18.5 re-solves (doc 20,
t3_pack_nomember/results/cut18.5): Delta kin = best IMBH - best no-IMBH, per dataset and HST shell, and per-model
changes.  Pure reading; writes compare_bright.json."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T3R = HERE.parent / "t3_pack_nomember/results"
DS = ("hst_pm", "gaia_pm", "veldist", "rvs")


def load(d):
    recs = [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))]
    return {r["directory"]: r for r in recs}


def kin(rec, ds=None, shell=None):
    d = rec["decomp"]
    if ds is None:
        return d["recon_kinchi2"]
    if shell is None:
        return d["datasets"][ds]["chi2_kin"]
    return d["datasets"][ds]["shells"].get(shell, {}).get("chi2_kin", np.nan)


def summary(recs):
    im = [r for r in recs.values() if r["params"]["m-bh"] >= 2e4]
    no = [r for r in recs.values() if r["params"]["m-bh"] <= 1e3]
    if not im or not no:
        return None
    bi, bn = min(im, key=kin), min(no, key=kin)
    return {"n": len(recs), "best_imbh": bi["directory"], "best_noimbh": bn["directory"], "delta_kin": kin(bi) - kin(bn),
            "delta_by_dataset": {ds: kin(bi, ds) - kin(bn, ds) for ds in DS},
            "delta_hst_by_shell": {s: kin(bi, "hst_pm", s) - kin(bn, "hst_pm", s)
                                   for s in bi["decomp"]["datasets"]["hst_pm"]["shells"]}}


out = {}
ref = load(T3R / "cut18.5")
out["cut18.5_mge_tracer"] = summary(ref)
for d in sorted(p for p in (HERE / "results").iterdir() if p.is_dir()):
    recs = load(d)
    s = summary(recs)
    if s is None:
        continue
    s["per_model"] = [{"dir": k, "m_bh": round(r["params"]["m-bh"]), "kin": round(kin(r), 2),
                       "d_kin_vs_mge_tracer": round(kin(r) - kin(ref[k]), 2) if k in ref else None,
                       "d_by_dataset": {ds: round(kin(r, ds) - kin(ref[k], ds), 2) for ds in DS} if k in ref else None}
                      for k, r in sorted(recs.items(), key=lambda kv: kin(kv[1]))]
    out[d.name] = s
for k, s in out.items():
    if s:
        print(f"{k}: Delta kin {s['delta_kin']:+.2f} ({s['best_imbh']} / {s['best_noimbh']}); by dataset",
              {a: round(b, 2) for a, b in s["delta_by_dataset"].items()}, "; HST shells",
              {a: round(b, 2) for a, b in s["delta_hst_by_shell"].items()})
(HERE / "compare_bright.json").write_text(json.dumps(out, indent=1))
