#!/usr/bin/env python3
"""Read Test 4: kinchi2 vs M_BH per mock pack, Delta(best IMBH - best no-IMBH) by dataset and radial shell,
next to the real-data numbers (Test 1: same two Grid v3 models on the real pack). Pure reading; numpy only.

Only HST PM and MUSE LOS are mocked; Gaia PM and RVS are the real data in every mock pack, so 'mocked' = hst_pm +
veldist is the clean statistic and the Gaia/RVS columns show real-data tension, not recovery.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DS = ("hst_pm", "veldist", "gaia_pm", "rvs")
SHELLS = ("<10", "10-30", "30-100", "100-300", ">300")
TRUTH_DIR = {"imbh": "orblib_025_011_ml02.52", "null": "orblib_026_006_ml02.45"}
# Test 1 (doc 05): orblib_025_011 minus orblib_026_006 on the real pack, original Grid v3 weights
REAL = {"total": 147.6, "hst_pm": 133.7, "veldist": -14.8, "gaia_pm": 28.0, "rvs": 0.7, "mocked": 118.9,
        "hst_shells": {"<10": 0.4, "10-30": 18.3, "30-100": 46.9, "100-300": 60.8, ">300": 7.3}, "hst_frac_30_300": 0.81}


def kin(rec, ds=None, shell=None):
    d = rec["decomp"]
    if ds is None:
        return d["recon_kinchi2"]
    if ds == "mocked":
        return kin(rec, "hst_pm") + kin(rec, "veldist")
    if shell is None:
        return d["datasets"][ds]["chi2_kin"]
    return d["datasets"][ds]["shells"].get(shell, {}).get("chi2_kin", np.nan)


def pair(a, b):
    return {"best_imbh": a["directory"], "best_noimbh": b["directory"], "delta": kin(a) - kin(b),
            "delta_mocked": kin(a, "mocked") - kin(b, "mocked"),
            "by_dataset": {ds: kin(a, ds) - kin(b, ds) for ds in DS},
            "hst_by_shell": {s: kin(a, "hst_pm", s) - kin(b, "hst_pm", s) for s in SHELLS},
            "muse_by_shell": {s: kin(a, "veldist", s) - kin(b, "veldist", s) for s in SHELLS}}


def summarise(recs, truth):
    im = [r for r in recs if r["params"]["m-bh"] >= 2e4]
    no = [r for r in recs if r["params"]["m-bh"] <= 1e3]
    out = {"n_models": len(recs), "n_imbh": len(im), "n_noimbh": len(no)}
    if im and no:
        for stat, key in (("total", None), ("mocked", "mocked")):
            d = pair(min(im, key=lambda r: kin(r, key)), min(no, key=lambda r: kin(r, key)))
            h = [d["hst_by_shell"][s] for s in SHELLS]
            d["hst_frac_30_300"] = float(np.nansum(h[2:4]) / np.nansum(h)) if np.nansum(h) else float("nan")
            out[f"delta_{stat}"] = d
    tr = {r["directory"]: r for r in recs}
    if all(v in tr for v in TRUTH_DIR.values()):  # the fixed Test 1 pair, like-for-like with REAL
        out["delta_truth_pair"] = pair(tr[TRUTH_DIR["imbh"]], tr[TRUTH_DIR["null"]])
    order = sorted(recs, key=lambda r: kin(r, "mocked"))
    out["truth_rank_mocked"] = next((i for i, r in enumerate(order) if r["directory"] == TRUTH_DIR[truth]), None)
    out["profile"] = [{"dir": r["directory"], "m_bh": round(r["params"]["m-bh"]), "mscale": r["params"]["mscale-sbh"],
                       "kin": round(kin(r), 2), "mocked": round(kin(r, "mocked"), 2), "hst": round(kin(r, "hst_pm"), 2),
                       "muse": round(kin(r, "veldist"), 2), "gaia": round(kin(r, "gaia_pm"), 2),
                       "certified": r["solved"].get("meta", {}).get("certified")} for r in order]
    return out


def show(name, d, real_key):
    print(f"   {name}: total {d['delta']:+.1f} (real +147.6), mocked HST+MUSE {d['delta_mocked']:+.1f} (real +118.9)"
          f"  [{d['best_imbh']} - {d['best_noimbh']}]")
    print("     by dataset:", {k: round(v, 1) for k, v in d["by_dataset"].items()})
    print("     HST by shell:", {k: round(v, 1) for k, v in d["hst_by_shell"].items()}, "real", REAL["hst_shells"])


def main():
    res = {"real_test1": REAL}
    for vd in sorted((HERE / "results").glob("*_s*")):
        recs = [json.loads(p.read_text()) for p in sorted(vd.glob("*.json"))]
        if not recs:
            continue
        s = summarise(recs, vd.name.split("_s")[0])
        res[vd.name] = s
        print(f"\n== {vd.name}: {s['n_models']} models ({s['n_imbh']} IMBH, {s['n_noimbh']} no-IMBH); "
              f"truth rank by mocked chi2 = {s['truth_rank_mocked']}")
        for k in ("delta_total", "delta_mocked", "delta_truth_pair"):
            if k in s:
                show(k, s[k], k)
        print("   kinchi2 vs M_BH (sorted by mocked chi2):")
        for m in s["profile"]:
            print(f"     {m['dir']:24s} M_BH={m['m_bh']:7d} mscale={m['mscale']:.2f} mocked={m['mocked']:9.2f} "
                  f"hst={m['hst']:8.2f} muse={m['muse']:7.2f} gaia={m['gaia']:7.2f} cert={m['certified']}")
    (HERE / "compare_t4.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
