#!/usr/bin/env python3
"""Test L reader: kinchi2 and per-dataset / per-shell chi2 per (model, lambda); Delta(point - extended) per lambda.

Reads test_L/results/lam<L>__<model>.json (resolve_L.py). Checks the lambda = 0.5 lane against the Test 2
kinchi2 (same library, same config): |diff| must be < SIGMA_MC (2.08, pocoMC kin-only summary; doc 04 (c)).
Writes test_L/compare_L.json. Usage: python compare_L.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIGMA_MC = 2.08
LAMS = ["off", "0p05", "0p5", "5", "50"]
MODELS = ["fin1_mbh100", "fin0_mbh15000", "fin0_mbh30000", "fin1_mbh15000"]
REF = "fin1_mbh100"  # extended inner dark mass, M_BH = 100
SHELLS = ["<10", "10-30", "30-100", "100-300", ">300"]


def summary(rec: dict) -> dict:
    ds = rec["decomp"]["datasets"]
    sh = ds["hst_pm"]["shells"]
    return {"kinchi2": rec["decomp"]["recon_kinchi2"],
            "hst": {s: sh.get(s, {}).get("chi2_kin") for s in SHELLS} | {"total": ds["hst_pm"]["chi2_kin"]},
            "gaia": ds["gaia_pm"]["chi2_kin"], "muse": ds["veldist"]["chi2_kin"], "rvs": ds["rvs"]["chi2_kin"],
            "wall_s": rec["solved"]["wall_s"], "test2_kinchi2": rec["test2_kinchi2"]}


def main() -> None:
    res = {}
    for lk in LAMS:
        for m in MODELS:
            f = HERE / "results" / f"lam{lk}__{m}.json"
            if f.exists():
                res.setdefault(lk, {})[m] = summary(json.loads(f.read_text()))
    out = {"per_lambda": res, "delta_vs_ref": {}, "repro_lam0p5": {}}
    for m, s in res.get("0p5", {}).items():
        d = s["kinchi2"] - s["test2_kinchi2"]
        out["repro_lam0p5"][m] = {"diff": d, "ok": abs(d) < SIGMA_MC}
    hdr = "lam    model            kinchi2  d_ref | d_hst <10  10-30 30-100 100-300  >300  total |  gaia  muse  rvs"
    print(hdr)
    for lk, mods in res.items():
        ref = mods.get(REF)
        for m, s in mods.items():
            d = s["kinchi2"] - ref["kinchi2"] if ref else float("nan")
            dsh = {k: (v - ref["hst"][k]) if (ref and v is not None and ref["hst"][k] is not None) else None
                   for k, v in s["hst"].items()}
            out["delta_vs_ref"].setdefault(lk, {})[m] = {"kinchi2": d, "hst": dsh,
                                                         "gaia": s["gaia"] - ref["gaia"] if ref else None,
                                                         "muse": s["muse"] - ref["muse"] if ref else None}
            print(f"{lk:5s}  {m:15s} {s['kinchi2']:9.1f} {d:+6.1f} | "
                  + " ".join(f"{(dsh[k] if dsh[k] is not None else float('nan')):+6.1f}" for k in [*SHELLS, "total"])
                  + f" | {s['gaia']:5.1f} {s['muse']:5.1f} {s['rvs']:4.1f}")
    print("\nlambda=0.5 reproduction of Test 2 (|diff| < sigma_mc = 2.08):",
          {m: round(v["diff"], 3) for m, v in out["repro_lam0p5"].items()},
          "OK" if all(v["ok"] for v in out["repro_lam0p5"].values()) else "FAIL")
    print("Delta(point fin0_mbh15000 - extended fin1_mbh100) per lambda:",
          {lk: round(v["fin0_mbh15000"]["kinchi2"], 1) for lk, v in out["delta_vs_ref"].items() if "fin0_mbh15000" in v})
    (HERE / "compare_L.json").write_text(json.dumps(out, indent=1))
    print("wrote", HERE / "compare_L.json")


if __name__ == "__main__":
    main()
