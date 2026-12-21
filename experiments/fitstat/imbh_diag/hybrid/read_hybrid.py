#!/usr/bin/env python3
"""Summarise hybrid_solve outputs (doc 17): per library and run, S_hybrid = chi2_kin(bulk) + (-2 ln L_central),
its split, Delta S against M_BH = 100 of the same family, the Test-2 pure-chi2 kinchi2 for comparison,
model-expected vs observed counts of stars faster than 60/70 km/s in the central apertures, and convergence."""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
T2 = json.loads((D.parent / "decoupled_sbh/results.json").read_text())
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
pk = np.load(D / (sys.argv[2] if len(sys.argv) > 2 else "central_prod7_qa.npz"), allow_pickle=True)
speed = np.hypot(pk["pm1"], pk["pm2"])
obs = {s: {v: int((speed[pk["selected"] & ~((s == "minus_haeberle") & pk["haeberle"])] > v).sum()) for v in (60, 70)}
       for s in ("selected", "minus_haeberle")}
obs["haeberle_member"] = obs["selected"]
rows = []
for f in sorted((D / OUT).glob("fin*_row*.json")):
    d = json.loads(f.read_text())
    tag, row = f.stem.split("_row")
    t2 = T2[f"{tag}_mbh{[100, 15000, 30000, 45000][int(row)]}"]
    for k, r in d["runs"].items():
        if r.get("excluded"):
            print(f"{tag} row{row} {k}: EXCLUDED, no orbit reaches member star(s) {r['unhosted']}")
            continue
        sset = k.rsplit("_fbad", 1)[0]
        rows.append(dict(fam=tag, mbh=t2["params"]["m_bh"], run=k, S=r["S_hybrid"], bulk=r["chi2_kin_bulk"],
                         cen=r["central"]["m2lnL_ext"], cen0=r["central_at_production_w"]["m2lnL_ext"],
                         t2=t2["table_kinchi2"], gap=r["history"][-1]["fw_gap"], it=len(r["history"]) - 1,
                         conv=r["converged"], e60=sum(r["tail_expected"][">60"]), e70=sum(r["tail_expected"][">70"]),
                         o60=obs[sset][60], o70=obs[sset][70], fast=r["haeberle_m2lnq"]))
base = {(r["fam"], r["run"]): r["S"] for r in rows if r["mbh"] == 100}
print(f"{'fam':5} {'M_BH':>6} {'run':26} {'S_hyb':>10} {'dS':>8} {'chi2bulk':>10} {'-2lnLc':>10} {'-2lnLc@w0':>10} "
      f"{'T2 kinchi2':>10} {'gap':>7} {'it':>3} {'exp>60':>6} {'obs>60':>6} {'exp>70':>6} {'obs>70':>6}")
for r in rows:
    ds = r["S"] - base.get((r["fam"], r["run"]), np.nan)
    print(f"{r['fam']:5} {r['mbh']:6.0f} {r['run']:26} {r['S']:10.2f} {ds:8.2f} {r['bulk']:10.2f} {r['cen']:10.2f} "
          f"{r['cen0']:10.2f} {r['t2']:10.2f} {r['gap']:7.3f} {r['it']:3d} {r['e60']:6.2f} {r['o60']:6d} {r['e70']:6.2f} {r['o70']:6d}"
          + ("" if r["conv"] else "  NOT CONVERGED"))
    if r["fast"]:
        print("      -2 ln q (Haeberle):", {k: round(v, 2) for k, v in r["fast"].items()})
