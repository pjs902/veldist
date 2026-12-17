#!/usr/bin/env python3
"""Print the IMBH discriminator per regulariser from two audit_reg scorecards.

usage: summarise.py LOW_MBH_scorecard.json HIGH_MBH_scorecard.json [SAVED_KIN_LOW SAVED_KIN_HIGH]
Delta = chi2_kin(low) - chi2_kin(high), unweighted, unregularised (positive favours the IMBH).
Rows where either solve did not converge are flagged and must not be quoted.
Gate: with the saved all_models kinchi2 (kinematics only, SB excluded, as here) given, prod_col003 must
match it to ~100 (cf01 549182.6, 007_001 554663.0); otherwise the cached-Gram path is not a reproduction.
"""
import json
import sys

KIN = ("veldist", "hst_pm", "lvm", "gaia_pm", "rvs")


def load(path):
    c = json.load(open(path))
    out = {}
    for i, name in enumerate(c["variants"]):
        ds = {d: c["datasets"][d]["chi2_unw"][i] for d in KIN if d in c["datasets"]}
        out[name] = (sum(ds.values()), ds, c["solve_meta"][name])
    return out


lo, hi = load(sys.argv[1]), load(sys.argv[2])
if len(sys.argv) == 5 and "prod_col003" in lo and "prod_col003" in hi:
    for lab, card, saved in (("low", lo, float(sys.argv[3])), ("high", hi, float(sys.argv[4]))):
        d = card["prod_col003"][0] - saved
        print(f"GATE {lab}: prod_col003 {card['prod_col003'][0]:.1f} - saved {saved:.1f} = {d:+.1f} -> {'PASS' if abs(d) < 100 else 'FAIL'}")
print(f"{'variant':14s} {'chi2_lo':>10s} {'chi2_hi':>10s} {'Delta':>8s} " + " ".join(f"{d:>8s}" for d in KIN) + "  reg_lo/reg_hi  conv")
for name in lo:
    if name not in hi:
        continue
    (k0, d0, m0), (k1, d1, m1) = lo[name], hi[name]
    conv = "ok" if (m0["success"] and m1["success"]) else f"UNCONVERGED({m0['iters']},{m1['iters']})"
    per = " ".join(f"{d0[d] - d1[d]:+8.0f}" for d in KIN if d in d0)
    print(f"{name:14s} {k0:10.0f} {k1:10.0f} {k0 - k1:+8.0f} {per}  {m0['reg_value']:.0f}/{m1['reg_value']:.0f}  {conv}")
