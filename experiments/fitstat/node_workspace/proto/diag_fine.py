"""Diagnostic M10: certify the h-grid HST star rows with the h/1.96 library (hf45: same orbits, HST grid 45x45 vs 23x23).
At the fixed coarse optima w0 (dx_00X_c), per star: coarse flat/sharp p (from diag_richardson's npz) vs fine flat/sharp p.
Truth: T_ff = pF + (pF - pf)/(r^2 - 1) (flat, h^2, coarse+fine; r = h/h_fine), T_ss = pS + (pS - ps)/(r^4 - 1) (sharp, h^4).
Fine p are scaled by r^2 (p ~ cell area). HST only (Gaia/MUSE grids unchanged).
usage: diag_fine.py RICH.npz OUT.npz COARSE_A FINE_A W_A COARSE_B FINE_B W_B   (read-only)"""
import sys, json, numpy as np, scipy.sparse as sp
from pathlib import Path
rich = np.load(sys.argv[1]); OUT = sys.argv[2]
libs = [(Path(sys.argv[i]), Path(sys.argv[i + 1]), sys.argv[i + 2]) for i in (3, 6)]
name = "hst_pm"
res = {}
for C, Fc, W0 in libs:
    mc, mf = (json.loads((d / "meta.json").read_text())["sets"][name] for d in (C, Fc))
    r = np.sqrt(mf["K2"]) / np.sqrt(mc["K2"])          # same velocity range -> h/h_fine = K_fine/K
    w = np.maximum(np.asarray(np.load(W0)["w_new"], float), 0); w *= json.loads((Fc / "meta.json").read_text())["sum_w"] / w.sum()
    Su, Ss = np.load(Fc / "stars_us.npz"), np.load(Fc / "stars_sharp.npz")
    apc = np.load(C / "stars_us.npz")[f"{name}_ap"]
    assert np.array_equal(Su[f"{name}_ap"], apc), "star order differs"
    H = sp.load_npz(Fc / f"H_{name}.npz")
    h = H @ w; del H
    nc = h.size
    rows = lambda S: sp.csr_matrix((S[f"{name}_data"], S[f"{name}_indices"], S[f"{name}_indptr"]), shape=(apc.size, nc))
    pF, pS = r * r * (rows(Su) @ h), r * r * (rows(Ss) @ h)
    k = f"{C.name}|{name}|"
    pf, ps, Tf, Ts, dist, R = (rich[k + q] for q in ("pf", "ps", "Tf", "Ts", "dist", "R"))
    Tff = pF + (pF - pf) / (r ** 2 - 1); Tss = pS + (pS - ps) / (r ** 4 - 1)
    res[C.name] = d = dict(pf=pf, ps=ps, pF=pF, pS=pS, Tf=Tf, Ts=Ts, Tff=Tff, Tss=Tss, dist=dist, R=R)
    core = (dist < 1) & (ps > 0) & (pS > 0)
    print(f"\n== {C.name} -> {Fc.name}: r = {r:.5f}; core median ps_coarse/pS_fine = {np.median(ps[core] / pS[core]):.6f} (1 if the scale is right)", flush=True)
    print("   dist/sigma      n   med ln(x / T_ff) for x = pf, pF, ps, pS, Tf(h/2h), Ts(h/2h), T_ss     frac pS<=0", flush=True)
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 99)):
        s = (dist >= lo) & (dist < hi)
        ok = s & np.all([d[q] > 0 for q in ("pf", "pF", "ps", "pS", "Tf", "Ts", "Tff", "Tss")], axis=0)
        if ok.sum() == 0: print(f"   [{lo},{hi}) {s.sum():8d}  (none with all > 0)"); continue
        med = [np.median(np.log(d[q][ok] / Tff[ok])) for q in ("pf", "pF", "ps", "pS", "Tf", "Ts", "Tss")]
        print(f"   [{lo},{hi}) {s.sum():8d}  " + " ".join(f"{m:+.5f}" for m in med) + f"   {(pS[s] <= 0).mean():.4f}", flush=True)

a, b = (c.name for c, _, _ in libs); A, B = res[a], res[b]
ok = np.ones(A["pf"].size, bool)
for Z in (A, B):
    ok &= np.all([Z[q] > 0 for q in ("pf", "pF", "ps", "pS", "Tff", "Tss")], axis=0)
print(f"\n== {a} - {b}, HST, {ok.sum()} stars with all p, T > 0 in both (excluded {(~ok).sum()})", flush=True)
print("   region      n      Delta F = -2 sum ln p_A/p_B for p = pf, pF, ps, pS, T_ff, T_ss  | bias vs T_ff: pf, pF, ps, pS", flush=True)
for lbl, sel in (("all", ok), ('R<30"', ok & (A["R"] < 30)), ('R>=30"', ok & (A["R"] >= 30))):
    D = {q: -2 * (np.log(A[q][sel]).sum() - np.log(B[q][sel]).sum()) for q in ("pf", "pF", "ps", "pS", "Tff", "Tss")}
    print(f"   {lbl:7s} {sel.sum():7d}  " + " ".join(f"{D[q]:+9.1f}" for q in ("pf", "pF", "ps", "pS", "Tff", "Tss"))
          + "  | " + " ".join(f"{D[q] - D['Tff']:+8.1f}" for q in ("pf", "pF", "ps", "pS")), flush=True)
np.savez(OUT, **{f"{k}|{q}": v for k, d in res.items() for q, v in d.items()})
