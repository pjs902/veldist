import numpy as np
z = np.load("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/diag/rich_005_008.npz")
g = lambda c, k: z[f"{c}|hst_pm|{k}"]
A, B = "cache_005_s4243b", "cache_008_s4243"
ok = np.ones(g(A, "pf").size, bool)
for c in (A, B):
    ok &= (g(c, "Tf") > 0) & (g(c, "Ts") > 0) & (g(c, "pf") > 0) & (g(c, "ps") > 0)
d = np.maximum(g(A, "dist"), g(B, "dist")); R = g(A, "R")
b = lambda c, p, t, s: -2 * np.log(g(c, p)[s] / g(c, t)[s]).sum()
print("dist bin   region   n        flat dF bias  sharp dF bias  Tf-vs-Ts disagreement")
for lo, hi in ((0, 2), (2, 3), (3, 99)):
    for lbl, rs in (('R<30', R < 30), ('R>=30', R >= 30)):
        s = ok & (d >= lo) & (d < hi) & rs
        dis = -2 * (np.log(g(A, "Tf")[s]).sum() - np.log(g(B, "Tf")[s]).sum()) + 2 * (np.log(g(A, "Ts")[s]).sum() - np.log(g(B, "Ts")[s]).sum())
        print(f"[{lo},{hi})  {lbl:6s} {s.sum():8d}  {b(A,'pf','Tf',s) - b(B,'pf','Tf',s):+10.1f}  {b(A,'ps','Ts',s) - b(B,'ps','Ts',s):+10.1f}  {dis:+10.1f}")
