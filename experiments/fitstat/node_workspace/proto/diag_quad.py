"""Diagnostic M6: which quadratic rows make F stiff. Per tag: row count, row norm |A_r|, data |b|, residual at w0,
and how many rows act as near-hard constraints (curvature 2|A_r|^2 vs the star part).  usage: diag_quad.py CACHE W0"""
import sys, json, numpy as np
from pathlib import Path
C = Path(sys.argv[1]); meta = json.loads((C / "meta.json").read_text()); T = meta["sum_w"]
Q = np.load(C / "quad.npz"); A, b, tags = Q["A"], Q["b"], Q["tags"]
w = np.maximum(np.asarray(np.load(sys.argv[2])["w_new"], float), 0); w *= T / w.sum()
r = A @ w - b; n = A.shape[1]
print(f"A {A.shape}, sum_w {T:.6g}, mean weight T/n {T / n:.3g}", flush=True)
for t in np.unique(tags):
    s = tags == t; nr = np.linalg.norm(A[s], axis=1)
    rel = np.abs(r[s]) / np.maximum(np.abs(b[s]), 1e-300)
    print(f"{t:12s} rows {s.sum():6d}  |A_r| q05/50/95 {np.quantile(nr, [.05, .5, .95])}  |b| q50 {np.median(np.abs(b[s])):.3g}"
          f"  resid^2 sum {float((r[s] ** 2).sum()):.4g}  |r| q50/95 {np.quantile(np.abs(r[s]), [.5, .95])}  |r|/|b| q50 {np.median(rel):.3g}"
          f"  max 2|A_r|^2 {2 * nr.max() ** 2:.3g}", flush=True)
s = tags == "intrinsic/"
if s.any():
    nr = np.linalg.norm(A[s], axis=1); o = np.argsort(nr)[::-1]
    print("intrinsic rows with the largest norms (row index, |A_r|, b, resid, nnz):", flush=True)
    for i in o[:8]:
        k = np.flatnonzero(s)[i]
        print(f"   {k:6d} {nr[i]:.3g} {b[k]:.3g} {r[k]:.3g} {(A[k] != 0).sum()}", flush=True)
    print(f"intrinsic: fraction of rows with |A_r| > 1e-3 max: {(nr > 1e-3 * nr.max()).mean():.3f}; zero rows {(nr == 0).sum()}", flush=True)
