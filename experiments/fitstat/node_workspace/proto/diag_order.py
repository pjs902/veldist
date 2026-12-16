"""Diagnostic M5: empirical convergence order of flat and sharpened star rows on the real library at w0.
p at h, 2h, 3h (cells merged m x m; padded half cells at the grid edge). For error ~ h^k the ratio
D3/D2 = (3^k - 1)/(2^k - 1): k=2 -> 2.67, k=4 -> 5.33; D_m = -2 sum ln(p_mh / p_h) over a star group (F level).
usage: diag_order.py CACHE W0.npz     (read-only)"""
import sys, json, numpy as np, scipy.sparse as sp
from pathlib import Path
C, W0 = Path(sys.argv[1]), sys.argv[2]

def sharpen(a, nd):
    for ax in range(1, nd + 1):
        s = 7.0 / 6.0 * a
        lo = [slice(None)] * a.ndim; hi = [slice(None)] * a.ndim
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        s[tuple(lo)] -= a[tuple(hi)] / 12.0
        s[tuple(hi)] -= a[tuple(lo)] / 12.0
        a = s
    return a

meta = json.loads((C / "meta.json").read_text()); T = meta["sum_w"]
w = np.maximum(np.asarray(np.load(W0)["w_new"], float), 0); w *= T / w.sum()
Su = np.load(C / "stars_us.npz")
for name, m in meta["sets"].items():
    K2, n_ap = m["K2"], m["n_ap"]; two = name.endswith("_pm"); nd = 2 if two else 1
    K = int(round(np.sqrt(K2))) if two else K2
    h = sp.load_npz(C / f"H_{name}.npz").astype(np.float64) @ w
    nc = h.size; ap = Su[f"{name}_ap"]
    Mu = sp.csr_matrix((Su[f"{name}_data"], Su[f"{name}_indices"], Su[f"{name}_indptr"]), shape=(ap.size, nc))
    cell = np.arange(nc) % K2; a_ = np.arange(nc) // K2
    cx, cy = (cell // K, cell % K) if two else (cell, np.zeros(nc, int))
    P = {}
    for f in (1, 2, 3):
        Kc = -(-K // f)
        cidx = a_ * Kc ** nd + ((cx // f) * Kc + cy // f if two else cx // f)
        Agg = sp.csr_matrix((np.ones(nc), (np.arange(nc), cidx)), shape=(nc, n_ap * Kc ** nd))
        hf = Agg.T @ h; Mf = (Mu @ Agg) / f ** nd
        P[("flat", f)] = Mf @ hf
        P[("sharp", f)] = Mf @ sharpen(hf.reshape((n_ap,) + (Kc,) * nd), nd).ravel()
    Sa = np.bincount(a_, h, minlength=n_ap); mom = lambda v: np.bincount(a_, h * v, minlength=n_ap) / Sa
    mx, my = mom(cx), mom(cy)
    sx = np.sqrt(np.maximum(mom(cx * cx) - mx ** 2 - 1 / 12, 1e-6)); sy = np.sqrt(np.maximum(mom(cy * cy) - my ** 2 - 1 / 12, 1e-6))
    rs = np.asarray(Mu.sum(axis=1)).ravel(); xs, ys = (Mu @ cx) / rs, (Mu @ cy) / rs
    dist = np.hypot((xs - mx[ap]) / sx[ap], ((ys - my[ap]) / sy[ap]) if two else 0)
    R = np.hypot(Su[f"{name}_x"], Su[f"{name}_y"])[ap] if f"{name}_x" in Su.files else np.full(ap.size, 99.0)
    ok = np.all([P[k] > 0 for k in P], axis=0)
    print(f"\n== {name}: {ap.size} stars ({(~ok).sum()} with some p <= 0 excluded). D2, D3 = -2 sum ln(p_mh/p_h); D3/D2: 2.67 if error ~h^2, 5.33 if ~h^4", flush=True)
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 99)):
        for lbl, rsel in (('R<30', R < 30), ('R>=30', R >= 30)):
            s = ok & (dist >= lo) & (dist < hi) & rsel
            if s.sum() < 5:
                continue
            out = []
            for meth in ("flat", "sharp"):
                D2 = -2 * np.log(P[(meth, 2)][s] / P[(meth, 1)][s]).sum()
                D3 = -2 * np.log(P[(meth, 3)][s] / P[(meth, 1)][s]).sum()
                out.append(f"{meth}: D2 {D2:+9.1f} D3 {D3:+9.1f} ratio {D3 / D2:6.2f}")
            print(f"   [{lo},{hi}) {lbl:6s} n {s.sum():7d}   " + "   ".join(out), flush=True)
