"""Diagnostics M1 (orbit LOSVD widths vs cell) and M2 (where sharpened rows go negative) on a real cache.
usage: diag_rows.py CACHE W0.npz FALLBACK.npz OUT.npz      (read-only; f = 1e-3 as in the solves)"""
import sys, json, numpy as np, scipy.sparse as sp
from pathlib import Path
C, W0, FBf, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
f = 1e-3
meta = json.loads((C / "meta.json").read_text())
T = meta["sum_w"]
w = np.maximum(np.asarray(np.load(W0)["w_new"], float), 0); w *= T / w.sum()
Ss, Su, FB = np.load(C / "stars_sharp.npz"), np.load(C / "stars_us.npz"), np.load(FBf)
QS = (0.05, 0.25, 0.5, 0.75, 0.95)
def wq(x, wt):  # weighted quantiles
    o = np.argsort(x); c = np.cumsum(wt[o]); c /= c[-1]
    return np.round(np.interp(QS, c, x[o]), 3).tolist()
save = {}
for name, m in meta["sets"].items():
    K2, n_ap = m["K2"], m["n_ap"]
    H = sp.load_npz(C / f"H_{name}.npz").astype(np.float64).tocsc()
    nc, n = H.shape
    two = name.endswith("_pm")
    K = int(round(np.sqrt(K2))) if two else K2
    assert (not two) or K * K == K2
    print(f"\n== {name}: {'2D K=%d' % K if two else '1D K=%d' % K}, n_ap {n_ap}, orbits {n}, weighted orbits {(w > 1e-3 * T / n).sum()}", flush=True)
    cell = np.arange(nc) % K2
    cx, cy = (cell // K, cell % K) if two else (cell, np.zeros(nc, int))
    apc = np.arange(nc) // K2
    # ---- M1: per (aperture, orbit) LOSVD width in cell units (Sheppard-corrected: var - 1/12)
    mom = np.zeros((5, n_ap * n))
    for j0 in range(0, n, 3000):
        sub = H[:, j0:j0 + 3000].tocoo()
        key = apc[sub.row].astype(np.int64) * n + sub.col + j0
        x, y, d = cx[sub.row], cy[sub.row], sub.data
        for i, v in enumerate((d, d * x, d * y, d * x * x, d * y * y)):
            mom[i] += np.bincount(key, v, minlength=n_ap * n)
    M0 = mom[0]; ok = M0 > 0
    vx = mom[3][ok] / M0[ok] - (mom[1][ok] / M0[ok]) ** 2 - 1 / 12
    vy = mom[4][ok] / M0[ok] - (mom[2][ok] / M0[ok]) ** 2 - 1 / 12
    sx, sy = np.sqrt(np.maximum(vx, 0)), np.sqrt(np.maximum(vy, 0))
    wt = (M0 * np.tile(w, n_ap))[ok]          # model mass the pair contributes at w0
    print(f"M1 per-orbit width sigma/h, weighted by model mass at w0: axis0 {wq(sx, wt)}" + (f"  axis1 {wq(sy, wt)}" if two else ""), flush=True)
    sm = np.minimum(sx, sy) if two else sx
    print("M1 model-mass fraction in orbit-aperture pairs with min sigma/h < 0.5 / 1 / 2: "
          + " / ".join(f"{wt[sm < t].sum() / wt.sum():.3f}" for t in (0.5, 1, 2)), flush=True)
    sig = (w > 1e-3 * T / n)[np.tile(np.arange(n), n_ap)][ok]
    print(f"M1 unweighted, orbits with weight: axis0 {np.round(np.quantile(sx[sig], QS), 3).tolist()}", flush=True)
    del mom, M0, ok, vx, vy, sx, sy, wt, sig
    # ---- model mixture per aperture at w0
    h = H @ w
    Sa = np.bincount(apc, h, minlength=n_ap)
    mx = np.bincount(apc, h * cx, minlength=n_ap) / Sa; my = np.bincount(apc, h * cy, minlength=n_ap) / Sa
    sxa = np.sqrt(np.maximum(np.bincount(apc, h * cx * cx, minlength=n_ap) / Sa - mx ** 2 - 1 / 12, 1e-6))
    sya = np.sqrt(np.maximum(np.bincount(apc, h * cy * cy, minlength=n_ap) / Sa - my ** 2 - 1 / 12, 1e-6)) if two else np.ones(n_ap)
    # ---- M2: stars, sharpened vs unsharpened p at w0
    ap = Ss[f"{name}_ap"]; assert np.array_equal(ap, Su[f"{name}_ap"])
    mk_ = lambda S: sp.csr_matrix((S[f"{name}_data"], S[f"{name}_indices"], S[f"{name}_indptr"]), shape=(ap.size, nc))
    Ms, Mu = mk_(Ss), mk_(Su)
    star_ap = sxa[ap]
    na = np.bincount(ap, minlength=n_ap)
    print(f"M1 model mixture sigma/h per aperture (star-weighted): axis0 {wq(sxa, na.astype(float) + 1e-12)}"
          + (f"  axis1 {wq(sya, na.astype(float) + 1e-12)}" if two else ""), flush=True)
    ps, pu = Ms @ h, Mu @ h
    mk = np.asarray(Ms.sum(axis=1)).ravel() / K2
    pm = (1 - f) * ps + f * Sa[ap] * mk
    rs = np.asarray(Mu.sum(axis=1)).ravel()
    xs = (Mu @ cx) / rs; ys = (Mu @ cy) / rs
    ev = (Mu @ (cx * cx)) / rs - xs ** 2 - 1 / 12
    err = np.sqrt(np.maximum(ev, 0))                      # star error in cell units (axis 0)
    dist = np.hypot((xs - mx[ap]) / sxa[ap], ((ys - my[ap]) / sya[ap]) if two else 0)
    ix, iy = (np.clip(np.rint(v), 0, K - 1).astype(np.int64) for v in (xs, ys))
    hc = h[ap.astype(np.int64) * K2 + (ix * K + iy if two else ix)]   # cell = cx * K + cy (see cx, cy above)
    peak = np.array([h[a * K2:(a + 1) * K2].max() for a in range(n_ap)])[ap]
    depth = hc / peak                                    # model mass in the star's cell / aperture peak cell
    R = np.hypot(Ss[f"{name}_x"], Ss[f"{name}_y"])[ap] if f"{name}_x" in Ss.files else np.full(ap.size, np.nan)
    bad = pm <= 0
    fbs = np.zeros(ap.size, bool); fbs[FB[f"{name}_stars"] if f"{name}_stars" in FB.files else []] = True
    print(f"M2 stars {ap.size}: sharpened pm <= 0 at w0: {bad.sum()}  (of them in the uniform-weight fallback list: {(bad & fbs).sum()}; list size {fbs.sum()})", flush=True)
    for lbl, sel in (("all", np.ones(ap.size, bool)), ("pm<=0", bad), ("fallback", fbs)):
        if sel.any():
            print(f"   {lbl:8s} n {sel.sum():7d}  dist/sigma {np.round(np.quantile(dist[sel], QS), 2).tolist()}  err/h {np.round(np.quantile(err[sel], QS), 2).tolist()}"
                  f"  cell depth {np.quantile(depth[sel], QS).round(5).tolist()}  R {np.round(np.nanquantile(R[sel], QS), 0).tolist()}", flush=True)
    print("   by dist/sigma: bin, n, frac pm<=0, median ps/pu, 5% ps/pu", flush=True)
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 99)):
        s_ = (dist >= lo) & (dist < hi) & (pu > 0)
        if s_.any():
            r = ps[s_] / pu[s_]
            print(f"     [{lo},{hi}) {s_.sum():7d}  {bad[s_].mean():.5f}  {np.median(r):.4f}  {np.quantile(r, 0.05):.4f}", flush=True)
    print("   by err/h: bin, n, frac pm<=0, median ps/pu", flush=True)
    for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1), (1, 99)):
        s_ = (err >= lo) & (err < hi) & (pu > 0)
        if s_.any():
            print(f"     [{lo},{hi}) {s_.sum():7d}  {bad[s_].mean():.5f}  {np.median(ps[s_] / pu[s_]):.4f}", flush=True)
    save.update({f"{name}_{k}": v for k, v in dict(ps=ps, pu=pu, pm=pm, dist=dist, err=err, depth=depth, R=R, ap=ap).items()})
    del H, Ms, Mu
np.savez(OUT, **save)
