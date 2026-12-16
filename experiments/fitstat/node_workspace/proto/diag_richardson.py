"""Diagnostic M4: accuracy of unsharpened (flat) and sharpened star rows on the REAL library, by Richardson
extrapolation in the cell width. At the fitted weights w0, per star: p at the native cells h and at 2h (2x2 cells
merged: star rows summed, orbit masses summed; K odd -> last coarse cell is a half cell, edge only).
Flat error ~ h^2: T_flat = p_h + (p_h - p_2h)/3.  Sharpened error ~ h^4: T_sharp = p_h + (p_h - p_2h)/15.
Where both expansions hold, T_flat = T_sharp (independent check). Per-star error ln(p_h / T); F bias = -2 sum of it.
Two libraries -> the bias of their Delta F.     usage: diag_richardson.py OUT.npz CACHE_A W_A CACHE_B W_B  (read-only)"""
import sys, json, numpy as np, scipy.sparse as sp
from pathlib import Path
OUT = sys.argv[1]; libs = [(Path(sys.argv[i]), sys.argv[i + 1]) for i in (2, 4)]
QS = (0.05, 0.5, 0.95)

def sharpen(a, ndim):  # a: (n_ap, K[, K]); [-1/12, 7/6, -1/12] per axis, truncated at the edges (fitstat.sharpen_matrix)
    for ax in range(1, ndim + 1):
        s = 7.0 / 6.0 * a
        lo = [slice(None)] * a.ndim; hi = [slice(None)] * a.ndim
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        s[tuple(lo)] -= a[tuple(hi)] / 12.0
        s[tuple(hi)] -= a[tuple(lo)] / 12.0
        a = s
    return a

res = {}
for C, W0 in libs:
    meta = json.loads((C / "meta.json").read_text()); T = meta["sum_w"]
    w = np.maximum(np.asarray(np.load(W0)["w_new"], float), 0); w *= T / w.sum()
    Su, Ss = np.load(C / "stars_us.npz"), np.load(C / "stars_sharp.npz")
    for name, m in meta["sets"].items():
        K2, n_ap = m["K2"], m["n_ap"]; two = name.endswith("_pm"); nd = 2 if two else 1
        K = int(round(np.sqrt(K2))) if two else K2
        h = sp.load_npz(C / f"H_{name}.npz").astype(np.float64) @ w
        nc = h.size; ap = Su[f"{name}_ap"]
        rows = lambda S: sp.csr_matrix((S[f"{name}_data"], S[f"{name}_indices"], S[f"{name}_indptr"]), shape=(ap.size, nc))
        Mu, Ms = rows(Su), rows(Ss)
        hk = h.reshape((n_ap,) + (K,) * nd)
        pf, ps = Mu @ h, Ms @ h
        ps_chk = Mu @ sharpen(hk, nd).ravel()
        core = pf > np.quantile(pf, 0.5)
        chk = float(np.max(np.abs(ps_chk[core] / ps[core] - 1)))
        # coarse 2h
        Kc = (K + 1) // 2
        cell = np.arange(nc) % K2; a_ = np.arange(nc) // K2
        cidx = a_ * Kc ** nd + ((cell // K // 2) * Kc + (cell % K) // 2 if two else cell // 2)
        Agg = sp.csr_matrix((np.ones(nc), (np.arange(nc), cidx)), shape=(nc, n_ap * Kc ** nd))
        h2 = Agg.T @ h
        M2 = (Mu @ Agg) / (2 ** nd)
        pf2 = M2 @ h2
        ps2 = M2 @ sharpen(h2.reshape((n_ap,) + (Kc,) * nd), nd).ravel()
        Tf, Ts = pf + (pf - pf2) / 3, ps + (ps - ps2) / 15
        # star position relative to its aperture's model distribution (cell units)
        cx, cy = (cell // K, cell % K) if two else (cell, np.zeros(nc, int))
        Sa = np.bincount(a_, h, minlength=n_ap)
        mom = lambda v: np.bincount(a_, h * v, minlength=n_ap) / Sa
        mx, my = mom(cx), mom(cy)
        sx = np.sqrt(np.maximum(mom(cx * cx) - mx ** 2 - 1 / 12, 1e-6)); sy = np.sqrt(np.maximum(mom(cy * cy) - my ** 2 - 1 / 12, 1e-6))
        rs = np.asarray(Mu.sum(axis=1)).ravel(); xs, ys = (Mu @ cx) / rs, (Mu @ cy) / rs
        dist = np.hypot((xs - mx[ap]) / sx[ap], ((ys - my[ap]) / sy[ap]) if two else 0)
        R = np.hypot(Su[f"{name}_x"], Su[f"{name}_y"])[ap] if f"{name}_x" in Su.files else np.full(ap.size, np.nan)
        res[(C.name, name)] = dict(pf=pf, ps=ps, pf2=pf2, ps2=ps2, Tf=Tf, Ts=Ts, dist=dist, R=R, ap=ap, sx=sx[ap], sy=sy[ap])
        print(f"\n== {C.name} {name}: {ap.size} stars; stencil check (mine vs production sharpened rows, core) max rel diff {chk:.2e}", flush=True)
        print("   dist/sigma   n        med ln(pf/Tf) med ln(ps/Ts) med ln(Tf/Ts) 95%|ln Tf/Ts|  frac Tf<=0 Ts<=0 ps<=0 ps2<=0", flush=True)
        for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 99)):
            s_ = (dist >= lo) & (dist < hi)
            ok = s_ & (Tf > 0) & (Ts > 0) & (pf > 0) & (ps > 0)
            if ok.sum() == 0:
                print(f"   [{lo},{hi})  {s_.sum():8d}  (no star with all p, T > 0)", flush=True)
                continue
            print(f"   [{lo},{hi})  {s_.sum():8d}  {np.median(np.log(pf[ok] / Tf[ok])):+.5f}      {np.median(np.log(ps[ok] / Ts[ok])):+.5f}      "
                  f"{np.median(np.log(Tf[ok] / Ts[ok])):+.5f}      {np.quantile(np.abs(np.log(Tf[ok] / Ts[ok])), .95):.4f}"
                  f"        {(Tf[s_] <= 0).mean():.4f} {(Ts[s_] <= 0).mean():.4f} {(ps[s_] <= 0).mean():.4f} {(ps2[s_] <= 0).mean():.4f}", flush=True)
        ok = (Tf > 0) & (Ts > 0) & (pf > 0) & (ps > 0)
        print(f"   F bias (-2 sum ln(p/T), {ok.sum()} stars with all > 0): flat {-2 * np.log(pf[ok] / Tf[ok]).sum():+.1f}  sharp {-2 * np.log(ps[ok] / Ts[ok]).sum():+.1f}", flush=True)

(a, b) = [c.name for c, _ in libs]
print(f"\n== Delta F bias, {a} - {b} (same stars; stars where all p, T > 0 in both libraries)", flush=True)
for name in json.loads((libs[0][0] / "meta.json").read_text())["sets"]:
    A, B = res[(a, name)], res[(b, name)]
    ok = np.ones(A["pf"].size, bool)
    for Z in (A, B):
        ok &= (Z["Tf"] > 0) & (Z["Ts"] > 0) & (Z["pf"] > 0) & (Z["ps"] > 0)
    def bias(Z, p, Tk, sel):
        return -2 * np.log(Z[p][sel] / Z[Tk][sel]).sum()
    sels = [("all", ok)]
    if np.isfinite(A["R"]).all():
        sels += [('R<30"', ok & (A["R"] < 30)), ('R>=30"', ok & (A["R"] >= 30))]
    for lbl, sel in sels:
        df = bias(A, "pf", "Tf", sel) - bias(B, "pf", "Tf", sel)
        ds = bias(A, "ps", "Ts", sel) - bias(B, "ps", "Ts", sel)
        dT = -2 * (np.log(A["Tf"][sel]).sum() - np.log(B["Tf"][sel]).sum()) + 2 * (np.log(A["Ts"][sel]).sum() - np.log(B["Ts"][sel]).sum())
        print(f"   {name:8s} {lbl:7s} n {sel.sum():7d}  Delta-F bias: flat {df:+8.1f}  sharp {ds:+8.1f}   (T_flat vs T_sharp disagreement in Delta: {dT:+8.1f}); excluded {(~ok).sum()}", flush=True)
np.savez(OUT, **{f"{k[0]}|{k[1]}|{q}": v for k, d in res.items() for q, v in d.items()})
