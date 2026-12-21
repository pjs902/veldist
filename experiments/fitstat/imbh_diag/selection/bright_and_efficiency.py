"""Doc 16 part 2: stratified test restricted to well-measured stars, blending strata, and eps(|v|,mag,R) tables."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import chi2 as chi2dist
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import common as C
df = pd.read_parquet(HERE / "selection_sample.parquet")
cuts = [c for c in df.columns if c.startswith("c_")]
VB = ["0-20", "20-40", "40-60", "60-80", ">80"]

def wilson(k, n, z=1.0):
    p = k / max(n, 1); den = 1 + z * z / max(n, 1); c = (p + z * z / (2 * max(n, 1))) / den
    h = z * np.sqrt(p * (1 - p) / max(n, 1) + z * z / (4 * max(n, 1) ** 2)) / den
    return p, h

def irls(X, y):
    b = np.zeros(X.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); w = np.maximum(p * (1 - p), 1e-9)
        H = X.T @ (X * w[:, None]) + 1e-6 * np.eye(X.shape[1]); s = np.linalg.solve(H, X.T @ (y - p)); b += s
        if np.abs(s).max() < 1e-8: break
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    ll = np.sum(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
    return b, np.linalg.inv(X.T @ (X * np.maximum(p * (1 - p), 1e-9)[:, None]) + 1e-6 * np.eye(X.shape[1])), ll

def X_of(g, strata, vspec):
    cols, names = [np.ones(len(g))], ["const"]
    for s in strata:
        for lv in sorted(g[s].astype(object).where(g[s].notna(), "na").astype(str).unique())[1:]:
            c = (g[s].astype(object).where(g[s].notna(), "na").astype(str) == lv).to_numpy(float)
            if c.std() > 0: cols.append(c); names.append(f"{s}={lv}")
    if vspec == "bins":
        for lv in VB[1:]:
            c = (g.vb == lv).to_numpy(float)
            if c.std() > 0: cols.append(c); names.append(f"v={lv}")
    elif vspec == "lin":  # log-odds slope per 10 km/s
        cols.append(g.v.to_numpy() / 10); names.append("v/10")
    return np.column_stack(cols), names

def test(g, y, strata, vspec="bins"):
    X1, n1 = X_of(g, strata, vspec); X0, _ = X_of(g, strata, None)
    b1, c1, l1 = irls(X1, y); _, _, l0 = irls(X0, y)
    nv = sum(n.startswith("v") for n in n1); st = 2 * (l1 - l0)
    sl = [(float(b1[i]), float(np.sqrt(c1[i, i]))) for i, n in enumerate(n1) if n.startswith("v")]
    return dict(chi2=float(st), dof=nv, p=float(chi2dist.sf(st, nv)) if nv else None, coef=sl)

df["ob"] = pd.cut(df.o, [-1, 0.02, 0.1, 0.3, 1e9], labels=["o0", "o1", "o2", "o3"]).astype(str)
df["mb2"] = pd.cut(df.mag, [-np.inf, 17, 18, 19, 20, 21, 22, np.inf], right=False).astype(str)
df["rb2"] = np.where(df.R < 10, "R<10", "R10-30")
df["nb"] = pd.qcut(df.nn25, 3, labels=False, duplicates="drop").astype(str)
out, lines = {"test": {}, "eps": {}}, []
samples = {"F814W<20, v<60": (df.mag < 20) & (df.v < 60), "F814W<20, v<80": (df.mag < 20) & (df.v < 80),
           "F814W<20, all v": (df.mag < 20), "F814W<21, v<80": (df.mag < 21) & (df.v < 80)}
lines.append("## LRT of |v| bins (and continuous slope per 10 km/s) at fixed finer F814W x R(2) x crowding; blending strata o added for cuts not using o")
for c in cuts:
    out["test"][c] = {}
    for sn, sm in samples.items():
        g = df[sm.to_numpy()].reset_index(drop=True); y = g[c].to_numpy(float)
        if y.sum() < 20 or (1 - y).sum() < 20: out["test"][c][sn] = None; continue
        r = test(g, y, ["mb2", "rb2", "nb"]); r["slope10"] = test(g, y, ["mb2", "rb2", "nb"], "lin")["coef"][0]
        if "o<0.2" not in c and "qa & QFIT" not in c:
            r["with_o"] = test(g, y, ["mb2", "rb2", "nb", "ob"])
        out["test"][c][sn] = r
    lines.append(c[2:].ljust(34) + " | ".join(
        f"{sn}: chi2={r['chi2']:.1f}/{r['dof']} p={r['p']:.2g} slope/10km/s={r['slope10'][0]:+.2f}+-{r['slope10'][1]:.2f}" + (f" [+o: p={r['with_o']['p']:.2g}]" if "with_o" in r else "")
        for sn, r in out["test"][c].items() if r))
# empirical eps table for the candidate cuts
lines.append("\n## eps(|v|, mag, R) = pass fraction +- 1 sigma Wilson [n]")
for c in ("c_HQ (selection_hq_astrometry)", "c_Haeberle qa (all)", "c_HQ | qa (core_tail union)", "c_qa & QFIT>0.95 & o<0.2"):
    out["eps"][c] = {}
    lines.append("-- " + c[2:])
    for rb in ("R<10", "R10-30"):
        for mg in ["[-inf, 17.0)", "[17.0, 18.0)", "[18.0, 19.0)", "[19.0, 20.0)", "[20.0, 21.0)", "[21.0, 22.0)", "[22.0, inf)"]:
            row = []
            for vb in VB:
                k = (df.rb2 == rb) & (df.mb2 == mg) & (df.vb == vb); n = int(k.sum()); kk = int(df.loc[k, c].sum())
                p, h = wilson(kk, n); row.append(dict(v=vb, n=n, k=kk, p=float(p), err=float(h)))
            out["eps"][c][f"{rb}|{mg}"] = row
            lines.append(f"{rb:7s}{mg:14s}" + "  ".join(f"{r['p']:.2f}+-{r['err']:.2f}[{r['n']}]" if r["n"] else "   -   " for r in row))
(HERE / "bright_results.json").write_text(json.dumps(out, indent=1))
(HERE / "bright_tables.txt").write_text("\n".join(lines)); print("\n".join(lines))
