"""Doc 16: is the astrometric-quality selection velocity-dependent in the centre of omega Cen? Light local compute.
Usage: python3 selection_vs_velocity.py  -> selection_results.json + selection_tables.txt (same folder)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.table import Table
from scipy.stats import chi2 as chi2dist
from scipy.spatial import cKDTree

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import common as C

P = "/Users/pesmith/research/omegaCen/oMEGACat/HST/fits/"
nat = lambda x: np.asarray(x).astype(np.asarray(x).dtype.newbyteorder("="))  # noqa: E731
FAST_IDS = {532867: "A", 475236: "B", 1422379: "C", 476492: "D", 509644: "E", 476467: "F", 510061: "G"}
d = C.load()
a = Table.read(C.AST, memmap=True)
t8 = Table.read(P + "F814W_photometry.fits", memmap=True)
t6 = Table.read(P + "F625W_photometry.fits", memmap=True)
for k, t in (("814", t8), ("625", t6)):  # row-aligned with astrometry.fits wherever the astrometry ID is real
    ok = nat(a["ID"]) < 999999
    assert np.array_equal(nat(t["ID"])[ok], nat(a["ID"])[ok])
s = d["sel"]
mag_all = nat(t8["corrected_mag"])
perr_all = np.maximum(d["ex"], d["ey"])
rk_all = np.full(len(mag_all), np.nan)  # per-magnitude PM-error percentile over the whole catalogue (0.5 mag bins)
mb = np.floor(mag_all * 2) / 2
okm = np.isfinite(mb) & np.isfinite(perr_all)
rk_all[okm] = pd.Series(perr_all[okm]).groupby(mb[okm]).rank(pct=True).to_numpy()

df = pd.DataFrame({
    "id": d["id"][s], "R": d["R"][s], "v": d["v"][s], "verr": d["verr"][s], "mag": mag_all[s], "nn1": d["nn1"],
    "hq": d["hq"][s], "f": nat(a["hst_pm_hq_flag"])[s] == 1,
    "p814": nat(t8["phot_hq_flag"])[s] == 1, "p625": nat(t6["phot_hq_flag"])[s] == 1,
    "qfit": nat(t8["qfit_weighted_mean"])[s], "o": nat(t8["o_weighted_mean"])[s], "bright": nat(t8["brightlist_flag"])[s],
    "perr_rk": rk_all[s], "chi2m": np.maximum(d["chi2x"][s], d["chi2y"][s]), "perr": perr_all[s],
})
for k, v in C.qa_parts(d, s).items():
    df["qa_" + k] = v
# neighbours within 2.5" (crowding at the scale of the PSF wings / the Haeberle neighbour check)
tree = cKDTree(np.c_[d["x"][np.isfinite(d["x"])], d["y"][np.isfinite(d["x"])]])
df["nn25"] = np.array([len(i) for i in tree.query_ball_point(np.c_[d["x"][s], d["y"][s]], 2.5)]) - 1
df = df[np.isfinite(df.v)].reset_index(drop=True)  # parent: a measured PM
with np.errstate(invalid="ignore"):
    crit = {
        "HQ (selection_hq_astrometry)": df.hq,
        "hst_pm_hq_flag": df.f,
        "phot_hq F814W": df.p814, "phot_hq F625W": df.p625,
        "QFIT>0.95": df.qfit > 0.95, "neighbour o<0.2": df.o < 0.2, "not saturated (brightlist=0)": df.bright == 0,
        "F814W<23 (finite)": df.mag < 23,
        "PM-err pct<0.9 at mag": df.perr_rk < 0.9,
        "nused>=20": df["qa_nused>=20"], "baseline>=20": df["qa_baseline>=20"],
        "(nf-nu)/nf<0.15": df["qa_(nf-nu)/nf<0.15"], "pm_err<0.194": df["qa_pm_err<0.194"],
        "chi2<10 (both axes)": df["qa_chi2<10"], "chi2<5 (both axes)": df.chi2m < 5,
        "Haeberle qa (all)": df["qa_qa"],
        "HQ | qa (core_tail union)": df.hq | df["qa_qa"],
        "HQ & qa": df.hq & df["qa_qa"],
        "qa & phot flags(814,625)": df["qa_qa"] & df.p814 & df.p625,
        "qa & QFIT>0.95 & o<0.2": df["qa_qa"] & (df.qfit > 0.95) & (df.o < 0.2),
    }
crit = {k: np.asarray(v, bool) for k, v in crit.items()}
df["vb"] = pd.cut(df.v, C.VBINS, labels=C.VLAB, right=False)
df["mb"] = pd.cut(df.mag, C.MBINS, labels=C.MLAB, right=False).astype(object).where(np.isfinite(df.mag), "none")
df["rb"] = pd.cut(df.R, [0, 3, 10, 30], labels=["<3", "3-10", "10-30"], right=False)
df["cb"] = pd.qcut(df.nn25, 3, labels=["lo", "mid", "hi"], duplicates="drop") if df.nn25.nunique() > 3 else "x"


def wilson(k, n, z=1.0):
    n = np.asarray(n, float); p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    den = 1 + z * z / np.maximum(n, 1)
    c = (p + z * z / (2 * np.maximum(n, 1))) / den
    h = z * np.sqrt(p * (1 - p) / np.maximum(n, 1) + z * z / (4 * np.maximum(n, 1) ** 2)) / den
    return p, np.where(n > 0, c - h, np.nan), np.where(n > 0, c + h, np.nan)


def irls(X, y, it=50):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        eta = np.clip(X @ b, -30, 30); p = 1 / (1 + np.exp(-eta)); w = np.maximum(p * (1 - p), 1e-9)
        H = X.T @ (X * w[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p)); b += step
        if np.max(np.abs(step)) < 1e-8: break
    eta = np.clip(X @ b, -30, 30); p = 1 / (1 + np.exp(-eta))
    ll = np.sum(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
    cov = np.linalg.inv(X.T @ (X * np.maximum(p * (1 - p), 1e-9)[:, None]) + 1e-6 * np.eye(X.shape[1]))
    return b, cov, ll


def design(g, vcols=True, vmax=None):
    cols = [np.ones(len(g))]
    names = ["const"]
    for var in ("mb", "rb", "cb"):
        for lv in sorted(g[var].astype(str).unique())[1:]:
            cols.append((g[var].astype(str) == lv).to_numpy(float)); names.append(f"{var}={lv}")
    if vcols:
        for lv in C.VLAB[1:]:
            c = (g.vb.astype(str) == lv).to_numpy(float)
            if c.sum() > 0: cols.append(c); names.append(f"v={lv}")
    return np.column_stack(cols), names


def lrt(g, y):
    keep = np.ones(len(g), bool)
    X1, n1 = design(g); X0, _ = design(g, vcols=False)
    # drop zero-variance columns
    nz = X1.std(0) > 0; nz[0] = True; X1 = X1[:, nz]; n1 = [n for n, k in zip(n1, nz) if k]
    nz0 = X0.std(0) > 0; nz0[0] = True; X0 = X0[:, nz0]
    b1, c1, l1 = irls(X1, y); b0, c0, l0 = irls(X0, y)
    nv = sum(n.startswith("v=") for n in n1)
    stat = 2 * (l1 - l0)
    out = dict(stat=float(stat), dof=int(nv), p=float(chi2dist.sf(stat, nv)) if nv else None)
    out["v_coef"] = {n: (float(b1[i]), float(np.sqrt(c1[i, i]))) for i, n in enumerate(n1) if n.startswith("v=")}
    return out


res = {"n_parent": {r: int((df.rb == r).sum()) for r in ["<3", "3-10", "10-30"]}, "tables": {}, "lrt": {}, "counts": {}}
lines = []
# 1. pass fraction vs |v| in R bins (raw)
for name, m in crit.items():
    res["tables"][name] = {}
    lines.append(f"\n## {name}  (overall pass {m.mean():.3f})")
    for rb in ["<3", "3-10", "10-30", "all"]:
        sel = np.ones(len(df), bool) if rb == "all" else (df.rb == rb).to_numpy()
        row = []
        for vl in C.VLAB:
            k = sel & (df.vb == vl).to_numpy(); n = k.sum(); kk = (m & k).sum()
            p, lo, hi = wilson(kk, n)
            row.append(dict(v=vl, n=int(n), k=int(kk), p=float(p), lo=float(lo), hi=float(hi)))
        res["tables"][name][rb] = row
        lines.append(f"R{rb:>6}: " + "  ".join(f"{r['v']}: {r['p']:.3f}+-{(r['hi']-r['lo'])/2:.3f} (n={r['n']})" for r in row))
# 2. LRT of v given mag x crowding x R strata, three samples
mfin = df.mag.notna().to_numpy()
samples = {"R<10, all": (df.R < 10).to_numpy(), "R<30, all": np.ones(len(df), bool),
           "R<10, v<80": ((df.R < 10) & (df.v < 80)).to_numpy(), "R<30, v<80": (df.v < 80).to_numpy(),
           "R<30, finite F814W, v<80": ((df.v < 80) & mfin).to_numpy()}
lines.append("\n## LRT: do |v| bins matter at fixed (F814W bin x crowding x R)? (chi2, dof, p) ")
for name, m in crit.items():
    res["lrt"][name] = {}
    for sn, sm in samples.items():
        g = df[sm].reset_index(drop=True)
        ym = m[sm].astype(float)
        if ym.mean() in (0.0, 1.0) or ym.sum() < 20 or (1 - ym).sum() < 20:
            res["lrt"][name][sn] = None; continue
        r = lrt(g, ym); res["lrt"][name][sn] = r
    lines.append(f"{name:34s} " + " | ".join(f"{sn}: chi2={r['stat']:.1f}/{r['dof']} p={r['p']:.2g}" if r else f"{sn}: n/a" for sn, r in res["lrt"][name].items()))
# 3. magnitude-standardised pass ratio (fast / slow) at fixed mag, R<30 and R<10, finite mag only
lines.append("\n## Direct standardisation: pass(v 60+)/pass(v<20) and pass(40-60..) vs 0-20 at fixed mag bin, finite F814W only, R<30")
res["std_ratio"] = {}
for name, m in crit.items():
    gm = mfin
    out = {}
    for lab, vmask in (("v>=40", df.v >= 40), ("v>=60", df.v >= 60)):
        num = 0.0; var = 0.0; wsum = 0.0; ref_tot = 0.0
        for mbin in C.MLAB:
            for rbn in ["<3", "3-10", "10-30"]:
                cell = gm & (df.mb == mbin).to_numpy() & (df.rb == rbn).to_numpy()
                lo = cell & (df.v < 20).to_numpy(); hi = cell & vmask.to_numpy()
                nl, nh = lo.sum(), hi.sum()
                if nl < 10 or nh < 3: continue
                pl = (m & lo).sum() / nl; ph = (m & hi).sum() / nh
                w = nh
                num += w * (ph - pl); var += w * w * (ph * (1 - ph) / nh + pl * (1 - pl) / nl); wsum += w
        out[lab] = (float(num / wsum), float(np.sqrt(var) / wsum), int(wsum)) if wsum else None
    res["std_ratio"][name] = out
    lines.append(f"{name:34s} " + "  ".join(f"{k}: dP={v[0]:+.3f}+-{v[1]:.3f} (nfast={v[2]})" if v else f"{k}: n/a" for k, v in out.items()))
# 4. pass rate vs magnitude (and v) pooled R<30
lines.append("\n## Pass rate by F814W bin x |v| bin, R<30 (n in brackets) for HQ, qa, HQ|qa")
res["mag_table"] = {}
for name in ("HQ (selection_hq_astrometry)", "Haeberle qa (all)", "HQ | qa (core_tail union)"):
    m = crit[name]; res["mag_table"][name] = {}
    lines.append(f"-- {name}")
    for mbin in C.MLAB + ["none"]:
        row = []
        for vl in C.VLAB:
            k = ((df.mb == mbin) & (df.vb == vl)).to_numpy(); n = k.sum(); kk = (m & k).sum()
            p, lo, hi = wilson(kk, n)
            row.append(dict(v=vl, n=int(n), k=int(kk), p=float(p), lo=float(lo), hi=float(hi)))
        res["mag_table"][name][mbin] = row
        lines.append(f"{mbin:>6}: " + "  ".join(f"{r['p']:.2f}[{r['n']}]" for r in row))
# 5. medians of diagnostics vs v at fixed mag (does chi2 scale with PM size?)
lines.append("\n## median max(chi2x,chi2y), median PM-error [km/s], median nused, median 'o' by F814W bin x |v| (R<30)")
res["diag"] = {}
for mbin in ["<16", "16-17", "17-18", "18-19", "19-20", ">20"]:
    row = []
    for vl in C.VLAB:
        k = ((df.mb == mbin) & (df.vb == vl)).to_numpy()
        row.append(dict(v=vl, n=int(k.sum()), chi2=float(np.nanmedian(df.chi2m[k])) if k.sum() else None,
                        perr_kms=float(np.nanmedian(df.perr[k]) * C.KMS) if k.sum() else None,
                        o=float(np.nanmedian(df.o[k])) if k.sum() else None))
    res["diag"][mbin] = row
    lines.append(f"{mbin:>6}: " + "  ".join(f"[{r['v']}] chi2={r['chi2']:.2f} e={r['perr_kms']:.1f} o={r['o']:.3f} (n={r['n']})" if r["n"] else f"[{r['v']}] -" for r in row))
# 6. counts under each cut
lines.append("\n## Counts inside 3 and 10 arcsec: N, and N with |v|>60,70,80 km/s (measured PM, parent = all measured PM)")
res["counts"]["parent"] = {}
for rr in (3, 10):
    for nm, m in [("parent (any measured PM)", np.ones(len(df), bool))] + list(crit.items()):
        k = (df.R < rr).to_numpy() & m
        row = dict(N=int(k.sum()), **{f"v>{t}": int((k & (df.v > t).to_numpy()).sum()) for t in (60, 70, 80)})
        res["counts"].setdefault(nm, {})[f"R<{rr}"] = row
        lines.append(f"R<{rr:<2} {nm:34s} N={row['N']:5d}  >60:{row['v>60']:4d}  >70:{row['v>70']:4d}  >80:{row['v>80']:4d}")
# 7. Haeberle fast stars: which criteria they pass
lines.append("\n## Haeberle+24 stars A..G: R, v, mag, and pass flags")
fs = {}
for i, l in FAST_IDS.items():
    r = df[df.id == i]
    if len(r) == 0: lines.append(f"{l} ({i}): not in R<30 measured-PM sample"); continue
    j = r.index[0]
    fl = {k: bool(m[j]) for k, m in crit.items()}
    fs[l] = dict(id=i, R=float(df.R[j]), v=float(df.v[j]), mag=float(df.mag[j]), nn25=int(df.nn25[j]), chi2=float(df.chi2m[j]), perr_kms=float(df.perr[j] * C.KMS), flags=fl)
    lines.append(f"{l} ({i}): R={df.R[j]:.2f} v={df.v[j]:.1f} F814W={df.mag[j]:.2f} nn2.5={df.nn25[j]} chi2={df.chi2m[j]:.2f} | fails: " + ", ".join(k for k, v in fl.items() if not v))
res["fast_stars"] = fs
out = df.drop(columns=["cb"]).copy()
for k, m in crit.items():
    out["c_" + k] = m
out["vb"] = out["vb"].astype(str); out["rb"] = out["rb"].astype(str)
out.to_parquet(HERE / "selection_sample.parquet")  # ~30k rows, R<30 measured-PM stars + every cut flag
(HERE / "selection_results.json").write_text(json.dumps(res, indent=1, default=float))
(HERE / "selection_tables.txt").write_text("\n".join(lines))
print("\n".join(lines))
