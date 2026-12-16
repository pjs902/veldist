"""The reconciled shape points (b/a vs major-axis radius) for the shape plots 02-05 and the fit (run_direct.load_data corrected=True); imported, not run directly.

One loader, `reconciled_shape()`.  Nothing is remeasured; every number is read from a saved table:
  imagers + Gaia (a2 families)  data/R6_refined_q_full.csv (R1's own log-slope plus R5's refined a2 -> q: local quadratic profile and the m = 1.07 R shift; q_corrected := q_refined).
        Columns used: q_raw, q_corrected, err (D53-scaled plotted error x n_used/n_own), err_nsys (cubic-vs-local slope systematic), n_used, n_own.  Plotted error = err (+) err_nsys.
        Rows: DECam-raw and WFI V120 (6 annuli, 199-496'') and Gaia VB21 bright (5 annuli, 330-730'') and 'all' (895, 1095''; plotted dq from data/raw_points.csv scaled by n_used/n_own).
  Gaia DR3 members (S8)         the first-order points of data/raw_points.csv, unchanged (low by <= ~0.005 at q ~ 0.96).
  oMEGACat HST counts           data/s12_q_table.csv (S12): safe tier 111-265'' (kind "main", err = stat (+) sys_nofloor) and the caution points 72, 89''
        (kind "caution", FITTED but weak: err = stat (+) sys_nofloor (+) dq_per_delta0p1, S12's faint-star 10% m=2 completeness sensitivity 0.095 / 0.057).

Returned dict:
  binned   family -> (4, n) array R, q, err, n_points; ground light and Gaia in log-R bins (4 per decade, inverse-variance mean, bin R = weighted geometric mean,
           error 1/sqrt(sum w)); 'HST star counts' = the S12 points unbinned (n = 1)
  rows     DataFrame family, dataset, R, q_old (value plotted before the reconciliation, NaN if none), q, err, kind, fitted
corrected_T(T, tracer) returns a copy of a shape_tracers() entry (data/shape_view_cache.npz) with q and dq replaced by the reconciled values.
"""
import numpy as np
import pandas as pd
import fl_common as F

R6 = F.DATA / "R6_refined_q_full.csv"   # R1 table + q_refined (reconcile/scripts/r6_refined_points.py)
RAW_CACHE = F.DATA / "raw_points.csv"       # per-tracer m=2 points of the v5 fit (figs_v5.shape_tracers, archived)
IMAG = ("DECam-raw", "WFI V120")
GAIA_FAM = "Gaia star counts"


def _raw():
    return pd.read_csv(RAW_CACHE)


def _r1():
    """R6 table with q_corrected set to R5's refined a2 -> q (local quadratic profile + m ~ 1.07 R shift)."""
    d = pd.read_csv(R6)
    d["q_corrected"] = d["q_refined"]
    d["err_nsys"] = d["err_nsys"].fillna(0.0)
    return d


def _bin(R, q, e):
    b = np.floor(np.log10(R) * F.BINS_PER_DEX).astype(int); out = []
    for k in np.unique(b):
        m = b == k; w = 1 / e[m] ** 2
        out.append((np.exp(np.sum(w * np.log(R[m])) / w.sum()), np.sum(w * q[m]) / w.sum(), w.sum() ** -0.5, m.sum()))
    return np.array(out).T


S12 = F.DATA / "s12_q_table.csv"


def _hst_s12():
    """S12 oMEGACat points: (safe rows, caution rows) as lists of (dataset, R, q, err).  safe err = stat (+) sys_nofloor; caution err also (+) dq_per_delta0p1."""
    t = pd.read_csv(S12); e0 = np.hypot(t.stat, t.sys_nofloor)
    safe = [("oMEGACat S12 (safe)", r.R, r.q, e) for r, e in zip(t[t.tier == "safe"].itertuples(), e0[t.tier == "safe"])]
    cau = [("oMEGACat S12 (caution)", r.R, r.q, float(np.hypot(e, r.dq_per_delta0p1))) for r, e in zip(t[t.tier == "caution"].itertuples(), e0[t.tier == "caution"])]
    return safe, cau


def reconciled_shape():
    r1, raw = _r1(), _raw()
    rows = []                                                         # (family, dataset, R, q_old, q, err, kind)
    safe, cau = _hst_s12()
    for ds, R, q, e in safe: rows.append(("HST star counts", ds, R, np.nan, q, e, "main"))
    for ds, R, q, e in cau: rows.append(("HST star counts", ds, R, np.nan, q, e, "caution"))
    for r in r1.itertuples():
        if r.tracer in IMAG and r.used:
            rows.append(("ground light", r.tracer, r.R, r.q_raw, r.q_corrected, float(np.hypot(r.err, r.err_nsys)), "main"))
        elif r.tracer == "Gaia bright" and r.used:
            rows.append((GAIA_FAM, r.tracer, r.R, r.q_raw, r.q_corrected, float(np.hypot(r.err, r.err_nsys)), "main"))
        elif r.tracer == "Gaia all":
            dq = raw[(raw.dataset == "Gaia all")].iloc[np.argmin(abs(raw[raw.dataset == "Gaia all"].R - r.R))].dq
            rows.append((GAIA_FAM, r.tracer, r.R, r.q_raw, r.q_corrected, float(np.hypot(dq * r.n_used / r.n_own, r.err_nsys)), "main"))
    for r in raw[raw.dataset == "S8"].itertuples():
        rows.append((GAIA_FAM, "S8", r.R, r.q, r.q, r.dq, "main"))   # not corrected (R1 does not cover S8)
    D = pd.DataFrame(rows, columns=["family", "dataset", "R", "q_old", "q", "err", "kind"])
    D["fitted"] = D.family != "ground light"      # DECam + WFI is check-only (R7); HST S12 (safe + caution) and Gaia members are fitted
    B = {}
    for f in F.STYLE:
        m = D[(D.family == f) & D.kind.isin(["main", "caution"])].sort_values("R")
        B[f] = np.array([m.R, m.q, m.err, np.ones(len(m))]) if f == "HST star counts" else _bin(m.R.values, m.q.values, m.err.values)
    return dict(binned=B, rows=D)


def corrected_T(T, tracer):
    """Copy of a shape_tracers() entry with q, dq replaced by R1's corrected q and (err (+) err_nsys) where R1 has them."""
    r1 = _r1(); r1 = r1[(r1.tracer == tracer) & r1.q_corrected.notna()]
    out = dict(T); q = np.array(T["q"], float); dq = np.array(T["dq"], float)
    for r in r1.itertuples():
        i = int(np.nanargmin(abs(T["R"] - r.R)))
        if abs(T["R"][i] - r.R) < 0.5:
            q[i] = r.q_corrected; dq[i] = np.hypot(dq[i] * r.n_used / r.n_own, r.err_nsys)
    out["q"], out["dq"] = q, dq
    return out
