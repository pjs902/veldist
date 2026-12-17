#!/usr/bin/env python
"""Unit audit of the weight-solving speed-ups in dynamite-turbo (e7596e8).

Compares, on synthetic matrices with omega-Cen-like sparsity, every new code
path against plain float64 numpy / scipy references:
  1. NormalEquationAccumulator.add hybrid paths (Gustavson sparse rows,
     active-column dsyrk + scatter_add_upper, full dsyrk on gathered dense
     rows, F-order fallback, non-contiguous shell slices) vs A^T A;
  2. _feed_kin_chunks C pack (float32 -> float64, x 1/econ) vs legacy
     copyto + _econ_divide_block path;
  3. _fast_orblib.potrs_lower_f64 vs scipy dpotrs;
  4. scatter_pm_hist_c vs the legacy numpy fancy-index scatter.
Run: OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 DYN_DIR=$W/dynamite-turbo python -u test_a_unit.py
Footprint: 1 core, < 1 GB, < 1 min.
"""
import sys, types, os
# Stub the package __init__ (it imports arviz via dynamite.analysis: >150 s on a loaded node).
import sys, types, os
_D = os.environ["DYN_DIR"] + "/dynamite"
_pkg = types.ModuleType("dynamite"); _pkg.__path__ = [_D]; sys.modules["dynamite"] = _pkg
for _m in ("analysis", "fitstat_pm", "kinematics"):  # heavy (arviz) and unused by these tests
    sys.modules["dynamite." + _m] = types.ModuleType("dynamite." + _m)
import numpy as np
from scipy.linalg.lapack import dpotrf, dpotrs
from dynamite import _fast_orblib
from dynamite.weight_solvers import NormalEquationAccumulator, _feed_kin_chunks, NNLS

assert _fast_orblib.available(), "libfast_orblib.so not loaded"
rng = np.random.default_rng(12345)
fails = []

def check(name, got, ref, tol):
    err = np.max(np.abs(got - ref)) / max(np.max(np.abs(ref)), 1e-300)
    ok = err <= tol
    print(f"{'PASS' if ok else 'FAIL'} {name}: max rel err {err:.3e} (tol {tol:.0e})")
    if not ok:
        fails.append(name)

def make_block(m, n, nnz_per_row, col_window=None, order="C", dtype=np.float64):
    A = np.zeros((m, n), dtype=dtype)
    for i, k in enumerate(nnz_per_row):
        if k == 0:
            continue
        pool = np.arange(n) if col_window is None else np.arange(*col_window)
        cols = rng.choice(pool, size=min(k, pool.size), replace=False)
        A[i, cols] = rng.lognormal(0, 2, size=cols.size)  # decades of spread
    return np.asarray(A, order=order)

def finalize_pair(acc_new, acc_ref, tag):
    Pn, qn, cn, bn = acc_new.finalize()
    Pr, qr, cr, br = acc_ref.finalize()
    check(f"{tag}: raw G (upper, via P*col*col)", Pn * np.outer(cn, cn), Pr * np.outer(cr, cr), 1e-13)
    check(f"{tag}: P", Pn, Pr, 1e-13)
    check(f"{tag}: q", qn, qr, 1e-13)

n = 1500  # >= 512 so the hybrid path is taken; sp_thresh = max(256, n//12) = 256
# --- 1a. C-order block, mixed zero / sparse / dense rows, dense rows on < 60% of columns
nnz = rng.choice([0, 3, 40, 200, 300, 600], size=700)
A1 = make_block(700, n, nnz, col_window=(0, 700))         # active cols <= 700 < 0.6 n
# --- 1b. C-order block whose dense rows span > 60% of columns (gather_rows + full dsyrk)
nnz2 = rng.choice([0, 30, 1200], size=600)
A2 = make_block(600, n, nnz2)
# --- 1c. C-order block, all rows dense (dn_rows == all rows -> dsyrk on A_g.T directly)
A3 = make_block(520, n, np.full(520, 1300))
# --- 1d. F-order block (legacy F path inside hybrid: sparse_ata_upper_f64 + F active cols)
A4 = make_block(800, n, rng.choice([0, 5, 100, 500], size=800), col_window=(200, 900), order="F")
# --- 1e. non-contiguous row slice of an F array (the per-shell intrinsic feed)
big = make_block(1200, n, rng.choice([0, 10, 400], size=1200), order="F")
A5 = big[300:700, :]
blocks = [A1, A2, A3, A4, A5]
for i, A in enumerate(blocks):
    b = rng.normal(size=A.shape[0])
    acc_new = NormalEquationAccumulator(n, active_cols=True)
    acc_ref = NormalEquationAccumulator(n, active_cols=False)  # legacy: plain dsyrk
    acc_new.add(A, b)
    acc_ref.add(A, b)
    # independent numpy reference on the upper triangle
    G_np = A.T @ A
    check(f"block{i} hybrid upper(G) vs numpy", np.triu(acc_new.G), np.triu(G_np), 1e-13)
    finalize_pair(acc_new, acc_ref, f"block{i} hybrid vs legacy-dsyrk")

# --- 1f. multi-block accumulation + reuse of the G_sub buffer across different k
acc_new = NormalEquationAccumulator(n, active_cols=True)
acc_ref = NormalEquationAccumulator(n, active_cols=False)
G_np = np.zeros((n, n))
for A in [A1, A3, A1[:600], A2, A4]:
    b = rng.normal(size=A.shape[0])
    acc_new.add(A, b); acc_ref.add(A, b); G_np += A.T @ A
check("multi-block hybrid upper(G) vs numpy", np.triu(acc_new.G), np.triu(G_np), 1e-13)
finalize_pair(acc_new, acc_ref, "multi-block")

# --- 2. _feed_kin_chunks: C pack (float32 src) vs legacy copy + econ divide
ws = types.SimpleNamespace(gram_chunk_rows=256, gram_active_cols=True,
                           direc_with_ml="synthetic", logger=None)
ws._econ_divide_block = types.MethodType(NNLS._econ_divide_block, ws)
n_rows = 900
src = make_block(n, n_rows, rng.choice([0, 2, 50, 700], size=n), dtype=np.float32)  # (n_orbs, rows), C
econ = rng.uniform(0.01, 3.0, size=n_rows)
bk = rng.normal(size=n_rows)
acc_c = NormalEquationAccumulator(n, active_cols=True)
_feed_kin_chunks(ws, acc_c, src, econ, bk, 1)
ws.gram_active_cols = False  # forces the legacy branch (F block, copyto, econ divide)
acc_l = NormalEquationAccumulator(n, active_cols=False)
_feed_kin_chunks(ws, acc_l, src, econ, bk, 1)
Aref = (src.astype(np.float64).T / econ[:, None])
check("feed_kin_chunks C-pack G vs numpy", np.triu(acc_c.G), np.triu(Aref.T @ Aref), 1e-13)
check("feed_kin_chunks C-pack v vs legacy v", acc_c.v, acc_l.v, 1e-13)
finalize_pair(acc_c, acc_l, "feed_kin_chunks C-pack vs legacy")

# --- 3. potrs_lower_f64 vs dpotrs (p >= 2048 triggers it in AdmmNonNegSolver)
p = 2600
X = rng.normal(size=(p + 50, p))
M = X.T @ X / p + 0.3 * np.eye(p)
C, info = dpotrf(np.array(M, order="F"), lower=1, clean=0, overwrite_a=0)
assert info == 0
for t in range(3):
    rhs = rng.normal(size=p)
    x_omp = _fast_orblib.potrs_lower_f64(C, rhs)
    x_ref = dpotrs(C, rhs.reshape(p, 1), lower=1)[0].ravel()
    check(f"potrs_lower_f64 vs dpotrs (rhs {t})", x_omp, x_ref, 1e-11)
    check(f"potrs_lower_f64 residual |Mx-b|/|b| (rhs {t})", M @ x_omp, rhs, 1e-10)

# --- 4. scatter_pm_hist_c vs legacy fancy-index scatter, on a synthetic Fortran pm file buffer
norb, n_ap_file, nv0, nv1 = 37, 5, 9, 11
recs, meta = [], []
pos32 = 0
def rec(payload_bytes):
    return np.int32(len(payload_bytes)).tobytes() + payload_bytes + np.int32(len(payload_bytes)).tobytes()
buf = bytearray()
start = np.zeros(norb * n_ap_file, np.int64); iv0 = start.copy(); iv1 = start.copy(); n0 = start.copy(); nvv = start.copy()
vals_all = {}
for k in range(norb * n_ap_file):
    if rng.random() < 0.3:
        buf += rec(np.array([1, 1, 0, 0], np.int32).tobytes())  # empty (imin > imax)
        continue
    a0, a1 = rng.integers(-4, 1), rng.integers(-5, 1)
    b0, b1 = rng.integers(a0, 5), rng.integers(a1, 6)
    buf += rec(np.array([a0, a1, b0, b1], np.int32).tobytes())
    vals = rng.random((b0 - a0 + 1) * (b1 - a1 + 1))
    start[k] = (len(buf) + 4) // 4
    iv0[k], iv1[k], n0[k], nvv[k] = a0, a1, b0 - a0 + 1, vals.size
    buf += rec(vals.tobytes())
    vals_all[k] = vals
bufa = np.frombuffer(bytes(buf), dtype=np.uint8)
w = _fast_orblib.walk_pm_records(bufa, norb * n_ap_file)
for name, x, y in zip(["start", "ivmin0", "ivmin1", "n0", "nv"], w, [start, iv0, iv1, n0, nvv]):
    if not np.array_equal(x[nvv > 0], y[nvv > 0]) or not np.all(x[nvv == 0] == 0) and name == "nv":
        fails.append("walk_pm_records " + name); print("FAIL walk_pm_records", name)
kept = np.array([0, 2, 3, 4]); loc = np.array([0, 1, 2, 3]); c0, c1 = 4, 5
out = np.zeros((norb, nv0, nv1, kept.size))
_fast_orblib.scatter_pm_hist(bufa, norb, n_ap_file, kept, loc, start, iv0, iv1, n0, nvv, c0, c1, out)
ref = np.zeros_like(out)
for o in range(norb):
    for j, s in enumerate(kept):
        k = o * n_ap_file + s
        if nvv[k] == 0:
            continue
        h = vals_all[k].reshape((n0[k], -1), order="F")
        ref[o, iv0[k] + c0: iv0[k] + c0 + h.shape[0], iv1[k] + c1: iv1[k] + c1 + h.shape[1], loc[j]] = h
print(("PASS" if np.array_equal(out, ref) else "FAIL") + " scatter_pm_hist_c bit-identical to reference scatter")
if not np.array_equal(out, ref):
    fails.append("scatter_pm_hist")

# --- 5. streamed read() walkers (walk_*_fd_c) vs the in-memory walkers on the same bytes
import tempfile
with tempfile.NamedTemporaryFile(dir=os.environ.get("AUD_TMP", "."), suffix=".dat", delete=True) as fh:
    fh.write(bytes(buf)); fh.flush()
    wf = _fast_orblib.walk_pm_records_file(fh.name, norb * n_ap_file)
    same = all(np.array_equal(x, y) for x, y in zip(wf, w))
    print(("PASS" if same else "FAIL") + " walk_pm_records_file (16 MB read()) identical to in-memory walk")
    if not same:
        fails.append("walk_pm_records_file")
# 1D losvd file: header record + (ivmin, ivmax) records + payloads
hdr = rec(np.arange(5, dtype=np.int32).tobytes())
lb = bytearray(hdr)
for k in range(400):
    if rng.random() < 0.3:
        lb += rec(np.array([3, 1], np.int32).tobytes()); continue
    a = int(rng.integers(-8, 1)); b_ = int(rng.integers(a, 9))
    lb += rec(np.array([a, b_], np.int32).tobytes()) + rec(rng.random(b_ - a + 1).tobytes())
lba = np.frombuffer(bytes(lb), dtype=np.uint8)
wm = _fast_orblib.walk_losvd_records(lba, len(hdr), 400)
with tempfile.NamedTemporaryFile(dir=os.environ.get("AUD_TMP", "."), suffix=".dat", delete=True) as fh:
    fh.write(bytes(lb)); fh.flush()
    wl = _fast_orblib.walk_losvd_records_file(fh.name, len(hdr), 400)
same = all(np.array_equal(x, y) for x, y in zip(wl, wm))
print(("PASS" if same else "FAIL") + " walk_losvd_records_file identical to in-memory walk")
if not same:
    fails.append("walk_losvd_records_file")
print("\nSUMMARY:", "ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
