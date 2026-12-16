"""M9: does any w >= 0 satisfy the intrinsic equalities C w = d?  usage: diag_eqfeas.py CACHE W0 MODE
MODE ipm : HiGHS interior point on min |s+|+|s-| s.t. C w + s+ - s- = d, w, s >= 0 (log on).
MODE nnls: L-BFGS-B on 0.5 |C w - d|^2, w >= 0 (from the soft solution W0), relative residual history."""
import sys, time, json
import numpy as np, scipy.sparse as sp
from pathlib import Path
from scipy.optimize import linprog, minimize
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:8.1f}s] {m}", flush=True)
cache = Path(sys.argv[1]); mode = sys.argv[3]
T = json.loads((cache / "meta.json").read_text())["sum_w"]
Q = np.load(cache / "quad.npz"); it = np.char.startswith(Q["tags"].astype(str), "intrinsic")
A = Q["A"][it]; b = Q["b"][it]; del Q
nr = np.linalg.norm(A, axis=1); C = np.ascontiguousarray(A / nr[:, None]); d = b / nr; del A
m, n = C.shape; dn = np.linalg.norm(d)
w0 = np.asarray(np.load(sys.argv[2])["w_new"], float); w0 *= T / w0.sum()
log(f"C {C.shape}; at W0: |Cw-d|/|d| {np.linalg.norm(C @ w0 - d) / dn:.3e}; raw sigma-unit residual rms {np.sqrt(np.mean(((C @ w0 - d) * nr) ** 2)):.3f}")
if mode == "nnls":
    s = 1.0  # plain; rows are unit norm
    def f(w):
        r = C @ w - d
        return 0.5 * float(r @ r), C.T @ r
    w = w0.copy()
    for k in range(40):
        r = minimize(f, w, jac=True, method="L-BFGS-B", bounds=[(0, None)] * n, options=dict(maxiter=500, maxcor=50, ftol=0, gtol=0))
        w = r.x
        res = C @ w - d
        log(f"round {k + 1}: |Cw-d|/|d| {np.linalg.norm(res) / dn:.3e}; sigma-unit rms {np.sqrt(np.mean((res * nr) ** 2)):.3e} max {np.abs(res * nr).max():.3e}; sum w {w.sum():.6f}; support {(w > 0).sum()}")
        np.savez(cache.parent / "diag" / "eqfeas_nnls_005.npz", w=w)
else:
    Cs = sp.csc_matrix(C); del C
    Aeq = sp.hstack([Cs, sp.eye(m), -sp.eye(m)]).tocsc()
    c = np.concatenate([np.zeros(n), np.ones(2 * m)])
    r = linprog(c, A_eq=Aeq, b_eq=d, bounds=(0, None), method="highs-ipm",
                options=dict(disp=True, time_limit=8 * 3600.0, run_crossover="off"))
    log(f"IPM status {r.status} ({r.message}); min L1 {r.fun}; dual-feasible bound (if available) {getattr(r, 'eqlin', None) is not None}")
    if getattr(r, "eqlin", None) is not None:
        y = r.eqlin.marginals  # LP dual: max d.y s.t. C'y <= 0, |y| <= 1 -> d.y > 0 certifies infeasibility of C w = d, w >= 0
        yc = np.clip(y, -1, 1)
        log(f"dual objective d.y {float(d @ yc):.4e}; max(C'y) {float((Cs.T @ yc).max()):.3e} (<= 0 for a valid certificate)")
    if getattr(r, "x", None) is not None:
        w = r.x[:n]; res = Cs @ w - d
        log(f"|Cw-d|/|d| {np.linalg.norm(res) / dn:.3e}; sigma-unit max {np.abs(res * nr).max():.3e}; sum w {w.sum():.6f}")
