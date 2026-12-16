"""M7: can the intrinsic-mass rows be exact equalities?  usage: diag_eq.py CACHE
(1) rank / redundancy of the unit-normalised intrinsic rows C (and whether sum(w) is implied);
(2) LP feasibility over all orbits: min ||C w - d||_1, w >= 0, sum w = T (HiGHS)."""
import sys, time, json, os
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
from scipy.sparse.linalg import lsqr
from scipy.optimize import linprog
from pathlib import Path

t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)
cache = Path(sys.argv[1])
T = json.loads((cache / "meta.json").read_text())["sum_w"]
Q = np.load(cache / "quad.npz")
tags = Q["tags"]
it = np.char.startswith(tags.astype(str), "intrinsic")
A = sp.csr_matrix(Q["A"][it]); b = Q["b"][it]
del Q
nrm = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
C = sp.diags(1 / nrm) @ A; d = b / nrm
m, n = C.shape
log(f"C {C.shape}, nnz {C.nnz} ({C.nnz / m / n:.3%}), T {T}, zero cols {int((np.diff(C.tocsc().indptr) == 0).sum())}")

# rank of C and whether 1 (sum w) is in its rowspace, from the eigendecomposition of C C' (dense BLAS)
Cd = C.toarray()
G = Cd @ Cd.T
log("G formed")
ev, V = np.linalg.eigh(G)
log(f"eig(CC') min {ev[0]:.3e} max {ev[-1]:.3e}; count < 1e-12/1e-10/1e-8/1e-6 x max: " +
    " ".join(str(int((ev < t * ev[-1]).sum())) for t in (1e-12, 1e-10, 1e-8, 1e-6)))
c1 = Cd.sum(axis=1)  # C 1
for t in (1e-12, 1e-8):
    k = ev > t * ev[-1]
    proj2 = float(((V[:, k].T @ c1) ** 2 / ev[k]).sum())  # ||P_rowspace 1||^2
    log(f"rank cut {t:g}: rank {int(k.sum())}; ||1 - P1||/||1|| = {np.sqrt(max(n - proj2, 0) / n):.3e} (small: sum(w)=T implied)")
np.save(cache.parent / "diag" / "eq_ev_005.npy", ev)
del G, V, Cd
dup = C @ C.T
dup.setdiag(0)
log(f"near-duplicate row pairs (cos > 0.999999): {int((dup.data > 0.999999).sum()) // 2}")

if os.environ.get("NO_LP"):
    sys.exit(0)
# LP feasibility
Cs = C.tocsc()
Aeq = sp.vstack([sp.hstack([Cs, sp.eye(m), -sp.eye(m)]),
                 sp.hstack([sp.csr_matrix(np.ones((1, n))), sp.csr_matrix((1, 2 * m))])]).tocsc()
beq = np.concatenate([d, [T]])
c = np.concatenate([np.zeros(n), np.ones(2 * m)])
log("LP start")
r = linprog(c, A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs", options=dict(disp=False, time_limit=7200))
log(f"LP status {r.status} ({r.message}); min L1 (normalised units) {r.fun:.4e}")
if getattr(r, 'x', None) is not None:
    w = r.x[:n]
    res = C @ w - d
    sig = res * nrm  # residual in the original 1%-error units
    log(f"residual in sigma units: max {np.abs(sig).max():.3e}, rows > 1e-6 sigma {int((np.abs(sig) > 1e-6).sum())}; "
        f"relative |res|/d max {np.abs(res / d).max():.3e}; nnz w {int((w > 0).sum())}")
    np.savez(cache.parent / "diag" / "eq_feas_005.npz", w=w, sig=sig)
