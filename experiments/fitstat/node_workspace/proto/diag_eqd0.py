"""M8c: the feasibility-restoring part d0 = -D^-1 C' S^-1 (C w - d) at the 005 warm start, per floor and mu: its size
relative to w, the max step a keeping w + a d0 >= 0, and where it pushes. Also the minimum-norm (Euclidean, unweighted)
correction's boundary step, which does not depend on the barrier weighting."""
import sys, time, importlib.util
import numpy as np
from scipy.linalg import cho_factor, cho_solve
W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
spec = importlib.util.spec_from_file_location("de", W + "/proto/direct_exact_eq.py")
de = importlib.util.module_from_spec(spec); sys.modules["de"] = de; spec.loader.exec_module(de)
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)
P = de.Problem(sys.argv[1], sys.argv[2], 1e-3, 8, eq_tag="intrinsic")
w0 = np.asarray(np.load(sys.argv[3])["w_new"], float)
n, T = w0.size, P.meta["sum_w"]; C = P.C
def amax(w, d):
    neg = d < 0
    return float(np.min(-w[neg] / d[neg])) if neg.any() else np.inf
G = C @ C.T
cf = cho_factor(G + 1e-14 * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), lower=True)
for floor in (1e-4, 1e-2, 1e-1, 1.0):
    w = np.maximum(w0 / w0.sum() * T, floor * T / n); w *= T / w.sum()
    rp = C @ w - P.d
    e = -C.T @ cho_solve(cf, rp)  # Euclidean min-norm correction
    log(f"floor {floor:g}: |rp|/|d| {np.linalg.norm(rp) / np.linalg.norm(P.d):.2e}; Euclidean d0: |d0|_1/T {np.abs(e).sum() / T:.2e}, step to boundary {amax(w, e):.3e}, residual after {np.linalg.norm(C @ (w + e) - P.d) / np.linalg.norm(P.d):.1e}")
    P.value_grad(w, grad=False, parts=False)
    Dh = np.maximum(P.diag_hessian(w), 0.0)
    for mu in (1000.0 / n, 1e5 / n):
        Dinv = 1 / (Dh + mu / w ** 2)
        S = (C * Dinv) @ C.T; sd = np.sqrt(np.diag(S)); S = S / sd[:, None] / sd[None, :]; S[np.diag_indices_from(S)] += 1e-14
        c2 = cho_factor(S, lower=True, check_finite=False)
        d0 = -Dinv * (C.T @ (cho_solve(c2, rp / sd, check_finite=False) / sd))
        a = amax(w, d0)
        worst = np.argsort(-np.where(d0 < 0, -d0 / w, 0))[:5]
        log(f"   mu {mu:.3g}: D-metric d0 |d0|_1/T {np.abs(d0).sum() / T:.2e}, step to boundary {a:.3e}; worst -d0/w {(-d0 / w)[worst]} at w {w[worst]}")
