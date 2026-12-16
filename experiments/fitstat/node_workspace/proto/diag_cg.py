"""Diagnostic M3: why barrier-Newton CG stalls. Splits the Hessian into the quadratic rows (2 A'A) and the per-star
part, and counts preconditioned CG iterations at central-path-like points with (a) the solver's diagonal
preconditioner and (b) diagonal + exact 2 A'A (Woodbury). usage: diag_cg.py CACHE TAG W0.npz [FALLBACK]   (read-only)"""
import sys, time, numpy as np
sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto")
from direct_exact import Problem
C, TAG, W0 = sys.argv[1:4]
FBk = dict(fallback=sys.argv[4], fallback_rows="us") if len(sys.argv) > 4 else {}
P = Problem(C, TAG, 1e-3, 6, **FBk)
A = P.A; m, n = A.shape; T = P.meta["sum_w"]
print(f"quadratic rows: {m} x {n}; per tag: {dict(zip(*np.unique(P.tags, return_counts=True)))}", flush=True)
G = 2.0 * (A @ A.T)
ev = np.linalg.eigvalsh(G)[::-1]
print(f"eig(2 A A') top 10 {np.array2string(ev[:10], precision=3)}; #eig > 1e-6*max: {(ev > 1e-6 * ev[0]).sum()}", flush=True)
w0 = np.maximum(np.asarray(np.load(W0)["w_new"], float), 0); w0 *= T / w0.sum()
F0, g0, parts = P.value_grad(w0)
print(f"at w0: F {F0:.3f} parts {parts}", flush=True)
dA = 2.0 * (A ** 2).sum(axis=0)
dS = P.diag_hessian(w0) - dA
on = w0 > 1e-3 * T / n
print(f"diag Hessian on support ({on.sum()} orbits): quad part quantiles {np.quantile(dA[on], [.05, .5, .95]).round(3).tolist()}  star part {np.quantile(dS[on], [.05, .5, .95]).round(3).tolist()}", flush=True)

def pcg(w, mu, prec, iters=400):
    F, g, _ = P.value_grad(w, parts=False)
    D = np.maximum(P.diag_hessian(w), 0) + mu / w ** 2      # also sets pm_last
    G_ = g - mu / w
    nu = float(((1 / D) * G_).sum() / (1 / D).sum()); r = G_ - nu
    pr = prec(w, mu)
    d, res = np.zeros(n), -r; z = pr(res); p = z.copy(); rz = float(res @ z); rz0 = rz; out = {}
    t0 = time.time()
    for k in range(1, iters + 1):
        Hp = P.hess_vec(p) + mu * p / w ** 2
        a = rz / float(p @ Hp); d += a * p; res -= a * Hp; z = pr(res); rzn = float(res @ z)
        p, rz = z + (rzn / rz) * p, rzn
        if k in (10, 30, 100, 200, 400):
            out[k] = f"{rz / rz0:.1e}"
    return out, (time.time() - t0) / iters

def proj(solve):
    def make(w, mu):
        S = solve(w, mu); u = S(np.ones(n)); su = u.sum()
        return lambda v: (lambda z: z - u * (z.sum() / su))(S(v))
    return make

def diag(w, mu):
    D = np.maximum(P.diag_hessian(w), 0) + mu / w ** 2
    return lambda v: v / D

def wood(w, mu):  # (Ds + 2 A'A)^-1, Ds = star-part diagonal + barrier
    Ds = np.maximum(P.diag_hessian(w) - dA, 1e-300) + mu / w ** 2
    AD = A / Ds
    L = np.linalg.cholesky(np.eye(m) / 2 + AD @ A.T)
    import scipy.linalg as sl
    def s(v):
        x = v / Ds
        y = sl.cho_solve((L, True), A @ x)
        return x - (AD.T @ y)
    return s

for mu in (40.0, 4.0):
    r_ = g0 - float(g0 @ w0) / T
    w = np.maximum(w0, np.minimum(np.where(r_ > 0, mu / np.maximum(r_, 1e-300), T / n), T / n)); w *= T / w.sum()
    for lbl, pc in (("diag", proj(diag)), ("diag+A'A", proj(wood))) if m <= 20000 else (("diag", proj(diag)),):
        o, sec = pcg(w, mu, pc)
        print(f"mu {mu} (n mu {n * mu:.3g}) prec {lbl:9s}: rz/rz0 at CG iter {o}  ({sec:.2f} s/iter)", flush=True)
