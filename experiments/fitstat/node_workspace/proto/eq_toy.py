"""Toy check of direct_exact.barrier_eq: min -2 sum ln(L w) + |A w - b|^2, w >= 0, C w = d with C rows spanning
10 decades in raw scale (unit-normalised before the solve, as in Problem), sum(w) implied by C. Reference: scipy
trust-constr (independent). Infeasible start from a perturbed w. usage: eq_toy.py [n] [m_eq] [seed]"""
import importlib.util, sys
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
spec = importlib.util.spec_from_file_location("de", W + "/proto/direct_exact_eq.py")
de = importlib.util.module_from_spec(spec); sys.modules["de"] = de; spec.loader.exec_module(de)

n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
m = int(sys.argv[2]) if len(sys.argv) > 2 else 15
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
L = rng.gamma(0.5, size=(400, n)) * (rng.random((400, n)) < 0.3)
L[:, :] += 1e-3
A = rng.standard_normal((10, n)); b = rng.standard_normal(10)
# intrinsic-like rows: nonnegative mass fractions; first row sums to 1 per orbit after mixing -> sum(w) implied
Craw = rng.random((m, n)) * (rng.random((m, n)) < 0.4)
Craw[0] = 1.0 - Craw[1:].sum(0) / max(Craw[1:].sum(0).max(), 1) * 0.5  # positive, makes 1 lie in rowspace via combination
scale = 10.0 ** rng.uniform(0, 10, m)
Craw = Craw * scale[:, None]
w_true = rng.dirichlet(np.ones(n))
dra = Craw @ w_true
T = 1.0
Cs = np.vstack([Craw, np.ones(n)])  # include sum explicitly only for the reference

class Toy:
    def __init__(s):
        nr = np.linalg.norm(Craw, axis=1)
        s.C, s.d = np.vstack([Craw / nr[:, None], np.ones(n) / np.sqrt(n)]), np.concatenate([dra / nr, [T / np.sqrt(n)]])
    def value_grad(s, w, grad=True, parts=True):
        p = L @ w
        if (p <= 0).any(): return np.inf, (np.zeros(n) if grad else None), {}
        s.p = p; r = A @ w - b
        return -2 * np.log(p).sum() + r @ r, (-2 * L.T @ (1 / p) + 2 * A.T @ r if grad else None), {}
    def hess_vec(s, v):
        return 2 * L.T @ ((L @ v) / s.p ** 2) + 2 * A.T @ (A @ v)
    def diag_hessian(s, w):
        return 2 * (L ** 2).T @ (1 / (L @ w) ** 2) + 2 * (A ** 2).sum(0)

P = Toy()
f = lambda w: P.value_grad(w, parts=False)[:2]
ref = minimize(f, w_true, jac=True, method="trust-constr",
               constraints=[LinearConstraint(Cs, np.concatenate([dra, [T]]), np.concatenate([dra, [T]]))],
               bounds=Bounds(0, np.inf), options=dict(gtol=1e-12, xtol=1e-14, maxiter=20000))
Fref = P.value_grad(np.maximum(ref.x, 0), parts=False)[0]
print(f"reference trust-constr: F {ref.fun:.8f} (clipped {Fref:.8f}), constr viol {ref.constr_violation:.2e}, status {ref.status}")
w0 = w_true * np.exp(0.5 * rng.standard_normal(n)); w0 /= w0.sum()
print(f"start: infeasibility {np.linalg.norm(P.C @ w0 - P.d) / np.linalg.norm(P.d):.2e}")
w, F, hist = de.barrier_eq(P, w0, 1e-8, print, mu0=1.0)
print(f"barrier_eq: F {F:.8f}  ref {ref.fun:.8f}  diff {F - ref.fun:.3e}  |w - w_ref|_1 {np.abs(w - ref.x).sum():.2e}  "
      f"raw rel resid max {np.abs((Craw @ w - dra) / dra).max():.2e}  sum w {w.sum():.12f}")
# rigorous certificate: any lam gives s = g + C'lam; for convex F, F* >= F(w) - s.w + min_{feasible w*} s.w* >= F(w) - s.w + T min(0, min s)
mu = hist[-1]["mu"]
g = P.value_grad(w, parts=False)[1]
sw = w / np.sqrt(mu)  # D^-1/2 metric on the central path: s_j ~ mu / w_j
lam = np.linalg.lstsq((P.C * sw).T, -(g - mu / w) * sw, rcond=None)[0]
s = g + P.C.T @ lam
gap = float(s @ w) - T * min(0.0, float(s.min()))
print(f"dual check: min s {s.min():.3e}, s.w {float(s @ w):.3e}, rigorous gap bound {gap:.3e} (n mu {n * mu:.1e})")
assert gap < 1e-5 and hist[-1]["centred"], "barrier_eq: no certificate"
print("OK")
