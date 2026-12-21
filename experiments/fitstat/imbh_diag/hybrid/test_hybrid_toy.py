"""Toy check of the hybrid SQP (doc 17): Newton rows reproduce f_c's gradient; the SQP optimum equals a direct
convex solve of the exact J on the simplex; the Frank-Wolfe certificate bounds J - J*. Pure numpy/scipy.
Run: python test_hybrid_toy.py  (or pytest)."""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hybrid_solve import CentralTerm, solve_hybrid  # noqa: E402


class DenseBackend:
    """0.5 |A w - b|^2 + 0.5 sum d w^2 on {w >= 0, sum w = total_mass}; QPs solved directly (SLSQP)."""

    def __init__(self, A, b, d, total_mass):
        self.A, self.b, self.d, self.total_mass = A, b, d, total_mass

    def value_grad(self, w):
        r = self.A @ w - self.b
        return 0.5 * (r @ r + self.d @ (w * w)), self.A.T @ r + self.d * w, {"chi2_kin": float(r @ r)}

    def solve_qp(self, M32, inv_e, bq):
        B = np.vstack([self.A, (M32.astype(np.float64) * inv_e[None, :]).T])
        y = np.r_[self.b, bq]
        H, c = B.T @ B + np.diag(self.d), B.T @ y
        return _simplex_min(lambda w: (0.5 * w @ H @ w - c @ w, H @ w - c), self.total_mass, len(self.d)), True


def _simplex_min(fg, m, n, w0=None):
    w0 = np.full(n, m / n) if w0 is None else w0
    res = minimize(fg, w0, jac=True, method="SLSQP", bounds=[(0, None)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - m, "jac": lambda w: np.ones(n)}],
                   options={"ftol": 1e-15, "maxiter": 2000})
    return np.maximum(res.x, 0.0)


def _toy(seed=1, n=30, n_star=60, n_ap=2):
    rng = np.random.default_rng(seed)
    A = rng.random((50, n))
    b = A @ rng.dirichlet(np.ones(n)) + 0.01 * rng.standard_normal(50)
    d = 1e-3 * np.ones(n)
    M = rng.random((n, n_star + n_ap)) ** 3
    star_ap = rng.integers(0, n_ap, n_star)
    for a in range(n_ap):  # L_a column = sum of that aperture's cells (here: anything positive)
        M[:, n_star + a] = M[:, :n_star][:, star_ap == a].sum(1) / 5.0
    l_obs = M[:, n_star:].mean(0) * 1.1
    c = 1e-3 * rng.random(n_star) + 1e-4
    return DenseBackend(A, b, d, 1.0), CentralTerm(M, star_ap, l_obs, c)


def test_newton_rows_gradient():
    be, ct = _toy()
    w = np.random.default_rng(2).dirichlet(np.ones(len(be.d)))
    inv_e, bq = ct.newton_rows(w)
    R = ct.M * inv_e[None, :]
    g_model = R @ (R.T @ w - bq)
    assert np.allclose(g_model, ct.grad(w), rtol=1e-10, atol=1e-10)
    e = 1e-6 * np.random.default_rng(3).standard_normal(len(w))
    fd = (ct.value(w + e) - ct.value(w - e)) / 2
    assert abs(fd - ct.grad(w) @ e) < 1e-8 * max(1.0, abs(fd))


def test_sqp_matches_direct():
    be, ct = _toy()

    def jfg(w):
        jb, gb, _ = be.value_grad(w)
        return jb + ct.value(w), gb + ct.grad(w)

    w_dir = _simplex_min(jfg, 1.0, len(be.d))
    w_sqp, res = solve_hybrid(be, ct, np.full(len(be.d), 1.0 / len(be.d)), max_iter=30, gap_tol=1e-4, log=lambda s: None)
    j_dir, j_sqp = jfg(w_dir)[0], jfg(w_sqp)[0]
    assert res["converged"], res["history"][-1]
    assert j_sqp <= j_dir + 1e-8, (j_sqp, j_dir)
    gaps = [h["fw_gap"] for h in res["history"]]
    js = [h["J_m2"] for h in res["history"]]
    assert all(2 * j - 2 * j_sqp <= gp + 1e-9 for j, gp in zip(np.array(js) / 2, gaps))  # FW bound holds
    assert all(b <= a + 1e-9 for a, b in zip(js, js[1:]))  # monotone


if __name__ == "__main__":
    test_newton_rows_gradient()
    test_sqp_matches_direct()
    print("ok")
