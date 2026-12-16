"""Positive Gaussian-basis orbit reconstruction (Richardson-Lucy per orbit; Gemini review agy_review_sharpen.txt) vs
exact / flat (unsharpened) / sharpened rows, in the 1D HST-like toy of sharp_domain_toy.py.

Each orbit's cell masses H_k are turned, once, into non-negative amounts C_k on Gaussians of width sb at the cell
centres by RL iterations against A_cb = int_cell N(v | x_b, sb); a star's row is N(v_s | x_b, sqrt(sb^2 + e_s^2)), so
p_s = sum_b Lb_sb C_b w stays a positive linear function of w (convex fit, no domain issue).
Test 1 (M/L proxy): library scaled by s on a grid, argmin_s of the fitted -2lnL per method vs exact.
Test 2 (IMBH proxy): Delta F(B - A) between the library and the library x 1.05.
Both for HST-like errors and for errors x 0.25 (bright stars, where a fixed stencil should over-correct).
    python rl_toy.py [N] [seed]
"""
import importlib.util
import sys
import time

import numpy as np
from scipy.special import erf
from scipy.stats import norm

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
spec = importlib.util.spec_from_file_location("de", W + "/proto/direct_exact.py")
de = importlib.util.module_from_spec(spec)
sys.modules["de"] = de
spec.loader.exec_module(de)
def sharpen_matrix(K, ndim=1):  # = veldist.fitstat.sharpen_matrix (the node env has no veldist)
    return (np.diag(np.full(K, 7.0 / 6.0)) + np.diag(np.full(K - 1, -1.0 / 12.0), 1)
            + np.diag(np.full(K - 1, -1.0 / 12.0), -1))
import pickle  # noqa: E402

K, half = 23, 82.80638794003434
e = np.linspace(-half, half, K + 1)
h = e[1] - e[0]
xc = 0.5 * (e[1:] + e[:-1])
SH = sharpen_matrix(K, ndim=1)
d = pickle.load(open(W + "/c3/hst_add_dump.pkl", "rb"))
err_all = np.concatenate([np.sqrt(b["cov"][:, 0, 0]) for b in d["bins"]])
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 2
SD_LO, SD_HI, MU_MAX = map(float, sys.argv[3].split(",")) if len(sys.argv) > 3 else (2.0, 10.0, 60.0)  # orbit sd range, |mean| max


class Lin:
    def __init__(self, L):
        self.L = L

    def value_grad(self, w, grad=True, parts=True):
        p = self.L @ w
        if (p <= 0).any():
            return np.inf, (np.zeros_like(w) if grad else None), {}
        self.p = p
        return -2 * np.log(p).sum(), (-2 * self.L.T @ (1 / p) if grad else None), {}

    def hess_vec(self, v):
        return 2 * self.L.T @ ((self.L @ v) / self.p ** 2)

    def diag_hessian(self, w):
        p = self.L @ w
        return 2 * (self.L ** 2).T @ (1 / p ** 2)


def fit(L, gap_tol=1e-3):
    """min -2 sum ln(L w) on the simplex: dense log-barrier Newton (200 orbits: the exact 200x200 Hessian is cheap).
    Certificate F - F* <= n mu at a centred point; +inf outside the domain (sharpened rows)."""
    n = L.shape[1]
    w = np.full(n, 1.0 / n)
    p = L @ w
    if (p <= 0).any():
        return np.nan
    F = -2 * np.log(p).sum()
    mu = 1.0
    while True:
        for _ in range(100):
            g = -2 * L.T @ (1 / p) - mu / w
            Hm = 2 * (L.T * (1 / p ** 2)) @ L + np.diag(mu / w ** 2)
            K = np.block([[Hm, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
            d = np.linalg.solve(K, np.concatenate([-g, [0.0]]))[:n]
            lam2 = float(-(g @ d))
            neg = d < 0
            a = min(1.0, 0.99 * float(np.min(-w[neg] / d[neg]))) if neg.any() else 1.0
            phi = F - mu * np.log(w).sum()
            for _ in range(60):
                wt = w + a * d
                pt = L @ wt
                if (pt > 0).all():
                    Ft = -2 * np.log(pt).sum()
                    if Ft - mu * np.log(wt).sum() <= phi - 1e-4 * a * lam2:
                        break
                a *= 0.5
            w, p, F = wt / wt.sum(), pt / wt.sum(), Ft + 2 * L.shape[0] * np.log(wt.sum())
            if lam2 / 2 < 1e-9:
                break
        if n * mu < gap_tol:
            return F
        mu /= 10


def rl_amounts(H, sb, iters):
    """H: cells x orbits (mass per cell). Returns C: basis x orbits, C >= 0, A C ~ H, sum C = sum H."""
    A = np.diff(norm.cdf(e[:, None], xc[None, :], sb), axis=0)  # cells x basis
    C = H.copy()
    norm_ = A.sum(axis=0)[:, None]
    for _ in range(iters):
        C *= (A.T @ (H / np.maximum(A @ C, 1e-300))) / norm_
    return C * (H.sum(0) / np.maximum(C.sum(0), 1e-300))


rng = np.random.default_rng(SEED)
n_orb = 200
mu = rng.uniform(-MU_MAX, MU_MAX, n_orb)
sd = rng.uniform(SD_LO, SD_HI, n_orb)
err0 = rng.choice(err_all, N)
# data drawn from the library itself (true weights on the orbits), so the exact likelihood's argmin is s ~ 1
w_true = rng.dirichlet(np.full(n_orb, 0.5))
comp = rng.choice(n_orb, N, p=w_true)
S_TRUE = 1.00
base = rng.normal(mu[comp], sd[comp])
noise = rng.normal(0, 1, N)
METHODS = sys.argv[5].split(",") if len(sys.argv) > 5 else ["exact", "flat", "sharp", "rl.40/10", "rl.50/10"]
SGRID = np.round(np.arange(0.92, 1.085, 0.02), 3)


def rows(method, v, err, s):
    H = np.diff(norm.cdf(e[:, None], s * mu[None, :], s * sd[None, :]), axis=0)
    if method == "exact":
        return norm.pdf(v[:, None], s * mu[None, :], np.sqrt((s * sd[None, :]) ** 2 + err[:, None] ** 2))
    R = 0.5 * np.diff(erf((e[None, :] - v[:, None]) / (np.sqrt(2) * err[:, None])), axis=1)
    if method == "flat":
        return R @ H / h
    if method == "sharp":
        return R @ SH @ H / h
    sbf, it = method[2:].split("/")
    sb = float(sbf) * h
    C = rl_amounts(H, sb, int(it))
    Lb = norm.pdf(v[:, None], xc[None, :], np.sqrt(sb ** 2 + err[:, None] ** 2))
    return Lb @ C


for lab, ef in (("HST errors", 1.0), ("errors x 0.25", 0.25)):
    err = err0 * ef
    v = S_TRUE * base + noise * err
    keep = np.abs(v) < half
    v, err = v[keep], err[keep]
    t0 = time.time()
    F = {m: np.array([fit(rows(m, v, err, s)) for s in SGRID]) for m in METHODS}
    FB = {m: fit(rows(m, v, err, 1.05)) for m in METHODS}
    print(f"== {lab}: N {v.size}, median err {np.median(err):.2f} km/s (err/h {np.median(err) / h:.2f}), s grid {SGRID.tolist()}  ({time.time() - t0:.0f} s)")
    def amin(f):
        i = int(np.nanargmin(f))
        lo, hi = max(i - 2, 0), min(i + 3, len(SGRID))
        c = np.polyfit(SGRID[lo:hi], f[lo:hi], 2)
        return -c[1] / (2 * c[0]), i in (0, len(SGRID) - 1)
    s_ex = amin(F["exact"])[0]
    i1 = list(SGRID).index(1.0)
    for m in METHODS:
        f = F[m]
        sm, edge = amin(f)
        print(f"  {m:9s} argmin s {sm:.4f}{' (grid edge!)' if edge else ''}  minus exact {sm - s_ex:+.4f}"
              f"  Delta F(1.05 - 1.00) {FB[m] - f[i1]:+8.1f}  feasible {np.isfinite(f).sum()}/{f.size}", flush=True)
