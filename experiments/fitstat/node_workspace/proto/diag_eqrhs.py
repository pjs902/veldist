"""M8b: the real Newton rhs at the warm start (floor 1e-4, mu 1000/n): how much of G = g - mu/w lies in range(C') (absorbed
by the multipliers), and PCG with vs without the residual update r <- r - C' S^-1 C D^-1 r (Gould-Hribar-Nocedal)."""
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
n, T = w0.size, P.meta["sum_w"]; C = P.C; mu = 1000.0 / n
w = np.maximum(w0 / w0.sum() * T, 1e-4 * T / n); w *= T / w.sum()
F, g, _ = P.value_grad(w, parts=False)
D = np.maximum(P.diag_hessian(w), 0.0) + mu / w ** 2; Dinv = 1 / D
P.value_grad(w, grad=False, parts=False)
S = (C * Dinv) @ C.T; sd = np.sqrt(np.diag(S)); S = S / sd[:, None] / sd[None, :]; S[np.diag_indices_from(S)] += 1e-14
cf = cho_factor(S, lower=True, check_finite=False)
Ss = lambda y: cho_solve(cf, y / sd, check_finite=False) / sd
rng_part = lambda r: C.T @ Ss(C @ (Dinv * r))  # D^-1-metric range(C') component of r
G = g - mu / w
Gr = rng_part(G)
nD = lambda r: float(np.sqrt(r @ (Dinv * r)))
log(f"|G|_D^-1 {nD(G):.3e}; range(C') part {nD(Gr):.3e}; null part {nD(G - Gr):.3e} (ratio {nD(G - Gr) / nD(G):.2e})")
Hv = lambda x: P.hess_vec(x) + mu * x / w ** 2
def proj(v):
    x = Dinv * v
    for _ in range(2): x = x - Dinv * (C.T @ Ss(C @ x))
    return x
for upd in (False, True):
    res = -G.copy()
    if upd: res -= rng_part(res)
    d = np.zeros(n); z = proj(res); p = z.copy(); rz = float(res @ z); rz0 = rz; hist = []
    for it in range(100):
        Hp = Hv(p); pHp = float(p @ Hp)
        if pHp <= 0: hist.append("pHp<=0"); break
        a = rz / pHp; d += a * p; res = res - a * Hp
        if upd: res -= rng_part(res)
        z = proj(res); rzn = float(res @ z); p = z + (rzn / rz) * p; rz = rzn
        if it + 1 in (5, 10, 20, 40, 70, 100): hist.append(f"{it + 1}:{rz / rz0:.1e}")
    lam2 = -float(G @ d)
    log(f"residual update {upd}: rz/rz0 {hist}; |C d|/|d| {np.linalg.norm(C @ d) / np.linalg.norm(d):.1e}; lam2/(2mu) {lam2 / 2 / mu:.3g}; "
        f"max step to boundary {min(1.0, float(np.min(-w[d < 0] / d[d < 0]))) if (d < 0).any() else 1:.3g}")
