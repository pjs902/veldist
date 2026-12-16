"""M8: is the constraint projection usable at the warm start?  usage: diag_eqproj.py CACHE TAG W0
For start points (floor 1e-4 / 1e-2 x T/n, mu0 = 1000/n): orbits that carry mass vs 16000 equalities, eig of the
Jacobi-scaled S = C D^-1 C', projector accuracy |C Pv| / |C D^-1 v|, symmetry u'Pv - v'Pu, and 40 PCG iterations'
rz history on a random rhs (single vs double projection)."""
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
n, T = w0.size, P.meta["sum_w"]
C = P.C
mu = 1000.0 / n
rng = np.random.default_rng(0)
for floor in (1e-4, 1e-2):
    w = np.maximum(w0 / w0.sum() * T, floor * T / n); w *= T / w.sum()
    P.value_grad(w, grad=False, parts=False)
    Dh = np.maximum(P.diag_hessian(w), 0.0)
    D = Dh + mu / w ** 2
    Dinv = 1 / D
    log(f"floor {floor:g}: D^-1 quantiles {np.quantile(Dinv, [0, .1, .5, .9, 1])}; barrier part dominates D for {np.mean(mu / w ** 2 > Dh):.3f}")
    srt = np.sort(Dinv)[::-1]
    log(f"  orbits within 1e-3 / 1e-6 of max D^-1: {int((Dinv > 1e-3 * srt[0]).sum())} / {int((Dinv > 1e-6 * srt[0]).sum())} (vs 16000 equalities)")
    S = (C * Dinv) @ C.T
    sd = np.sqrt(np.diag(S))
    Ss = S / sd[:, None] / sd[None, :]
    ev = np.linalg.eigvalsh(Ss)
    log(f"  eig(S scaled) min {ev[0]:.3e} max {ev[-1]:.3e} cond {ev[-1] / max(ev[0], 1e-300):.2e}; below 1e-12/1e-8 x max: {int((ev < 1e-12 * ev[-1]).sum())}/{int((ev < 1e-8 * ev[-1]).sum())}")
    for ridge in (1e-14, 1e-10):
        Sr = Ss.copy(); Sr[np.diag_indices_from(Sr)] += ridge
        try:
            cf = cho_factor(Sr, lower=True, check_finite=False)
        except Exception as e:
            log(f"  ridge {ridge:g}: cholesky failed {e}"); continue
        Ssolve = lambda y: cho_solve(cf, y / sd, check_finite=False) / sd
        def proj(v, k):
            x = Dinv * v
            for _ in range(k):
                x = x - Dinv * (C.T @ Ssolve(C @ x))
            return x
        u, v = rng.standard_normal(n), rng.standard_normal(n)
        for k in (1, 2):
            pv, pu = proj(v, k), proj(u, k)
            log(f"  ridge {ridge:g} k {k}: |C Pv|/|C D^-1 v| {np.linalg.norm(C @ pv) / np.linalg.norm(C @ (Dinv * v)):.2e}  "
                f"asym {abs(u @ pv - v @ pu) / abs(u @ pv):.2e}  v'Pv>0 {v @ pv > 0}")
            # 40 PCG its on H z = -b over null(C)
            Hv = lambda x: P.hess_vec(x) + mu * x / w ** 2
            res = -rng.standard_normal(n) * np.sqrt(D)
            z = proj(res, k); p = z.copy(); rz = float(res @ z); rz0 = rz; hist = []
            for it in range(40):
                Hp = Hv(p); pHp = float(p @ Hp)
                if pHp <= 0: hist.append("pHp<=0"); break
                a = rz / pHp; res = res - a * Hp; z = proj(res, k); rzn = float(res @ z)
                p = z + (rzn / rz) * p; rz = rzn
                if it in (4, 9, 19, 39): hist.append(f"{it + 1}:{rz / rz0:.1e}")
            log(f"    PCG rz/rz0 {hist}")
