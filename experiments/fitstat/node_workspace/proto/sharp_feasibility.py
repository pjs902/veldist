"""Why the sharpened-row barrier finds no feasible start: per set, stars with p_s <= 0 at uniform weights and at the
unsharpened optimum, and stars no orbit can give p_s > 0 (max_j (M H)_sj <= 0: the domain needs the f floor for them).
    python sharp_feasibility.py CACHE TAG W.npz"""
import sys, importlib.util, numpy as np
spec = importlib.util.spec_from_file_location("dx", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/direct_exact.py"); dx = importlib.util.module_from_spec(spec); spec.loader.exec_module(dx)
cache, tag, wf = sys.argv[1:4]
P = dx.Problem(cache, tag, 1e-3, threads=8)
T = P.meta["sum_w"]; n = P.meta["n_orbs"]
w0 = np.asarray(np.load(wf)["w_new"], float); w0 *= T / w0.sum()
for name, s in P.sets.items():
    import scipy.sparse as sp
    H = sp.vstack(s["H"]).tocsc()[: s["n_used"]]
    res = {}
    for lab, w in (("uniform", np.full(n, T / n)), ("w0", w0)):
        t = P.set_terms(name, w, grad=False)
        res[lab] = (int((t["p"] <= 0).sum()), int((t["pm"] <= 0).sum()))
    mx = np.full(s["M"].shape[0], -np.inf)
    for c0 in range(0, n, 400):
        B = (s["M"] @ H[:, c0:c0 + 400]).toarray() if sp.issparse(s["M"] @ H[:, c0:c0 + 1]) else s["M"] @ H[:, c0:c0 + 400]
        mx = np.maximum(mx, B.max(axis=1))
    bad = np.flatnonzero(mx <= 0)
    rowsum = np.asarray(s["M"].sum(axis=1)).ravel()
    print(f"{name}: stars {mx.size}, p<=0 / pm<=0 at uniform {res['uniform']}, at w0 {res['w0']}; "
          f"no orbit gives p>0: {bad.size} (apertures {np.unique(s['ap'][bad]).size}); row sums of those: "
          f"{np.round(np.quantile(rowsum[bad], [0, .5, 1]), 4) if bad.size else '-'}", flush=True)
    np.save(f"{cache}/nofeas_{tag}_{name}.npy", bad)
