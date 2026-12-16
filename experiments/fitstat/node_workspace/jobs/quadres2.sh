cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto && /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u - <<'EOF'
import numpy as np, time
for tag, c in (("005", "cache_005_s4243b"), ("008", "cache_008_s4243")):
    t0 = time.time(); Q = np.load(f"{c}/quad.npz"); A, b, t = Q["A"], Q["b"], Q["tags"]
    w = np.load(f"dx_{tag}_c.npz")["w_new"]; r = A @ w - b
    i = t == "intrinsic/"
    np.savez(f"quadres_{tag}.npz", r=r, b=b, tags=t, Aw=A @ w, rownorm=np.linalg.norm(A[i], axis=1), w=w)
    print(tag, {u: round(float((r[t == u] ** 2).sum()), 1) for u in np.unique(t)}, f"{time.time() - t0:.0f}s", flush=True)
    del A, Q
EOF
