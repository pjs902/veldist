import sys, numpy as np
sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto")
from direct_exact import Problem
P = Problem("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/cache_005_s4243b", "sharp", 1e-3, 6, False, None, "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/fb_imbh.npz", "us")
w = np.asarray(np.load("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/dx_005_c.npz")["w_new"], float); T = P.meta["sum_w"]; w = np.maximum(w, 0) * T / w.sum()
def show(lbl, w):
    F, g, parts = P.value_grad(w, grad=True)
    big = {k: f"{v:.4g}" for k, v in parts.items()}
    print(lbl, f"F {F:.6g}", big, "gmax", f"{np.abs(g).max():.3g}", flush=True)
    for name in P.sets:
        t = P.set_terms(name, w, grad=False); pm = t["pm"]
        print("   ", name, "pm min", f"{pm.min():.3g}", "n pm<1e-12", int((pm < 1e-12).sum()), "E", f"{t['E']:.6g}", flush=True)
    return g
P0 = Problem("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/cache_005_s4243b", "us", 1e-3, 6, False)
F0, _, p0 = P0.value_grad(w); print("unsharpened at w0", F0, p0, flush=True); del P0
w = P.repair(w, print); g = show("after repair", w)
mu = 20000 / w.size; r_ = g - float(g @ w) / T; n = w.size
wl = np.maximum(w, np.minimum(np.where(r_ > 0, mu / np.maximum(r_, 1e-300), T / n), T / n)); wl *= T / wl.sum()
show("after lift", wl)
