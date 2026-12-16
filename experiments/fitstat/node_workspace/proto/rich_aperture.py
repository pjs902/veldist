import numpy as np, sys
for f, A, B in (("rich_005_008", "cache_005_s4243b", "cache_008_s4243"), ("rich_m10_m32", "cache_m10_ml288", "cache_m32_ml288")):
    z = np.load(f"/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/diag/{f}.npz")
    g = lambda c, k: z[f"{c}|hst_pm|{k}"]
    ok = np.ones(g(A, "pf").size, bool)
    for c in (A, B):
        ok &= (g(c, "Tf") > 0) & (g(c, "pf") > 0)
    ap = g(A, "ap"); na = ap.max() + 1
    bias = lambda c: np.bincount(ap[ok], -2 * np.log(g(c, "pf")[ok] / g(c, "Tf")[ok]), minlength=na)
    dB = bias(A) - bias(B)
    s2 = lambda c: np.bincount(ap, (g(c, "sx") ** 2 + g(c, "sy") ** 2) / 2, minlength=na) / np.maximum(np.bincount(ap, minlength=na), 1)
    N = np.bincount(ap[ok], minlength=na)
    x = N * (1 / s2(A) - 1 / s2(B))
    R = np.bincount(ap, g(A, "R"), minlength=na) / np.maximum(np.bincount(ap, minlength=na), 1)
    m = N > 0
    cc = np.corrcoef(x[m], dB[m])[0, 1]
    k = (x[m] @ dB[m]) / (x[m] @ x[m])
    print(f"{f}: apertures {m.sum()}, sum dBias {dB.sum():+.1f}; corr(dBias_a, N_a * d(1/sigma_a^2)) {cc:.3f}; slope {k:.3g}; "
          f"variance explained {1 - ((dB[m] - k * x[m]) ** 2).sum() / ((dB[m] - dB[m].mean()) ** 2).sum():.3f}")
    print(f"   median per-aperture sigma^2 (cells^2) A {np.median(s2(A)[m]):.3f} B {np.median(s2(B)[m]):.3f}; median rel diff {np.median((s2(A) / s2(B) - 1)[m]):+.4f}; "
          f"R>=30: sum dBias {dB[m & (R >= 30)].sum():+.1f}, predicted k*x {k * x[m & (R >= 30)].sum():+.1f}")
