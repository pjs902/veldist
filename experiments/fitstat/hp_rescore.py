"""Score a solved model with the per-star Laplace statistic taken in a power of h (docs/ml-reuse-investigation.md).

The production Laplace score is the quadratic of the exact -2 ln L about the data point h0, in the cell masses h.
This scorer takes the same quadratic in w = h^p - h0^p (chain rule: J = h0^(1-p)/p, C = (1/p)(1/p-1) h0^(1-2p)):
    Q_p(h) = 2 g'(J w) + |Lt (J w)|^2 + g'(C w^2)          (offset-free; p = 1 is the production score)
Weights are unchanged (score only). Needs the model's per-aperture h: exact.npz from ml_stretch_exact.py.

    python hp_rescore.py CONFIG EXACT.npz [hst_pm=0.44 gaia_pm=0.60 veldist=0.45]
Prints per set: production score (p = 1) and the power score; LVM / other sets are not touched.
"""
import os
import sys
from pathlib import Path

import numpy as np

P_DEFAULT = {"hst_pm": 0.44, "gaia_pm": 0.60, "veldist": 0.45}  # calibrated on library 005 vs exact, checked on 008


def q_power(h, Lt, g, h0, p):
    """Offset-free quadratic of -2 ln L about h0 in w = h^p - h0^p (p = 1: |Lt d|^2 + 2 g'd)."""
    w = np.maximum(h, 0.0) ** p - h0 ** p
    J = h0 ** (1.0 - p) / p
    C = (1.0 / p) * (1.0 / p - 1.0) * h0 ** (1.0 - 2.0 * p)
    q = Lt @ (J * w)
    return float(2.0 * g @ (J * w) + q @ q + g @ (C * w * w))


def main():
    cfg, ex = Path(sys.argv[1]).resolve(), np.load(sys.argv[2])
    ps = dict(P_DEFAULT, **{k: float(v) for k, v in (a.split("=") for a in sys.argv[3:])})
    sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith")
    import grid_env  # noqa: F401
    import dynamite as dyn
    from dynamite import fitstat_pm as fs
    os.chdir(cfg.parent)
    c = dyn.config_reader.Configuration(str(cfg), reset_logging=True, user_logfile=False, reset_existing_output=False)
    kins = {k.name: k for k in c.system.get_unique_triaxial_visible_component().kinematic_data}
    tot1 = totp = 0.0
    for name, p in ps.items():
        if f"{name}_h" not in ex.files:
            continue
        H, Ma, k = ex[f"{name}_h"].astype(float), ex[f"{name}_Ma"], kins[name]
        s1 = sp = 0.0
        for a in range(len(Ma)):
            Lt, g, h0 = k.laplace_terms(a, Ma[a])
            if a == 0:  # self-check: p = 1 is the production offset-free statistic
                assert abs(q_power(H[a], Lt, g, h0, 1.0) - fs.stat_offset_free(H[a], Lt, g, h0)) < 1e-6 * (1 + abs(fs.stat_offset_free(H[a], Lt, g, h0)))
            s1 += q_power(H[a], Lt, g, h0, 1.0)
            sp += q_power(H[a], Lt, g, h0, p)
        tot1 += s1; totp += sp
        print(f"{name:8s} p={p:.3f}  laplace {s1:12.2f}  power {sp:12.2f}", flush=True)
    print(f"{'sum':8s}          laplace {tot1:12.2f}  power {totp:12.2f}")


if __name__ == "__main__":
    main()
