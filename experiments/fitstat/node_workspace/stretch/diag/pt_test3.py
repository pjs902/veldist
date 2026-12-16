"""Is the Laplace (veldist) M/L-slope error a parameterisation effect?  Per aperture, exact -2lnL vs three
second-order Taylor expansions about the same data point h0, all built from the production laplace_terms (Lt, g, h0):
  lin : quadratic in h          (production)
  log : quadratic in u = ln(h/h0)
  sqrt: quadratic in v = sqrt(h) - sqrt(h0)
evaluated at the solve's model h (exact.npz).  Apertures holding any p<=0 star (either run) are skipped for all methods.
    pt_test.py STRETCH_DIR GOLD_DIR
"""
import ast, sys, os
sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith")
import grid_env  # noqa
from pathlib import Path
import numpy as np
import dynamite as dyn
from dynamite import fitstat_pm as fs

def load(d):
    os.chdir(d)
    c = dyn.config_reader.Configuration(str(d / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False)
    return {k.name: k for k in c.system.get_unique_triaxial_visible_component().kinematic_data}, np.load(d / "exact.npz")

AS = (1.0, 0.6, 0.5, 0.45, 0.44, 0.4, 1/3)  # pt_test3: includes the A-prime per-set powers (HST 0.44, Gaia 0.60, MUSE 0.45)
def stats(k, h, Ma, a):
    Lt, g, h0 = k.laplace_terms(a, Ma)
    M = np.asarray(k.laplace_design(a), float); n = len(M)
    e0 = fs.stat_exact(h0, M, n, Ma); ex = fs.stat_exact(h, M, n, Ma)
    out = [ex]
    for p in AS:   # quadratic in w = h^p - h0^p
        w = np.maximum(h, 0) ** p - h0 ** p; J = h0 ** (1 - p) / p; C = (1 / p) * (1 / p - 1) * h0 ** (1 - 2 * p)
        q = Lt @ (J * w); out.append(e0 + 2 * g @ (J * w) + q @ q + g @ (C * w * w))
    return np.array(out), np.any(M @ h <= 0)

sdir, gdir = Path(sys.argv[1]), Path(sys.argv[2])
KS, ES = load(sdir); KG, EG = load(gdir)
for name in ("hst_pm", "gaia_pm", "veldist"):
    hs, hg = ES[f"{name}_h"].astype(float), EG[f"{name}_h"].astype(float)
    Ms, Mg = ES[f"{name}_Ma"], EG[f"{name}_Ma"]
    D = []; nbad = 0
    for a in range(len(Ms)):
        xs, bs = stats(KS[name], hs[a], Ms[a], a); xg, bg = stats(KG[name], hg[a], Mg[a], a)
        if bs or bg: nbad += 1; continue
        D.append(xs - xg)
    D = np.array(D); t = D.sum(0)
    print(name, len(D), "aps; d_exact %+.1f; gap (exact - quad in h^p) for p=" % t[0] + " ".join("%.3f:%+.1f" % (p, t[0] - t[i + 1]) for i, p in enumerate(AS)), flush=True)
