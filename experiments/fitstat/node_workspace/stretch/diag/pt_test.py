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

def stats(k, h, Ma, a):
    Lt, g, h0 = k.laplace_terms(a, Ma)
    M = np.asarray(k.laplace_design(a), float); n = len(M)
    e0 = fs.stat_exact(h0, M, n, Ma)
    ex = fs.stat_exact(h, M, n, Ma)
    d = h - h0; q = Lt @ d; lin = e0 + q @ q + 2 * g @ d
    u = np.log(np.maximum(h, 1e-300) / h0); qu = Lt @ (h0 * u)
    log = e0 + 2 * (g * h0) @ u + qu @ qu + (g * h0) @ (u * u)
    r0 = np.sqrt(h0); v = np.sqrt(np.maximum(h, 0)) - r0; qv = Lt @ (2 * r0 * v)
    sq = e0 + 2 * g @ (2 * r0 * v) + qv @ qv + 2 * g @ (v * v)
    bad = np.any(M @ h <= 0)
    return np.array([ex, lin, log, sq]), bad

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
    print(f"{name}: {len(D)} aps (skip {nbad})  d_exact {t[0]:+.1f}  d_lin {t[1]:+.1f} (gap {t[0]-t[1]:+.1f})  "
          f"d_log {t[2]:+.1f} (gap {t[0]-t[2]:+.1f})  d_sqrt {t[3]:+.1f} (gap {t[0]-t[3]:+.1f})", flush=True)
