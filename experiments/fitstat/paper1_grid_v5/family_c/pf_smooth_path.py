"""Smoothed Grid v5 family C structure path in M_BH (doc 19 section 7).

The continuation sweeps (pf_continuation.py, cont/{A,B,C}_{up,down}.npz) show that the joint profile in M_BH has
one flat valley, not separate branches: at 12-28k sweeps that end 0.1-0.2 nat apart in log_post differ by up to 2 in phi0,
and L-BFGS-B stops wherever the valley floor is flat. So the structure at fixed M_BH is not identified to better than the
valley width, and any point within the noise (about 0.5 nat, the repo's own profile noise) is an equally good member.
This script picks the smooth path through that valley and certifies it:
  1. pool every sweep point within 1 nat of the best log_post at its M_BH (envelope);
  2. per parameter, likelihood-weighted mean mu(M) (weights exp(lp - env)) and spread sigma(M) (weighted sd, floored at
     1% of the parameter's pooled range); cubic smoothing spline in u = log10(max(M_BH, 100)) with weights 1/sigma and
     s = number of M_BH values (residuals ~ the valley width); clipped to the fit bounds;
  3. exact log_post on the path at every M_BH (same engine and objective as the sweeps);
  4. where env - log_post > 0.5 nat (or infeasible): penalised polish, minimising -log_post + 0.5 sum((x - x_spline)/sigma)^2
     (an explicit continuity term that keeps the point on the path), maxiter 100; reported per point.
Writes cont/smooth.npz (mbh, x, ll, log_post, lp_env, x_spline, sigma, polished) for pf_solve_nodes.py --xfile.
Run (node, phaseflow-limepy .venv_jax python): python pf_smooth_path.py
"""

import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
P = HERE + "/pf_snapshot"
os.chdir(P)
sys.path.insert(0, P)
os.environ.setdefault("LIMEPY_DATA_DIR", P + "/real_world_data")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)  # noqa: FBT003
import numpy as np  # noqa: E402
from scipy.interpolate import UnivariateSpline  # noqa: E402

import real_world.omega_cen_omegacat as oc  # noqa: E402
from real_world._common import GATED_OBJECTIVE, _make_fixed_eval, _optimize_core  # noqa: E402
from real_world._imf import load_gcfit_mf_data  # noqa: E402

POOL_NAT, CERT_NAT = 1.0, 0.5

sweeps = [dict(np.load(f)) for f in sorted(glob.glob(HERE + "/cont/[ABC]_*.npz"))]
mb = np.concatenate([s["mbh"] for s in sweeps])
xs = np.concatenate([s["x"] for s in sweeps])
lp = np.concatenate([s["log_post"] for s in sweeps])
grid = np.unique(mb)
env = np.array([lp[mb == m].max() for m in grid])
bounds = np.array(oc._make_bounds_and_inits()["bounds_joint"])
floor = 0.01 * (xs.max(0) - xs.min(0)) + 1e-6
mu, sig = np.zeros((len(grid), xs.shape[1])), np.zeros((len(grid), xs.shape[1]))
for k, m in enumerate(grid):
    sel = (mb == m) & (lp >= env[k] - POOL_NAT)
    w = np.exp(lp[sel] - env[k])
    mu[k] = np.average(xs[sel], axis=0, weights=w)
    sig[k] = np.maximum(np.sqrt(np.average((xs[sel] - mu[k]) ** 2, axis=0, weights=w)), floor)
u = np.log10(np.maximum(grid, 100.0))
x_spl = np.column_stack([UnivariateSpline(u, mu[:, j], w=1 / sig[:, j], k=3, s=len(u))(u) for j in range(xs.shape[1])])
x_spl = np.clip(x_spl, bounds[:, 0], bounds[:, 1])

mf = load_gcfit_mf_data(oc._data_path("ngc5139_gcfit_mf.npz", "real_world_data/ngc5139_gcfit_mf.npz"))
binned = oc.load_binned_ngc5139(exclude_inner_omegacat_arcsec=15.0)
disc = oc.load_discrete_omegacat(oc.RA_AVDM, oc.DEC_AVDM, r_max_arcsec=15.0, strict_phot_hq=True)
eng = {hb: oc.build_omega_engine(binned, disc, mf, has_bh=hb, fit_center=True) for hb in (True, False)}

out = {k: [] for k in ("x", "ll", "log_post", "polished")}
for k, m in enumerate(grid):
    ev = _make_fixed_eval(eng[bool(m > 0)], float(m))
    v, ll, _, _ = ev(x_spl[k])
    x_k, pol = x_spl[k], False
    if not np.isfinite(v) or v >= GATED_OBJECTIVE or env[k] - (-v) > CERT_NAT:
        s_k = sig[k]

        def ev_pen(x, ev=ev, xk=x_spl[k], s_k=s_k):
            v_, ll_, aux_, g_ = ev(x)
            d = (x - xk) / s_k
            return v_ + 0.5 * float(d @ d), ll_, aux_, g_ + d / s_k

        res = _optimize_core(
            ev_pen, x_spl[k], list(map(tuple, bounds)), maxiter=100, gtol=1e-6, ftol=1e-12, maxls=40, x_fallback=None,
            polish_if_short=False, restarts=None, grad_tol=1e-2, label=f"pen M_bh={m:.0f}", verbose=False,
        )  # fmt: skip
        x_k, pol = res.x, True
        v, ll, _, _ = ev(x_k)
    out["x"].append(x_k)
    out["ll"].append(ll)
    out["log_post"].append(-v)
    out["polished"].append(pol)
    print(
        f"M_BH={m:7.0f} env={env[k]:.2f} path={-v:.2f} d={env[k] + v:+.2f} polished={pol} "
        f"phi0={x_k[oc.IDX_PHI0]:.3f} delta={x_k[oc.IDX_DELTA]:.3f} log10_ra={x_k[oc.IDX_LOG10_RA]:.3f} "
        f"|x-x_spl|/sig max={np.abs((x_k - x_spl[k]) / sig[k]).max():.2f}",
        flush=True,
    )
np.savez(
    HERE + "/cont/smooth.npz",
    mbh=grid,
    lp_env=env,
    x_spline=x_spl,
    mu=mu,
    sigma=sig,
    pnames=sweeps[0]["pnames"],
    **{k: np.asarray(v) for k, v in out.items()},
)
d = env - np.asarray(out["log_post"])
print(f"path deficit vs envelope: max {d.max():.2f} nat, n > {CERT_NAT}: {(d > CERT_NAT).sum()} of {len(d)}")
