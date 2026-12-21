"""Branch-following continuation of the phaseflow-limepy joint profile in M_BH (doc 19 section 7).

Why: the 17 profile optima behind pfseq (real_omega_cen.npz joint_x, polish_profile_sweep, maxiter 120) all stopped
WARN_UNCONVERGED (|grad| 0.9-6.8 vs the repo's own tol 1e-2) on a flat structure ridge, and between 20k and 22k the
structure jumps (phi0 8.61 -> 6.67, log10_ra 0.569 -> 0.378) while log_post changes by only 0.1. This script follows
ONE basin through M_BH: each point is warm-started from its converged neighbour (the repo's own bisection
continuation _continue_seed for feasibility) and polished with a tighter L-BFGS-B (maxiter 300, gtol 1e-6, ftol 1e-12).
Running it from three seeds (20k, 22k, 45k) up and down tells whether there are separate branches and what staying on
one costs in log_post. Same objective, data, bounds and engine as the repo's Test 2 (_run_joint_profile_and_map).

Read-only use of the pf_snapshot (HEAD 74b5f64). Run (node, phaseflow-limepy .venv_jax python):
  python pf_continuation.py --seed-idx 9 --direction up --tag A_up      -> cont/A_up.npz (rewritten after every point)
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
P = HERE + "/pf_snapshot"
os.chdir(P)
sys.path.insert(0, P)
os.environ.setdefault("LIMEPY_DATA_DIR", P + "/real_world_data")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)  # noqa: FBT003
import numpy as np  # noqa: E402

import real_world.omega_cen_omegacat as oc  # noqa: E402
from real_world._common import GATED_OBJECTIVE, _continue_seed, _make_fixed_eval, _optimize_core  # noqa: E402
from real_world._imf import load_gcfit_mf_data  # noqa: E402

GRID = np.array(
    [0, 300, 600, 1e3, 1.5e3, 2e3, 3e3, 4.5e3, 6e3, 8.2e3, 1e4, 1.2e4, 1.4e4, 1.6e4, 1.8e4, 2e4, 2.1e4, 2.2e4,
     2.4e4, 2.6e4, 2.8e4, 3e4, 3.25e4, 3.5e4, 4e4, 4.5e4, 5.2e4, 6e4, 7e4, 8e4, 9e4, 1e5]
)  # fmt: skip

ap = argparse.ArgumentParser()
ap.add_argument("--seed-idx", type=int, required=True, help="index into the converged profile file's mbh_grid")
ap.add_argument("--direction", choices=["up", "down"], required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--maxiter", type=int, default=300)
a = ap.parse_args()

prof = np.load(P + "/results/profiles_2026-12-17_converged/real_omega_cen.npz", allow_pickle=True)
m_seed, x_prev = float(prof["mbh_grid"][a.seed_idx]), np.asarray(prof["joint_x"][a.seed_idx], float)
above, below = sorted(g for g in GRID if g > m_seed), sorted((g for g in GRID if g < m_seed), reverse=True)
targets = [m_seed] + (above if a.direction == "up" else below)

mf = load_gcfit_mf_data(oc._data_path("ngc5139_gcfit_mf.npz", "real_world_data/ngc5139_gcfit_mf.npz"))
binned = oc.load_binned_ngc5139(exclude_inner_omegacat_arcsec=15.0)
disc = oc.load_discrete_omegacat(oc.RA_AVDM, oc.DEC_AVDM, r_max_arcsec=15.0, strict_phot_hq=True)
bounds = oc._make_bounds_and_inits()["bounds_joint"]
eng = {True: oc.build_omega_engine(binned, disc, mf, has_bh=True, fit_center=True)}
os.makedirs(HERE + "/cont", exist_ok=True)
out = HERE + f"/cont/{a.tag}.npz"
rows: dict[str, list] = {k: [] for k in ("mbh", "x", "log_post", "ll", "aux", "grad_norm", "nit", "sec")}
m_prev = None
for m in targets:
    t0 = time.perf_counter()
    has_bh = m > 0
    if has_bh not in eng:
        eng[has_bh] = oc.build_omega_engine(binned, disc, mf, has_bh=False, fit_center=True)
    x_seed = _continue_seed(eng[True], m_prev, m, x_prev, bounds) if has_bh else x_prev
    res = _optimize_core(
        _make_fixed_eval(eng[has_bh], m), x_seed, bounds, maxiter=a.maxiter, gtol=1e-6, ftol=1e-12, maxls=40,
        x_fallback=None, polish_if_short=True, restarts=None, grad_tol=1e-2, label=f"{a.tag} M_bh={m:.0f}",
        verbose=True,
    )  # fmt: skip
    if not np.isfinite(res.val) or res.val >= GATED_OBJECTIVE:
        print(f"{a.tag}: branch infeasible at M_BH = {m:.0f}; stopping", flush=True)
        break
    for k, v in (("mbh", m), ("x", res.x), ("log_post", -res.val), ("ll", res.ll), ("aux", np.asarray(res.aux, float)),
                 ("grad_norm", res.grad_norm), ("nit", res.nit), ("sec", time.perf_counter() - t0)):  # fmt: skip
        rows[k].append(v)
    np.savez(out, **{k: np.asarray(v) for k, v in rows.items()}, pnames=prof["pnames"][:-1], seed_idx=a.seed_idx)
    print(
        f"{a.tag} M_BH={m:7.0f} log_post={-res.val:.3f} ll={res.ll:.3f} |g|={res.grad_norm:.2e} nit={res.nit} "
        f"phi0={res.x[oc.IDX_PHI0]:.3f} g={res.x[oc.IDX_G]:.3f} delta={res.x[oc.IDX_DELTA]:.3f} "
        f"log10_ra={res.x[oc.IDX_LOG10_RA]:.3f} M={np.exp(res.x[oc.IDX_LOG_M]):.4g} bhret={res.x[oc.IDX_BHRET]:.1f} "
        f"{time.perf_counter() - t0:.0f}s",
        flush=True,
    )
    x_prev, m_prev = res.x, m
