"""Solve phaseflow-limepy (bw_kha cusp) at every M_BH node of the converged profile scan; dump per-species M_j(<r).

Read-only use of a SNAPSHOT of phaseflow-limepy HEAD 74b5f64 (limepy_jax/, real_world/, real_world_data/ and
results/profiles_2026-12-17_converged/real_omega_cen.npz rsynced to ./pf_snapshot; the repo itself is untouched).
Same forward call as imbh_diag/dark_profiles/pf_limepy_forward.py (doc 09) and the repo's _forward (omega_cen_omegacat.py
l.485): theta = joint_x[i] at fixed M_BH, scf1d solver, bw_kha, r_cap 0, n_r 768, r_max 4000.
Variants:
  base   : the profile optimum as fitted (f_sBH ~ 12%).
  fsbh46 : same structure params, BH retention bh_ret_dyn lowered (brentq) so that f_sBH = 4.6% (Baumgardt+19);
           NOT a refit to the data (total M, phi0, g, delta, ra, rh and the IMF fixed; the mass taken from the sBH bins goes
           to the other species through the fM renormalisation).
Run (node): pf_python pf_solve_nodes.py --variant base --idx 0 1 2 ...   -> nodes/<variant>_<i>.npz
  check mode: --mbh 21000 --idx 9  (structure of node 9 at M_BH 21000) -> checks/<variant>_m21000_s09.npz
  extra nodes: --mbh 1000 --idx 1 --as-node -> nodes/<variant>_m1000_s01.npz (frozen structure, outside the scan)
  continuation: --xfile cont/A_up.npz --outdir nodes_cont/A_up  (structure from pf_continuation.py; every point)
                -> <outdir>/<variant>_m<M_BH>.npz
"""

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P = HERE + "/pf_snapshot"
os.chdir(P)
sys.path.insert(0, P)
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)  # noqa: FBT003
import jax.numpy as jnp  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

import real_world.omega_cen_omegacat as oc  # noqa: E402
from limepy_jax.scf1d import make_scf1d_diff_solver  # noqa: E402
from real_world._imf import load_gcfit_mf_data  # noqa: E402

FSBH_LOW = 0.046

ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=["base", "fsbh46"], default="base")
ap.add_argument("--idx", type=int, nargs="*", default=None)
ap.add_argument("--mbh", type=float, default=None, help="check mode: this M_BH with the structure of node --idx")
ap.add_argument("--as-node", action="store_true", help="with --mbh: write a frozen-structure extra node to nodes/")
ap.add_argument("--xfile", default=None, help="pf_continuation.py output: solve at its (mbh, x) rows instead")
ap.add_argument("--outdir", default=None, help="with --xfile: output directory")
a = ap.parse_args()
mf = load_gcfit_mf_data(oc._data_path("ngc5139_gcfit_mf.npz", "real_world_data/ngc5139_gcfit_mf.npz"))
d = np.load(P + "/results/profiles_2026-12-17_converged/real_omega_cen.npz", allow_pickle=True)
grid, jx, jll = d["mbh_grid"], d["joint_x"], d["joint_ll"]
if a.xfile:
    c = np.load(os.path.join(HERE, a.xfile))
    grid, jx, jll = c["mbh"], c["x"], c["ll"]
    os.makedirs(os.path.join(HERE, a.outdir), exist_ok=True)
os.makedirs(HERE + "/nodes", exist_ok=True)
os.makedirs(HERE + "/checks", exist_ok=True)
solvers = {}


def imf(x, bhret):
    a1 = x[oc.IDX_A1]
    a2, a3 = oc._unpack_imf_np(a1, x[oc.IDX_FA2], x[oc.IDX_FA3])
    mj, fM, _, _ = oc.evolve_imf_jax(a1, a2, a3, bhret, mf, n_wd=oc.N_WD_IMF, n_bh=oc.N_BH_IMF)
    return np.asarray(mj), np.asarray(fM)


def fsbh(x, bhret):
    _, fM = imf(x, bhret)
    return fM[-oc.N_BH_IMF :].sum() / fM.sum()


for i in a.idx if a.idx is not None else range(len(grid)):
    t0 = time.perf_counter()
    x, mbh = np.asarray(jx[i], float), float(grid[i] if a.mbh is None else a.mbh)
    has_bh = mbh > 0
    if has_bh not in solvers:
        solvers[has_bh] = make_scf1d_diff_solver(
            n_bin=oc.N_BIN_IMF,
            n_r=oc.N_R_SCF,
            r_max=4000.0,
            max_iter=200,
            aniso=True,
            has_bh=has_bh,
            cusp_mode="bw_kha",
            r_cap=0.0,
            tol=1e-7,
        )
    bhret = float(x[oc.IDX_BHRET])
    if a.variant == "fsbh46":
        bhret = brentq(lambda b: fsbh(x, b) - FSBH_LOW, 1e-3, bhret)  # noqa: B023 (used immediately)
    mj, fM = imf(x, bhret)
    M, rh = np.exp(x[oc.IDX_LOG_M]), np.exp(x[oc.IDX_LOG_RH])
    th = (
        x[oc.IDX_PHI0],
        x[oc.IDX_G],
        x[oc.IDX_DELTA],
        10.0 ** x[oc.IDX_LOG10_RA],
        jnp.asarray(0.0),
        mbh / M * float(has_bh),
        jnp.asarray(oc.DEFAULT_BW_KHA_PARAMS),
        jnp.asarray(mj),
        jnp.asarray(fM),
    )
    out = solvers[has_bh](th, jnp.asarray(M), jnp.asarray(rh), oc.G_PHYS, jnp.asarray([1.0, 10.0]))
    r = np.asarray(out["r_phys"])
    rho = np.asarray(out["rhoj_phys"])
    f = 4 * np.pi * r**3 * rho
    mcj = np.concatenate(
        [np.zeros((rho.shape[0], 1)), np.cumsum(0.5 * (f[:, 1:] + f[:, :-1]) * np.diff(np.log(r)), axis=1)], axis=1
    )
    conv = bool(np.asarray(out.get("converged", True)))
    np.savez(
        f"{HERE}/{a.outdir}/{a.variant}_m{mbh:.0f}.npz"
        if a.xfile
        else f"{HERE}/nodes/{a.variant}_{i:02d}.npz"
        if a.mbh is None
        else f"{HERE}/{'nodes' if a.as_node else 'checks'}/{a.variant}_m{a.mbh:.0f}_s{i:02d}.npz",
        r_pc=r,
        mcj=mcj,
        rhoj=rho,
        mj=mj,
        fM=fM,
        M=M,
        rh=rh,
        mbh=mbh,
        bhret=bhret,
        converged=conv,
        joint_ll=float(jll[i]),
        mc_tot=np.asarray(out["mc_phys"]),
        d_pc=oc.D_PC,
    )
    print(
        f"{a.variant} i={i:2d} M_BH={mbh:8.0f} conv={conv} fsBH={fM[-3:].sum() / fM.sum():.4f} bhret={bhret:.2f} "
        f"M={M:.4g} sumMj={mcj[:, -1].sum():.4g} mc_end={float(np.asarray(out['mc_phys'])[-1]):.4g} "
        f"M_sBH={mcj[-3:, -1].sum():.4g} M_NS={mcj[-4, -1]:.4g} M_WD={mcj[-6:-4, -1].sum():.4g} "
        f"{time.perf_counter() - t0:.1f}s",
        flush=True,
    )
