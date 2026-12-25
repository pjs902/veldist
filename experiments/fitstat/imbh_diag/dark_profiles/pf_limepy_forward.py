"""Forward-evaluate phaseflow-limepy (bw_kha cusp, omega Cen) at profile-scan optima and dump per-species M(<r).

Read-only on phaseflow-limepy: imports its code, evaluates ONE scf solve per M_bh grid point from
results/profiles_2026-12-17_converged/real_omega_cen.npz (joint_x = 18 free params at fixed M_bh).
Run: /Users/pesmith/research/phaseflow-limepy/.venv/bin/python pf_limepy_forward.py
Output: pf_limepy_profiles.npz (r_pc, per-species mc_j(<r) [Msun], masses, species labels).
"""
import os, sys
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
P = "/Users/pesmith/research/phaseflow-limepy"
os.chdir(P); sys.path.insert(0, P)
import real_world.omega_cen_omegacat as oc
from real_world._imf import load_gcfit_mf_data
from limepy_jax.scf1d import make_scf1d_diff_solver
OUT = os.path.dirname(os.path.abspath(__file__)) + "/pf_limepy_profiles.npz"
mf = load_gcfit_mf_data(oc._data_path("ngc5139_gcfit_mf.npz", "real_world_data/ngc5139_gcfit_mf.npz"))
d = np.load(P + "/results/profiles_2026-12-17_converged/real_omega_cen.npz", allow_pickle=True)
pn = list(d["pnames"]); grid = d["mbh_grid"]; jx = d["joint_x"]
want = [0.0, 8200.0, 20000.0, 30000.0]
res = {}
for mbh in want:
    i = int(np.argmin(abs(grid - mbh)))
    x = jx[i]  # 18 params, no log_mbh
    has_bh = mbh > 0
    scf = make_scf1d_diff_solver(n_bin=oc.N_BIN_IMF, n_r=oc.N_R_SCF, r_max=4000.0, max_iter=200, aniso=True,
                                 has_bh=has_bh, cusp_mode="bw_kha", r_cap=0.0, tol=1e-7)
    a1 = x[oc.IDX_A1]; a2, a3 = oc._unpack_imf_np(a1, x[oc.IDX_FA2], x[oc.IDX_FA3])
    mj, fM, dmj, _ = oc.evolve_imf_jax(a1, a2, a3, x[oc.IDX_BHRET], mf, n_wd=oc.N_WD_IMF, n_bh=oc.N_BH_IMF)
    M = np.exp(x[oc.IDX_LOG_M]); rh = np.exp(x[oc.IDX_LOG_RH])
    mu = mbh / M * float(has_bh)
    cusp = jnp.asarray(oc.DEFAULT_BW_KHA_PARAMS)
    th = (x[oc.IDX_PHI0], x[oc.IDX_G], x[oc.IDX_DELTA], 10.0 ** x[oc.IDX_LOG10_RA], jnp.asarray(0.0), mu, cusp, mj, fM)
    out = scf(th, jnp.asarray(M), jnp.asarray(rh), oc.G_PHYS, jnp.asarray([1.0, 10.0]))
    rphys = np.asarray(out["r_phys"]); rho = np.asarray(out["rhoj_phys"])  # (15, n_r) Msun/pc^3
    mc = np.asarray(out["mc_phys"])
    # per-species enclosed mass from rho_j (log-trapezoid), consistent with mc_phys total
    t = np.log(rphys); f = 4 * np.pi * rphys ** 3 * rho
    mcj = np.concatenate([np.zeros((rho.shape[0], 1)), np.cumsum(0.5 * (f[:, 1:] + f[:, :-1]) * np.diff(t), axis=1)], axis=1)
    print(mbh, "grid", grid[i], "M_phys", M, "rh", rh, "fM", np.asarray(fM).round(4), "mj", np.asarray(mj).round(3),
          "mc_tot(end)", mc[-1], "sum mcj", mcj[:, -1].sum(), "converged", bool(out.get("converged", True)), "rt", float(out["rt_hat"] * out["Rstar"]))
    res[f"r_{int(mbh)}"] = rphys; res[f"mcj_{int(mbh)}"] = mcj; res[f"rhoj_{int(mbh)}"] = rho
    res[f"mj_{int(mbh)}"] = np.asarray(mj); res[f"fM_{int(mbh)}"] = np.asarray(fM); res[f"M_{int(mbh)}"] = M
    res[f"mc_{int(mbh)}"] = mc
np.savez(OUT, **res)
print("saved", OUT)
