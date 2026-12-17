import os, sys, json, logging, time
os.environ["OMP_NUM_THREADS"] = "1"
W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
for p in (W + "/pocomc_pkgs", W + "/dynamite-turbo", "/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite_analysis", W + "/dr4std/inference"):
    sys.path.insert(0, p)
import numpy as np, torch
torch.set_num_threads(1)
import active_gp_inference_v2 as ag
torch.set_num_threads = lambda n: None
import dynamite as dyn
from astropy.table import Table
from scipy.stats import qmc
logging.disable(logging.INFO)
c = dyn.config_reader.Configuration(W + "/dr4std/grid/config_turbo_v3.yaml", reset_logging=False, reset_existing_output=False)
out = {}
# (3) log P_bound distribution by M_BH bin (v1 production adapter = config fast stars, hard)
import active_gp_inference as ag1
ad1 = ag1.ParameterSpaceAdapter.from_dynamite_config(c, escape_mode="auto")
u = qmc.Sobol(7, scramble=True, seed=3).random_base2(m=13)
th = ad1.unit_to_theta(u); ok = (th[:, 3] <= th[:, 4]) & (th[:, 4] <= th[:, 5]); th = th[ok]
lp = ad1.log_escape_batch(th)
out["logP_by_bin"] = {}
for a, b in ((3.5, 3.75), (3.75, 4.0), (4.0, 4.25), (4.25, 4.5), (4.5, 5.0)):
    s = (th[:, 0] >= a) & (th[:, 0] < b)
    out["logP_by_bin"][f"{10**a/1e3:.1f}-{10**b/1e3:.1f}k"] = {"median": float(np.median(lp[s])), "max": float(lp[s].max()), "min": float(lp[s].min())}
# (1) posterior_kappa fixed-noise GP (sigma 200, dy<50k, all rows): global min over Sobol vs L-BFGS z0
ad = ag.ParameterSpaceAdapter.from_dynamite_config(c, escape_mode="off")
t = Table.read(W + "/dr4std/grid/NGC5139_output/all_models.ecsv")
t = t[np.asarray(t["all_done"], bool) & np.isfinite(np.asarray(t["kinchi2"], float))]
XU = ad.theta_to_unit(np.vstack([ad.row_to_theta(r) for r in t])); y = np.asarray(t["kinchi2"], float)
sys.path.insert(0, W + "/dr4std/inference")
import posterior_kappa as pk
gp = pk.make_fixed_noise_gp(200.0, 50000.0); gp.fit(XU, y)
z0 = ad.theta_to_unit(np.array(json.load(open(W + "/dr4std/inference/posterior_kappa/smoke_s200/posterior_kappa_summary.json"))["gpmean_min"]["theta"])[None, :])
U = qmc.Sobol(7, scramble=True, seed=11).random_base2(m=17)
TH = ad.unit_to_theta(U); f = (TH[:, 3] <= TH[:, 4]) & (TH[:, 4] <= TH[:, 5]); U = U[f]
mu = np.concatenate([gp.predict_dy(U[i:i+20000])[0] for i in range(0, len(U), 20000)])
k = np.argmin(mu)
out["fixed200_z0_dy"] = float(gp.predict_dy(z0)[0][0])
out["fixed200_sobol_min_dy"] = float(mu[k]); out["fixed200_sobol_min_theta"] = ad.unit_to_theta(U[k:k+1])[0].round(4).tolist()
v, _ = ad.feasibility_and_log_prior_extra(ad.unit_to_theta(U[k:k+1])); out["sobol_min_feasible"] = bool(v[0])
# local refine from the Sobol argmin and from the 20 lowest Sobol points
from scipy.optimize import minimize
fun = lambda z: float(gp.predict_dy(np.clip(z, 0, 1)[None, :])[0][0])
best = min((minimize(fun, U[i], method="L-BFGS-B", bounds=[(0, 1)] * 7) for i in np.argsort(mu)[:20]), key=lambda r: r.fun)
out["fixed200_multistart_min_dy"] = float(best.fun); out["fixed200_multistart_min_theta"] = ad.unit_to_theta(best.x[None, :])[0].round(4).tolist()
v, _ = ad.feasibility_and_log_prior_extra(ad.unit_to_theta(best.x[None, :])); out["multistart_min_feasible"] = bool(v[0])
json.dump(out, open(W + "/tmp/gp_audit/followup.json", "w"), indent=1)
print(json.dumps(out, indent=1))
