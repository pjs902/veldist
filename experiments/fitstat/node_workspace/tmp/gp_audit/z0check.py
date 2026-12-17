import os, sys, json, logging
W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
for p in (W + "/pocomc_pkgs", W + "/dynamite-turbo", W + "/dr4std/inference", W + "/dr4std/lowmbh"):
    sys.path.insert(0, p)
import numpy as np, torch
torch.set_num_threads(1)
import active_gp_inference_v2 as ag
import dynamite as dyn
logging.disable(logging.INFO)
c = dyn.config_reader.Configuration(W + "/dr4std/grid/config_turbo_v3.yaml", reset_logging=False, reset_existing_output=False)
ad = ag.ParameterSpaceAdapter.from_dynamite_config(c, escape_mode="off")
s = json.load(open(W + "/dr4std/inference/posterior_kappa/smoke_s200/posterior_kappa_summary.json"))
th = np.array(s["gpmean_min"]["theta"])
v, _ = ad.feasibility_and_log_prior_extra(th[None, :])
print("z0 theta", th.round(4).tolist(), "feasible:", bool(v[0]))
from astropy.table import Table
t = Table.read(W + "/dr4std/grid/NGC5139_output/all_models.ecsv")
t = t[np.asarray(t["all_done"], bool) & np.isfinite(np.asarray(t["kinchi2"], float))]
XU = ad.theta_to_unit(np.vstack([ad.row_to_theta(r) for r in t])); y = np.asarray(t["kinchi2"], float)
wall = ag.WarpedChi2GP(warp="log1p", warp_scale=15000.0, noise_chi2_floor=250.0); wall.fit(XU, y)
print("wall GP dy at z0:", float(wall.predict_dy(ad.theta_to_unit(th[None, :]))[0][0]))
