"""Read-only: fraction of prior volume removed by v1 hard escape cut, by M_BH bin."""
import os, sys, time, json, logging
os.environ["OMP_NUM_THREADS"] = "1"
W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
for p in (W + "/pocomc_pkgs", W + "/dynamite-turbo", "/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite_analysis", W + "/dr4std/inference"):
    sys.path.insert(0, p)
import numpy as np, torch
torch.set_num_threads(1)
import active_gp_inference as ag  # v1 (production)
import dynamite as dyn
logging.disable(logging.INFO)
t0 = time.time()
cfg = dyn.config_reader.Configuration(W + "/dr4std/grid/config_turbo_v3.yaml", reset_logging=False, reset_existing_output=False)
ad = ag.ParameterSpaceAdapter.from_dynamite_config(cfg, escape_mode="auto")
print("mode", ad.escape_mode, "names", ad.names, time.time() - t0, flush=True)
from scipy.stats import qmc
u = qmc.Sobol(7, scramble=True, seed=3).random_base2(m=13)
th = ad.unit_to_theta(u)
ok = (th[:, 3] <= th[:, 4]) & (th[:, 4] <= th[:, 5]); th = th[ok]
lp = ad.log_escape_batch(th)
cut = lp >= ad.escape_feasibility.log_p_propose
near = (th[:, 6] > 2.8) & (th[:, 6] < 3.0) & (th[:, 3] > 0.35) & (th[:, 3] < 0.55)
out = {"n": int(len(th)), "log_p_propose": float(ad.escape_feasibility.log_p_propose), "bins": {}}
for a, b in ((3.5, 3.75), (3.75, 4.0), (4.0, 4.25), (4.25, 4.5), (4.5, 4.75), (4.75, 5.0)):
    s = (th[:, 0] >= a) & (th[:, 0] < b)
    out["bins"][f"{10**a/1e3:.1f}-{10**b/1e3:.1f}k"] = {"pass_frac_all": float(cut[s].mean()),
        "pass_frac_ml2.8-3.0_q.35-.55": float(cut[s & near].mean()) if np.any(s & near) else None,
        "n_near": int(np.sum(s & near))}
out["wall_s"] = time.time() - t0
json.dump(out, open(W + "/tmp/gp_audit/esc_cut_audit.json", "w"), indent=1)
print(json.dumps(out, indent=1))
