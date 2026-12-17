"""Blind GP predictions for the prepared lowmbh A/B points, saved BEFORE they run (read-only)."""
import os, sys, json, time, logging, hashlib
os.environ["OMP_NUM_THREADS"] = "1"
W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
for p in (W + "/pocomc_pkgs", W + "/dynamite-turbo", W + "/dr4std/inference", W + "/dr4std/lowmbh"):
    sys.path.insert(0, p)
import numpy as np, torch
torch.set_num_threads(1)
import active_gp_inference_v2 as ag
torch.set_num_threads = lambda n: None
import run_lowmbh as rl
import dynamite as dyn
from astropy.table import Table
logging.disable(logging.INFO)
OUT = W + "/tmp/gp_audit"
src = Table.read(rl.GRID_TABLE)
c = dyn.config_reader.Configuration(W + "/dr4std/grid/config_turbo_v3.yaml", reset_logging=False, reset_existing_output=False)
ok = rl.validator(c)
pts = rl.points_a(src) + rl.points_b(src, ok)[0]
specs = [("m-bh",3.5,5.0,True),("mscale-sbh",-0.30103,0.30103,True),("rscale-sbh",-0.30103,0.30103,True),
         ("q-stars",0.2,0.75,False),("p-stars",0.9,0.999,False),("u-stars",0.95,0.9999,False),("ml",2.4,3.4,False)]
lo = np.array([s[1] for s in specs]); hi = np.array([s[2] for s in specs])
toU = lambda rows: np.clip((np.column_stack([np.log10([r[s[0]] for r in rows]) if s[3] else np.array([r[s[0]] for r in rows]) for s in specs]) - lo) / (hi - lo), 0, 1)
done = src[np.asarray(src["all_done"], bool) & np.isfinite(np.asarray(src["kinchi2"], float))]
XU = toU([{s[0]: float(r[s[0]]) for s in specs} for r in done]); y = np.asarray(done["kinchi2"], float)
XP = toU(pts)
res = {"grid_table": rl.GRID_TABLE, "n_train": int(len(y)), "y_min": float(y.min()),
       "run_lowmbh_md5": hashlib.md5(open(W + "/dr4std/lowmbh/run_lowmbh.py", "rb").read()).hexdigest(),
       "note": "dy relative to grid y_min; sd_tot includes observation noise. Score later: z=(obs-pred)/sd_tot", "points": []}
g1 = ag.WarpedChi2GP(warp="linlog", warp_scale=2000.0, basin_cut=30000.0, noise_chi2_floor=250.0); g1.fit(XU, y)
m1, s1 = g1.predict_dy(XP); _, s1t = g1.predict_dy(XP, include_obs_noise=True)
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.priors import GammaPrior
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll
dy = y - y.min(); m = dy < 5e4; sig = 167.0
Yt = torch.tensor(dy[m][:, None])
g2 = SingleTaskGP(torch.tensor(XU[m]), Yt, train_Yvar=torch.full_like(Yt, sig**2),
                  covar_module=ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=7, lengthscale_prior=GammaPrior(3.0, 6.0)), outputscale_prior=GammaPrior(2.0, 0.15)),
                  outcome_transform=Standardize(m=1))
fit_gpytorch_mll(ExactMarginalLogLikelihood(g2.likelihood, g2)); g2.eval()
with torch.no_grad():
    post = g2.posterior(torch.tensor(XP)); m2 = post.mean.numpy().ravel(); s2 = post.variance.clamp_min(0).sqrt().numpy().ravel()
s2t = np.sqrt(s2**2 + sig**2)
for k, r in enumerate(pts):
    res["points"].append({"tag": r["_tag"], **{s[0]: float(r[s[0]]) for s in specs},
        "linlog": {"dy": float(m1[k]), "sd_lat": float(s1[k]), "sd_tot": float(s1t[k])},
        "fixed167": {"dy": float(m2[k]), "sd_lat": float(s2[k]), "sd_tot": float(s2t[k])}})
# HST PM histogram extent vs fast-star speeds (booleans only)
inp = c.settings.io_settings["input_directory"]
z = np.load(os.path.join(inp, "hst_veldist_pm_2dhist.npz"), allow_pickle=True)
res["hst_npz_keys"] = list(z.keys())
json.dump(res, open(OUT + "/preregister_lowmbh.json", "w"), indent=1)
for p in res["points"]:
    print(f"{p['tag']:34s} M={p['m-bh']:7.0f} linlog {p['linlog']['dy']:8.0f}+-{p['linlog']['sd_tot']:6.0f}  fixed167 {p['fixed167']['dy']:8.0f}+-{p['fixed167']['sd_tot']:6.0f}")
print(res["hst_npz_keys"])
for k in res["hst_npz_keys"]:
    a = z[k]
    print(k, getattr(a, "shape", None), getattr(a, "dtype", None), (float(np.nanmin(a)), float(np.nanmax(a))) if getattr(a, "dtype", None) is not None and a.dtype.kind == "f" and a.size < 5000 else "")
