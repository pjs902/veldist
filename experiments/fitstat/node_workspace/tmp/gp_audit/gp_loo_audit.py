"""Read-only GP audit on the N=184 DR4 grid (scratch; gp_audit). Single core."""
import os, sys, time, json, math
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
sys.path.insert(0, W + "/pocomc_pkgs"); sys.path.insert(0, W + "/dr4std/inference")
import numpy as np
import torch
torch.set_num_threads(1)
import active_gp_inference_v2 as ag
torch.set_num_threads = lambda n: None  # keep single thread (fit() calls set_num_threads(4))
from astropy.table import Table
from scipy.stats import qmc, norm
t0 = time.time()
OUT = W + "/tmp/gp_audit"
specs = [("m-bh",3.5,5.0,True),("mscale-sbh",-0.30103,0.30103,True),("rscale-sbh",-0.30103,0.30103,True),
         ("q-stars",0.2,0.75,False),("p-stars",0.9,0.999,False),("u-stars",0.95,0.9999,False),("ml",2.4,3.4,False)]
tb = Table.read(OUT + "/all_models_N184.ecsv")
tb = tb[np.asarray(tb["all_done"], bool) & np.isfinite(np.asarray(tb["kinchi2"], float))]
lo = np.array([s[1] for s in specs]); hi = np.array([s[2] for s in specs])
TH = np.column_stack([np.log10(np.asarray(tb[s[0]], float)) if s[3] else np.asarray(tb[s[0]], float) for s in specs])
XU = np.clip((TH - lo) / (hi - lo), 0, 1)
y = np.asarray(tb["kinchi2"], float); dy = y - y.min(); it = np.asarray(tb["which_iter"], int)
res = {"n": int(len(y)), "y_min": float(y.min()), "range_violations": int(np.sum((TH < lo - 1e-9) | (TH > hi + 1e-9)))}

def loo_generic(gp, Xtr, gtr_std):
    """Analytic LOO in standardized space; returns (mu, sd) incl. obs noise."""
    with torch.no_grad():
        Xt = torch.tensor(Xtr, dtype=torch.double)
        K = gp.covar_module(Xt).to_dense().numpy()
        nz = gp.likelihood.noise.detach().numpy().ravel()
        m0 = float(gp.mean_module.constant.item())
    n = len(gtr_std)
    Ky = K + np.diag(np.broadcast_to(nz, (n,)) + 1e-8)
    Ki = np.linalg.inv(Ky); a = Ki @ (gtr_std - m0); d = np.diag(Ki)
    return gtr_std - a / d, np.sqrt(1.0 / d)

def cover(z, mask):
    z = z[mask]
    return {"n": int(mask.sum()), "z_mean": round(float(z.mean()), 3), "z_sd": round(float(z.std()), 3),
            "in68": round(float(np.mean(np.abs(z) < 1.0)), 3), "in95": round(float(np.mean(np.abs(z) < 1.96)), 3)}

def report(name, gp, Xtr, dytr, gtr):
    ot = gp.gp.outcome_transform if hasattr(gp, "gp") else gp.outcome_transform
    g_mean, g_std = float(ot.means.item()), float(ot.stdvs.item())
    core = gp.gp if hasattr(gp, "gp") else gp
    mu_s, sd_s = loo_generic(core, Xtr, (gtr - g_mean) / g_std)
    mu_g, sd_g = mu_s * g_std + g_mean, sd_s * g_std
    z = (gtr - mu_g) / sd_g
    out = {b: cover(z, dytr < c) for b, c in (("b2k", 2e3), ("b5k", 5e3), ("b10k", 1e4), ("b30k", 3e4), ("all", 1e99))}
    if hasattr(gp, "inv"):
        e = gp.inv(mu_g) - dytr
        out["rmse_dy_b5k"] = float(np.sqrt(np.mean(e[dytr < 5e3] ** 2)))
        out["rmse_dy_b10k"] = float(np.sqrt(np.mean(e[dytr < 1e4] ** 2)))
        out["best_model_loo_pred_dy"] = float(gp.inv(mu_g)[np.argmin(dytr)])
        out["sd_dy_at_best"] = float(gp.inv_deriv(mu_g[np.argmin(dytr)]) * sd_g[np.argmin(dytr)])
    return out, z

# (1) v1 production GP: log1p s0=2000, no priors (reproduce v1 fit spec)
class V1GP(ag.WarpedChi2GP):
    def fit(self, X_u, y_raw):
        from botorch.models import SingleTaskGP
        from botorch.models.transforms.outcome import Standardize
        from gpytorch.likelihoods import GaussianLikelihood
        from gpytorch.constraints import GreaterThan
        from gpytorch.kernels import MaternKernel, ScaleKernel
        from gpytorch.mlls import ExactMarginalLogLikelihood
        from botorch.fit import fit_gpytorch_mll
        self.y_min = float(np.min(y_raw)); d = y_raw - self.y_min; g = np.log1p(np.maximum(d, 0) / 2000.0)
        self.X_tr_np, self.dy_tr_np, self.g_tr_np = X_u, d, g
        gp = SingleTaskGP(torch.tensor(X_u), torch.tensor(g[:, None]),
                          covar_module=ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=7)),
                          likelihood=GaussianLikelihood(noise_constraint=GreaterThan(1e-4)),
                          outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp)); gp.eval(); self.gp = gp
        self.g_std = float(gp.outcome_transform.stdvs.item()); self.g_mean = float(gp.outcome_transform.means.item())
        self.noise_std_g = math.sqrt(gp.likelihood.noise.item()) * self.g_std
        self.lengthscales = gp.covar_module.base_kernel.lengthscale.detach().numpy().ravel()
gp1 = V1GP(warp="log1p", warp_scale=2000.0); gp1.fit(XU, y)
r1, z1 = report("v1_log1p", gp1, XU, dy, gp1.g_tr_np)
r1["noise_chi2_at_dy0"] = 2000 * gp1.noise_std_g; r1["noise_chi2_at_1k"] = 3000 * gp1.noise_std_g
r1["lengthscales"] = gp1.lengthscales.round(3).tolist()
res["v1_log1p_nopriors"] = r1
print("v1 done", time.time() - t0, flush=True)

# (2) adopted audited GP: v2 linlog c=30k, priors, floor 250
gp2 = ag.WarpedChi2GP(warp="linlog", warp_scale=2000.0, basin_cut=30000.0, noise_chi2_floor=250.0); gp2.fit(XU, y)
r2, z2 = report("v2_linlog", gp2, XU, dy, gp2.g_tr_np)
r2["noise_chi2_basin"] = 30000 * gp2.noise_std_g; r2["lengthscales"] = gp2.lengthscales.round(3).tolist()
res["v2_linlog"] = r2
# (2b) same, noise floor removed (is the floor binding?)
gp2b = ag.WarpedChi2GP(warp="linlog", warp_scale=2000.0, basin_cut=30000.0, noise_chi2_floor=0.0); gp2b.fit(XU, y)
r2b, _ = report("v2_linlog_nofloor", gp2b, XU, dy, gp2b.g_tr_np)
r2b["noise_chi2_basin"] = 30000 * gp2b.noise_std_g; res["v2_linlog_nofloor"] = r2b
print("v2 done", time.time() - t0, flush=True)

# (3) candidate recipe: plain linear GP on dy<50k, FIXED noise = measured sigma_mc (167), priors as v2
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.priors import GammaPrior
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll
for sig in (167.0, 400.0):
    m = dy < 5e4
    Yt = torch.tensor(dy[m][:, None]); Xt = torch.tensor(XU[m])
    g3 = SingleTaskGP(Xt, Yt, train_Yvar=torch.full_like(Yt, sig ** 2),
                      covar_module=ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=7, lengthscale_prior=GammaPrior(3.0, 6.0)),
                                               outputscale_prior=GammaPrior(2.0, 0.15)),
                      outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(g3.likelihood, g3)); g3.eval()
    ot = g3.outcome_transform; gm, gs = float(ot.means.item()), float(ot.stdvs.item())
    mu_s, sd_s = loo_generic(g3, XU[m], (dy[m] - gm) / gs)
    z = (dy[m] - (mu_s * gs + gm)) / (sd_s * gs); dd = dy[m]
    rr = {b: cover(z, dd < c) for b, c in (("b2k", 2e3), ("b5k", 5e3), ("b10k", 1e4), ("b30k", 3e4), ("all", 1e99))}
    e = (mu_s * gs + gm) - dd
    rr["rmse_dy_b5k"] = float(np.sqrt(np.mean(e[dd < 5e3] ** 2))); rr["rmse_dy_b10k"] = float(np.sqrt(np.mean(e[dd < 1e4] ** 2)))
    rr["best_model_loo_pred_dy"] = float((mu_s * gs + gm)[np.argmin(dd)]); rr["sd_dy_at_best"] = float(sd_s[np.argmin(dd)] * gs)
    rr["lengthscales"] = g3.covar_module.base_kernel.lengthscale.detach().numpy().ravel().round(3).tolist()
    with torch.no_grad():
        rr["mll"] = float(ExactMarginalLogLikelihood(g3.likelihood, g3)(g3(Xt), g3.train_targets).item())
    res[f"linear50k_fixednoise{int(sig)}"] = rr
print("fixed-noise done", time.time() - t0, flush=True)

# (4) refit-LOO (hyperparameters re-optimised per fold) for the adopted linlog GP, basin dy<5k
idx = np.where(dy < 5e3)[0]; zr = []
for i in idx:
    k = np.ones(len(y), bool); k[i] = False
    g = ag.WarpedChi2GP(warp="linlog", warp_scale=2000.0, basin_cut=30000.0, noise_chi2_floor=250.0); g.fit(XU[k], y[k])
    mu, sd = g.predict_warped(XU[i:i+1], include_obs_noise=True)
    zr.append(float((g.fwd(np.array([y[i] - g.y_min]))[0] - mu[0]) / sd[0]))
    if time.time() - t0 > 150: break
zr = np.array(zr)
res["v2_linlog_refitLOO_b5k"] = {"n": int(len(zr)), "z_mean": float(zr.mean()), "z_sd": float(zr.std()),
                                 "in68": float(np.mean(np.abs(zr) < 1)), "in95": float(np.mean(np.abs(zr) < 1.96))}
print("refit done", time.time() - t0, flush=True)

# (5) where were models placed? per which_iter
mbh = 10 ** TH[:, 0]
place = []
for w in np.unique(it):
    s = it == w
    place.append({"iter": int(w), "n": int(s.sum()), "dy_med": float(np.median(dy[s])), "n_dy<5k": int(np.sum(dy[s] < 5e3)),
                  "n_dy<20k": int(np.sum(dy[s] < 2e4)), "n_mbh<10k": int(np.sum(mbh[s] < 1e4)),
                  "mbh_med": float(np.median(mbh[s]))})
res["placement"] = place
res["basin_by_mbh"] = {f"{a}-{b}k": {"n": int(np.sum((mbh >= a*1e3) & (mbh < b*1e3))),
                       "n_dy<5k": int(np.sum((mbh >= a*1e3) & (mbh < b*1e3) & (dy < 5e3))),
                       "n_dy<10k": int(np.sum((mbh >= a*1e3) & (mbh < b*1e3) & (dy < 1e4))),
                       "min_dy": float(np.min(dy[(mbh >= a*1e3) & (mbh < b*1e3)])) if np.any((mbh >= a*1e3) & (mbh < b*1e3)) else None}
                       for a, b in ((3.16, 6), (6, 10), (10, 15), (15, 25), (25, 40), (40, 100))}

# (6) pocoMC vs plain QMC importance sampling on the same GP mean (kin-only, T=2000 and smaller T)
sob = qmc.Sobol(7, scramble=True, seed=7).random_base2(m=17)
th = lo + sob * (hi - lo)
ok = (th[:, 3] <= th[:, 4]) & (th[:, 4] <= th[:, 5])
U = sob[ok]; T_ = th[ok]
mu = np.concatenate([gp2.predict_warped(U[i:i+20000])[0] for i in range(0, len(U), 20000)])
dmu = gp2.inv(mu)
qs = {}
for T in (2000.0, 1263.0, 600.0, 100.0, 10.0, 1.0):
    lw = -0.5 * dmu / T; w = np.exp(lw - lw.max()); w /= w.sum()
    o = np.argsort(T_[:, 0]); c = np.cumsum(w[o])
    qs[f"T{int(T)}"] = {"ess": float(1 / np.sum(w ** 2)), "mbh_q16_50_84": [float(10 ** np.interp(p, c, T_[o, 0])) for p in (0.16, 0.5, 0.84)],
                        "frac_mbh<10k": float(w[T_[:, 0] < 4].sum())}
res["qmc_is_linlog_kinonly"] = {"n_feasible": int(ok.sum()), "min_gp_mean_dy": float(dmu.min()),
                                "theta_at_min": (T_[np.argmin(dmu)]).round(4).tolist(), "by_T": qs}
res["wall_s"] = time.time() - t0
json.dump(res, open(OUT + "/gp_loo_audit.json", "w"), indent=1)
print(json.dumps(res, indent=1))
