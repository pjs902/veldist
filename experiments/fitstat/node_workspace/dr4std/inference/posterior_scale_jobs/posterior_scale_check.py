"""Posterior-scale check for docs/handover-2026-12-16/09-posterior-scale.md (read-only on grid data).

Kinematics only. Fits a GP to kinchi2 of the N=184 dr4std grid (basin dy<50k) with the observation
noise FIXED at sigma_mc (not learned), then forms the GP-marginalised posterior
    p(theta) = E_f[ exp(-f(theta)/(2k)) / Z_f ]
on a candidate cloud = the saved T=2000 kin-only pocoMC samples (importance-corrected for that proposal).
Prints M_BH 16/50/84 for several (sigma_mc, k). Single core, < 3 min.
shortcut: candidate cloud is the old T=2000 posterior, so widths cannot exceed its support; upgrade = sample per GP draw.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from astropy.table import Table
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std"
post = np.load(W + "/inference/final_audited_posteriors/kin_only_T2000.npz", allow_pickle=True)
names = [str(n) for n in post["names"]]; is_log = np.asarray(post["is_log"], bool)
t = Table.read(W + "/grid/NGC5139_output/all_models.ecsv", format="ascii.ecsv")
X = np.column_stack([np.log10(np.asarray(t[n], float)) if lg else np.asarray(t[n], float) for n, lg in zip(names, is_log)])
y = np.asarray(t["kinchi2"], float); ok = np.isfinite(y); X, y = X[ok], y[ok]
dy = y - y.min(); basin = dy < 50000.0; Xb, yb = X[basin], dy[basin]
lo, hi = X.min(0), X.max(0); sc = lambda A: (A - lo) / (hi - lo)
S = post["samples"]; w0 = post["weights"] / post["weights"].sum(); logl0 = post["logl"]
rng = np.random.default_rng(1)
idx = rng.choice(len(S), size=2500, replace=True, p=w0); idx = np.unique(idx)
C = S[idx]
# proposal density of the cloud ~ prior * exp(logl0); prior uniform in sampling space -> correct by exp(-logl0)
lq = logl0[idx]
mcol = names.index("m-bh")
print("n_train(basin)", basin.sum(), "of", len(y), "| y_min", y.min(), "| n_cand", len(C), "| names", names)
def q(v, w):
    o = np.argsort(v); c = np.cumsum(w[o]); return [float(np.interp(p, c, v[o])) for p in (0.16, 0.5, 0.84)]
print("T=2000 saved kin_only M_BH q16/50/84:", [round(10**x) for x in q(S[:, mcol], w0)])
for sig in (250.0, 600.0, 1500.0):
    k = ConstantKernel(1e8, (1e4, 1e12)) * Matern(length_scale=np.full(X.shape[1], 0.3), length_scale_bounds=(0.02, 10.0), nu=2.5) \
        + WhiteKernel(sig**2, noise_level_bounds="fixed")
    gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=2, random_state=0).fit(sc(Xb), yb - yb.mean())
    mu, cov = gp.predict(sc(C), return_cov=True); mu = mu + yb.mean()
    # remove the white-noise term from the joint predictive (latent f only)
    cov = cov - sig**2 * np.eye(len(C)); cov = 0.5 * (cov + cov.T)
    L = np.linalg.cholesky(cov + 1e-6 * np.mean(np.diag(cov)) * np.eye(len(C)))
    F = mu[None, :] + (L @ rng.standard_normal((len(C), 400))).T
    epi = float(np.median(np.sqrt(np.clip(np.diag(cov), 0, None))))
    for kap in (1.0, 5.0, 40.0, 2000.0):
        lw = -0.5 * F / kap - lq[None, :]
        lw -= lw.max(1, keepdims=True); wd = np.exp(lw); wd /= wd.sum(1, keepdims=True)
        wm = wd.mean(0); ess_draw = float(np.median(1.0 / (wd**2).sum(1)))
        print(f"sigma_mc={sig:6.0f} med_epi_sd={epi:7.0f} k={kap:6.0f} | M_BH q16/50/84 = {[round(10**x) for x in q(C[:, mcol], wm)]} | median per-draw ESS {ess_draw:7.1f} | ESS(marg) {1/(wm**2).sum():7.1f} | kernel {gp.kernel_}")
