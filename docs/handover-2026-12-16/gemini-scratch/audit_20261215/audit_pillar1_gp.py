#!/usr/bin/env python3
"""Independent verification of Pillar 1:
  1. Exact kinematic N_obs, chi2_red, and van den Bosch (2009) sqrt(2 N_obs)
  2. Posterior sensitivity to tempering T (2000 vs 1000 vs 500 vs 200) via exact IS reweighting
  3. Quantify soft Bayesian logP_bound ('prior') vs hard 2-sigma cliff ('hard') on N=69
  4. Verify GP noise-floor collapse math (GreaterThan(1e-4) -> sigma_chi2@1k ~ 35)
  5. Check replace=False epistemic cloud sampling distortion
"""
import json, math, os
import numpy as np
from astropy.table import Table
from scipy.special import log_ndtr

# 1. Exact kinematic constraint count (N_obs) from dataset_coords_diag.json + known bin grids
coords = json.load(open("/Users/pesmith/research/veldist/experiments/fitstat/inference/audit_iter6/dataset_coords_diag.json"))
n_ap = {k: len(v["x"]) for k, v in coords.items()}
# Grid sizes: HST PM 23x23=529, Gaia DR4 PM 27x27=729 (from grid_config_dr4std_pooled.yaml line 3),
# MUSE LOSVD ~ 19-27 vbins, LVM 2 GH moments (v, sigma), RVS ~ 19-27 vbins
# Let's check v4pack MUSE veldist_kinematics.ecsv for exact vbins
t_muse = Table.read("/Users/pesmith/research/veldist/experiments/fitstat/work/v4pack/veldist_kinematics.ecsv")
nv_muse = len([c for c in t_muse.colnames if c.startswith("losvd_") and not c.endswith("_err") and not c.endswith("_d")])
if nv_muse == 0 and "losvd" in t_muse.colnames:
    nv_muse = t_muse["losvd"].shape[1]
n_hst_pix = n_ap["hst_pm"] * 23 * 23
n_gaia_pix = n_ap["gaia_pm"] * 27 * 27
n_muse_pix = n_ap["veldist"] * max(nv_muse, 19)
n_lvm_pix = n_ap["lvm"] * 2  # number_GH = 2 (v, sigma) -- note dsigma=100 effectively drops sigma!
n_rvs_pix = n_ap["rvs"] * 19
n_tot = n_hst_pix + n_gaia_pix + n_muse_pix + n_lvm_pix + n_rvs_pix

print("=== 1. EXACT KINEMATIC N_obs & REDUCED CHI2 ===")
print(f"  HST PM  : {n_ap['hst_pm']:4d} bins x 23x23 = {n_hst_pix:7d} rows (chi2~488,927 -> chi2/N = {488927/n_hst_pix:.3f})")
print(f"  Gaia PM : {n_ap['gaia_pm']:4d} bins x 27x27 = {n_gaia_pix:7d} rows (chi2~ 59,355 -> chi2/N = {59355/n_gaia_pix:.3f})")
print(f"  MUSE    : {n_ap['veldist']:4d} bins x ~{max(nv_muse,19):2d}   = {n_muse_pix:7d} rows (chi2~  4,079 -> chi2/N = {4079/n_muse_pix:.3f})")
print(f"  LVM     : {n_ap['lvm']:4d} bins x  2    = {n_lvm_pix:7d} rows (chi2~  1,729 -> chi2/N = {1729/n_lvm_pix:.3f}; only 107 v active!)")
print(f"  RVS     : {n_ap['rvs']:4d} bins x ~19   = {n_rvs_pix:7d} rows (chi2~  1,559 -> chi2/N = {1559/n_rvs_pix:.3f})")
print(f"  TOTAL   : N_obs ~ {n_tot:,d} kinematic rows | chi2_kin ~ 554,663 -> chi2_red ~ {554663/n_tot:.3f}")
print(f"  van den Bosch & van de Ven (2009) sqrt(2 * N_obs) = {math.sqrt(2.0 * n_tot):.1f}")
print(f"  Share of chi2_kin: HST PM = {100*488927/554663:.1f}%, Gaia PM = {100*59355/554663:.1f}%, MUSE+LVM+RVS = {100*(4079+1729+1559)/554663:.2f}%")

# 2. GP noise floor collapse math
print("\n=== 2. GP NOISE FLOOR COLLAPSE MATH (GreaterThan(1e-4)) ===")
ev = np.load("/Users/pesmith/research/veldist/experiments/fitstat/inference/dr4grid_posterior_N64/vesc_off_T2000/evaluated_models.npz")
dy = ev["dy"]
g = np.log1p(dy / 2000.0)
g_std = float(np.std(g))
floor_sigma_g = math.sqrt(1e-4) * g_std
floor_sigma_chi2_1k = (2000.0 + 1000.0) * floor_sigma_g
print(f"  N=64: g_std = {g_std:.4f}, GreaterThan(1e-4) floor -> noise_std_g_min = {floor_sigma_g:.5f} -> sigma_chi2@1k_min = {floor_sigma_chi2_1k:.1f}!")
print(f"  Heteroscedasticity of constant sigma_chi2=1300 in log1p(dy/2000):")
for dval in (0, 1000, 5000, 20000, 100000, 300000):
    print(f"    dy={dval:6d}: sigma_g = 1300/(2000+dy) = {1300/(2000+dval):.4f} | conversely homoscedastic noise_std_g=0.424 -> sigma_chi2 = {0.424*(2000+dval):8.0f}")

# 3. Tempering T sensitivity & Soft vs Hard EscapeFeasibility on N=69
print("\n=== 3. TEMPERING T SENSITIVITY (N=69 kin_only & goold26_nw) ===")
base = "/Users/pesmith/research/veldist/experiments/fitstat/inference/goold26_posterior_N69"
def wq(x, w, qs=(0.16, 0.50, 0.84)):
    w = w / w.sum()
    o = np.argsort(x)
    c = np.cumsum(w[o]); c /= c[-1]
    return np.interp(qs, c, x[o])

for tag in ("kin_only", "goold26_nw", "goold26_avdm10"):
    d = np.load(os.path.join(base, tag, "surrogate_posterior_current.npz"), allow_pickle=True)
    th = d["samples"]
    w0 = d["weights"]; w0 /= w0.sum()
    ll0 = d["logl"]  # at T0 = 2000: ll0 = -0.5 * dy / 2000 (since escape_mode == 'hard', extra_lp == 0!)
    T0 = float(d["chi2_temp"])
    dy_pred = -2.0 * T0 * ll0
    print(f"\n  [{tag}] (saved T={T0:.0f}, min pred dy={dy_pred.min():.0f}, max pred dy={dy_pred.max():.0f})")
    for T_new in (4000.0, 2000.0, 1000.0, 500.0):
        # IS reweight from T0 to T_new: log_r = -0.5 * dy * (1/T_new - 1/T0)
        lr = -0.5 * dy_pred * (1.0 / T_new - 1.0 / T0)
        lr -= lr.max()
        w_new = w0 * np.exp(np.clip(lr, -700, 0))
        w_new /= w_new.sum()
        ess = 1.0 / np.sum(w_new**2)
        mbh = 10.0 ** th[:, 0]
        q_mbh = wq(mbh, w_new)
        q_q = wq(th[:, 3], w_new)
        q_ml = wq(th[:, 6], w_new)
        print(f"    T={T_new:5.0f} (ESS={ess:6.1f}): M_BH={q_mbh[1]/1e3:5.1f}k [{q_mbh[0]/1e3:5.1f}k, {q_mbh[2]/1e3:5.1f}k] | q={q_q[1]:.3f}+/-{0.5*(q_q[2]-q_q[0]):.3f} | ml={q_ml[1]:.3f}+/-{0.5*(q_ml[2]-q_ml[0]):.3f}")

# 4. Soft Bayesian logP_bound ('prior') vs Hard 2-sigma cliff ('hard') on N=69 kin_only!
print("\n=== 4. HARD 2-SIGMA CLIFF ('hard') vs SOFT BAYESIAN LIKELIHOOD ('prior') ON N=69 ===")
d_kin = np.load(os.path.join(base, "kin_only", "surrogate_posterior_current.npz"), allow_pickle=True)
th = d_kin["samples"]
w_kin = d_kin["weights"]; w_kin /= w_kin.sum()
mge = json.load(open("/Users/pesmith/research/veldist/experiments/fitstat/inference/audit_iter6/mge_mass_model.json"))
L_i = np.asarray(mge["stars_L"], float)
sig_s = np.asarray(mge["stars_sig_arcsec"], float)
q_s = np.asarray(mge["stars_q"], float)
M_sbh = np.asarray(mge["sbh_M"], float)
sig_d = np.asarray(mge["sbh_sig_arcsec"], float)
arc_pc = float(mge["arcsec_to_pc"])
G_PC = 4.30091727003628e-3

# Compute approximate psi_stars(0, q, ml) + psi_sbh(0, fM, fr) + psi_bh(R_i, mbh) for all 12 stars
tbl_fs = Table.read("/Users/pesmith/research/veldist/experiments/fitstat/inference/fast_stars_goold26.ecsv")
# Sphericalized stars psi(0) per unit ml, scaled by ~1.10 for oblate deprojection at q~0.47
psi_star_sph0 = float(np.sum(G_PC * L_i * math.sqrt(2.0 / math.pi) / (sig_s * arc_pc)))
psi_sbh_sph0 = float(np.sum(G_PC * M_sbh * math.sqrt(2.0 / math.pi) / (sig_d * arc_pc)))
# Fast check on NW offset for 10 Goold+26 stars (using exact v3d + linearized error)
stars10 = [r for r in tbl_fs if str(r["label"]) not in ("F", "G")]
r_nw = np.array([math.hypot(float(r["dx_arcsec"]) + 0.372, float(r["dy_arcsec"]) - 0.408) for r in stars10])
v2d = np.array([float(r["v2d"]) for r in stars10])
ev2d = np.array([float(r["v2d_err"]) for r in stars10])
vlos = np.array([float(r["vlos"]) for r in stars10])
evlos = np.array([float(r["vlos_err"]) for r in stars10])
v3d = np.hypot(v2d, vlos)
ev3d = np.sqrt((v2d*ev2d)**2 + (vlos*evlos)**2) / v3d

mbh = 10.0 ** th[:, 0]
fM = 10.0 ** th[:, 1]
fr = 10.0 ** th[:, 2]
ml = th[:, 6]
# Approximate deprojection factor ~ 1.10 (matches exact 65.84 vs 62.55 -> 1.108)
psi_cl = 1.108 * ml * psi_star_sph0 + (fM / fr) * psi_sbh_sph0  # (Ns,)
ve_2d = np.sqrt(2.0 * (psi_cl[:, None] + G_PC * mbh[:, None] / np.hypot(r_nw[None, :] * arc_pc, 0.01 * arc_pc)))
lp_2d = np.sum(log_ndtr((ve_2d - v3d[None, :]) / ev3d[None, :]), axis=1)

# Hard cut (P >= 0.02275) vs Soft prior (exp(lp_2d))
w_hard = w_kin * (lp_2d >= math.log(0.02275))
w_hard /= w_hard.sum()
w_soft = w_kin * np.exp(np.clip(lp_2d - lp_2d.max(), -700, 0))
w_soft /= w_soft.sum()
qh = wq(mbh, w_hard)
qs = wq(mbh, w_soft)
print(f"  Kin-only reweighted (2D z=0, NW, Phi(inf)=0):")
print(f"    HARD cut (P>=0.02275): M_BH = {qh[1]/1e3:.2f}k [{qh[0]/1e3:.2f}k, {qh[2]/1e3:.2f}k] (ESS={1/np.sum(w_hard**2):.0f})")
print(f"    SOFT Bayesian (logP) : M_BH = {qs[1]/1e3:.2f}k [{qs[0]/1e3:.2f}k, {qs[2]/1e3:.2f}k] (ESS={1/np.sum(w_soft**2):.0f})")

# Also check with tidal truncation r_t = 2800" (subtracts 219.6 (km/s)^2 from psi_cl)
psi_cl_tidal = psi_cl - 219.6 * (ml / 2.9149)
ve_2d_tid = np.sqrt(2.0 * np.maximum(psi_cl_tidal[:, None] + G_PC * mbh[:, None] / np.hypot(r_nw[None, :] * arc_pc, 0.01 * arc_pc), 0.0))
lp_2d_tid = np.sum(log_ndtr((ve_2d_tid - v3d[None, :]) / ev3d[None, :]), axis=1)
w_soft_tid = w_kin * np.exp(np.clip(lp_2d_tid - lp_2d_tid.max(), -700, 0))
w_soft_tid /= w_soft_tid.sum()
qst = wq(mbh, w_soft_tid)
print(f"    SOFT + Tidal(r_t=2800\"): M_BH = {qst[1]/1e3:.2f}k [{qst[0]/1e3:.2f}k, {qst[2]/1e3:.2f}k] (ESS={1/np.sum(w_soft_tid**2):.0f})")

# 5. Check replace=False cloud distortion
print("\n=== 5. EPISTEMIC CLOUD replace=False DISTORTION CHECK ===")
for tag in ("kin_only", "goold26_nw", "goold26_avdm10"):
    d = np.load(os.path.join(base, tag, "surrogate_posterior_current.npz"), allow_pickle=True)
    w = d["weights"]; w /= w.sum()
    q_full = wq(10**d["samples"][:, 0], w)
    q_cl_unw = wq(10**d["cloud_theta"][:, 0], np.ones(len(d["cloud_theta"])))
    q_cl_marg = wq(10**d["cloud_theta"][:, 0], d["cloud_w_marg"])
    print(f"  {tag:15s}: full={q_full[1]/1e3:.2f}k [{q_full[0]/1e3:.2f}k,{q_full[2]/1e3:.2f}k] | cloud_unw={q_cl_unw[1]/1e3:.2f}k | cloud_marg={q_cl_marg[1]/1e3:.2f}k [{q_cl_marg[0]/1e3:.2f}k,{q_cl_marg[2]/1e3:.2f}k]")
EOF