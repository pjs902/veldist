#!/usr/bin/env python3
"""Independent verification of Pillar 4:
  1. PM_2dhist normalization check (for D=5.25 rescaling validity)
  2. Full mathematical audit of kamann_logistic_ml.py on the actual DR4 MGE
     (spherical vs oblate deprojected 3D M/L(r), enclosed mass M(<r), NNLS weight behavior,
      and the missing L_weights bug in effective_ml_profile_3d)
"""
import json, math, sys
import numpy as np
from scipy.special import gammainc

sys.path.insert(0, "/Users/pesmith/research/veldist/experiments/fitstat/kamann_ml")
import kamann_logistic_ml as kml

# 1. Check PM_2dhist normalization in v4pack
print("=== 1. PM_2dhist NORMALIZATION CHECK (for D=5.25 vxrange/vyrange rescaling) ===")
for name, p in [
    ("hst_pm", "/Users/pesmith/research/veldist/experiments/fitstat/work/v4pack/hst_veldist_pm_2dhist.npz"),
    ("gaia_pm", "/Users/pesmith/research/veldist/experiments/fitstat/work/v4pack/gaia_veldist_pm_2dhist.npz"),
]:
    d = np.load(p)
    h = d["PM_2dhist"]
    s = h.sum(axis=(1, 2))
    print(f"  {name:8s}: shape={h.shape}, bin sums min/med/max = {s.min():.6f} / {np.median(s):.6f} / {s.max():.6f}, vxrange={d['vxrange']}, vyrange={d['vyrange']}")

# 2. Audit kamann_logistic_ml.py on the ACTUAL DR4 MGE from mge_mass_model.json
mge = json.load(open("/Users/pesmith/research/veldist/experiments/fitstat/inference/audit_iter6/mge_mass_model.json"))
L_i = np.asarray(mge["stars_L"], float)
sig = np.asarray(mge["stars_sig_arcsec"], float)
q_obs = np.asarray(mge["stars_q"], float)

# Reconstruct I_val proportional to L_i / (2*pi*sig^2*q_obs)
I_val = L_i / (2.0 * np.pi * sig**2 * q_obs)

KAMANN_MODELS = [
    {"tag": "kam01_mild",   "ml_in": 2.95, "ml_out": 2.45, "r_ml": 300.0, "k_ml": 2.0},
    {"tag": "kam02_strong", "ml_in": 3.15, "ml_out": 2.25, "r_ml": 250.0, "k_ml": 2.0},
    {"tag": "kam03_wide",   "ml_in": 3.05, "ml_out": 2.30, "r_ml": 400.0, "k_ml": 2.0},
]

r_test = np.array([1.0, 5.0, 20.0, 50.0, 100.0, 200.0, 300.0, 500.0, 800.0, 1200.0, 2000.0, 3000.0])

# Compute intrinsic q_j for oblate deprojection at q_stars = 0.4723 (007_001)
q_min = np.min(q_obs)
cos2i = (q_min**2 - 0.4723**2) / (1.0 - 0.4723**2)
sin2i = 1.0 - cos2i
q_intr = np.sqrt(np.maximum((q_obs**2 - cos2i) / sin2i, 1e-6))

print("\n=== 2. KAMANN LOGISTIC M/L(r) AUDIT ON ACTUAL DR4 MGE (14 Gaussians) ===")
for spec in KAMANN_MODELS:
    ml_in, ml_out, r0, k = spec["ml_in"], spec["ml_out"], spec["r_ml"], spec["k_ml"]
    ratio = ml_in / ml_out
    w_nnls = kml.logistic_gaussian_weights(sig, ml_ratio=ratio, r_ml=r0, k_ml=k, L_weights=L_i, reg=1e-3)
    w_naive = kml.logistic_gaussian_weights(sig, ml_ratio=ratio, r_ml=r0, k_ml=k, L_weights=None)
    ml_target = ml_out * (1.0 + (ratio - 1.0) / (1.0 + (r_test / r0)**k))

    # Sphericalized 3D local M/L(r) with NNLS vs naive (which effective_ml_profile_3d mistakenly computes!)
    basis_sph = (L_i[:, None] / (2.0 * np.pi * sig[:, None]**2)**1.5) * np.exp(-0.5 * (r_test[None, :] / sig[:, None])**2)
    rho_lum_sph = basis_sph.sum(axis=0)
    ml_real_nnls_sph = ml_out * (w_nnls[:, None] * basis_sph).sum(axis=0) / rho_lum_sph
    ml_real_bug = kml.effective_ml_profile_3d(r_test, L_i, sig, ml_out, ratio, r0, k)

    # Oblate deprojected 3D M/L along major axis (R=r, z=0) and minor axis (R=0, z=r) at q_stars=0.4723!
    basis_maj = (L_i[:, None] / ((2.0 * np.pi)**1.5 * sig[:, None]**3 * q_intr[:, None])) * np.exp(-0.5 * (r_test[None, :] / sig[:, None])**2)
    basis_min = (L_i[:, None] / ((2.0 * np.pi)**1.5 * sig[:, None]**3 * q_intr[:, None])) * np.exp(-0.5 * (r_test[None, :] / (sig[:, None] * q_intr[:, None]))**2)
    ml_real_maj = ml_out * (w_nnls[:, None] * basis_maj).sum(axis=0) / basis_maj.sum(axis=0)
    ml_real_min = ml_out * (w_nnls[:, None] * basis_min).sum(axis=0) / basis_min.sum(axis=0)

    # 3D enclosed mass M(<r) and cumulative M/L(<r)
    u = r_test[None, :] / (np.sqrt(2.0) * sig[:, None])
    L_enc = L_i @ gammainc(1.5, u**2)
    M_enc_nnls = ml_out * ((w_nnls * L_i) @ gammainc(1.5, u**2))
    # True continuous target enclosed mass via numerical quadrature
    r_fine = np.geomspace(1e-2, 4000.0, 2000)
    bf = (L_i[:, None] / (2.0 * np.pi * sig[:, None]**2)**1.5) * np.exp(-0.5 * (r_fine[None, :] / sig[:, None])**2)
    rho_l_f = bf.sum(axis=0)
    ml_t_f = ml_out * (1.0 + (ratio - 1.0) / (1.0 + (r_fine / r0)**k))
    dM_f = 4.0 * np.pi * r_fine**2 * rho_l_f * ml_t_f
    M_enc_true = np.array([np.trapezoid(dM_f[r_fine <= rt], r_fine[r_fine <= rt]) for rt in r_test])

    print(f"\n--- {spec['tag']} (Ups_in={ml_in}, Ups_out={ml_out}, r0={r0}\", ratio={ratio:.3f}) ---")
    print("  Significant Gaussians (G08..G13) weights:")
    for j in range(8, len(sig)):
        print(f"    G{j:02d} (sig={sig[j]:6.1f}\", q_obs={q_obs[j]:.3f}, q_intr={q_intr[j]:.3f}, L%={100*L_i[j]/L_i.sum():4.1f}%): w_nnls={w_nnls[j]:.4f}, w_naive={w_naive[j]:.4f}")
    print(f"  Zero/tiny NNLS weights (w < 0.01): {np.where(w_nnls < 0.01)[0].tolist()} (values: {w_nnls[w_nnls < 0.01].round(4).tolist()})")
    print(f"  Max rel err vs target (sph NNLS) : {100*np.max(np.abs(ml_real_nnls_sph - ml_target)/ml_target):.2f}%")
    print(f"  Max rel err vs target (BUG naive): {100*np.max(np.abs(ml_real_bug - ml_target)/ml_target):.2f}%")
    print(f"  Max rel err vs target (oblate maj): {100*np.max(np.abs(ml_real_maj - ml_target)/ml_target):.2f}%")
    print(f"  Max rel err vs target (oblate min): {100*np.max(np.abs(ml_real_min - ml_target)/ml_target):.2f}%")
    print(f"  Max rel err on M(<r) (sph NNLS)  : {100*np.max(np.abs(M_enc_nnls - M_enc_true)/M_enc_true):.2f}%")
    print(f"  Total stellar mass M_tot: {ml_out * np.sum(w_nnls * L_i) / 1e6:.3f}e6 Msun (vs const ml=2.915: {2.9149*L_i.sum()/1e6:.3f}e6)")
    print(f"  {'r\"':>6s} | {'target':>6s} | {'NNLS_sph':>8s} {'BUG_eff':>8s} | {'obl_maj':>7s} {'obl_min':>7s} | {'M_err%':>6s}")
    for i, rt in enumerate(r_test):
        print(f"  {rt:6.0f} | {ml_target[i]:6.3f} | {ml_real_nnls_sph[i]:8.3f} {ml_real_bug[i]:8.3f} | {ml_real_maj[i]:7.3f} {ml_real_min[i]:7.3f} | {100*(M_enc_nnls[i]-M_enc_true[i])/M_enc_true[i]:+6.2f}%")
