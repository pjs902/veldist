#!/usr/bin/env python3
"""Independent verification of Pillar 2:
  1. Star-by-star audit of fast_stars_goold26.ecsv vs Goold+26 Table 1 (arXiv:2612.17784)
  2. Exact MGE total mass & v_esc(r) with Phi(inf)=0 vs tidal truncation Phi(r_t)=0
  3. Quantify the 71-74 km/s vs 62.0 km/s discrepancy and its impact on M_BH,min
  4. Quantify 2D projected R (z=0) vs 3D LOS-marginalized r bias
"""
import json
import math
import numpy as np
from astropy.table import Table
from scipy import integrate
from scipy.special import log_ndtr, logsumexp

G_KM = 4.30091727003628e-3 * 3.0856775814913673e13  # pc (km/s)^2 / Msun -> km^3 / (s^2 Msun)
G_PC = 4.30091727003628e-3  # pc (km/s)^2 / Msun

# 1. Goold+26 Table 1 exact transcribed values (lines 587-596 of 2612.17784.txt)
GOOLD26_T1 = {
    "A": dict(id=532867,  ra=201.696745, dec=-47.479574, vlos=286.05, evlos=23.51, v3d=125.26, ep=12.38, em=7.73),
    "B": dict(id=475236,  ra=201.696901, dec=-47.479708, vlos=233.10, evlos=3.32,  v3d=70.75,  ep=2.39,  em=2.11),
    "C": dict(id=1422379, ra=201.696647, dec=-47.479355, vlos=148.29, evlos=5.43,  v3d=128.65, ep=3.71,  em=4.15),
    "D": dict(id=476492,  ra=201.696847, dec=-47.479328, vlos=190.53, evlos=10.49, v3d=87.35,  ep=5.92,  em=4.65),
    "E": dict(id=509644,  ra=201.697297, dec=-47.479748, vlos=238.81, evlos=6.76,  v3d=66.13,  ep=2.15,  em=1.49),
    "H": dict(id=509643,  ra=201.697391, dec=-47.479515, vlos=279.92, evlos=5.89,  v3d=65.29,  ep=4.73,  em=4.24),
    "I": dict(id=1438945, ra=201.696558, dec=-47.479233, vlos=214.70, evlos=12.15, v3d=63.27,  ep=7.15,  em=4.81),
    "J": dict(id=475234,  ra=201.697415, dec=-47.479621, vlos=197.83, evlos=5.23,  v3d=62.95,  ep=3.47,  em=3.13),
    "K": dict(id=1394577, ra=201.696545, dec=-47.479182, vlos=319.87, evlos=9.99,  v3d=95.17,  ep=9.35,  em=8.36),
    "L": dict(id=542684,  ra=201.697517, dec=-47.479568, vlos=177.58, evlos=7.78,  v3d=68.84,  ep=6.37,  em=5.62),
}

RA0, DEC0 = 201.696833, -47.479569  # AvdM10
V_SYS = 232.99
NW_DX, NW_DY = -0.372, +0.408  # Goold+26 Fig 7 caption: (201.696680, -47.479456)
# Verify NW offset from RA/Dec
nw_dx_calc = (201.696680 - RA0) * math.cos(math.radians(DEC0)) * 3600.0
nw_dy_calc = (-47.479456 - DEC0) * 3600.0
print(f"NW offset check: calc=({nw_dx_calc:+.4f}, {nw_dy_calc:+.4f})\" vs caption=({NW_DX:+.3f}, {NW_DY:+.3f})\"")

tbl = Table.read("/Users/pesmith/research/veldist/experiments/fitstat/inference/fast_stars_goold26.ecsv")
print("\n=== 1. STAR-BY-STAR CROSS-CHECK: fast_stars_goold26.ecsv vs Goold+26 Table 1 ===")
print(f"{'Star':>4s} | {'dx_ecsv':>8s} {'dx_T1':>8s} | {'dy_ecsv':>8s} {'dy_T1':>8s} | {'r_ecsv':>6s} {'r_NW':>6s} | {'vlos_d':>6s} {'ev_d':>5s} | {'v3d_calc':>8s} {'v3d_T1':>7s} {'diff':>6s}")
for row in tbl:
    lab = str(row["label"])
    dx = float(row["dx_arcsec"])
    dy = float(row["dy_arcsec"])
    r = float(row["r_arcsec"])
    v2d = float(row["v2d"])
    ev2d = float(row["v2d_err"])
    vlos = float(row["vlos"])
    evlos = float(row["vlos_err"])
    r_nw = math.hypot(dx - NW_DX, dy - NW_DY)
    if lab in GOOLD26_T1:
        g = GOOLD26_T1[lab]
        dx_t1 = (g["ra"] - RA0) * math.cos(math.radians(DEC0)) * 3600.0
        dy_t1 = (g["dec"] - DEC0) * 3600.0
        vlos_t1 = g["vlos"] - V_SYS
        v3d_calc = math.hypot(v2d, vlos)
        print(
            f"{lab:>4s} | {dx:+8.4f} {dx_t1:+8.4f} | {dy:+8.4f} {dy_t1:+8.4f} | "
            f"{r:6.3f} {r_nw:6.3f} | {vlos - vlos_t1:+6.2f} {evlos - g['evlos']:+5.2f} | "
            f"{v3d_calc:8.3f} {g['v3d']:7.2f} {v3d_calc - g['v3d']:+6.3f}"
        )
    else:
        print(f"{lab:>4s} | {dx:+8.4f}      N/A | {dy:+8.4f}      N/A | {r:6.3f} {r_nw:6.3f} | (Haeberle+24 only: v2d={v2d:.2f}+/-{ev2d:.2f})")

# Check Goold+26 Eq. (5) minimum BH mass reproduction at v_esc,cluster = 62 km/s
print("\n=== 2. REPRODUCING GOOLD+26 EQ (5) MINIMUM M_BH (D=5.43 kpc, v_esc_cl=62 km/s) ===")
arc_pc_543 = 5430.0 * math.pi / 648000.0
arc_pc_5494 = 5494.0 * math.pi / 648000.0
for label_c, cx, cy in [("AvdM10 (0,0)", 0.0, 0.0), ("NW (-0.372,+0.408)", NW_DX, NW_DY)]:
    print(f"\n  Center: {label_c}")
    for vcl in (62.0, 71.0, 74.2):
        ms = []
        for row in tbl:
            lab = str(row["label"])
            if lab in ("F", "G"):
                continue
            r_as = math.hypot(float(row["dx_arcsec"]) - cx, float(row["dy_arcsec"]) - cy)
            v3d = math.hypot(float(row["v2d"]), float(row["vlos"]))
            m_req = max(0.0, (r_as * arc_pc_543) * (v3d**2 - vcl**2) / (2.0 * G_PC))
            ms.append((m_req, lab, r_as, v3d))
        ms.sort(reverse=True)
        top3 = ", ".join(f"{l}:{m/1e4:.2f}e4(R={ra:.2f}\",v={v:.1f})" for m, l, ra, v in ms[:3])
        print(f"    v_esc_cl={vcl:4.1f} km/s -> M_BH,min = {ms[0][0]:7.0f} Msun | top3: {top3}")

# Also check with D=5.494 kpc AND v2d rescaled by 5.494/5.43 vs UNSCALED v2d!
print("\n  Distance check: what if fast_stars_goold26.ecsv (v2d at 5.43 kpc) is evaluated in D=5.494 kpc model?")
for scale_v2d in (False, True):
    ms = []
    for row in tbl:
        lab = str(row["label"])
        if lab in ("F", "G"):
            continue
        r_as = math.hypot(float(row["dx_arcsec"]) - NW_DX, float(row["dy_arcsec"]) - NW_DY)
        v2d = float(row["v2d"]) * (5.494 / 5.43 if scale_v2d else 1.0)
        v3d = math.hypot(v2d, float(row["vlos"]))
        m_req = max(0.0, (r_as * arc_pc_5494) * (v3d**2 - 62.0**2) / (2.0 * G_PC))
        ms.append((m_req, lab))
    ms.sort(reverse=True)
    print(f"    D=5.494 kpc, scale_v2d={str(scale_v2d):5s}, v_cl=62 -> M_BH,min = {ms[0][0]:.0f} Msun (driver: {ms[0][1]})")

# 3. EXACT MGE POTENTIAL & ESCAPE VELOCITY FROM mge_mass_model.json
mge = json.load(open("/Users/pesmith/research/veldist/experiments/fitstat/inference/audit_iter6/mge_mass_model.json"))
L_i = np.asarray(mge["stars_L"], float)
sig_s = np.asarray(mge["stars_sig_arcsec"], float)
q_s = np.asarray(mge["stars_q"], float)
M_sbh = np.asarray(mge["sbh_M"], float)
sig_d = np.asarray(mge["sbh_sig_arcsec"], float)
arc_pc = float(mge["arcsec_to_pc"])

print("\n=== 3. EXACT MGE MASS & ESCAPE VELOCITY AUDIT (DR4 MGE, D=5.494 kpc) ===")
print(f"Total stellar luminosity L_tot = {L_i.sum():.4e} Lsun")
for ml in (2.85, 2.91, 2.95):
    print(f"  At Upsilon_r = {ml:.2f}: M_stars_tot = {ml * L_i.sum()/1e6:.4f} x 10^6 Msun")
print(f"Fiducial sBH total mass (fM=1.0) = {M_sbh.sum():.1f} Msun (at fM=1.96: {1.96*M_sbh.sum():.1f} Msun)")

# Spherical Gaussian potential: psi_i(r) = G M_i / r * erf(r / (sqrt(2) * sig_i))
# At r -> 0: psi_i(0) = G M_i * sqrt(2/pi) / sig_i
def psi_gauss_sph(r_as, M_arr, sig_as_arr, arc_pc_val=arc_pc):
    from scipy.special import erf
    r_pc = np.atleast_1d(np.asarray(r_as, float)) * arc_pc_val
    sig_pc = np.asarray(sig_as_arr, float) * arc_pc_val
    psi = np.zeros_like(r_pc)
    for m, s in zip(M_arr, sig_pc):
        u = r_pc / (math.sqrt(2.0) * s)
        # handle r -> 0 smoothly
        term = np.where(r_pc > 1e-9, G_PC * m * erf(u) / r_pc, G_PC * m * math.sqrt(2.0 / math.pi) / s)
        psi += term
    return psi

# Also compute EXACT oblate/triaxial Cappellari eq 12 central potential at r=0 for q_stars=0.4723!
def psi_mge_triax_r0(M_arr, sig_obs_as, q_obs, q_intr_min=0.4723, p_intr=0.9612, u_intr=0.9997):
    # For oblate (p=1, u=1), q_j_intr = sqrt((q_j^2 - cos^2 i) / sin^2 i)
    # Using q_min_obs = min(q_obs) = 0.766044 -> cos^2 i = (q_min_obs^2 - q_intr^2) / (1 - q_intr^2)
    q_min = np.min(q_obs)
    cos2i = (q_min**2 - q_intr_min**2) / (1.0 - q_intr_min**2)
    sin2i = 1.0 - cos2i
    psi0 = 0.0
    for m, sig, qo in zip(M_arr, sig_obs_as, q_obs):
        sig_pc = sig * arc_pc
        qi = math.sqrt(max((qo**2 - cos2i) / sin2i, 1e-6))
        # Cappellari 2002 eq 12 at r=0:
        # V0 = G M * sqrt(2/pi) / sig_intr * int_0^1 dt / sqrt((1-(1-p^2)t^2)(1-(1-q^2)t^2))
        val, _ = integrate.quad(lambda t: 1.0 / math.sqrt((1.0 - (1.0 - p_intr**2)*t*t)*(1.0 - (1.0 - qi**2)*t*t)), 0.0, 1.0)
        psi0 += G_PC * m * math.sqrt(2.0 / math.pi) / sig_pc * val
    return psi0

ml_ref = 2.9149
r_eval = np.array([0.0, 0.5, 1.0, 2.0, 10.0, 100.0, 500.0, 1500.0, 2000.0, 2800.0, 3500.0, 5000.0])
psi_st = psi_gauss_sph(r_eval, ml_ref * L_i, sig_s)
psi_st_triax0 = psi_mge_triax_r0(ml_ref * L_i, sig_s, q_s)
psi_sbh_1 = psi_gauss_sph(r_eval, M_sbh, sig_d)
psi_sbh_701 = psi_gauss_sph(r_eval, 1.9611 * M_sbh, 0.7206 * sig_d)

print(f"\nCentral stellar potential (ml={ml_ref:.4f}):")
print(f"  Sphericalized MGE:  psi*(0) = {psi_st[0]:.2f} (km/s)^2 -> v_esc_inf(0) = {math.sqrt(2*psi_st[0]):.2f} km/s")
print(f"  Deprojected (q=.47): psi*(0) = {psi_st_triax0:.2f} (km/s)^2 -> v_esc_inf(0) = {math.sqrt(2*psi_st_triax0):.2f} km/s")
print(f"  + fiducial sBH (fM=1, fr=1):     v_esc_inf(0) = {math.sqrt(2*(psi_st_triax0 + psi_sbh_1[0])):.2f} km/s (sBH adds {psi_sbh_1[0]:.1f} (km/s)^2)")
print(f"  + 007_001 sBH (fM=1.96, fr=0.72): v_esc_inf(0) = {math.sqrt(2*(psi_st_triax0 + psi_sbh_701[0])):.2f} km/s (sBH adds {psi_sbh_701[0]:.1f} (km/s)^2)")

print("\nTidal truncation effect: v_esc_tidal(0; r_t) = sqrt(2 * (psi(0) - psi(r_t)))")
print(f"{'r_t [arcsec]':>12s} {'r_t [pc]':>9s} | {'sqrt(2 psi(r_t))':>16s} | {'v_esc*(0) sph':>13s} {'v_esc*(0) triax':>15s} {'+sBH(701)':>10s} | {'M(<r_t) [1e6]':>13s}")
from scipy.special import gammainc
for rt_as in (1500.0, 2000.0, 2500.0, 2800.0, 3000.0, 3500.0, 5000.0, 1e9):
    psi_rt = psi_gauss_sph([rt_as], ml_ref * L_i, sig_s)[0] if rt_as < 1e8 else 0.0
    psi_rt_sbh = psi_gauss_sph([rt_as], 1.9611 * M_sbh, 0.7206 * sig_d)[0] if rt_as < 1e8 else 0.0
    v_rt = math.sqrt(2.0 * psi_rt)
    v0_sph = math.sqrt(max(2.0 * (psi_st[0] - psi_rt), 0.0))
    v0_tri = math.sqrt(max(2.0 * (psi_st_triax0 - psi_rt), 0.0))
    v0_sbh = math.sqrt(max(2.0 * (psi_st_triax0 + psi_sbh_701[0] - psi_rt - psi_rt_sbh), 0.0))
    m_enc = (ml_ref * L_i @ gammainc(1.5, (rt_as / (math.sqrt(2.0) * sig_s))**2)) if rt_as < 1e8 else ml_ref * L_i.sum()
    lbl = f"{rt_as:12.0f}" if rt_as < 1e8 else "         inf"
    rpc = f"{rt_as*arc_pc:9.1f}" if rt_as < 1e8 else "      inf"
    print(f"{lbl} {rpc} | {v_rt:13.2f} km/s | {v0_sph:10.2f} km/s {v0_tri:12.2f} km/s {v0_sbh:7.2f} km/s | {m_enc/1e6:13.3f}")

# Check outer Gaussian #14 contribution!
print("\nPer-Gaussian contribution to total mass and central potential psi*(0):")
for i, (li, si, qi) in enumerate(zip(L_i, sig_s, q_s)):
    mi = ml_ref * li
    pi0 = G_PC * mi * math.sqrt(2.0 / math.pi) / (si * arc_pc)
    if mi > 1e3:
        print(f"  G{i:02d}: sig={si:7.2f}\" ({si*arc_pc:5.2f} pc), q={qi:.3f}, M={mi/1e6:6.3f}e6 Msun ({100*li/L_i.sum():4.1f}%), psi0={pi0:7.1f} (km/s)^2 ({100*pi0/psi_st[0]:4.1f}%)")

# What if Baumgardt's M_tot = 3.55e6 Msun (i.e. 3.55 / 4.21 = 0.843x mass)?
scale_bh = 3.55e6 / (ml_ref * L_i.sum())
print(f"\nMass ratio Baumgardt (3.55e6) / DR4 MGE at ml=2.915 ({ml_ref*L_i.sum()/1e6:.3f}e6) = {scale_bh:.4f} -> sqrt = {math.sqrt(scale_bh):.4f}")
print(f"  Scaling v_esc_inf*(0) = {math.sqrt(2*psi_st_triax0):.2f} by sqrt(3.55/4.21) gives {math.sqrt(2*psi_st_triax0*scale_bh):.2f} km/s")
print(f"  Scaling v_esc_tidal*(0; r_t=2800\") = {math.sqrt(2*(psi_st_triax0 - psi_gauss_sph([2800.0], ml_ref*L_i, sig_s)[0])):.2f} by sqrt(3.55/4.21) gives {math.sqrt(2*(psi_st_triax0 - psi_gauss_sph([2800.0], ml_ref*L_i, sig_s)[0])*scale_bh):.2f} km/s")

# 4. 2D R (z=0) vs 3D LOS-marginalized r check (strict vs marginal on Goold+26 10 stars)
print("\n=== 4. 2D PROJECTED R (z=0) vs 3D LOS-MARGINALIZED r (sigma_z isotropic) ===")
# Using 10 Goold+26 stars at NW center with exact v3d and Monte Carlo / Gaussian error approx
# Compare M_BH where P_bound = 0.02275 (2-sigma) and P_bound = 0.1587 (1-sigma) and soft logP_bound!
stars10 = [r for r in tbl if str(r["label"]) not in ("F", "G")]
r_nw_arr = np.array([math.hypot(float(r["dx_arcsec"]) - NW_DX, float(r["dy_arcsec"]) - NW_DY) for r in stars10])
v2d_arr = np.array([float(r["v2d"]) for r in stars10])
ev2d_arr = np.array([float(r["v2d_err"]) for r in stars10])
vlos_arr = np.array([float(r["vlos"]) for r in stars10])
evlos_arr = np.array([float(r["vlos_err"]) for r in stars10])
v3d_arr = np.hypot(v2d_arr, vlos_arr)
# Linearized error on v3d
ev3d_arr = np.sqrt((v2d_arr * ev2d_arr)**2 + (vlos_arr * evlos_arr)**2) / v3d_arr
sig_z = math.sqrt(float(np.mean(r_nw_arr**2)) / 2.0)
print(f"Isotropic sigma_z (10 stars about NW) = {sig_z:.3f}\" ({sig_z*arc_pc:.4f} pc)")

z_grid = np.linspace(0.0, 8.0 * sig_z, 1001)
dz = z_grid[1] - z_grid[0]
trap = np.full(len(z_grid), 2.0 * dz); trap[0] = trap[-1] = dz
log_pz = -0.5 * (z_grid / sig_z)**2 - math.log(sig_z * math.sqrt(2.0 * math.pi))

for vcl_label, vcl in [("v_cl=62.0 (Goold+26/Baumgardt)", 62.0), ("v_cl=67.3 (DR4 stars tidal r_t=2800\")", 67.3), ("v_cl=71.0 (DR4 stars Phi(inf)=0)", 71.0), ("v_cl=74.2 (DR4 stars+sBH_701 Phi(inf)=0)", 74.2)]:
    mbh_grid = np.geomspace(3e3, 1.2e5, 400)
    logp_2d = []
    logp_3d = []
    for mbh in mbh_grid:
        # 2D (z=0)
        ve_2d = np.sqrt(vcl**2 + 2.0 * G_PC * mbh / np.hypot(r_nw_arr * arc_pc, 0.01 * arc_pc))
        lp2 = float(np.sum(log_ndtr((ve_2d - v3d_arr) / ev3d_arr)))
        logp_2d.append(lp2)
        # 3D (marginalized z)
        r3d = np.hypot(r_nw_arr[:, None], z_grid[None, :])
        ve_3d = np.sqrt(vcl**2 + 2.0 * G_PC * mbh / np.hypot(r3d * arc_pc, 0.01 * arc_pc))
        lp3_star = logsumexp(np.log(trap)[None, :] + log_pz[None, :] + log_ndtr((ve_3d - v3d_arr[:, None]) / ev3d_arr[:, None]), axis=1)
        logp_3d.append(float(np.sum(lp3_star)))
    logp_2d = np.array(logp_2d)
    logp_3d = np.array(logp_3d)
    # Find 2-sigma threshold (logP = log(0.02275) = -3.783) and 1-sigma (logP = -1.841)
    m2d_2s = float(np.interp(math.log(0.02275), logp_2d, mbh_grid))
    m2d_1s = float(np.interp(math.log(0.15866), logp_2d, mbh_grid))
    # For 3D, logP_total < 0 even at large M because of tail; find where delta_logP from M=1e5 equals -2.0 (2sig) and -0.5 (1sig)
    # and also absolute logP = -3.783
    m3d_abs2s = float(np.interp(math.log(0.02275), logp_3d, mbh_grid))
    m3d_rel2s = float(np.interp(logp_3d[-1] - 2.0, logp_3d, mbh_grid))
    print(f"  {vcl_label:40s} | 2D(z=0): 2sig={m2d_2s/1e3:5.1f}k, 1sig={m2d_1s/1e3:5.1f}k | 3D(marg z): P>=.023={m3d_abs2s/1e3:5.1f}k, dlogP=-2={m3d_rel2s/1e3:5.1f}k")
