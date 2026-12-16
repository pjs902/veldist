"""r2_mass.npz (enclosed 3D mass) and r3_escape.npz (escape velocity) for the best model.

Usage: python extract_potential.py        (seconds; no orbit library is read)
"""
import numpy as np
from scipy.special import erf
from common import *

DESC_COMMON = (
    f"Model: sBH_GP_grid_v4 {BEST_DIR} (v4 kinchi2 {BEST_KINCHI2:.1f}). "
    "Distance 5494 pc (1 arcsec = 0.026635 pc). Dark masses are PHYSICAL (rescaled from the "
    "orblib ml to the model ml, dynamite_analysis.escape_chi2._model_with_physical_masses). ")


def mge_sphere_mass(model, mge, r_arcsec, n=64):
    """Mass inside a SPHERE of radius r of the deprojected (triaxial) MGE, per Gaussian summed.

    MASS (not density): each Gaussian carries its exact total M_i = 2 pi sig_obs^2 q_obs Sigma_i
    (conserved by deprojection) and M_i(<r) is the exact angular integral of the radial
    integral of the 3D Gaussian, M(<r)/M = int dOmega s^3 F(r/s) / (sqrt(pi/2) int dOmega s^3),
    F(x) = sqrt(pi/2) erf(x/sqrt2) - x exp(-x^2/2), s(n)^-2 = sum_k n_k^2 / sig_k^2
    (sig_k = sig, p sig, q sig). Octant quadrature (Gauss-Legendre in cos(theta) x midpoint phi).
    Returns (M_enc[n_r], M_tot, per-Gaussian M_i) in the units of the MGE surface density x pc^2 (km^2->arcsec^2 handled).
    """
    from dynamite import constants
    p, q, sig_km, surf_km, qobs, sigobs_km = mge._get_intrinsic(model, mge.data)
    arc_km = constants.ARC_KM(model.config.system.distMPc)
    mi = 2 * np.pi * sigobs_km ** 2 * qobs * surf_km   # surf_km is Msun/km^2 (cf. escape._mge_terms)
    sig = sig_km / arc_km                                              # arcsec
    mu, wmu = np.polynomial.legendre.leggauss(n)
    mu, wmu = 0.5 * (mu + 1), 0.5 * wmu                                # cos(theta) in (0,1)
    ph = (np.arange(n) + 0.5) * (np.pi / 2) / n
    st2 = 1 - mu[:, None] ** 2
    nx2, ny2, nz2 = st2 * np.cos(ph) ** 2, st2 * np.sin(ph) ** 2, np.broadcast_to(mu[:, None] ** 2, (n, n))
    wgt = wmu[:, None] * np.ones(n)                                    # (n_mu, n_ph)
    r = np.atleast_1d(np.asarray(r_arcsec, float))
    out = np.zeros(r.shape)
    for k in range(len(sig)):
        s = (nx2 + ny2 / p[k] ** 2 + nz2 / q[k] ** 2) ** -0.5 * sig[k]   # (n, n), arcsec
        x = r[:, None, None] / s
        F = np.sqrt(np.pi / 2) * erf(x / np.sqrt(2)) - x * np.exp(-x ** 2 / 2)
        out += mi[k] * np.sum(wgt * s ** 3 * F, axis=(1, 2)) / (np.sqrt(np.pi / 2) * np.sum(wgt * s ** 3))
    return out, mi.sum(), mi


def nfw_mass(model, cmp, r_arcsec):
    """NFW enclosed mass [Msun], same normalisation as escape.psi_nfw (units: km)."""
    import math
    from dynamite_analysis import escape
    c = float(model.parset[f"c-{cmp.name}"]); f = float(model.parset[f"f-{cmp.name}"])
    system = model.config.system
    m_stars = system.get_unique_triaxial_visible_component().get_M_stars_tot(system.distMPc, model.parset)
    rho_c = (200.0 / 3.0) * system.RHO_CRIT * c ** 3 / (math.log(1 + c) - c / (1 + c))
    rc = (3.0 * f * m_stars / (800.0 * math.pi * system.RHO_CRIT * c ** 3)) ** (1 / 3)
    x = escape._r_km(model, r_arcsec) / rc
    return 4 * math.pi * rho_c * rc ** 3 * (np.log1p(x) - x / (1 + x))


def main():
    from dynamite import physical_system as phs
    from dynamite_analysis import escape, profiles
    c, row, model = load_model()
    par = model.parset
    ml = float(par["ml"])
    r = np.geomspace(0.05, 3000.0, 160)
    stars = c.system.get_unique_triaxial_visible_component()
    sbh = next(k for k in c.system.cmp_list if isinstance(k, phs.StellarBlackHolesMGE))
    bh = next(k for k in c.system.cmp_list if isinstance(k, phs.Plummer))
    nfw = next((k for k in c.system.cmp_list if isinstance(k, phs.NFW)), None)

    # ---- r2: enclosed mass --------------------------------------------------
    m_st, m_st_tot, _ = mge_sphere_mass(model, stars.mge_pot, r)
    m_st *= ml
    m_sb, m_sb_tot, _ = mge_sphere_mass(model, sbh.scaled_mge(par), r)
    mbh, abh = escape._plummer_pars_of(model, bh)
    m_bh = mbh * r ** 3 / (r ** 2 + abh ** 2) ** 1.5
    m_dh = nfw_mass(model, nfw, r) if nfw is not None else np.zeros_like(r)
    tot = m_st + m_sb + m_bh + m_dh
    # cross-check: the sBH MGE is (nearly) round, so it must equal the textbook spherical-Gaussian
    # enclosed mass  M[erf(u) - 2u exp(-u^2)/sqrt(pi)], u = r/(sqrt2 sigma).
    # NB profiles._gaussian_enclosed uses sqrt(2/pi) u instead of 2/sqrt(pi) u (factor sqrt2 too
    # small in the subtracted term), so it is NOT used here -- see the report.
    lum, sg = profiles._mge_light_table(model, sbh.scaled_mge(par).data)
    u = r[:, None] / (np.sqrt(2) * sg)
    ref_sb = (lum * (erf(u) - 2 * u * np.exp(-u ** 2) / np.sqrt(np.pi))).sum(1)
    assert np.allclose(m_sb, ref_sb, rtol=2e-3), (m_sb / ref_sb)
    print(f"stars total {ml * m_st_tot:.4g} Msun; sBH total {m_sb_tot:.4g}; IMBH {mbh:.4g}; "
          f"NFW M(<3000'') {m_dh[-1]:.3g}")
    desc = np.array([
        "r2_mass.npz -- enclosed 3D (spherical-shell) MASS M(<r) in Msun vs 3D radius r. " + DESC_COMMON,
        "r_arcsec [n]: log grid 0.05..3000 arcsec; r_pc [n] = r_arcsec * 0.026635 pc/arcsec.",
        "M_stars [n]: ml x deprojected stellar MGE (this model's viewing angles, triaxial), EXACT mass inside a sphere (not sphericalised).",
        "M_sbh [n]: stellar-BH (dark-remnant) MGE, mscale/rscale applied, mass inside a sphere (q=1).",
        "M_imbh [n]: Plummer, M r^3/(r^2+a^2)^1.5, a = 0.01 arcsec.",
        "M_halo [n]: NFW (c=5, f=1e-6 of M*), negligible (see halo_frac_max); kept for completeness.",
        "M_total [n] = sum of the four.",
        "scalars: ml, m_imbh (Msun), a_imbh (arcsec), mscale_sbh, rscale_sbh (parset values, physical), m_stars_tot, m_sbh_tot (Msun), halo_frac_max = max(M_halo/M_total).",
    ])
    np.savez(f"{OUT}/r2_mass.npz", desc=desc, r_arcsec=r, r_pc=r * PC_PER_ARCSEC,
             M_stars=m_st, M_sbh=m_sb, M_imbh=m_bh, M_halo=m_dh, M_total=tot,
             ml=ml, m_imbh=mbh, a_imbh=abh, mscale_sbh=float(par["mscale-sbh"]),
             rscale_sbh=float(par["rscale-sbh"]), m_stars_tot=ml * m_st_tot, m_sbh_tot=m_sb_tot,
             halo_frac_max=float(np.max(m_dh / tot)))

    # ---- r3: escape velocity --------------------------------------------------
    psi_st = ml * escape.psi_stars(model, r)
    psi_sb = escape.psi_sbh_mge(model, sbh, r)
    psi_bh = escape.psi_bh(model, r)
    psi_dh = escape.psi_nfw(model, nfw, r) if nfw is not None else np.zeros_like(r)
    tot_psi = psi_st + psi_sb + psi_bh + psi_dh
    chk = escape.v_esc_at(model, r[::40])
    assert np.allclose(chk, np.sqrt(2 * tot_psi[::40]), rtol=1e-9)
    from astropy.table import Table
    fs = Table.read(f"{GRID}/escape_restart/fast_stars.ecsv")
    d = {k: np.asarray(fs[k], float) for k in fs.colnames if k != "label"}
    v3, e3 = escape.fast_star_speeds({"v2d": d["v2d"], "v2d_err": d["v2d_err"], "vlos": d["vlos"], "vlos_err": d["vlos_err"]})
    desc = np.array([
        "r3_escape.npz -- escape speed v_esc(r) = sqrt(2 psi), psi = -Phi (zero at infinity, no tide), in km/s vs 3D radius. " + DESC_COMMON,
        "Same potential as the escape constraint (dynamite_analysis.escape.psi_*): stellar MGE axis-averaged over the 3 principal axes (sub-percent for this near-axisymmetric model).",
        "r_arcsec [n], r_pc [n]; vesc_stars (ml x MGE), vesc_sbh (dark-remnant MGE), vesc_imbh (Plummer a=0.01''), vesc_halo (NFW), vesc_total = sqrt(2 sum psi) [km/s each, [n]].",
        "psi_* [n]: the corresponding potentials in (km/s)^2 (components add; v_esc components do NOT).",
        "Fast stars (escape_restart/fast_stars.ecsv; Haeberle+24 PMs at 5.43 kpc, PRELIMINARY NIRSpec RVs Goold+ in prep): fs_label, fs_r_proj_arcsec (projected radius from AvdM10 centre; LOWER LIMIT on 3D r), fs_dx/fs_dy (East/North offset arcsec),",
        "fs_v2d, fs_v2d_err (plane-of-sky speed, LOWER LIMIT on 3D speed), fs_vlos, fs_vlos_err (LOS rel. to systemic, NaN if not measured), fs_v3d, fs_v3d_err (= sqrt(v2d^2+vlos^2) where vlos exists, else = v2d; still a lower limit in r).",
        "Both coordinates are lower limits: a star plots to the right of/above its true (r, v) point only in r; v is a lower limit, so the arrows point to larger r and larger v.",
    ])
    np.savez(f"{OUT}/r3_escape.npz", desc=desc, r_arcsec=r, r_pc=r * PC_PER_ARCSEC,
             vesc_stars=np.sqrt(2 * psi_st), vesc_sbh=np.sqrt(2 * psi_sb), vesc_imbh=np.sqrt(2 * psi_bh),
             vesc_halo=np.sqrt(2 * psi_dh), vesc_total=np.sqrt(2 * tot_psi),
             psi_stars=psi_st, psi_sbh=psi_sb, psi_imbh=psi_bh, psi_halo=psi_dh,
             fs_label=np.array(list(fs["label"])), fs_r_proj_arcsec=d["r_arcsec"], fs_dx=d["dx_arcsec"], fs_dy=d["dy_arcsec"],
             fs_v2d=d["v2d"], fs_v2d_err=d["v2d_err"], fs_vlos=d["vlos"], fs_vlos_err=d["vlos_err"], fs_v3d=v3, fs_v3d_err=e3)
    for rr in (0.3, 1, 3, 20):
        j = np.argmin(abs(r - rr))
        print(f"r={r[j]:.2f}'' M_tot={tot[j]:.4g} (stars {m_st[j]:.3g}, sBH {m_sb[j]:.3g}, IMBH {m_bh[j]:.3g}) vesc={np.sqrt(2*tot_psi[j]):.1f}")


if __name__ == "__main__":
    main()
