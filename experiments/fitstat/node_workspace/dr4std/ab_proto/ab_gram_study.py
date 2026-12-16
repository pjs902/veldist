#!/usr/bin/env python3
"""In-memory component-Gram factorial A/B study for P1 (Weighting), P2 (Regularization), P3 (Mass).

Builds raw un-normalized symmetric float64 Gram matrices ONCE in RAM per model (using dynamite-v2's
exact C-accelerated NormalEquationAccumulator + _feed_kin_chunks), then solves all 22 isolated and
interaction A/B variants via AdmmNonNegSolver with zero repeated disk reads, and scores ALL 22
weight vectors in ONE fast ab_scorecard.py pass.

Run on astro-node-11 (1,290 GB RAM; ~60 GB peak RSS per model).
Never touches $W/dynamite-turbo, $W/dr4std/grid/, or $W/dr4std/grid_v2/.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.linalg import blas
from scipy.special import ndtr

W_ROOT = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
sys.path.insert(0, str(W_ROOT / "dynamite-v2"))
sys.path.insert(0, str(W_ROOT / "dr4std/ab_proto"))

import dynamite as dyn  # noqa: E402
from dynamite import _fast_orblib as fo  # noqa: E402
from dynamite.weight_solvers import (  # noqa: E402
    AdmmNonNegSolver,
    NormalEquationAccumulator,
    _feed_kin_chunks,
)
from ab_scorecard import LVM_SHOT_SIG1, score_weight_vectors  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Per-Aperture Smoothed kappa(R) for P1b & P1c (floor_fraction=0.05)
# ---------------------------------------------------------------------------
def _cell_gauss_1d(edges: np.ndarray, mu: float, sig: float) -> np.ndarray:
    g = np.diff(ndtr((edges - mu) / sig))
    return g / g.sum()


def _cell_bivar_gauss_2d(
    ex: np.ndarray, ey: np.ndarray, mux: float, muy: float, sx: float, sy: float, rho: float
) -> np.ndarray:
    gl_x = np.array([-0.7745966692414834, 0.0, 0.7745966692414834])
    gl_w = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
    vx = 0.5 * (ex[1:] - ex[:-1])[:, None] * gl_x[None, :] + 0.5 * (ex[1:] + ex[:-1])[:, None]
    vy = 0.5 * (ey[1:] - ey[:-1])[:, None] * gl_x[None, :] + 0.5 * (ey[1:] + ey[:-1])[:, None]
    dx = (vx - mux) / sx
    dy = (vy - muy) / sy
    omr2 = max(1.0 - rho * rho, 1e-6)
    q = (dx[:, :, None, None] ** 2 + dy[None, None, :, :] ** 2 - 2.0 * rho * dx[:, :, None, None] * dy[None, None, :, :]) / omr2
    dens = np.exp(-0.5 * q) / (2.0 * np.pi * sx * sy * np.sqrt(omr2))
    w2 = np.outer(gl_w, gl_w)
    hx = 0.5 * (ex[1:] - ex[:-1])
    hy = 0.5 * (ey[1:] - ey[:-1])
    mass = np.einsum("iajb,ab,i,j->ij", dens, w2, hx, hy)
    return mass / mass.sum()


def _smooth_kappa_vs_r(r: np.ndarray, kappa_raw: np.ndarray, n_knots: int = 8) -> np.ndarray:
    """Smooth monotone-ish radial curve kappa_tilde(R) via winsorized quantile bin medians."""
    ok = np.isfinite(kappa_raw) & (kappa_raw > 0)
    lo, hi = np.percentile(kappa_raw[ok], [5, 95])
    k_win = np.clip(np.where(ok, kappa_raw, np.nanmedian(kappa_raw[ok])), lo, hi)
    if len(r) < 30:
        # Few apertures (e.g. RVS): just use constant median
        return np.full_like(r, float(np.median(k_win)))
    n_bins = min(n_knots, max(3, len(r) // 12))
    qs = np.quantile(r, np.linspace(0.0, 1.0, n_bins + 1))
    rmed, kmed = [], []
    for i in range(n_bins):
        m = (r >= qs[i]) & (r <= qs[i + 1] + (1e-6 if i == n_bins - 1 else 0.0))
        if np.any(m):
            rmed.append(float(np.median(r[m])))
            kmed.append(float(np.median(k_win[m])))
    rmed = np.asarray(rmed)
    kmed = np.asarray(kmed)
    # Log-radius linear interpolation (clamped at endpoints)
    return np.interp(np.log10(np.maximum(r, 1.0)), np.log10(np.maximum(rmed, 1.0)), kmed)


def compute_per_aperture_kappa_2d(npz_path: Path, floor_frac: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (r_arcsec, kappa_smooth, err_modified) for a 2D PM dataset.

    If floor_frac is set (e.g. 0.05), raises per-aperture error floor to floor_frac * max(e)
    before computing I_diag and kappa_5d.
    """
    z = np.load(npz_path)
    h = np.asarray(z["PM_2dhist"], dtype=np.float64)
    e = np.asarray(z["PM_2dhist_sigma"], dtype=np.float64).copy()
    xbin = np.asarray(z["xbin"], dtype=np.float64)
    ybin = np.asarray(z["ybin"], dtype=np.float64)
    rbin = np.hypot(xbin, ybin)
    vxr = float(np.asarray(z["vxrange"]).ravel()[0])
    vyr = float(np.asarray(z["vyrange"]).ravel()[0])
    n_ap, kx, ky = h.shape
    ex = np.linspace(-vxr, vxr, kx + 1)
    ey = np.linspace(-vyr, vyr, ky + 1)
    cx = 0.5 * (ex[:-1] + ex[1:])
    cy = 0.5 * (ey[:-1] + ey[1:])
    dvx, dvy = float(ex[1] - ex[0]), float(ey[1] - ey[0])

    if floor_frac is not None:
        for a in range(n_ap):
            emax = float(np.max(e[a]))
            e[a] = np.maximum(e[a], floor_frac * emax)

    indptr = np.asarray(z["PM_star_indptr"], dtype=np.int64)
    cell = np.asarray(z["PM_star_cell"], dtype=np.int64)
    mass = np.asarray(z["PM_star_mass"], dtype=np.float32)
    ap_id = np.asarray(z["PM_star_aperture"], dtype=np.int64)
    h0_all = np.asarray(z["PM_lap_h0"], dtype=np.float64)
    counts = np.bincount(ap_id, minlength=n_ap)
    ap_ptr = np.zeros(n_ap + 1, dtype=np.int64)
    np.cumsum(counts, out=ap_ptr[1:])

    kappa = np.full(n_ap, np.nan)
    for a in range(n_ap):
        s = float(h[a].sum())
        hn = h[a] / s
        en = (e[a] / s).ravel()
        w = np.maximum(hn, 0.0)
        mux = float(np.sum(w.sum(axis=1) * cx))
        muy = float(np.sum(w.sum(axis=0) * cy))
        vx = float(np.sum(w.sum(axis=1) * (cx - mux) ** 2)) - dvx**2 / 12.0
        vy = float(np.sum(w.sum(axis=0) * (cy - muy) ** 2)) - dvy**2 / 12.0
        sx = float(np.sqrt(max(vx, (0.25 * dvx) ** 2)))
        sy = float(np.sqrt(max(vy, (0.25 * dvy) ** 2)))
        cov = float(np.sum(w * np.outer(cx - mux, cy - muy)))
        rho = float(np.clip(cov / (sx * sy), -0.6, 0.6))

        eps = [1e-3 * sx, 1e-3 * sy, 1e-3 * sx, 1e-3 * sy, 1e-3]
        p0 = [mux, muy, sx, sy, rho]
        cols = []
        for k, de in enumerate(eps):
            pp, pm = list(p0), list(p0)
            pp[k] += de
            pm[k] -= de
            cols.append(((_cell_bivar_gauss_2d(ex, ey, *pp) - _cell_bivar_gauss_2d(ex, ey, *pm)) / (2.0 * de)).ravel())
        J = np.column_stack(cols)
        inv_e2 = np.where(en > 0, 1.0 / (en**2), 0.0)
        I_d = J.T @ (inv_e2[:, None] * J)

        s0, s1 = int(ap_ptr[a]), int(ap_ptr[a + 1])
        i0, i1 = int(indptr[s0]), int(indptr[s1])
        sub_ptr = indptr[s0 : s1 + 1] - i0
        sub_cell = cell[i0:i1]
        sub_mass = mass[i0:i1].astype(np.float64)
        starts = sub_ptr[:-1]
        h0f = h0_all[a].ravel()
        h0f = h0f / h0f.sum()
        p0_s = np.add.reduceat(sub_mass * h0f[sub_cell], starts)
        MJ = np.column_stack([np.add.reduceat(sub_mass * J[sub_cell, k], starts) for k in range(5)])
        ok = p0_s > 1e-12
        W_s = MJ[ok] / p0_s[ok, None]
        I_e = W_s.T @ W_s
        try:
            eigs = np.real(np.linalg.eigvals(np.linalg.solve(I_e, I_d)))
            kappa[a] = float(np.mean(np.maximum(eigs, 1e-12)))
        except np.linalg.LinAlgError:
            pass

    k_smooth = _smooth_kappa_vs_r(rbin, kappa, n_knots=8 if n_ap > 200 else 4)
    return rbin, k_smooth, e


# ---------------------------------------------------------------------------
# 2. Exact Spherical Isotropic Eddington Differential Energy Prior M_Edd(E)
# ---------------------------------------------------------------------------
def compute_eddington_shell_prior(cfg, model, orblib, nE: int) -> np.ndarray:
    """Compute spherical isotropic Eddington differential energy mass M_Edd(iE) over the nE orbit shells."""
    # Evaluate sphericalized luminous density rho(r) and total potential Phi(r) on a fine log grid
    stars = cfg.system.get_unique_triaxial_visible_component()
    mge_lum = stars.mge_lum
    ml = float(model.parset["ml"])
    dist_pc = float(cfg.system.distMPc) * 1.0e6
    arcsec_to_pc = dist_pc * np.pi / (180.0 * 3600.0)
    G_pc = 4.30091e-3  # pc (km/s)^2 / Msun

    # Luminous MGE Gaussians (sphericalized sigma_3d = sigma_k * sqrt(q_k))
    I_k = np.asarray(mge_lum.data["I"], dtype=np.float64)
    s_k = np.asarray(mge_lum.data["sigma"], dtype=np.float64) * arcsec_to_pc
    q_k = np.asarray(mge_lum.data["q"], dtype=np.float64)
    # Total luminosity per Gaussian: L_k = 2 * pi * I_k * sigma_k^2 * q_k
    L_k = 2.0 * np.pi * I_k * (s_k**2) * q_k
    s3_k = s_k * np.sqrt(q_k)  # sphericalized 3D dispersion
    L_tot = float(L_k.sum())
    w_lum = L_k / L_tot  # unit-mass luminous weights

    # Total mass MGE (stars * ml + sBH + BH Plummer)
    M_star_k = L_k * ml
    m_bh = float(model.parset["m-bh"])
    a_bh = 0.01 * arcsec_to_pc

    # sBH MGE if present
    sbh_comps = [c for c in cfg.system.cmp_list if type(c).__name__ == "StellarBlackHolesMGE"]
    M_sbh_k, s3_sbh_k = np.array([]), np.array([])
    if sbh_comps:
        sbh = sbh_comps[0]
        mscale = float(model.parset["mscale-sbh"])
        rscale = float(model.parset["rscale-sbh"])
        sbh_d = sbh.mge_pot.data
        s_s = np.asarray(sbh_d["sigma"], dtype=np.float64) * arcsec_to_pc * rscale
        q_s = np.asarray(sbh_d["q"], dtype=np.float64)
        I_s = np.asarray(sbh_d["I"], dtype=np.float64) * mscale
        M_sbh_k = 2.0 * np.pi * I_s * (s_s**2) * q_s
        s3_sbh_k = s_s * np.sqrt(q_s)

    M_pot_k = np.concatenate([M_star_k, M_sbh_k])
    s_pot_k = np.concatenate([s3_k, s3_sbh_k])

    from scipy.special import erf

    def rho_lum(r: np.ndarray) -> np.ndarray:
        r2 = r[:, None] ** 2
        return np.sum(w_lum[None, :] / ((2.0 * np.pi) ** 1.5 * s3_k[None, :] ** 3) * np.exp(-0.5 * r2 / (s3_k[None, :] ** 2)), axis=1)

    def psi_tot(r: np.ndarray) -> np.ndarray:
        # Relative potential Psi(r) = -Phi(r) > 0, with Psi(inf) = 0
        x = r[:, None] / (np.sqrt(2.0) * s_pot_k[None, :])
        psi_g = np.sum(G_pc * M_pot_k[None, :] * erf(x) / r[:, None], axis=1)
        psi_bh = G_pc * m_bh / np.sqrt(r**2 + a_bh**2)
        return psi_g + psi_bh

    # Fine radial grid covering 0.05" to 2e5"
    r_grid = np.geomspace(0.05 * arcsec_to_pc, 2.0e5 * arcsec_to_pc, 1200)
    psi_g = psi_tot(r_grid)  # strictly decreasing with r
    rho_g = rho_lum(r_grid)
    # Sort by increasing Psi (decreasing r)
    psi_inc = psi_g[::-1]
    rho_inc = rho_g[::-1]

    # Smooth log-derivative d^2 rho / d Psi^2 via finite differences in Psi
    drho_dpsi = np.gradient(rho_inc, psi_inc)
    d2rho_dpsi2 = np.gradient(drho_dpsi, psi_inc)

    # Orbit shell circular-radius boundaries (logrmin..logrmax)
    lmin = float(cfg.settings.orblib_settings["logrmin"])
    lmax = float(cfg.settings.orblib_settings["logrmax"])
    r_edges = np.geomspace(10.0**lmin, 10.0**lmax, nE + 1) * arcsec_to_pc
    r_cent = np.sqrt(r_edges[:-1] * r_edges[1:])
    # Effective binding energy E_c(r_c) = Psi(r_c) - 0.5 * v_c(r_c)^2
    # Approximate with Psi(r_c) - 0.5 * r_c * |dPsi/dr|
    def e_circ(r_arr: np.ndarray) -> np.ndarray:
        eps_r = 1e-4 * r_arr
        dpsi_dr = (psi_tot(r_arr + eps_r) - psi_tot(r_arr - eps_r)) / (2.0 * eps_r)
        return psi_tot(r_arr) + 0.5 * r_arr * dpsi_dr  # since dpsi_dr < 0

    E_edges = e_circ(r_edges)  # decreasing with iE
    E_cent = e_circ(r_cent)

    # Evaluate Eddington f(E) and density of states g(E) at E_cent
    m_shell = np.zeros(nE, dtype=np.float64)
    for i in range(nE):
        Ec = float(E_cent[i])
        # f(E) = 1/(sqrt(8)*pi^2) * int_0^E (d^2rho/dPsi^2) / sqrt(E - Psi) dPsi
        msk = psi_inc < Ec
        if np.sum(msk) < 5:
            m_shell[i] = 1e-7
            continue
        p_sub = psi_inc[msk]
        d2_sub = d2rho_dpsi2[msk]
        # Integrable square-root singularity handled via u = sqrt(Ec - Psi) -> dPsi = -2 u du
        u = np.sqrt(np.maximum(Ec - p_sub, 0.0))
        # Integrate -2 * d2_sub du from u_max to 0 = +2 * int_0^{u_max} d2_sub du
        _trapz = getattr(np, "trapezoid", np.trapz)
        fE = float(_trapz(2.0 * d2_sub[::-1], u[::-1])) / (np.sqrt(8.0) * np.pi**2)
        fE = max(fE, 0.0)
        # Density of states g(E) = 16 pi^2 int_0^{r_max(E)} r^2 sqrt(2 (Psi(r) - E)) dr
        rm = psi_g > Ec
        if np.sum(rm) < 3:
            gE = 0.0
        else:
            r_sub = r_grid[rm]
            gE = float(16.0 * np.pi**2 * _trapz(r_sub**2 * np.sqrt(2.0 * np.maximum(psi_g[rm] - Ec, 0.0)), r_sub))
        dE = abs(float(E_edges[i] - E_edges[i + 1]))
        m_shell[i] = max(fE * gE * dE, 1e-7)

    # Normalize and apply soft floor (1e-5 per shell) so core bound orbits aren't crushed
    m_shell = m_shell / m_shell.sum()
    m_shell = np.maximum(m_shell, 1e-5)
    m_shell = m_shell / m_shell.sum()
    return m_shell


def build_shell_prior_weights(nE: int, nI2: int, nI3: int, shell_mass: np.ndarray) -> np.ndarray:
    """Map shell masses (len nE) onto all 3 * nE * nI2 * nI3 orbit columns (interlaced +/-L tubes + box)."""
    n_ang = nI2 * nI3
    w_per_orb_shell = shell_mass / (3.0 * n_ang)  # (nE,)
    # Tubes: 2 * nE * n_ang (even = +L, odd = -L), C-order (iE, iI2, iI3)
    w_tube = np.repeat(w_per_orb_shell, 2 * n_ang)
    w_box = np.repeat(w_per_orb_shell, n_ang)
    return np.concatenate([w_tube, w_box])


def add_intrashell_laplacian(G: np.ndarray, nE: int, nI2: int, nI3: int, shell_mass: np.ndarray, lam_lap: float) -> None:
    """Add intra-shell (I2, I3) 2D graph-Laplacian penalty IN PLACE to upper triangle of G.

    Within each (iE, block in {+L tube, -L tube, box}), adds:
        (lam_lap / w_prior_shell[iE]) * sum_{(u,v) 4-neighbors} (w_u - w_v)^2
    Zero radial bias (L @ 1 = 0 within every shell & block!).
    """
    n_ang = nI2 * nI3
    n_tube_total = 2 * nE * n_ang
    w_per_orb_shell = shell_mass / (3.0 * n_ang)

    # Precompute 4-neighbor pairs (u < v) on (nI2, nI3) grid
    edges_u, edges_v = [], []
    for i2 in range(nI2):
        for i3 in range(nI3):
            u = i2 * nI3 + i3
            if i2 + 1 < nI2:
                edges_u.append(u)
                edges_v.append((i2 + 1) * nI3 + i3)
            if i3 + 1 < nI3:
                edges_u.append(u)
                edges_v.append(i2 * nI3 + (i3 + 1))
    eu = np.asarray(edges_u, dtype=np.int64)
    ev = np.asarray(edges_v, dtype=np.int64)

    for iE in range(nE):
        scale = float(lam_lap / w_per_orb_shell[iE])
        base_tube = 2 * iE * n_ang
        # +L tubes (even offsets) and -L tubes (odd offsets)
        for parity in (0, 1):
            iu = base_tube + 2 * eu + parity
            iv = base_tube + 2 * ev + parity
            np.add.at(G, (iu, iu), scale)
            np.add.at(G, (iv, iv), scale)
            np.add.at(G, (iu, iv), -scale)  # iu < iv -> upper triangle!
        # Box orbits
        base_box = n_tube_total + iE * n_ang
        iu = base_box + eu
        iv = base_box + ev
        np.add.at(G, (iu, iu), scale)
        np.add.at(G, (iv, iv), scale)
        np.add.at(G, (iu, iv), -scale)


# ---------------------------------------------------------------------------
# 3. Component-Gram Builder & Exact ADMM Solver Wrapper
# ---------------------------------------------------------------------------
def build_component_cache(cfg, model, orblib, ws, input_dir: Path, ncorr_json: Path) -> dict:
    """Build raw un-normalized symmetric float64 Gram matrices ONCE in RAM for one model."""
    t0 = time.perf_counter()
    stars = cfg.system.get_unique_triaxial_visible_component()
    ws.settings["dataset_weights"] = None
    ws.dataset_weights = {}

    # Read 3D intrinsic mass density & set 0
    orblib.read_vel_histograms(kin_sets=[0], skip_density=False, dtype=np.float32)
    n_orbs = int(orblib.intrinsic_masses.shape[0])
    n_r = int(cfg.settings.orblib_settings["quad_nr"])
    n_th = int(cfg.settings.orblib_settings["quad_nth"])
    n_ph = int(cfg.settings.orblib_settings["quad_nph"])
    n_ang = n_th * n_ph

    dens_4d = np.asarray(orblib.intrinsic_masses, dtype=np.float64).reshape(n_orbs, n_r, n_th, n_ph)
    mge_3d = np.asarray(ws.intrinsic_masses, dtype=np.float64).reshape(n_r, n_th, n_ph)
    # Match exact k0 cutoff from ws (intrinsic_core_r_arcsec = 15.0)
    # Check ws's exact shell_plus_outer_polar k0 via radial grid
    sh_r_hi = np.geomspace(
        10.0 ** float(cfg.settings.orblib_settings["logrmin"]),
        10.0 ** float(cfg.settings.orblib_settings["logrmax"]),
        n_r,
    )
    k0 = int(np.searchsorted(sh_r_hi, float(ws.settings.get("intrinsic_core_r_arcsec", 15.0))))
    # Store raw UNWEIGHTED mass matrices so we can apply ANY (shell, polar, lum, sb) rel_err in 2s!
    A_sh_raw = dens_4d.sum(axis=(2, 3)).T.copy()  # (n_r, n_orbs)
    b_sh_raw = mge_3d.sum(axis=(1, 2)).copy()  # (n_r,)
    A_pol_raw = dens_4d[:, k0:, :, :].reshape(n_orbs, -1).T.copy()  # ((n_r-k0)*n_ang, n_orbs)
    b_pol_raw = mge_3d[k0:, :, :].ravel().copy()

    # Precompute smooth per-aperture kappa(R) for P1b and P1c (floor_fraction=0.05)
    print("[cache] Computing exact P1b & P1c per-aperture kappa(R)...", flush=True)
    nc_data = json.loads(ncorr_json.read_text())
    r_hst, k_hst_p1b = _smooth_from_json(nc_data["hst_pm"], n_knots=8)
    r_gaia, k_gaia_p1b = _smooth_from_json(nc_data["gaia_pm"], n_knots=4)
    kappa_ref_p1b = float(np.median(k_hst_p1b))  # ~31.4

    _, k_hst_p1c, err_hst_f05 = compute_per_aperture_kappa_2d(input_dir / "hst_veldist_pm_2dhist.npz", floor_frac=0.05)
    _, k_gaia_p1c, err_gaia_f05 = compute_per_aperture_kappa_2d(input_dir / "gaia_veldist_pm_2dhist.npz", floor_frac=0.05)
    kappa_ref_p1c = float(np.median(k_hst_p1c))
    print(
        f"[cache] kappa_ref: P1b={kappa_ref_p1b:.2f} (Gaia {k_gaia_p1b.min():.1f}-{k_gaia_p1b.max():.1f}) | "
        f"P1c(f05)={kappa_ref_p1c:.2f} (Gaia {k_gaia_p1c.min():.1f}-{k_gaia_p1c.max():.1f})",
        flush=True,
    )

    # LVM calibrated error ratio (col 0 = v; col 1 = sigma w/ dsig=100)
    lvm_tbl = Table.read(input_dir / "lvm_kins.ecsv")
    lvm_nstars = np.asarray(lvm_tbl["Nstars"], dtype=np.float64)
    lvm_dv_raw = np.asarray(lvm_tbl["dv"], dtype=np.float64)
    lvm_dv_cal = np.sqrt(lvm_dv_raw**2 + (LVM_SHOT_SIG1**2) / np.maximum(lvm_nstars, 1.0))

    # Accumulate raw Gram matrices per dataset & error mode
    obs_values = [k.get_observed_values_and_uncertainties(ws.settings) for k in stars.kinematic_data]
    n_ap_tot = sum(k.n_spatial_bins for k in stars.kinematic_data)
    A_sb_raw = np.zeros((n_ap_tot, n_orbs), dtype=np.float64)
    b_sb_raw = np.asarray(ws.projected_masses, dtype=np.float64).copy()

    grams: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    gap = int(cfg.settings.weight_solver_settings.get("gram_aperture_group", 128))
    idx_ap = 0

    for si, kins in enumerate(stars.kinematic_data):
        kname = kins.name
        n_ap = kins.n_spatial_bins
        prj_obs = b_sb_raw[idx_ap : idx_ap + n_ap]
        obs_full, err_full = obs_values[si]
        is_pm2d = isinstance(kins, dyn.kinematics.ProperMotions)
        t_ds = time.perf_counter()

        if kname == "hst_pm":
            # Build 3 HST Gram variants in ONE single streaming read!
            acc_base = NormalEquationAccumulator(n_orbs, dtype=np.float64, active_cols=True, syrk_dtype=np.float64)
            acc_p1b = NormalEquationAccumulator(n_orbs, dtype=np.float64, active_cols=True, syrk_dtype=np.float64)
            acc_p1c = NormalEquationAccumulator(n_orbs, dtype=np.float64, active_cols=True, syrk_dtype=np.float64)

            # Prepare per-aperture scale factors for P1b and P1c
            # Scale err by sqrt(kappa_smooth(R_a) / kappa_ref)
            scale_p1b = np.sqrt(k_hst_p1b / kappa_ref_p1b)  # (n_ap,)
            # For P1c, normalize err_hst_f05 identically to err_full (by per-aperture raw hist sum)
            z_h = np.load(input_dir / "hst_veldist_pm_2dhist.npz")
            h_sum = np.asarray(z_h["PM_2dhist"], dtype=np.float64).sum(axis=(1, 2))
            err_f05_norm = (err_hst_f05 / h_sum[:, None, None]).reshape(n_ap, -1)
            scale_p1c = np.sqrt(k_hst_p1c / kappa_ref_p1c)
            err_p1b_full = err_full * scale_p1b[:, None]
            err_p1c_full = err_f05_norm * scale_p1c[:, None]

            with getattr(orblib, "hold_decompressed", contextlib.nullcontext)():
                for g0 in range(0, n_ap, gap):
                    g1 = min(g0 + gap, n_ap)
                    orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                    ghist = orblib.vel_histograms[si]
                    A_sb_raw[idx_ap + g0 : idx_ap + g1] = np.asarray(np.sum(ghist.y, axis=(1, 2)), dtype=np.float64).T
                    obs_k, err_k_base, orb_k = ws._prepare_kinematic_block(
                        kins, ghist, (obs_full[g0:g1], err_full[g0:g1]), prj_obs[g0:g1], ap0=g0
                    )
                    src = orb_k.reshape(n_orbs, -1)
                    # Feed base
                    b_base = np.zeros_like(obs_k)
                    np.divide(obs_k, err_k_base, out=b_base, where=err_k_base != 0)
                    _feed_kin_chunks(ws, acc_base, src, err_k_base, b_base, 0, si=si)
                    # Feed P1b
                    err_k_p1b = np.ravel((err_p1b_full[g0:g1].T * prj_obs[g0:g1]).T)
                    b_p1b = np.zeros_like(obs_k)
                    np.divide(obs_k, err_k_p1b, out=b_p1b, where=err_k_p1b != 0)
                    _feed_kin_chunks(ws, acc_p1b, src, err_k_p1b, b_p1b, 0, si=si)
                    # Feed P1c
                    err_k_p1c = np.ravel((err_p1c_full[g0:g1].T * prj_obs[g0:g1]).T)
                    b_p1c = np.zeros_like(obs_k)
                    np.divide(obs_k, err_k_p1c, out=b_p1c, where=err_k_p1c != 0)
                    _feed_kin_chunks(ws, acc_p1c, src, err_k_p1c, b_p1c, 0, si=si)

                    orblib.vel_histograms[si] = None
                    del orb_k, src, ghist

            grams["hst_base"] = (acc_base.G, acc_base.v, float(acc_base.b_sq_sum))
            grams["hst_p1b"] = (acc_p1b.G, acc_p1b.v, float(acc_p1b.b_sq_sum))
            grams["hst_p1c"] = (acc_p1c.G, acc_p1c.v, float(acc_p1c.b_sq_sum))
            print(f"[cache] hst_pm (base+p1b+p1c) built in {time.perf_counter()-t_ds:.1f}s", flush=True)

        elif kname == "gaia_pm":
            orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32)
            ghist = orblib.vel_histograms[si]
            A_sb_raw[idx_ap : idx_ap + n_ap] = np.asarray(orblib.projected_masses[si], dtype=np.float64).T
            obs_k, err_k_base, orb_k = ws._prepare_kinematic_block(kins, ghist, (obs_full, err_full), prj_obs, ap0=0)
            src = orb_k.reshape(n_orbs, -1)

            z_g = np.load(input_dir / "gaia_veldist_pm_2dhist.npz")
            h_sum = np.asarray(z_g["PM_2dhist"], dtype=np.float64).sum(axis=(1, 2))
            err_f05_norm = (err_gaia_f05 / h_sum[:, None, None]).reshape(n_ap, -1)
            err_p1b_full = err_full * np.sqrt(k_gaia_p1b / kappa_ref_p1b)[:, None]
            err_p1c_full = err_f05_norm * np.sqrt(k_gaia_p1c / kappa_ref_p1c)[:, None]

            for tag, e_arr in [
                ("gaia_base", err_k_base),
                ("gaia_p1b", np.ravel((err_p1b_full.T * prj_obs).T)),
                ("gaia_p1c", np.ravel((err_p1c_full.T * prj_obs).T)),
            ]:
                acc = NormalEquationAccumulator(n_orbs, dtype=np.float64, active_cols=True, syrk_dtype=np.float64)
                bv = np.zeros_like(obs_k)
                np.divide(obs_k, e_arr, out=bv, where=e_arr != 0)
                _feed_kin_chunks(ws, acc, src, e_arr, bv, 0, si=si)
                grams[tag] = (acc.G, acc.v, float(acc.b_sq_sum))
            orblib.vel_histograms[si] = None
            del orb_k, src, ghist
            print(f"[cache] gaia_pm (base+p1b+p1c) built in {time.perf_counter()-t_ds:.1f}s", flush=True)

        else:
            if si > 0:
                orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32)
            ghist = orblib.vel_histograms[si]
            A_sb_raw[idx_ap : idx_ap + n_ap] = np.asarray(orblib.projected_masses[si], dtype=np.float64).T
            obs_k, err_k_base, orb_k = ws._prepare_kinematic_block(kins, ghist, (obs_full, err_full), prj_obs, ap0=0)
            src = orb_k.reshape(n_orbs, -1)

            acc = NormalEquationAccumulator(n_orbs, dtype=np.float64, active_cols=True, syrk_dtype=np.float64)
            bv = np.zeros_like(obs_k)
            np.divide(obs_k, err_k_base, out=bv, where=err_k_base != 0)
            _feed_kin_chunks(ws, acc, src, err_k_base, bv, 0, si=si)
            grams[f"{kname}_base"] = (acc.G, acc.v, float(acc.b_sq_sum))

            if kname == "lvm":
                # Also build shot-noise-calibrated LVM Gram
                err_lvm_cal_full = err_full.copy()
                err_lvm_cal_full[:, 0] = lvm_dv_cal
                err_k_cal = np.ravel((err_lvm_cal_full.T * prj_obs).T)
                acc_c = NormalEquationAccumulator(n_orbs, dtype=np.float64, active_cols=True, syrk_dtype=np.float64)
                bvc = np.zeros_like(obs_k)
                np.divide(obs_k, err_k_cal, out=bvc, where=err_k_cal != 0)
                _feed_kin_chunks(ws, acc_c, src, err_k_cal, bvc, 0, si=si)
                grams["lvm_cal"] = (acc_c.G, acc_c.v, float(acc_c.b_sq_sum))

            if si > 0:
                orblib.vel_histograms[si] = None
            del orb_k, src
            print(f"[cache] {kname} built in {time.perf_counter()-t_ds:.1f}s", flush=True)

        idx_ap += n_ap

    print(f"[cache] ALL components built in {(time.perf_counter()-t0)/60.0:.2f} min", flush=True)
    return {
        "n_orbs": n_orbs,
        "k0": k0,
        "n_ang": n_ang,
        "A_sh_raw": A_sh_raw,
        "b_sh_raw": b_sh_raw,
        "A_pol_raw": A_pol_raw,
        "b_pol_raw": b_pol_raw,
        "A_sb_raw": A_sb_raw,
        "b_sb_raw": b_sb_raw,
        "grams": grams,
        "kappa_ref_p1b": kappa_ref_p1b,
        "kappa_ref_p1c": kappa_ref_p1c,
    }


def _smooth_from_json(entry: dict, n_knots: int) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(entry["per_ap_r_arcsec"], dtype=np.float64)
    k = np.asarray(entry["per_ap_kappa_5d"], dtype=np.float64)
    return r, _smooth_kappa_vs_r(r, k, n_knots=n_knots)


def _add_mass_rows_to_gram(
    G: np.ndarray,
    v: np.ndarray,
    cache: dict,
    shell_rel: float,
    polar_floor: float,
    lum_rel: float,
    sb_rel: float,
) -> float:
    """Add shell_plus_outer_polar + projected SB rows into upper triangle of G and v; return max(|b|)."""
    # 1. 40 radial shells
    b_sh = cache["b_sh_raw"]
    e_sh = np.where(b_sh < 1.0e-6, 0.02 * b_sh, shell_rel * b_sh)
    e_sh = np.where(e_sh > 0, e_sh, 1.0)
    A_s = cache["A_sh_raw"] / e_sh[:, None]
    b_s = b_sh / e_sh
    blas.dsyrk(1.0, A_s, beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
    v += A_s.T @ b_s

    # 2. Outer polar 3D cells (k0..39)
    b_pol = cache["b_pol_raw"]
    k0 = cache["k0"]
    n_ang = cache["n_ang"]
    floor_vec = np.repeat(polar_floor * b_sh[k0:] / n_ang, n_ang)
    e_pol = np.hypot(lum_rel * b_pol, floor_vec)
    e_pol = np.where(e_pol > 0, e_pol, 1.0)
    A_p = cache["A_pol_raw"] / e_pol[:, None]
    b_p = b_pol / e_pol
    blas.dsyrk(1.0, A_p, beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
    v += A_p.T @ b_p

    # 3. 2D Projected SB (1,766 apertures)
    b_sb = cache["b_sb_raw"]
    e_sb = np.where(b_sb > 0, sb_rel * b_sb, 1.0)
    A_b = cache["A_sb_raw"] / e_sb[:, None]
    b_b = b_sb / e_sb
    blas.dsyrk(1.0, A_b, beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
    v += A_b.T @ b_b

    return float(max(np.max(np.abs(b_s)), np.max(np.abs(b_p)), np.max(np.abs(b_b))))


def solve_variant(
    cache: dict,
    spec: dict,
    w_prior_rad: np.ndarray,
    w_prior_edd: np.ndarray,
    m_shell_edd: np.ndarray,
    nE: int,
    nI2: int,
    nI3: int,
) -> tuple[np.ndarray, dict]:
    """Assemble G_tot + v_tot for one variant spec and solve via exact AdmmNonNegSolver."""
    t0 = time.perf_counter()
    n_orbs = cache["n_orbs"]
    G = np.zeros((n_orbs, n_orbs), dtype=np.float64, order="F")
    v = np.zeros(n_orbs, dtype=np.float64)

    # 1. Sum weighted kinematic Grams (upper triangle only, column-strip blockwise to avoid 16 GB temp!)
    grams = cache["grams"]
    blk_add = 2048
    for gkey, w_d in spec["kin_weights"].items():
        if w_d <= 0.0:
            continue
        Gd, vd, _ = grams[gkey]
        wf = float(w_d)
        for j0 in range(0, n_orbs, blk_add):
            j1 = min(j0 + blk_add, n_orbs)
            G[:j1, j0:j1] += wf * Gd[:j1, j0:j1]
        v += wf * vd

    # 2. Add mass constraints (P3)
    m_cfg = spec["mass"]
    b_max = _add_mass_rows_to_gram(
        G,
        v,
        cache,
        shell_rel=m_cfg["shell"],
        polar_floor=m_cfg["polar"],
        lum_rel=m_cfg["lum"],
        sb_rel=m_cfg["sb"],
    )
    # Match DYNAMITE's b_max convention (safe positive scale, ADMM is invariant to b_max up to float64 scaling)
    b_max = max(b_max, 100.0)

    # 3. Add regularization (P2) in raw-G space BEFORE column normalization!
    reg = spec["reg"]
    rmode = reg["mode"]
    if rmode == "uniform_w":
        # Match DYNAMITE's _apply_uniform_w_ridge: cap at 10 * col_norm^2
        d_raw = np.maximum(np.diag(G), 1e-30)
        add_diag = np.minimum(float(reg["mu"]), 10.0 * d_raw)
        G.flat[:: n_orbs + 1] += add_diag
    elif rmode == "pearson_kl_rad":
        add_diag = float(reg["lam"]) / w_prior_rad
        G.flat[:: n_orbs + 1] += add_diag
    elif rmode == "pearson_kl_edd":
        add_diag = float(reg["lam"]) / w_prior_edd
        G.flat[:: n_orbs + 1] += add_diag
    elif rmode == "shell_laplacian":
        add_diag = float(reg.get("lam0", 20.0)) / w_prior_edd
        G.flat[:: n_orbs + 1] += add_diag
        add_intrashell_laplacian(G, nE, nI2, nI3, m_shell_edd, float(reg["lam"]))
    else:
        raise ValueError(f"Unknown reg mode: {rmode}")

    # 4. Column-normalize P (mirror upper -> lower in blocks to keep RAM bounded)
    col_norm = np.sqrt(np.maximum(np.diag(G), 0.0))
    col_norm[col_norm == 0.0] = 1.0
    inv_cn = 1.0 / col_norm
    # Mirror upper triangle to lower triangle and normalize in place
    blk = 4096
    for j0 in range(0, n_orbs, blk):
        j1 = min(j0 + blk, n_orbs)
        # Scale rows j0:j1 in upper triangle
        G[j0:j1, j0:] *= inv_cn[j0:j1, None] * inv_cn[None, j0:]
        # Symmetrize diagonal block
        sub = G[j0:j1, j0:j1]
        il = np.tril_indices(j1 - j0, k=-1)
        sub[il] = sub.T[il]
        # Copy upper block to lower transpose
        if j1 < n_orbs:
            G[j1:, j0:j1] = G[j0:j1, j1:].T
    q = -v * (inv_cn / b_max)

    t_asm = time.perf_counter() - t0
    t_s = time.perf_counter()
    solver = AdmmNonNegSolver(
        G,
        q,
        eq_coeff=b_max * inv_cn,
        eq_rhs=1.0,
        rho=float(spec.get("rho", 0.3)),
        alpha=1.8,
        max_iters=int(spec.get("max_iters", 4000)),
        tol=float(spec.get("tol", 1.0e-7)),
        factor_in_place=True,
        precision="float64",
    )
    w = solver.beta * b_max * inv_cn
    t_solve = time.perf_counter() - t_s
    meta = {
        "name": spec["name"],
        "admm_status": str(solver.status),
        "admm_success": bool(solver.success),
        "admm_iters": int(solver.iterations),
        "asm_s": round(t_asm, 2),
        "solve_s": round(t_solve, 2),
        "sum_w": float(w.sum()),
    }
    print(
        f"  [{spec['name']:24s}] status={meta['admm_status']:8s} iters={meta['admm_iters']:4d} "
        f"asm={meta['asm_s']:5.1f}s solve={meta['solve_s']:6.1f}s nnz={(w>1e-12).sum():5d}",
        flush=True,
    )
    return w, meta


def build_variant_suite(kappa_ref_p1b: float, kappa_ref_p1c: float) -> list[dict]:
    """22-variant isolated + interaction factorial A/B suite."""
    m_ctrl = {"shell": 0.004, "polar": 0.020, "lum": 0.010, "sb": 0.020}
    m_p3a = {"shell": 0.002, "polar": 0.006, "lum": 0.005, "sb": 0.006}
    m_p3b = {"shell": 0.001, "polar": 0.004, "lum": 0.003, "sb": 0.004}
    m_pol = {"shell": 0.004, "polar": 0.006, "lum": 0.010, "sb": 0.020}

    w_pareto = {"hst_base": 1.0, "gaia_base": 4.0, "veldist_base": 8.0, "lvm_base": 8.0, "rvs_base": 8.0}
    w_unw = {"hst_base": 1.0, "gaia_base": 1.0, "veldist_base": 1.0, "lvm_base": 1.0, "rvs_base": 1.0}
    w_p1a_fix = {
        "hst_base": 1.0,
        "gaia_base": 2.08,
        "veldist_base": 4.98,
        "lvm_cal": 31.4,
        "rvs_base": 5.23,
    }
    w_p1a_nofix = {
        "hst_base": 1.0,
        "gaia_base": 2.08,
        "veldist_base": 4.98,
        "lvm_base": 31.4,
        "rvs_base": 5.23,
    }
    w_p1b = {
        "hst_p1b": 1.0,
        "gaia_p1b": 1.0,
        "veldist_base": kappa_ref_p1b / 6.30,
        "lvm_cal": kappa_ref_p1b,
        "rvs_base": kappa_ref_p1b / 6.00,
    }
    w_p1c = {
        "hst_p1c": 1.0,
        "gaia_p1c": 1.0,
        "veldist_base": kappa_ref_p1c / 6.30,
        "lvm_cal": kappa_ref_p1c,
        "rvs_base": kappa_ref_p1c / 6.00,
    }

    r_unif = {"mode": "uniform_w", "mu": 1.0e5}
    r_edd200 = {"mode": "pearson_kl_edd", "lam": 200.0}
    r_lap200 = {"mode": "shell_laplacian", "lam": 200.0, "lam0": 20.0}

    return [
        # Control
        {"name": "00_ctrl_pareto_unifw", "kin_weights": w_pareto, "mass": m_ctrl, "reg": r_unif, "max_iters": 4500},
        # Wave A: P2 Isolated
        {"name": "01_p2_pkl_rad_50", "kin_weights": w_pareto, "mass": m_ctrl, "reg": {"mode": "pearson_kl_rad", "lam": 50.0}},
        {"name": "02_p2_pkl_rad_200", "kin_weights": w_pareto, "mass": m_ctrl, "reg": {"mode": "pearson_kl_rad", "lam": 200.0}},
        {"name": "03_p2_pkl_rad_1000", "kin_weights": w_pareto, "mass": m_ctrl, "reg": {"mode": "pearson_kl_rad", "lam": 1000.0}},
        {"name": "04_p2_pkl_edd_50", "kin_weights": w_pareto, "mass": m_ctrl, "reg": {"mode": "pearson_kl_edd", "lam": 50.0}},
        {"name": "05_p2_pkl_edd_200", "kin_weights": w_pareto, "mass": m_ctrl, "reg": r_edd200},
        {"name": "06_p2_pkl_edd_1000", "kin_weights": w_pareto, "mass": m_ctrl, "reg": {"mode": "pearson_kl_edd", "lam": 1000.0}},
        {"name": "07_p2_lap_200", "kin_weights": w_pareto, "mass": m_ctrl, "reg": r_lap200},
        {"name": "08_p2_lap_1000", "kin_weights": w_pareto, "mass": m_ctrl, "reg": {"mode": "shell_laplacian", "lam": 1000.0, "lam0": 20.0}},
        # Wave B: P3 Isolated
        {"name": "09_p3_a_med", "kin_weights": w_pareto, "mass": m_p3a, "reg": r_edd200},
        {"name": "10_p3_b_tight", "kin_weights": w_pareto, "mass": m_p3b, "reg": r_edd200},
        {"name": "11_p3_polar_only", "kin_weights": w_pareto, "mass": m_pol, "reg": r_edd200},
        # Wave C: P1 Isolated
        {"name": "12_p1_unweighted", "kin_weights": w_unw, "mass": m_ctrl, "reg": r_edd200},
        {"name": "13_p1a_scalar_lvmfix", "kin_weights": w_p1a_fix, "mass": m_ctrl, "reg": r_edd200},
        {"name": "14_p1a_scalar_nolvmfix", "kin_weights": w_p1a_nofix, "mass": m_ctrl, "reg": r_edd200},
        {"name": "15_p1b_perap", "kin_weights": w_p1b, "mass": m_ctrl, "reg": r_edd200},
        {"name": "16_p1c_floor05", "kin_weights": w_p1c, "mass": m_ctrl, "reg": r_edd200},
        # Wave D: Interaction Matrix
        {"name": "17_int_p1b_edd_p3a", "kin_weights": w_p1b, "mass": m_p3a, "reg": r_edd200},
        {"name": "18_int_p1c_edd_p3a", "kin_weights": w_p1c, "mass": m_p3a, "reg": r_edd200},
        {"name": "19_int_p1b_lap_p3a", "kin_weights": w_p1b, "mass": m_p3a, "reg": r_lap200},
        {"name": "20_int_p1c_lap_p3a", "kin_weights": w_p1c, "mass": m_p3a, "reg": r_lap200},
        {"name": "21_int_p1b_edd_p3b", "kin_weights": w_p1b, "mass": m_p3b, "reg": r_edd200},
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--ncorr-json", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--variants", type=str, default="",
                   help="comma-separated variant-name prefixes to run (default: all), run in the given order")
    p.add_argument("--max-iters", type=int, default=4000)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ab_gram_study] tag={args.tag} model={args.model_dir} fast_orblib={fo.available()}", flush=True)
    cfg = dyn.config_reader.Configuration(str(args.config), reset_logging=False, reset_existing_output=False)
    input_dir = Path(cfg.settings.io_settings["input_directory"])

    model_dir = args.model_dir.resolve()
    rel_dir = f"{model_dir.parent.name}/{model_dir.name}/"
    am = cfg.all_models.table
    match_idx = [i for i in range(len(am)) if str(am["directory"][i]).strip().rstrip("/") == rel_dir.rstrip("/")][0]
    model = cfg.all_models.get_model_from_row(match_idx)
    orblib = model.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=cfg, model=model)

    nE = int(cfg.settings.orblib_settings["nE"])
    nI2 = int(cfg.settings.orblib_settings["nI2"])
    nI3 = int(cfg.settings.orblib_settings["nI3"])

    # Compute M_rad (tail-capped) and M_Edd priors
    rm_tbl = Table.read(model_dir.parent / "datfil/mass_radmass.ecsv")
    m_rad = np.asarray(rm_tbl["mass_radmass"], dtype=np.float64)
    m_rad[-1] = max(m_rad[-1], 0.01)
    m_rad = np.maximum(m_rad, 1e-5)
    m_rad = m_rad / m_rad.sum()
    m_edd = compute_eddington_shell_prior(cfg, model, orblib, nE)
    # Isotropic-Eddington f(E) -> 0 near the isolated-MGE edge, but bench_01 puts ~0.9% of mass in iE=29
    # (outer halo needed by Gaia). Floor at 0.25 * M_rad so Pearson-KL cannot erase physical outer shells.
    m_edd = np.maximum(m_edd, 0.25 * m_rad)
    m_edd = m_edd / m_edd.sum()
    print(f"[prior] M_rad(iE=0,14,22,29) = {m_rad[0]:.2e}, {m_rad[14]:.2e}, {m_rad[22]:.3f}, {m_rad[29]:.3f}", flush=True)
    print(f"[prior] M_Edd(iE=0,14,22,29) = {m_edd[0]:.2e}, {m_edd[14]:.2e}, {m_edd[22]:.3f}, {m_edd[29]:.3f}", flush=True)

    w_prior_rad = build_shell_prior_weights(nE, nI2, nI3, m_rad)
    w_prior_edd = build_shell_prior_weights(nE, nI2, nI3, m_edd)

    # Build component Gram cache ONCE in RAM
    cache = build_component_cache(cfg, model, orblib, ws, input_dir, args.ncorr_json)
    suite = build_variant_suite(cache["kappa_ref_p1b"], cache["kappa_ref_p1c"])
    if args.variants:
        order = [s.strip() for s in args.variants.split(",") if s.strip()]
        suite = [next(s for s in suite if s["name"].startswith(pre)) for pre in order]
    for s in suite:
        s.setdefault("max_iters", args.max_iters)
    print(f"[ab_gram_study] running {len(suite)} variants: {[s['name'] for s in suite]}", flush=True)

    weights_dict: dict[str, np.ndarray] = {}
    solve_meta: dict[str, dict] = {}
    for spec in suite:
        w, meta = solve_variant(cache, spec, w_prior_rad, w_prior_edd, m_edd, nE, nI2, nI3)
        weights_dict[spec["name"]] = w
        solve_meta[spec["name"]] = meta
        # Save weights incrementally so partial runs are never lost
        np.savez_compressed(args.out_dir / f"{args.tag}_weights.npz", **weights_dict)
        (args.out_dir / f"{args.tag}_solve_meta.json").write_text(json.dumps(solve_meta, indent=2))

    # Free large Gram matrices before scoring
    del cache

    # Score ALL 22 weight vectors simultaneously in ONE fast streaming pass!
    print(f"\n[ab_gram_study] Scoring all {len(weights_dict)} variants via ab_scorecard...", flush=True)
    scorecard = score_weight_vectors(args.config, model_dir, weights_dict, input_dir=input_dir, cfg=cfg)
    scorecard["solve_meta"] = solve_meta
    out_json = args.out_dir / f"{args.tag}_scorecard.json"
    out_json.write_text(json.dumps(scorecard, indent=2))
    print(f"[ab_gram_study] COMPLETE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
