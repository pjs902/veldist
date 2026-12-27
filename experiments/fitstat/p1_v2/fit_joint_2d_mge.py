#!/usr/bin/env python3
"""Formal raw-data joint 2D MGE refit for Paper I v2 (p1_7set_v2).

Simultaneously fits radial surface-density data and 2D isophote axial ratios b/a(R)
in the canonical Anderson & van der Marel (2010) / PA = 104.3 deg frame (ocen_frame.json),
following the multi-start TRF methodology of omegaCen/numdens/mge/scripts/run_final.py:

FITTED radial (zero extra weights; one analytic scale per non-reference dataset):
  - JWST F814W-equivalent mag < 22 completeness-corrected profile (R < 20", 10 annuli)
  - HST oMEGACat F814W < 22 PM members (20" <= R <= 300", 13 annuli, exact 2D footprint)
  - Gaia DR4 unique SEA-inclusive G < 19 members (200" <= R <= 1500", 13 annuli)
  - Gaia DR4 outer S8 radial table (1200" <= R <= 4340", 185 bins)

FITTED 2D shape b/a(R) (exact isophote axial ratio at major-axis radius R):
  - HST oMEGACat S12 bias-corrected (6 safe bins 111"-265" + 2 caution bins 72", 89")
  - Gaia DR4 unique SEA-inclusive G < 18 shape at AvdM10 / PA = 104.3 deg (6 bins, 322"-1352")
  - Gaia DR4 outer S8 shape bin (2009", 0.964 +/- 0.036)

CHECK-ONLY (chi2/N reported, NOT fitted):
  - Geyer, Hopp & Nelles (1983) 12 binned isophote points (83"-1685")
  - Gaia DR4 non-SEA shape_binned_corrected outer 4 bins (423"-2009")
  - JWST radial profile 20"-150"

Also fits the matching 2D bright-tracer segregation MGE (mge_lum_2d_v2.ecsv) to
oMEGACat F814W < 18.5 counts (0"-350") + mge_pot_2d_v2 (300"-4000") while matching
the exact 2D isophote b/a(R) of mge_pot_2d_v2.

Run on astro-node-12 with ENV_mkl (16 cores, < 1 min).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.io import fits
from astropy.table import Table
from scipy.optimize import least_squares
from scipy.special import i0e

W_ROOT = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
BRIGHT_DIR = W_ROOT / "dr4std/imbh_diag/bright_tracer"
MGE_IN = W_ROOT / "dr4std/p1_v2/mge_inputs"
OUT_DIR = W_ROOT / "dr4std/p1_v2/mge_fit"
REF_MGE = W_ROOT / "dr4std/pack_p1_7set/mge_refit_sea.ecsv"

# Include bright_tracer + imbh_diag on sys.path to reuse exact HST catalogue & footprint
_IMBH = W_ROOT / "dr4std/imbh_diag"
for _p in (
    str(BRIGHT_DIR),
    str(W_ROOT / "veldist/src"),
    str(W_ROOT / "pylib"),
    str(W_ROOT / "dr4std/pack_v2_scripts"),
    str(_IMBH / "t3_pack_nomember"),
    str(_IMBH / "core_tail"),
    str(_IMBH / "hybrid"),
    str(_IMBH / "equipartition"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import measure_bright_density as MB  # noqa: E402

N_IN = 6
SIG_FLOOR = 2.0
SIG_CORE_MAX = 30.0
Q_FLOOR = float(np.cos(np.radians(40.0)))  # 0.766044 -> deprojects for all i >= 40 deg
Q_MAX = 0.9999
TAU_Q_SMOOTH = 0.20
MONO_SIG = 5e-4
R_MONO = np.geomspace(600.0, 4000.0, 90)
R_OUT_PEN = np.array([2700.0, 3000.0, 4000.0])
R_BA_REPORT = (30, 50, 70, 90, 120, 170, 210, 265, 322, 448, 598, 811, 1050, 1352, 2009, 3000)

_WORKER_DATA: dict[str, Any] = {}


def circ_annulus_mean(
    comp: np.ndarray,
    rlo: np.ndarray,
    rhi: np.ndarray,
    nr: int = 5,
) -> np.ndarray:
    """Exact azimuthal-and-radial annulus mean of a 2D coaxial MGE.

    Parameters
    ----------
    comp : ndarray, shape (3, n)
        Rows are (L_k, sigma_k [arcsec], q_k), where I0_k = L_k / (2 pi sigma_k^2 q_k).
    rlo, rhi : ndarray, shape (m,)
        Inner and outer annulus radii [arcsec].
    """
    u_gl, w_gl = np.polynomial.legendre.leggauss(nr)
    r2 = (0.5 * (rhi**2 - rlo**2))[:, None] * 0.5 * (u_gl + 1.0) + (rlo**2)[:, None]
    L, s, q = comp[0], comp[1], comp[2]
    i0 = L / (2.0 * np.pi * s**2 * q)
    x = r2[..., None] / (2.0 * s**2)
    # Exact azimuthal mean of exp(-(R^2/(2 s^2)) * (cos^2 phi + sin^2 phi / q^2)):
    # = exp(-x * (1 + 1/q^2)/2) * I_0(x * (1/q^2 - 1)/2)
    # = exp(-x) * i0e(x * (1/q^2 - 1)/2)
    val = np.sum(i0 * np.exp(-x) * i0e(x * (1.0 / q**2 - 1.0) / 2.0), axis=-1)
    return (val @ w_gl) / np.sum(w_gl)


def isoq(comp: np.ndarray, r_maj: np.ndarray) -> np.ndarray:
    """Isophote axial ratio b/a through major-axis radius r_maj (bisection to 2^-60)."""
    L, s, q = comp[0], comp[1], comp[2]
    i0 = L / (2.0 * np.pi * s**2 * q)
    rr = np.atleast_1d(np.asarray(r_maj, dtype=float))
    target = np.sum(i0 * np.exp(-0.5 * (rr[:, None] / s) ** 2), axis=1)
    lo = 0.4 * rr
    hi = rr.copy()
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        big = np.sum(i0 * np.exp(-0.5 * (mid[:, None] / (s * q)) ** 2), axis=1) > target
        lo = np.where(big, mid, lo)
        hi = np.where(big, hi, mid)
    return 0.5 * (lo + hi) / rr


def comp_from_x(x: np.ndarray, n_in: int, n_out: int) -> np.ndarray:
    """Decode parameter vector x -> (3, n_in + n_out) with round inner block q=1."""
    n = n_in + n_out
    L = np.exp(x[:n])
    s = np.exp(x[n : 2 * n])
    q = np.concatenate([np.ones(n_in), x[2 * n :]])
    return np.vstack([L, s, q])


def build_polar_footprint_cells(
    fp: dict[str, Any],
    redges: np.ndarray,
    pa_deg: float,
    n_rsub: int = 8,
    n_phi: int = 36,
) -> dict[str, np.ndarray]:
    """Compress the exact 4x4 sub-pixel HST F814W footprint into polar cells per annulus.

    For coaxial Gaussians oriented at pa_deg, the 2D Gaussian depends only on
    (u^2, v^2) = (r^2 cos^2 phi_m, r^2 sin^2 phi_m). Binning the sub-pixels into
    (n_ann, n_rsub, n_phi) cells yields sub-1e-4 accuracy vs full 4x4 pixel sums
    at 1000x faster evaluation inside least_squares.
    """
    nann = len(redges) - 1
    k = np.flatnonzero(fp["core"].ravel())
    xc, yc = fp["xc"].ravel()[k], fp["yc"].ravel()[k]
    da = (MB.PIX / MB.SUB) ** 2
    offs = (np.arange(MB.SUB) + 0.5) / MB.SUB * MB.PIX - MB.PIX / 2.0
    pa = np.radians(pa_deg)
    ux, uy = -np.sin(pa), np.cos(pa)

    # Accumulate area and weighted u^2, v^2 in each (ann, rsub, phi_bin)
    n_cells = nann * n_rsub * n_phi
    cell_area = np.zeros(n_cells, dtype=float)
    cell_u2 = np.zeros(n_cells, dtype=float)
    cell_v2 = np.zeros(n_cells, dtype=float)
    ann_area = np.zeros(nann, dtype=float)

    for dx in offs:
        for dy in offs:
            x = xc + dx
            y = yc + dy
            r = np.hypot(x, y)
            j = np.digitize(r, redges) - 1
            ok = (j >= 0) & (j < nann)
            j = j[ok]
            r_ok = r[ok]
            xm = ux * x[ok] + uy * y[ok]
            ym = -uy * x[ok] + ux * y[ok]
            # Radial sub-bin inside annulus [rlo, rhi]
            rlo = redges[j]
            rhi = redges[j + 1]
            ir = np.clip(
                np.floor((r_ok - rlo) / np.maximum(rhi - rlo, 1e-9) * n_rsub).astype(int),
                0,
                n_rsub - 1,
            )
            # Fold phi into [0, pi/2] by symmetry of u^2, v^2
            phi = np.arctan2(np.abs(ym), np.abs(xm))
            ip = np.clip(np.floor(phi / (0.5 * np.pi) * n_phi).astype(int), 0, n_phi - 1)
            cid = (j * n_rsub + ir) * n_phi + ip
            cell_area += np.bincount(cid, minlength=n_cells) * da
            cell_u2 += np.bincount(cid, weights=xm * xm * da, minlength=n_cells)
            cell_v2 += np.bincount(cid, weights=ym * ym * da, minlength=n_cells)
            ann_area += np.bincount(j, minlength=nann) * da

    keep = cell_area > 0.0
    ann_idx = np.repeat(np.arange(nann), n_rsub * n_phi)[keep]
    area_k = cell_area[keep]
    u2_k = cell_u2[keep] / area_k
    v2_k = cell_v2[keep] / area_k
    return {
        "ann_idx": ann_idx.astype(np.int32),
        "area": area_k,
        "u2": u2_k,
        "v2": v2_k,
        "ann_area": ann_area,
        "nann": np.array(nann, dtype=np.int32),
    }


def eval_hst_footprint_counts(comp: np.ndarray, cells: dict[str, np.ndarray]) -> np.ndarray:
    """Integrate 2D MGE comp over each HST annulus inside the exact F814W footprint."""
    L, s, q = comp[0], comp[1], comp[2]
    i0 = L / (2.0 * np.pi * s**2 * q)
    inv_2s2 = 0.5 / (s**2)
    inv_2s2q2 = 0.5 / ((s * q) ** 2)
    # Shape: (n_cells, n_gauss)
    expo = -(cells["u2"][:, None] * inv_2s2[None, :] + cells["v2"][:, None] * inv_2s2q2[None, :])
    sb = np.exp(np.maximum(expo, -700.0)) @ i0
    return np.bincount(
        cells["ann_idx"],
        weights=sb * cells["area"],
        minlength=int(cells["nann"]),
    )


def load_all_datasets(frame: dict[str, Any]) -> dict[str, Any]:
    """Load all raw radial and 2D shape datasets on the node."""
    pa_deg = float(frame["pa_kin_deg"])
    # 1. HST oMEGACat catalogue & footprint
    cat = MB.load_catalogue()
    f814 = cat["ok"] & np.isfinite(cat["m814"])
    fp = MB.footprint(cat["x"][f814], cat["y"][f814])
    core = cat["ok"] & MB.in_core(fp, cat["x"], cat["y"])
    base = core & cat["member"]
    redges = MB.REDGES.astype(float)
    rlo, rhi = redges[:-1], redges[1:]
    n22 = MB.ann_counts(cat["r"], base & (cat["m814"] < 22.0))
    n185 = MB.ann_counts(cat["r"], base & (cat["m814"] < 18.5))
    cells = build_polar_footprint_cells(fp, redges, pa_deg=pa_deg)

    hu_pot = (rlo >= 20.0) & (rhi <= 300.0) & (cells["ann_area"] > 0.0)
    eh_pot = np.sqrt(n22 + (0.01 * n22) ** 2)

    # 2. JWST radial profile
    jw = fits.getdata(MGE_IN / "profile_2arcsec_circular_mag22.fits")
    jr_lo = np.asarray(jw["r_min"], dtype=float)
    jr_hi = np.asarray(jw["r_max"], dtype=float)
    jr_m = np.asarray(jw["r_mean"], dtype=float)
    jd = np.asarray(jw["density"], dtype=float)
    je_raw = np.asarray(jw["e_density"], dtype=float)
    jw_in = (jr_m < 20.0) & np.isfinite(jd) & (je_raw > 0.0)
    jw_chk = (jr_m >= 20.0) & (jr_m <= 150.0) & np.isfinite(jd) & (je_raw > 0.0)
    je_in = np.hypot(je_raw[jw_in], 0.01 * jd[jw_in])
    je_chk = np.where(
        (jr_m[jw_chk] >= 20.0) & (jr_m[jw_chk] <= 50.0),
        1.8 * je_raw[jw_chk],
        je_raw[jw_chk],
    )
    je_chk = np.hypot(je_chk, 0.01 * jd[jw_chk])

    # 3. Gaia DR4 unique SEA-inclusive radial profile (200"-1500")
    uq = json.loads((BRIGHT_DIR / "gaia_dr4_unique.json").read_text())
    glim = str(uq["glim_best"])
    ge = np.asarray(uq["edges"], dtype=float)
    gl, gh = ge[:-1], ge[1:]
    gn = np.asarray(uq["limits"][glim]["N"], dtype=float)
    gc = np.asarray(uq["limits"][glim]["c"], dtype=float)
    g_cnt = gn / gc
    g_err = np.hypot(np.sqrt(gn) / gc, 0.03 * g_cnt)
    gu = (gl >= 200.0) & (gh <= 1500.0)

    # 4. Gaia DR4 outer S8 radial table (1200"-4340")
    g4 = np.load(MGE_IN / "gaia_dr4_inputs.npz")
    s8 = np.asarray(g4["s8_radial_table"], dtype=float)
    # Columns: [R_mid, SB, frac_err, N_net, R_lo, R_hi]
    s8_r = s8[:, 0]
    s8_sb = s8[:, 1]
    s8_ferr = s8[:, 2]
    s8_lo = s8[:, 4]
    s8_hi = s8[:, 5]

    # 5. Shape datasets
    s12 = pd.read_csv(MGE_IN / "s12_q_table.csv")
    s12_use = s12[s12["tier"].isin(["safe", "caution"])].copy()
    s12_err = np.where(
        s12_use["tier"] == "safe",
        np.hypot(s12_use["stat"], s12_use["sys_nofloor"]),
        np.sqrt(
            s12_use["stat"] ** 2
            + s12_use["sys_nofloor"] ** 2
            + s12_use["dq_per_delta0p1"] ** 2
        ),
    )

    sea_shp = json.loads((MGE_IN / "sea_dr4_shape_pa104.json").read_text())["bins"]
    sea_r = np.array([b["r_maj"] for b in sea_shp], dtype=float)
    sea_q = np.array([b["q"] for b in sea_shp], dtype=float)
    sea_e = np.array([b["e_tot"] for b in sea_shp], dtype=float)

    g4_shp = np.asarray(g4["shape_binned_corrected"], dtype=float)
    # Last bin at 2008.9" (clean outer Gaia DR4 shape); outer 4 bins [1:] for check-only
    s8_shp_r = np.array([g4_shp[0, -1]], dtype=float)
    s8_shp_q = np.array([g4_shp[1, -1]], dtype=float)
    s8_shp_e = np.array([g4_shp[2, -1]], dtype=float)

    gey = pd.read_csv(MGE_IN / "geyer83_ngc5139.csv", comment="#")
    gey = gey[gey["kind"] == "bin"].copy()

    # Reference total luminosity from calibrated mge_refit_sea.ecsv
    m_ref = Table.read(REF_MGE)
    i_ref = np.asarray(m_ref["I"], dtype=float)
    s_ref = np.asarray(m_ref["sigma"], dtype=float)
    q_ref = np.asarray(m_ref["q"], dtype=float)
    l_tot_ref = float(np.sum(2.0 * np.pi * i_ref * q_ref * s_ref**2))

    return {
        "fp": fp,
        "cells": cells,
        "redges": redges,
        "rlo": rlo,
        "rhi": rhi,
        "n22": n22,
        "n185": n185,
        "hu_pot": hu_pot,
        "eh_pot": eh_pot,
        "jwst_in": (jr_lo[jw_in], jr_hi[jw_in], jd[jw_in], je_in),
        "jwst_chk": (jr_lo[jw_chk], jr_hi[jw_chk], jd[jw_chk], je_chk),
        "gaia_sea_rad": (gl[gu], gh[gu], g_cnt[gu], g_err[gu], glim),
        "gaia_s8_rad": (s8_lo, s8_hi, s8_r, s8_sb, s8_ferr),
        "shape_hst": (
            s12_use["R"].to_numpy(float),
            s12_use["q"].to_numpy(float),
            s12_err.astype(float),
            s12_use["tier"].to_numpy(str),
        ),
        "shape_sea_dr4": (sea_r, sea_q, sea_e),
        "shape_s8_outer": (s8_shp_r, s8_shp_q, s8_shp_e),
        "shape_g4_chk": (g4_shp[0, 1:], g4_shp[1, 1:], g4_shp[2, 1:]),
        "shape_geyer_chk": (
            gey["R_arcsec"].to_numpy(float),
            gey["q"].to_numpy(float),
            gey["q_err"].to_numpy(float),
        ),
        "l_tot_ref": l_tot_ref,
        "ref_mge": (i_ref, s_ref, q_ref),
    }


def _analytic_scale(data: np.ndarray, model: np.ndarray, err: np.ndarray) -> float:
    w = 1.0 / (err**2)
    denom = float(np.sum(w * model * model))
    if denom <= 0.0:
        return 1.0
    return max(float(np.sum(w * data * model)) / denom, 1e-30)


def data_residuals(comp: np.ndarray, d: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute per-dataset residuals (fitted + check-only) and analytic scale factors."""
    res: dict[str, np.ndarray] = {}
    scales: dict[str, float] = {}

    # 1. HST F814W < 22 (reference normalization)
    hu = d["hu_pot"]
    m_hst = eval_hst_footprint_counts(comp, d["cells"])[hu]
    res["HST_F814W22_rad"] = (m_hst - d["n22"][hu]) / d["eh_pot"][hu]

    # 2. JWST < 20" (analytic scale)
    jlo, jhi, jd, je = d["jwst_in"]
    m_jw = circ_annulus_mean(comp, jlo, jhi)
    s_jw = _analytic_scale(jd, m_jw, je)
    scales["s_jwst"] = s_jw
    res["JWST_lt20_rad"] = (s_jw * m_jw - jd) / je

    # Check-only JWST 20-150" (using same s_jw)
    clo, chi, cd, ce = d["jwst_chk"]
    m_jc = circ_annulus_mean(comp, clo, chi)
    res["CHK_JWST_20_150_rad"] = (s_jw * m_jc - cd) / ce

    # 3. Gaia DR4 SEA 200"-1500" (analytic scale)
    glo, ghi, gcnt, gerr, _ = d["gaia_sea_rad"]
    g_area = np.pi * (ghi**2 - glo**2)
    m_gaia = circ_annulus_mean(comp, glo, ghi) * g_area
    s_gaia = _analytic_scale(gcnt, m_gaia, gerr)
    scales["s_gaia"] = s_gaia
    res["Gaia_DR4_SEA_rad"] = (s_gaia * m_gaia - gcnt) / gerr

    # 4. Gaia DR4 outer S8 1200"-4340" (analytic scale on relative SB)
    slo, shi, _, ssb, sferr = d["gaia_s8_rad"]
    m_s8 = circ_annulus_mean(comp, slo, shi)
    u_s8 = m_s8 / ssb
    w = 1.0 / (sferr**2)
    s_s8 = max(float(np.sum(w * u_s8)) / max(float(np.sum(w * u_s8 * u_s8)), 1e-30), 1e-30)
    scales["s_s8"] = s_s8
    res["Gaia_DR4_S8_rad"] = (s_s8 * u_s8 - 1.0) / sferr

    # 5. Shape datasets
    rh, qh, eh, _ = d["shape_hst"]
    res["HST_S12_shape"] = (isoq(comp, rh) - qh) / eh

    rs, qs, es = d["shape_sea_dr4"]
    res["Gaia_DR4_SEA_shape"] = (isoq(comp, rs) - qs) / es

    ro, qo, eo = d["shape_s8_outer"]
    res["Gaia_DR4_S8_outer_shape"] = (isoq(comp, ro) - qo) / eo

    # Check-only shapes
    rg4, qg4, eg4 = d["shape_g4_chk"]
    res["CHK_Gaia_DR4_binned_shape"] = (isoq(comp, rg4) - qg4) / eg4

    rgey, qgey, egey = d["shape_geyer_chk"]
    res["CHK_Geyer83_shape"] = (isoq(comp, rgey) - qgey) / egey

    return res, scales


def fit_objective(x: np.ndarray, n_in: int, n_out: int, d: dict[str, Any]) -> np.ndarray:
    """Full residual vector for nonlinear least_squares (data + run_final.py priors)."""
    comp = comp_from_x(x, n_in, n_out)
    res, _ = data_residuals(comp, d)
    parts = [v for k, v in res.items() if not k.startswith("CHK_")]

    # One-sided monotonic b/a penalty beyond 600"
    qb_mono = isoq(comp, R_MONO)
    parts.append(np.maximum(0.0, -np.diff(qb_mono)) / MONO_SIG)

    # One-sided outer floor penalty at 2700-4000" (>= outer S8 shape bin)
    _, qo, eo = d["shape_s8_outer"]
    parts.append(np.maximum(0.0, qo[0] - isoq(comp, R_OUT_PEN)) / eo[0])

    # Mild q(sigma) smoothness prior on sorted outer Gaussians (tau = 0.20 outside core;
    # exact run_final.py: tau_core = None inside 300" so core Gaussian is not dragged flat)
    s_out = comp[1, n_in:]
    q_out = comp[2, n_in:]
    order = np.argsort(s_out)
    s_ord, q_ord = s_out[order], q_out[order]
    tau = np.where((s_ord[:-1] >= 30.0) & (s_ord[1:] <= 300.0), np.inf, TAU_Q_SMOOTH)
    parts.append(np.diff(q_ord) / tau)

    # Physical spherical-core prior (run_final.py --core97): isotropic slowly-rotating core
    # (V/sigma -> 0 inside 40") rounds smoothly to b/a = 0.97 +/- 0.02 at R = 10, 20, 40"
    parts.append((isoq(comp, np.array([10.0, 20.0, 40.0])) - 0.97) / 0.02)

    return np.concatenate(parts)


def make_bounds(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Parameter bounds matching run_final.py (sigma_in in [2, 30], sigma_out in [30, 6000])."""
    n = n_in + n_out
    s_in_grid = np.geomspace(SIG_FLOOR, SIG_CORE_MAX, n_in)
    lo_s_in = np.maximum(np.log(s_in_grid / 1.8), np.log(SIG_FLOOR))
    hi_s_in = np.minimum(np.log(s_in_grid * 1.8), np.log(SIG_CORE_MAX))
    lo = np.concatenate(
        [
            np.full(n, -15.0),
            lo_s_in,
            np.full(n_out, np.log(SIG_CORE_MAX)),
            np.full(n_out, Q_FLOOR),
        ]
    )
    hi = np.concatenate(
        [
            np.full(n, 25.0),
            hi_s_in,
            np.full(n_out, np.log(6000.0)),
            np.ones(n_out),
        ]
    )
    return lo, hi


def make_starts(n_in: int, n_out: int, n_starts: int, seed: int) -> list[np.ndarray]:
    """Diverse multi-start initial vectors (log L, log sigma, q_out)."""
    rng = np.random.default_rng(seed)
    lo, hi = make_bounds(n_in, n_out)
    s_in0 = np.geomspace(SIG_FLOOR * 1.15, 24.0, n_in)
    starts: list[np.ndarray] = []
    for k in range(n_starts):
        s_in = np.clip(s_in0 * np.exp(rng.normal(0.0, 0.15, n_in)), SIG_FLOOR * 1.01, 29.5)
        s_out = np.geomspace(
            rng.uniform(35.0, 55.0),
            rng.uniform(1600.0, 3200.0),
            n_out,
        ) * np.exp(rng.normal(0.0, 0.08, n_out))
        s_out = np.clip(s_out, 31.0, 5800.0)
        if k % 3 == 0:
            q_out = np.interp(
                np.log(s_out),
                np.log([40.0, 150.0, 450.0, 1100.0, 2500.0]),
                [0.92, 0.89, 0.81, 0.94, 0.99],
            )
            q_out = np.clip(q_out + rng.normal(0.0, 0.02, n_out), Q_FLOOR + 0.005, 0.999)
        else:
            q_out = rng.uniform(Q_FLOOR + 0.01, 0.998, n_out)
        # Rough total counts ~ 1e6 distributed smoothly across Gaussians
        s_all = np.concatenate([s_in, s_out])
        w_l = np.exp(-0.5 * ((np.log(s_all) - np.log(180.0)) / 1.8) ** 2)
        L_all = 6.0e5 * (w_l / np.sum(w_l)) * np.exp(rng.normal(0.0, 0.6, n_in + n_out))
        x0 = np.concatenate([np.log(L_all), np.log(s_all), q_out])
        starts.append(np.clip(x0, lo + 1e-6, hi - 1e-6))
    return starts


def _init_worker(data_pickle: dict[str, Any]) -> None:
    global _WORKER_DATA
    _WORKER_DATA = data_pickle


def _run_one_start(arg: tuple[int, int, np.ndarray]) -> tuple[float, np.ndarray, int]:
    n_in, n_out, x0 = arg
    n = n_in + n_out
    lo, hi = make_bounds(n_in, n_out)
    x_scale = np.concatenate([np.ones(2 * n), np.full(n_out, 0.05)])
    sol = least_squares(
        fit_objective,
        x0,
        args=(n_in, n_out, _WORKER_DATA),
        bounds=(lo, hi),
        x_scale=x_scale,
        max_nfev=1200,
    )
    return float(2.0 * sol.cost), sol.x, int(sol.nfev)


def deprojection_sanity(comp_norm: np.ndarray, i_deg: float = 46.0) -> dict[str, Any]:
    """Check 3D oblate deprojection positivity, SB monotonicity, and q_3D smoothness."""
    L, s, q_raw = comp_norm[0], comp_norm[1], comp_norm[2]
    q = np.minimum(q_raw, Q_MAX)
    i0 = L / (2.0 * np.pi * s**2 * q)
    q_min = float(np.min(q))
    i_min = float(np.degrees(np.arccos(q_min)))

    # 3D oblate deprojection at inclination i_deg (q_3d_k = sqrt((q_k^2 - cos^2 i) / sin^2 i))
    ci2 = np.cos(np.radians(i_deg)) ** 2
    si2 = np.sin(np.radians(i_deg)) ** 2
    q3_k = np.sqrt((q**2 - ci2) / si2)
    s_pc = s * MB.A2PC
    rho0 = i0 * q / (np.sqrt(2.0 * np.pi) * s_pc * q3_k)

    r_pc = np.geomspace(0.01, 100.0, 600)
    rho_maj = np.sum(rho0 * np.exp(-0.5 * (r_pc[:, None] / s_pc) ** 2), axis=1)
    rho_min = np.sum(rho0 * np.exp(-0.5 * (r_pc[:, None] / (s_pc * q3_k)) ** 2), axis=1)

    # 3D isodensity q_3D(R) on 0.5-20 pc
    r3 = np.geomspace(0.5, 20.0, 200)
    t3 = np.sum(rho0 * np.exp(-0.5 * (r3[:, None] / s_pc) ** 2), axis=1)
    lo, hi = 0.2 * r3, r3.copy()
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        big = np.sum(rho0 * np.exp(-0.5 * (mid[:, None] / (s_pc * q3_k)) ** 2), axis=1) > t3
        lo = np.where(big, mid, lo)
        hi = np.where(big, hi, mid)
    q3_prof = 0.5 * (lo + hi) / r3

    # Projected SB monotonicity on major/minor axes
    ra = np.geomspace(0.05, 5000.0, 2000)
    i_maj = np.sum(i0 * np.exp(-0.5 * (ra[:, None] / s) ** 2), axis=1)
    i_min_ax = np.sum(i0 * np.exp(-0.5 * (ra[:, None] / (s * q)) ** 2), axis=1)

    # b/a turning points on 20"-3000"
    rg = np.geomspace(20.0, 3000.0, 500)
    qb = isoq(comp_norm, rg)
    dq = np.diff(qb)
    dq = dq[np.abs(dq) > 1e-5]
    ba_turns = int(np.sum(np.sign(dq[1:]) != np.sign(dq[:-1])))

    def qstar_of_i(inc_deg: float) -> float:
        c2 = np.cos(np.radians(inc_deg)) ** 2
        if q_min**2 <= c2:
            return float("nan")
        return float(np.sqrt((q_min**2 - c2) / (1.0 - c2)))

    return {
        "q_min": round(q_min, 5),
        "i_min_deg": round(i_min, 2),
        "q_stars_map": {
            f"i_{inc}deg": round(qstar_of_i(float(inc)), 4)
            for inc in (38, 40, 42, 44, 46, 48, 50, 52, 56)
        },
        "rho_pos_major": bool(np.all(rho_maj > 0.0) and np.all(np.isfinite(rho_maj))),
        "rho_pos_minor": bool(np.all(rho_min > 0.0) and np.all(np.isfinite(rho_min))),
        "sb_monotonic_major": bool(np.all(np.diff(i_maj) < 0.0)),
        "sb_monotonic_minor": bool(np.all(np.diff(i_min_ax) < 0.0)),
        "q3d_i46_range": [round(float(q3_prof.min()), 4), round(float(q3_prof.max()), 4)],
        "ba_min": round(float(qb.min()), 4),
        "ba_min_at_arcsec": round(float(rg[int(np.argmin(qb))]), 1),
        "ba_turning_points_20_3000": ba_turns,
    }


def fit_segregation_tracer(
    comp_pot_norm: np.ndarray,
    d: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit 2D segregation tracer mge_lum_2d_v2 (F814W < 18.5 inside 350", mge_pot beyond).

    Preserves the exact 2D isophote axial ratio b/a(R) of mge_pot_2d_v2 everywhere.
    """
    rlo, rhi = d["rlo"], d["rhi"]
    n185 = d["n185"]
    hu = (rhi <= 350.0) & (d["cells"]["ann_area"] > 0.0) & (n185 > 0.0)
    eh = np.sqrt(n185 + (0.01 * n185) ** 2)

    # Reference model radial counts in HST footprint and outer radial profile
    m_pot_hst = eval_hst_footprint_counts(comp_pot_norm, d["cells"])
    w_norm = (rlo >= 200.0) & (rhi <= 300.0)
    c_scale = float(np.sum(n185[w_norm]) / np.sum(m_pot_hst[w_norm]))

    r_out = np.geomspace(300.0, 4000.0, 20)
    sb_pot_out = circ_annulus_mean(comp_pot_norm, r_out * 0.99, r_out * 1.01) * c_scale

    r_shp = np.geomspace(60.0, 3000.0, 28)
    ba_pot = isoq(comp_pot_norm, r_shp)

    # Start from comp_pot_norm scaled by c_scale, keeping same (n_in, n_out) structure
    n_tot = comp_pot_norm.shape[1]
    n_in = int(np.sum(comp_pot_norm[1] <= SIG_CORE_MAX + 1e-6))
    n_out = n_tot - n_in
    # Reorder so inner Gaussians are first
    order_in = np.where(comp_pot_norm[1] <= SIG_CORE_MAX + 1e-6)[0]
    order_out = np.where(comp_pot_norm[1] > SIG_CORE_MAX + 1e-6)[0]
    order = np.concatenate([order_in, order_out])
    c0 = comp_pot_norm[:, order].copy()
    c0[0] *= c_scale

    x0 = np.concatenate([np.log(c0[0]), np.log(c0[1]), np.clip(c0[2, n_in:], Q_FLOOR, 1.0)])
    lo, hi = make_bounds(n_in, n_out)
    # Keep outer sigma & q close to mge_pot beyond 300" while allowing inner radial freedom
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)

    def resid_seg(x: np.ndarray) -> np.ndarray:
        c = comp_from_x(x, n_in, n_out)
        m_h = eval_hst_footprint_counts(c, d["cells"])[hu]
        r_hst = (m_h - n185[hu]) / eh[hu]
        m_o = circ_annulus_mean(c, r_out * 0.99, r_out * 1.01)
        r_outer = (m_o - sb_pot_out) / (0.015 * sb_pot_out)
        r_ba = (isoq(c, r_shp) - ba_pot) / 0.003
        s_o = c[1, n_in:]
        q_o = c[2, n_in:]
        ord_o = np.argsort(s_o)
        r_sm = np.diff(q_o[ord_o]) / TAU_Q_SMOOTH
        return np.concatenate([r_hst, r_outer, r_ba, r_sm])

    sol = least_squares(
        resid_seg,
        x0,
        bounds=(lo, hi),
        x_scale=np.concatenate([np.ones(2 * n_tot), np.full(n_out, 0.05)]),
        max_nfev=1500,
    )
    c_seg = comp_from_x(sol.x, n_in, n_out)
    # Normalize total luminosity to match comp_pot_norm
    l_seg_raw = float(np.sum(c_seg[0]))
    c_seg_norm = c_seg.copy()
    c_seg_norm[0] *= d["l_tot_ref"] / l_seg_raw

    m_h_fit = eval_hst_footprint_counts(c_seg, d["cells"])[hu]
    pull_h = (m_h_fit - n185[hu]) / eh[hu]
    ba_diff = isoq(c_seg_norm, r_shp) - ba_pot
    diag = {
        "chi2_hst_185": round(float(np.sum(pull_h**2)), 2),
        "n_hst_185": int(np.sum(hu)),
        "max_abs_pull_hst_185": round(float(np.max(np.abs(pull_h))), 2),
        "max_abs_ba_diff_vs_pot": round(float(np.max(np.abs(ba_diff))), 4),
        "seg_ratio_at_10_50_150_500": [
            round(
                float(
                    circ_annulus_mean(c_seg_norm, np.array([r * 0.99]), np.array([r * 1.01]))[0]
                    / circ_annulus_mean(comp_pot_norm, np.array([r * 0.99]), np.array([r * 1.01]))[0]
                ),
                4,
            )
            for r in (10.0, 50.0, 150.0, 500.0)
        ],
    }
    return c_seg_norm, diag


def export_mge_ecsv(
    path: Path,
    comp_norm: np.ndarray,
    frame: dict[str, Any],
    comments: list[str],
) -> None:
    """Export MGE (L_k [Lsun/pc^2 * arcsec^2], sigma_k, q_k) to DYNAMITE ECSV."""
    # Sort by increasing sigma, drop negligible components
    lum, s, q = comp_norm[0], comp_norm[1], np.minimum(comp_norm[2], Q_MAX)
    i0 = lum / (2.0 * np.pi * s**2 * q)
    keep = lum > 1e-6 * np.sum(lum)
    idx = np.argsort(s[keep])
    i_k = i0[keep][idx]
    s_k = s[keep][idx]
    q_k = q[keep][idx]

    # Re-preserve exact total luminosity after negligible drop / Q_MAX clip
    l_target = float(np.sum(lum))
    i_k *= l_target / float(np.sum(2.0 * np.pi * i_k * q_k * s_k**2))

    tbl = Table()
    tbl["I"] = i_k * (u.Lsun / u.pc**2)
    tbl["sigma"] = s_k * u.arcsec
    tbl["q"] = q_k
    tbl["PA_twist"] = np.zeros_like(i_k)
    tbl.meta["comments"] = [
        f"Canonical frame: AvdM10 ({frame['center']['ra_deg']}, {frame['center']['dec_deg']}), "
        f"PA = {frame['pa_kin_deg']} deg, d = {frame['distance_kpc']} kpc, PA_twist = 0.",
        *comments,
    ]
    tbl.write(str(path), format="ascii.ecsv", overwrite=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame = json.loads((MGE_IN / "ocen_frame.json").read_text())
    print("Loading raw radial & 2D shape datasets...", flush=True)
    d = load_all_datasets(frame)
    # Strip non-picklable / heavy arrays before spawning workers
    d_worker = {k: v for k, v in d.items() if k not in ("fp", "ref_mge")}

    # Verify polar-cell HST footprint accuracy vs exact MB.area_integrals on ref_mge
    i_ref, s_ref, q_ref = d["ref_mge"]
    comp_ref = np.vstack([2.0 * np.pi * i_ref * q_ref * s_ref**2, s_ref, q_ref])
    ai_exact = MB.area_integrals(d["fp"], s_ref, q_ref, i_ref)
    exact_hst = ai_exact["B"] @ i_ref
    polar_hst = eval_hst_footprint_counts(comp_ref, d["cells"])
    hu = d["hu_pot"]
    max_rel_polar = float(np.max(np.abs(polar_hst[hu] - exact_hst[hu]) / exact_hst[hu]))
    print(f"Polar-cell HST footprint accuracy vs exact 4x4 sub-pixel: max rel err = {max_rel_polar:.2e}", flush=True)
    assert max_rel_polar < 5e-4, f"Polar footprint approximation too coarse: {max_rel_polar}"

    # Multi-start optimization across N_out = 6, 7, 8
    candidates: dict[str, Any] = {}
    ctx = mp.get_context("spawn")
    n_starts = 32
    n_proc = 16
    for n_out in (6, 7):
        starts = make_starts(N_IN, n_out, n_starts=n_starts, seed=100 + 17 * n_out)
        with ctx.Pool(n_proc, initializer=_init_worker, initargs=(d_worker,)) as pool:
            results = pool.map(_run_one_start, [(N_IN, n_out, x0) for x0 in starts], chunksize=1)
        results.sort(key=lambda t: t[0])
        costs = np.array([r[0] for r in results], dtype=float)
        best_x = results[0][1]
        comp_raw = comp_from_x(best_x, N_IN, n_out)
        res_map, scales = data_residuals(comp_raw, d_worker)
        chi_tbl = {
            k: {
                "chi2": round(float(np.sum(v**2)), 2),
                "N": int(v.size),
                "chi2_per_N": round(float(np.mean(v**2)), 3),
                "fitted": not k.startswith("CHK_"),
            }
            for k, v in res_map.items()
        }
        fitted_tot = round(sum(v["chi2"] for v in chi_tbl.values() if v["fitted"]), 2)
        fitted_n = sum(v["N"] for v in chi_tbl.values() if v["fitted"])
        # Normalize to exact reference L_tot
        comp_norm = comp_raw.copy()
        comp_norm[0] *= d["l_tot_ref"] / float(np.sum(comp_raw[0]))
        san = deprojection_sanity(comp_norm)
        nbest = int(np.sum(costs - costs[0] < 0.5))
        candidates[f"Nout{n_out}"] = {
            "n_in": N_IN,
            "n_out": n_out,
            "best_obj_cost": round(float(costs[0]), 2),
            "starts_within_0p5": [nbest, n_starts],
            "top6_offsets": np.round(costs[:6] - costs[0], 2).tolist(),
            "fitted_chi2_total": fitted_tot,
            "fitted_N_total": fitted_n,
            "scales": {k: float(v) for k, v in scales.items()},
            "chi2_by_dataset": chi_tbl,
            "ba_profile": {int(r): round(float(v), 4) for r, v in zip(R_BA_REPORT, isoq(comp_norm, np.array(R_BA_REPORT, float)))},
            "sanity": san,
            "comp_norm": comp_norm,
            "comp_raw": comp_raw,
        }
        print(
            f"N_out={n_out}: fitted_chi2={fitted_tot:.2f}/{fitted_n}, "
            f"HST_shp={chi_tbl['HST_S12_shape']['chi2']:.2f}/{chi_tbl['HST_S12_shape']['N']}, "
            f"SEA_shp={chi_tbl['Gaia_DR4_SEA_shape']['chi2']:.2f}/{chi_tbl['Gaia_DR4_SEA_shape']['N']}, "
            f"Geyer_chk={chi_tbl['CHK_Geyer83_shape']['chi2']:.2f}/{chi_tbl['CHK_Geyer83_shape']['N']}, "
            f"i_min={san['i_min_deg']} deg, starts_at_min={nbest}/{n_starts}",
            flush=True,
        )

    # Parsimony selection (run_final.py rule: prefer simpler N_out unless +1 lowers fitted chi2 by > 10)
    chosen_key = "Nout6"
    for nxt in ("Nout7",):
        c_cur = candidates[chosen_key]
        c_nxt = candidates[nxt]
        ok_san = (
            c_nxt["sanity"]["rho_pos_major"]
            and c_nxt["sanity"]["rho_pos_minor"]
            and c_nxt["sanity"]["sb_monotonic_major"]
            and c_nxt["sanity"]["sb_monotonic_minor"]
        )
        if ok_san and (c_cur["fitted_chi2_total"] - c_nxt["fitted_chi2_total"] > 10.0):
            chosen_key = nxt
    chosen = candidates[chosen_key]
    comp_pot = chosen["comp_norm"]
    print(f"\n>>> SELECTED MODEL: {chosen_key} (fitted_chi2={chosen['fitted_chi2_total']})", flush=True)

    # Fit matching 2D segregation tracer mge_lum_2d_v2
    comp_lum, seg_diag = fit_segregation_tracer(comp_pot, d_worker)
    print("Segregation tracer diagnostics:", json.dumps(seg_diag), flush=True)

    # Export both ECSV files
    pot_path = OUT_DIR / "mge_pot_2d_v2.ecsv"
    lum_path = OUT_DIR / "mge_lum_2d_v2.ecsv"
    export_mge_ecsv(
        pot_path,
        comp_pot,
        frame,
        [
            f"Joint 2D mass-follows-light MGE ({chosen_key}, N_in={N_IN} round core sigma>=2\", N_out={chosen['n_out']}).",
            "Fitted radial: JWST (<20\"), HST F814W<22 (20-300\", exact footprint), Gaia DR4 SEA G<19 (200-1500\"), Gaia DR4 S8 (1200-4340\").",
            "Fitted shape: HST oMEGACat S12 (72-265\"), Gaia DR4 SEA G<18 PA=104.3 deg (322-1352\"), Gaia DR4 S8 outer (2009\").",
        ],
    )
    export_mge_ecsv(
        lum_path,
        comp_lum,
        frame,
        [
            "Matching 2D bright-tracer segregation MGE (mge_lum only; use with mge_pot_2d_v2.ecsv).",
            "Fitted to HST oMEGACat F814W<18.5 counts (<350\", exact footprint) + mge_pot_2d_v2 beyond 300\",",
            "constrained to match the exact 2D isophote b/a(R) of mge_pot_2d_v2.",
        ],
    )

    # Save curves for plotting & Paper I validation figure
    r_grid = np.geomspace(1.0, 4500.0, 300)
    sb_pot = circ_annulus_mean(comp_pot, r_grid * 0.99, r_grid * 1.01)
    sb_lum = circ_annulus_mean(comp_lum, r_grid * 0.99, r_grid * 1.01)
    sb_old = circ_annulus_mean(comp_ref, r_grid * 0.99, r_grid * 1.01)
    ba_pot = isoq(comp_pot, r_grid)
    ba_lum = isoq(comp_lum, r_grid)
    ba_old = isoq(comp_ref, r_grid)

    # Also compute exact data points scaled into Lsun/pc^2 for plotting
    scales_raw = chosen["scales"]
    norm_fac = d["l_tot_ref"] / float(np.sum(chosen["comp_raw"][0]))
    hst_sb_data = (d["n22"][hu] / d["cells"]["ann_area"][hu]) * norm_fac
    hst_sb_err = (d["eh_pot"][hu] / d["cells"]["ann_area"][hu]) * norm_fac
    hst_r_mid = np.sqrt(d["rlo"][hu] * d["rhi"][hu])

    jlo, jhi, jd, je = d["jwst_in"]
    jw_r_mid = np.sqrt(np.maximum(jlo, 0.5) * jhi)
    jw_sb_data = (jd / scales_raw["s_jwst"]) * norm_fac
    jw_sb_err = (je / scales_raw["s_jwst"]) * norm_fac

    glo, ghi, gcnt, gerr, _ = d["gaia_sea_rad"]
    g_area = np.pi * (ghi**2 - glo**2)
    g_r_mid = np.sqrt(glo * ghi)
    g_sb_data = (gcnt / g_area / scales_raw["s_gaia"]) * norm_fac
    g_sb_err = (gerr / g_area / scales_raw["s_gaia"]) * norm_fac

    _, _, s8_r, s8_sb, s8_ferr = d["gaia_s8_rad"]
    s8_sb_data = (s8_sb / scales_raw["s_s8"]) * norm_fac
    s8_sb_err = s8_sb_data * s8_ferr

    np.savez(
        OUT_DIR / "mge_2d_v2_curves.npz",
        r_grid=r_grid,
        sb_pot=sb_pot,
        sb_lum=sb_lum,
        sb_old=sb_old,
        ba_pot=ba_pot,
        ba_lum=ba_lum,
        ba_old=ba_old,
        hst_r=hst_r_mid,
        hst_sb=hst_sb_data,
        hst_err=hst_sb_err,
        jw_r=jw_r_mid,
        jw_sb=jw_sb_data,
        jw_err=jw_sb_err,
        gaia_r=g_r_mid,
        gaia_sb=g_sb_data,
        gaia_err=g_sb_err,
        s8_r=s8_r,
        s8_sb=s8_sb_data,
        s8_err=s8_sb_err,
        shp_hst_r=d["shape_hst"][0],
        shp_hst_q=d["shape_hst"][1],
        shp_hst_e=d["shape_hst"][2],
        shp_hst_tier=d["shape_hst"][3],
        shp_sea_r=d["shape_sea_dr4"][0],
        shp_sea_q=d["shape_sea_dr4"][1],
        shp_sea_e=d["shape_sea_dr4"][2],
        shp_s8_r=d["shape_s8_outer"][0],
        shp_s8_q=d["shape_s8_outer"][1],
        shp_s8_e=d["shape_s8_outer"][2],
        shp_geyer_r=d["shape_geyer_chk"][0],
        shp_geyer_q=d["shape_geyer_chk"][1],
        shp_geyer_e=d["shape_geyer_chk"][2],
    )

    # Save full JSON report (strip numpy arrays from candidates)
    report: dict[str, Any] = {
        "frame": frame,
        "polar_footprint_max_rel_err": max_rel_polar,
        "selected": chosen_key,
        "l_tot_ref_Lsun_pc2_arcsec2": d["l_tot_ref"],
        "segregation_tracer": seg_diag,
        "candidates": {},
    }
    for k, v in candidates.items():
        c_copy = {kk: vv for kk, vv in v.items() if kk not in ("comp_norm", "comp_raw")}
        cn = v["comp_norm"]
        order = np.argsort(cn[1])
        c_copy["gaussians_I_sigma_q"] = [
            {
                "I_Lsun_pc2": round(float(cn[0, j] / (2.0 * np.pi * cn[1, j] ** 2 * min(cn[2, j], Q_MAX))), 4),
                "sigma_arcsec": round(float(cn[1, j]), 4),
                "q": round(float(min(cn[2, j], Q_MAX)), 5),
                "L_frac": round(float(cn[0, j] / np.sum(cn[0])), 5),
            }
            for j in order
        ]
        report["candidates"][k] = c_copy
    (OUT_DIR / "mge_2d_v2_report.json").write_text(json.dumps(report, indent=2))
    print(f"Wrote {pot_path}, {lum_path}, and mge_2d_v2_report.json", flush=True)


if __name__ == "__main__":
    main()
