#!/usr/bin/env python3
"""Comprehensive quantitative audit for Track 3 (Data Pack v2 & Report 23).

Runs under /nexus/posix0/MIA-astro-env/nneum/pesmith/dr4_gc/venv/bin/python
(read-only against all production packs and DR4 data).

Parts:
  1. LVM vs Gaia DR4 RVS deep comparison (coverage, inner-36 LVM bins, inner-6 RVS bins
     & blending, RVS flux share & N_eff per LVM bin, Fisher information on mean v & shape,
     overlap consistency after LOS perspective correction, error-model health with model 012_002).
  2. Gaia DR4 Membership & Tidal Radius Audit (PM + RVS membership/outliers/P vs R,
     Jacobi/tidal radius r_J, radial/azimuthal kinematics for PM & RVS out to R_max,
     DR4 surface-density profile, MGE outer Gaussians & residuals, isophote b/a(R) & PA(R)).
  3. MUSE e_RVel calibration check against APOGEE.

Outputs (under $W/tmp/pack_v2_audit/):
  - audit_summary.json  (all headline tables and statistics)
  - audit_plot_data.npz (compact aggregated arrays for plotting on laptop; no raw DR4 stars)
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u
from scipy.optimize import minimize

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
PACK = W / "dr4std" / "grid" / "input" / "NGC5139_dr4grid_xeast"
DR4_WIDE = Path(
    "/nexus/posix0/MIA-astro-env/nneum/pesmith/dr4_gc/research/omegaCen/gaia_dr4/results/membership_v3_dr4wide/members_v2.parquet"
)
DR4_CONE = Path(
    "/nexus/posix0/MIA-astro-env/nneum/pesmith/dr4_gc/data/NGC_5139/gaia_source_cone.parquet"
)
RVS_IN = W / "dr4std" / "inv" / "rvs" / "veldist_input_rvs.parquet"
PM_IN = W / "dr4std" / "inv" / "pm" / "veldist_input_dr4.parquet"
MUSE_ALL = W / "dr4std" / "inv" / "rvs" / "muse_all.parquet"
APOGEE_IN = W / "dr4std" / "inv" / "rvs" / "apogee_n5139.parquet"
LVM_FITS = W / "tmp" / "dataprep_audit" / "lvm_combined.fits"
MGE_INPUTS = (
    W / "dr4std" / "inv" / "mge" / "numdens_mge" / "products" / "dr4_inputs_infl" / "gaia_dr4_inputs.npz"
)
OUTDIR = W / "tmp" / "pack_v2_audit"

# Shared astrometric constants (AvdM10 centre, DR4 bulk PM, adopted distance)
RA0_DEG = 201.696833
DEC0_DEG = -47.479569
D_KPC = 5.494
K_VEL = 4.740470 * D_KPC  # km/s per (mas/yr) = 26.04414
MU_E_BULK = -3.2490  # mas/yr (East-positive)
MU_N_BULK = -6.7217  # mas/yr (North-positive)
ARCSEC_PER_RAD = 206264.80624709636
PA_KIN_DEG = 104.3


def radec_to_east_north_arcsec(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gnomonic/tangent-plane sky offsets (x_East, y_North) in arcsec about AvdM10."""
    a = np.radians(np.asarray(ra_deg, dtype=float))
    d = np.radians(np.asarray(dec_deg, dtype=float))
    a0 = np.radians(RA0_DEG)
    d0 = np.radians(DEC0_DEG)
    x_e = np.cos(d) * np.sin(a - a0) * ARCSEC_PER_RAD
    y_n = (np.sin(d) * np.cos(d0) - np.cos(d) * np.sin(d0) * np.cos(a - a0)) * ARCSEC_PER_RAD
    return x_e, y_n


def los_perspective_term(x_east_arcsec: np.ndarray, y_north_arcsec: np.ndarray) -> np.ndarray:
    """LOS perspective velocity Delta v_los = 4.74047 * D * (mu_E * xi + mu_N * eta) [km/s]."""
    xi = np.asarray(x_east_arcsec, dtype=float) / ARCSEC_PER_RAD
    eta = np.asarray(y_north_arcsec, dtype=float) / ARCSEC_PER_RAD
    return K_VEL * (MU_E_BULK * xi + MU_N_BULK * eta)


def read_aperture(path: Path) -> dict[str, float | int]:
    lines = [ln.strip().split() for ln in path.read_text().strip().splitlines()[1:] if ln.strip()]
    return {
        "x0": float(lines[0][0]),
        "y0": float(lines[0][1]),
        "wx": float(lines[1][0]),
        "wy": float(lines[1][1]),
        "ang": float(lines[2][0]),
        "nx": int(lines[3][0]),
        "ny": int(lines[3][1]),
    }


def read_bins(path: Path) -> np.ndarray:
    toks = path.read_text().split()
    n = int(toks[1])
    return np.asarray(toks[2 : 2 + n], dtype=int)


def load_pixel_grid(ap_path: Path, bin_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    ap = read_aperture(ap_path)
    b = read_bins(bin_path)
    dx = ap["wx"] / ap["nx"]
    dy = ap["wy"] / ap["ny"]
    xc = ap["x0"] + (np.arange(ap["nx"]) + 0.5) * dx
    yc = ap["y0"] + (np.arange(ap["ny"]) + 0.5) * dy
    X, Y = np.meshgrid(xc, yc, indexing="xy")  # x fastest in DYNAMITE file
    return X.ravel(), Y.ravel(), b, ap


def map_points_to_bins(x_e: np.ndarray, y_n: np.ndarray, ap: dict, b: np.ndarray) -> np.ndarray:
    dx = ap["wx"] / ap["nx"]
    dy = ap["wy"] / ap["ny"]
    ix = np.floor((x_e - ap["x0"]) / dx).astype(int)
    iy = np.floor((y_n - ap["y0"]) / dy).astype(int)
    ok = (ix >= 0) & (ix < ap["nx"]) & (iy >= 0) & (iy < ap["ny"])
    out = np.zeros(len(x_e), dtype=int)
    out[ok] = b[iy[ok] * ap["nx"] + ix[ok]]
    return out


def rmad(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def fit_los_dipole(x_e: np.ndarray, y_n: np.ndarray, v: np.ndarray, err: np.ndarray) -> dict[str, float]:
    """Weighted linear fit v = v0 + a * x_E + b * y_N (and cosine-only V_rot * cos(PA - PA_kin))."""
    ok = np.isfinite(x_e) & np.isfinite(y_n) & np.isfinite(v) & np.isfinite(err) & (err > 0)
    x_e, y_n, v, err = x_e[ok], y_n[ok], v[ok], err[ok]
    w = 1.0 / err**2
    # 1) Linear plane v = v0 + gx * (x_E/60) + gy * (y_N/60)
    A = np.column_stack([np.ones(len(v)), x_e / 60.0, y_n / 60.0])
    Aw = A * np.sqrt(w)[:, None]
    yw = v * np.sqrt(w)
    cov = np.linalg.pinv(Aw.T @ Aw)
    beta = cov @ (Aw.T @ yw)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    # Sky PA of receding gradient: PA measured N through E -> tan(PA) = gx / gy
    pa_grad = float(np.degrees(np.arctan2(beta[1], beta[2])) % 360.0)
    grad_amp = float(np.hypot(beta[1], beta[2]))
    # 2) Pure azimuthal dipole v = v0 + A_E * sin(PA) + A_N * cos(PA)
    r = np.hypot(x_e, y_n)
    sin_pa = np.where(r > 0, x_e / r, 0.0)
    cos_pa = np.where(r > 0, y_n / r, 0.0)
    Ad = np.column_stack([np.ones(len(v)), sin_pa, cos_pa])
    Adw = Ad * np.sqrt(w)[:, None]
    cov_d = np.linalg.pinv(Adw.T @ Adw)
    bd = cov_d @ (Adw.T @ yw)
    v_rot = float(np.hypot(bd[1], bd[2]))
    pa_rot = float(np.degrees(np.arctan2(bd[1], bd[2])) % 360.0)
    # Propagate errors on v_rot and pa_rot
    if v_rot > 1e-9:
        j_v = np.array([0.0, bd[1] / v_rot, bd[2] / v_rot])
        e_vrot = float(np.sqrt(max(j_v @ cov_d @ j_v, 0.0)))
        j_pa = np.array([0.0, bd[2] / v_rot**2, -bd[1] / v_rot**2]) * (180.0 / np.pi)
        e_pa = float(np.sqrt(max(j_pa @ cov_d @ j_pa, 0.0)))
    else:
        e_vrot = float("nan")
        e_pa = float("nan")
    # 3) Amplitude along fixed PA_KIN = 104.3 deg: cos(PA - PA_KIN) = sin(PA)*sin(PA_K) + cos(PA)*cos(PA_K)
    pk = np.radians(PA_KIN_DEG)
    proj = sin_pa * np.sin(pk) + cos_pa * np.cos(pk)
    Ap = np.column_stack([np.ones(len(v)), proj])
    Apw = Ap * np.sqrt(w)[:, None]
    cov_p = np.linalg.pinv(Apw.T @ Apw)
    bp = cov_p @ (Apw.T @ yw)
    return {
        "n": int(len(v)),
        "v0_dipole": float(bd[0]),
        "e_v0_dipole": float(np.sqrt(max(cov_d[0, 0], 0.0))),
        "v_rot_kms": v_rot,
        "e_v_rot_kms": e_vrot,
        "pa_kin_deg": pa_rot,
        "e_pa_kin_deg": e_pa,
        "v_rot_at_104p3_kms": float(bp[1]),
        "e_v_rot_at_104p3_kms": float(np.sqrt(max(cov_p[1, 1], 0.0))),
        "grad_kms_per_arcmin": grad_amp,
        "pa_grad_deg": pa_grad,
        "v0_plane": float(beta[0]),
        "e_v0_plane": float(se[0]),
    }


def mle_1d_gauss(v: np.ndarray, e: np.ndarray) -> dict[str, float]:
    """1D Gaussian MLE for (mean, intrinsic sigma) accounting for individual errors e."""
    ok = np.isfinite(v) & np.isfinite(e) & (e >= 0)
    v, e = v[ok], e[ok]
    if len(v) < 5:
        return {"n": int(len(v)), "mu": np.nan, "e_mu": np.nan, "sig": np.nan, "e_sig": np.nan}

    def nll(p: np.ndarray) -> float:
        mu, lns = p[0], p[1]
        var = np.exp(2.0 * lns) + e**2
        return float(0.5 * np.sum(np.log(var) + (v - mu) ** 2 / var))

    s0 = max(rmad(v), 1.0)
    res = minimize(nll, [float(np.median(v)), float(np.log(s0))], method="BFGS")
    mu, lns = float(res.x[0]), float(res.x[1])
    sig = float(np.exp(lns))
    # Fisher information exact
    var = sig**2 + e**2
    i_mm = float(np.sum(1.0 / var))
    i_ss = float(np.sum(2.0 * sig**2 / var**2))
    return {
        "n": int(len(v)),
        "mu": mu,
        "e_mu": float(1.0 / np.sqrt(i_mm)) if i_mm > 0 else np.nan,
        "sig": sig,
        "e_sig": float(1.0 / np.sqrt(i_ss)) if i_ss > 0 else np.nan,
    }


def mle_2d_polar(
    vR: np.ndarray,
    vT: np.ndarray,
    Crr: np.ndarray,
    Ctt: np.ndarray,
    Crt: np.ndarray,
) -> dict[str, float]:
    """2D Gaussian MLE for (vR, vT, sigR, sigT) in mas/yr with per-star error covariance."""
    ok = np.isfinite(vR) & np.isfinite(vT) & np.isfinite(Crr) & np.isfinite(Ctt)
    vR, vT, Crr, Ctt, Crt = vR[ok], vT[ok], Crr[ok], Ctt[ok], Crt[ok]
    n = len(vR)
    if n < 15:
        return {"n": int(n), "vR": np.nan, "e_vR": np.nan, "vT": np.nan, "e_vT": np.nan,
                "sigR": np.nan, "e_sigR": np.nan, "sigT": np.nan, "e_sigT": np.nan}

    def nll(p: np.ndarray) -> float:
        sR2, sT2 = np.exp(2.0 * p[0]), np.exp(2.0 * p[1])
        mR, mT = p[2], p[3]
        a = sR2 + Crr
        b = sT2 + Ctt
        c = Crt
        det = a * b - c**2
        dr, dt = vR - mR, vT - mT
        quad = (b * dr**2 - 2.0 * c * dr * dt + a * dt**2) / det
        return float(0.5 * np.sum(np.log(det) + quad))

    r0 = [np.log(max(rmad(vR), 0.05)), np.log(max(rmad(vT), 0.05)), float(np.median(vR)), float(np.median(vT))]
    res = minimize(nll, r0, method="L-BFGS-B")
    # Numerical Hessian
    h = 1e-4
    H = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            ei, ej = np.zeros(4), np.zeros(4)
            ei[i] = h
            ej[j] = h
            H[i, j] = (nll(res.x + ei + ej) - nll(res.x + ei - ej) - nll(res.x - ei + ej) + nll(res.x - ei - ej)) / (4 * h * h)
    err = np.sqrt(np.clip(np.diag(np.linalg.pinv(H)), 0.0, None))
    sR, sT = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
    return {
        "n": int(n),
        "sigR": sR,
        "e_sigR": sR * float(err[0]),
        "sigT": sT,
        "e_sigT": sT * float(err[1]),
        "vR": float(res.x[2]),
        "e_vR": float(err[2]),
        "vT": float(res.x[3]),
        "e_vT": float(err[3]),
    }


def eval_mge_circular_sb(mge_tbl: Table, r_arcsec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate azimuthally averaged (or geometric-mean) SB of MGE [Lsun/pc^2] and per-Gaussian matrix."""
    I = np.asarray(mge_tbl["I"], dtype=float)
    sig = np.asarray(mge_tbl["sigma"], dtype=float)
    q = np.asarray(mge_tbl["q"], dtype=float)
    # Exact azimuthal average of exp(-r^2/(2 s^2) * (cos^2 t + sin^2 t / q^2))
    theta = np.linspace(0.0, 0.5 * np.pi, 181)
    ct2 = np.cos(theta) ** 2
    st2 = np.sin(theta) ** 2
    r = np.asarray(r_arcsec, dtype=float)
    comp = np.zeros((len(I), len(r)))
    for j in range(len(I)):
        arg = -0.5 * (r[:, None] / sig[j]) ** 2 * (ct2[None, :] + st2[None, :] / q[j] ** 2)
        comp[j] = I[j] * np.mean(np.exp(arg), axis=1)
    return comp.sum(axis=0), comp


def main() -> None:
    t0 = time.perf_counter()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {}
    plot_data: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # 0. Load pack tables & grids
    # ------------------------------------------------------------------
    print("[0] Loading pack grids and tables...", flush=True)
    lvm_k = Table.read(PACK / "lvm_kins.ecsv", format="ascii.ecsv")
    rvs18_k = Table.read(PACK / "rvs_veldist_kinematics.ecsv", format="ascii.ecsv")
    rvs24_k = Table.read(PACK / "rvs_veldist_kinematics_all24.ecsv.bak", format="ascii.ecsv")
    muse_k = Table.read(PACK / "veldist_kinematics.ecsv", format="ascii.ecsv")
    mge_tbl = Table.read(PACK / "mge.ecsv", format="ascii.ecsv")
    gaia_pm_npz = np.load(PACK / "gaia_veldist_pm_2dhist.npz")
    hst_pm_npz = np.load(PACK / "hst_veldist_pm_2dhist.npz")

    grids = {}
    for name, apf, bnf in [
        ("lvm", "lvm_aperture.dat", "lvm_bins.dat"),
        ("rvs18", "rvs_veldist_aperture.dat", "rvs_veldist_bins.dat"),
        ("rvs24", "rvs_veldist_aperture.dat", "rvs_veldist_bins_all24.dat.bak"),
        ("muse", "veldist_aperture.dat", "veldist_bins.dat"),
        ("hst", "hst_veldist_aperture.dat", "hst_veldist_bins.dat"),
        ("gaia", "gaia_veldist_aperture.dat", "gaia_veldist_bins.dat"),
    ]:
        X, Y, b, ap = load_pixel_grid(PACK / apf, PACK / bnf)
        grids[name] = (X, Y, b, ap)

    # Save compact pixel masks for plotting footprints
    for name in ("lvm", "rvs18", "rvs24", "muse", "hst", "gaia"):
        X, Y, b, ap = grids[name]
        m = b > 0
        plot_data[f"pix_{name}_x"] = X[m].astype(np.float32)
        plot_data[f"pix_{name}_y"] = Y[m].astype(np.float32)
        plot_data[f"pix_{name}_b"] = b[m].astype(np.int32)
        plot_data[f"pix_{name}_dx"] = np.array([ap["wx"] / ap["nx"], ap["wy"] / ap["ny"]], dtype=np.float64)

    # ------------------------------------------------------------------
    # 1. Coverage & spatial overlap (Task 1)
    # ------------------------------------------------------------------
    print("[1] Computing coverage & spatial overlaps...", flush=True)
    cov_summary = {}
    for name in ("lvm", "rvs18", "rvs24", "muse", "hst", "gaia"):
        X, Y, b, ap = grids[name]
        m = b > 0
        dx = ap["wx"] / ap["nx"]
        dy = ap["wy"] / ap["ny"]
        R = np.hypot(X[m], Y[m])
        cov_summary[name] = {
            "n_bins": int(b.max()),
            "n_active_pix": int(m.sum()),
            "pix_arcsec": [float(dx), float(dy)],
            "active_area_arcmin2": float(m.sum() * dx * dy / 3600.0),
            "r_pix_min": float(R.min()),
            "r_pix_p10": float(np.percentile(R, 10)),
            "r_pix_p50": float(np.percentile(R, 50)),
            "r_pix_p90": float(np.percentile(R, 90)),
            "r_pix_max": float(R.max()),
        }

    # Check every LVM active pixel against MUSE, HST, RVS-18, RVS-24, Gaia PM
    Xl, Yl, bl, apl = grids["lvm"]
    lvm_act = bl > 0
    lvm_in = {}
    for other in ("rvs18", "rvs24", "muse", "hst", "gaia"):
        _, _, bo, apo = grids[other]
        lvm_in[other] = map_points_to_bins(Xl[lvm_act], Yl[lvm_act], apo, bo) > 0

    dA_lvm = (apl["wx"] / apl["nx"]) * (apl["wy"] / apl["ny"]) / 3600.0  # arcmin^2 per LVM pix
    cov_summary["lvm_pixel_overlap"] = {
        "total_active_pix": int(lvm_act.sum()),
        "total_area_arcmin2": float(lvm_act.sum() * dA_lvm),
        "in_rvs18_pix": int(lvm_in["rvs18"].sum()),
        "in_rvs24_pix": int(lvm_in["rvs24"].sum()),
        "in_muse_pix": int(lvm_in["muse"].sum()),
        "in_hst_pix": int(lvm_in["hst"].sum()),
        "in_gaia_pix": int(lvm_in["gaia"].sum()),
        "in_rvs18_or_muse_pix": int((lvm_in["rvs18"] | lvm_in["muse"]).sum()),
        "in_rvs24_or_muse_pix": int((lvm_in["rvs24"] | lvm_in["muse"]).sum()),
        "in_rvs18_or_muse_or_hst_pix": int((lvm_in["rvs18"] | lvm_in["muse"] | lvm_in["hst"]).sum()),
        "in_rvs24_or_muse_or_hst_pix": int((lvm_in["rvs24"] | lvm_in["muse"] | lvm_in["hst"]).sum()),
        "unique_vs_rvs18_muse_pix": int((~(lvm_in["rvs18"] | lvm_in["muse"])).sum()),
        "unique_vs_rvs18_muse_area_arcmin2": float((~(lvm_in["rvs18"] | lvm_in["muse"])).sum() * dA_lvm),
        "unique_vs_rvs24_muse_pix": int((~(lvm_in["rvs24"] | lvm_in["muse"])).sum()),
        "unique_vs_rvs24_muse_area_arcmin2": float((~(lvm_in["rvs24"] | lvm_in["muse"])).sum() * dA_lvm),
    }

    # Check the 36 LVM bins with centroid r < 362"
    lvm_x = np.asarray(lvm_k["x"], dtype=float)
    lvm_y = np.asarray(lvm_k["y"], dtype=float)
    lvm_r = np.hypot(lvm_x, lvm_y)
    lvm_v = np.asarray(lvm_k["v"], dtype=float)
    lvm_dv = np.asarray(lvm_k["dv"], dtype=float)
    lvm_sig_basis = np.asarray(lvm_k["sigma"], dtype=float)
    lvm_N = np.asarray(lvm_k["Nstars"], dtype=float)

    lvm_bin_in_rvs18 = np.zeros(len(lvm_k), dtype=float)
    lvm_bin_in_rvs24 = np.zeros(len(lvm_k), dtype=float)
    lvm_bin_in_muse = np.zeros(len(lvm_k), dtype=float)
    lvm_bin_in_hst = np.zeros(len(lvm_k), dtype=float)
    lvm_bin_area = np.zeros(len(lvm_k), dtype=float)
    bl_act = bl[lvm_act]
    for i in range(len(lvm_k)):
        mi = bl_act == (i + 1)
        ni = max(int(mi.sum()), 1)
        lvm_bin_area[i] = mi.sum() * dA_lvm
        lvm_bin_in_rvs18[i] = float(lvm_in["rvs18"][mi].sum()) / ni
        lvm_bin_in_rvs24[i] = float(lvm_in["rvs24"][mi].sum()) / ni
        lvm_bin_in_muse[i] = float(lvm_in["muse"][mi].sum()) / ni
        lvm_bin_in_hst[i] = float(lvm_in["hst"][mi].sum()) / ni

    inner36 = lvm_r < 362.0
    cov_summary["lvm_inner36"] = {
        "n_bins": int(inner36.sum()),
        "r_min_max": [float(lvm_r[inner36].min()), float(lvm_r[inner36].max())],
        "area_arcmin2": float(lvm_bin_area[inner36].sum()),
        "n_touching_rvs18": int((lvm_bin_in_rvs18[inner36] > 0).sum()),
        "n_touching_rvs24": int((lvm_bin_in_rvs24[inner36] > 0).sum()),
        "n_gt50pct_rvs24": int((lvm_bin_in_rvs24[inner36] >= 0.5).sum()),
        "n_touching_muse": int((lvm_bin_in_muse[inner36] > 0).sum()),
        "n_touching_hst": int((lvm_bin_in_hst[inner36] > 0).sum()),
        "n_gt50pct_hst": int((lvm_bin_in_hst[inner36] >= 0.5).sum()),
        "mean_frac_in_rvs24": float(lvm_bin_in_rvs24[inner36].mean()),
        "mean_frac_in_hst": float(lvm_bin_in_hst[inner36].mean()),
        "mean_frac_in_muse": float(lvm_bin_in_muse[inner36].mean()),
    }
    summary["coverage"] = cov_summary

    # ------------------------------------------------------------------
    # 2. Star overlap, RVS flux share, and N_eff per LVM bin
    # ------------------------------------------------------------------
    print("[2] Loading DR4 cone/members + RVS + MUSE for flux-share & star-overlap...", flush=True)
    rvs_df = pd.read_parquet(RVS_IN)
    rvs_df["xE"], rvs_df["yN"] = radec_to_east_north_arcsec(rvs_df["RAdeg"].values, rvs_df["DEdeg"].values)
    rvs_df["r_arcsec"] = np.hypot(rvs_df["xE"], rvs_df["yN"])
    rvs_df["dv_persp"] = los_perspective_term(rvs_df["xE"].values, rvs_df["yN"].values)
    rvs_df["RVel_corr"] = rvs_df["RVel"] - rvs_df["dv_persp"]

    # Blending excess exc = (G - G_RVS) - quad(bp_rp) fitted at R > 8' (exact inv/rvs/x13 recipe)
    rvs_df["gg"] = rvs_df["phot_g_mean_mag"] - rvs_df["grvs"]
    b_fit = rvs_df[np.isfinite(rvs_df["bp_rp"]) & np.isfinite(rvs_df["gg"]) & (rvs_df["R"] > 8.0)]
    co_gg = np.polyfit(b_fit["bp_rp"].values, b_fit["gg"].values, 2)
    rvs_df["blend_exc"] = rvs_df["gg"] - np.polyval(co_gg, rvs_df["bp_rp"].fillna(rvs_df["bp_rp"].median()).values)
    rvs_keep = rvs_df[rvs_df["keep"]].copy().reset_index(drop=True)

    # Load DR4 wide members + cone fluxes (for G, RP, BP flux share inside LVM footprint r < 1000")
    mem = pd.read_parquet(DR4_WIDE)
    cone_flux = pq.read_table(
        DR4_CONE,
        columns=[
            "source_id",
            "phot_g_mean_flux",
            "phot_rp_mean_flux",
            "phot_bp_mean_flux",
            "pmra_error",
            "pmdec_error",
            "pmra_pmdec_corr",
            "ruwe",
            "ipd_frac_multi_peak",
            "blended",
            "visibility_periods_used",
            "unreliable_astrometry",
        ],
    ).to_pandas()
    for col in ("ruwe", "ipd_frac_multi_peak", "blended", "visibility_periods_used", "unreliable_astrometry"):
        if isinstance(cone_flux[col].dtype, pd.api.extensions.ExtensionDtype):
            cone_flux[col] = cone_flux[col].astype("float64")

    # Merge only stars inside R < 18' for LVM flux share (very fast!)
    mem_lvm_zone = mem[(mem["R"] < 18.0) & (mem["P"] > 0.5)].merge(
        cone_flux[["source_id", "phot_g_mean_flux", "phot_rp_mean_flux", "phot_bp_mean_flux"]],
        on="source_id",
        how="left",
    )
    xE_m, yN_m = radec_to_east_north_arcsec(mem_lvm_zone["ra"].values, mem_lvm_zone["dec"].values)
    lvm_bid_mem = map_points_to_bins(xE_m, yN_m, apl, bl)
    lvm_bid_rvs_keep = map_points_to_bins(rvs_keep["xE"].values, rvs_keep["yN"].values, apl, bl)
    lvm_bid_rvs_all = map_points_to_bins(rvs_df["xE"].values, rvs_df["yN"].values, apl, bl)

    # Also attach cone fluxes to rvs_keep
    rvs_keep = rvs_keep.merge(
        cone_flux[["source_id", "phot_g_mean_flux", "phot_rp_mean_flux", "phot_bp_mean_flux"]],
        on="source_id",
        how="left",
    )

    n_lvm = len(lvm_k)
    n_dr4_mem = np.zeros(n_lvm, dtype=int)
    n_rvs_in_lvm = np.zeros(n_lvm, dtype=int)
    n_rvs_all_in_lvm = np.zeros(n_lvm, dtype=int)
    n_bright_g14 = np.zeros(n_lvm, dtype=int)
    n_bright_g15 = np.zeros(n_lvm, dtype=int)
    f_rvs_G = np.zeros(n_lvm, dtype=float)
    f_rvs_RP = np.zeros(n_lvm, dtype=float)
    f_rvs_BP = np.zeros(n_lvm, dtype=float)
    neff_G = np.zeros(n_lvm, dtype=float)
    neff_RP = np.zeros(n_lvm, dtype=float)
    neff_G_bright14 = np.zeros(n_lvm, dtype=float)
    rvs_v_in_lvm = np.full(n_lvm, np.nan)
    rvs_ev_in_lvm = np.full(n_lvm, np.nan)
    rvs_v_in_lvm_lw = np.full(n_lvm, np.nan)  # RP-flux-weighted mean RVS velocity in each LVM bin!

    fg_m = np.nan_to_num(mem_lvm_zone["phot_g_mean_flux"].values, nan=0.0)
    frp_m = np.nan_to_num(mem_lvm_zone["phot_rp_mean_flux"].values, nan=0.0)
    fbp_m = np.nan_to_num(mem_lvm_zone["phot_bp_mean_flux"].values, nan=0.0)
    gmag_m = mem_lvm_zone["phot_g_mean_mag"].values

    fg_r = np.nan_to_num(rvs_keep["phot_g_mean_flux"].values, nan=0.0)
    frp_r = np.nan_to_num(rvs_keep["phot_rp_mean_flux"].values, nan=0.0)
    fbp_r = np.nan_to_num(rvs_keep["phot_bp_mean_flux"].values, nan=0.0)
    vr_corr = rvs_keep["RVel_corr"].values
    er_rvs = rvs_keep["e_RVel"].values

    for i in range(n_lvm):
        bid = i + 1
        mm = lvm_bid_mem == bid
        mr = lvm_bid_rvs_keep == bid
        ma = lvm_bid_rvs_all == bid
        n_dr4_mem[i] = int(mm.sum())
        n_rvs_in_lvm[i] = int(mr.sum())
        n_rvs_all_in_lvm[i] = int(ma.sum())
        n_bright_g14[i] = int((mm & (gmag_m < 14.0)).sum())
        n_bright_g15[i] = int((mm & (gmag_m < 15.0)).sum())

        tot_g = float(fg_m[mm].sum())
        tot_rp = float(frp_m[mm].sum())
        tot_bp = float(fbp_m[mm].sum())
        if tot_g > 0:
            f_rvs_G[i] = float(fg_r[mr].sum()) / tot_g
            neff_G[i] = tot_g**2 / float(np.sum(fg_m[mm] ** 2))
        if tot_rp > 0:
            f_rvs_RP[i] = float(frp_r[mr].sum()) / tot_rp
            neff_RP[i] = tot_rp**2 / float(np.sum(frp_m[mm] ** 2))
        if tot_bp > 0:
            f_rvs_BP[i] = float(fbp_r[mr].sum()) / tot_bp
        mb14 = mm & (gmag_m < 14.0)
        if mb14.sum() > 0:
            s14 = float(fg_m[mb14].sum())
            neff_G_bright14[i] = s14**2 / float(np.sum(fg_m[mb14] ** 2))
        if mr.sum() >= 1:
            # Inverse-variance (intrinsic + meas) mean velocity of RVS stars in this LVM bin
            w_r = 1.0 / (lvm_sig_basis[i] ** 2 + er_rvs[mr] ** 2)
            rvs_v_in_lvm[i] = float(np.sum(w_r * vr_corr[mr]) / np.sum(w_r))
            rvs_ev_in_lvm[i] = float(1.0 / np.sqrt(np.sum(w_r)))
            if frp_r[mr].sum() > 0:
                rvs_v_in_lvm_lw[i] = float(np.sum(frp_r[mr] * vr_corr[mr]) / np.sum(frp_r[mr]))

    # Note: DR4 members P>0.5 reach G<20 (missing ~10-15% of total integrated light from faint MS stars G>20).
    # Unresolved faint stars add to sum(L_i) by factor (1 + f_unres) but negligibly to sum(L_i^2),
    # so true N_eff scales by (1 + f_unres)^2 ~ 1.25 if f_unres = 0.12 (sigma_shot scales by 1/(1+f_unres) ~ 0.89).
    sigma_shot_G = lvm_sig_basis / np.sqrt(np.clip(neff_G, 1.0, None))
    sigma_shot_RP = lvm_sig_basis / np.sqrt(np.clip(neff_RP, 1.0, None))
    dv_eff_G = np.hypot(lvm_dv, sigma_shot_G)
    dv_eff_RP = np.hypot(lvm_dv, sigma_shot_RP)

    summary["lvm_star_overlap_and_shot_noise"] = {
        "n_rvs_keep_in_lvm_pixels": int((lvm_bid_rvs_keep > 0).sum()),
        "n_rvs_all_in_lvm_pixels": int((lvm_bid_rvs_all > 0).sum()),
        "lvm_bins_with_ge1_rvs_keep": int((n_rvs_in_lvm >= 1).sum()),
        "lvm_bins_with_ge5_rvs_keep": int((n_rvs_in_lvm >= 5).sum()),
        "rvs_flux_share_G_pct": [float(x) for x in np.percentile(f_rvs_G, [10, 25, 50, 75, 90])],
        "rvs_flux_share_RP_pct": [float(x) for x in np.percentile(f_rvs_RP, [10, 25, 50, 75, 90])],
        "rvs_flux_share_BP_pct": [float(x) for x in np.percentile(f_rvs_BP, [10, 25, 50, 75, 90])],
        "rvs_flux_share_RP_outer71_med": float(np.median(f_rvs_RP[lvm_r >= 362.0])),
        "rvs_flux_share_RP_inner36_med": float(np.median(f_rvs_RP[lvm_r < 362.0])),
        "neff_G_pct": [float(x) for x in np.percentile(neff_G, [10, 25, 50, 75, 90])],
        "neff_RP_pct": [float(x) for x in np.percentile(neff_RP, [10, 25, 50, 75, 90])],
        "sigma_shot_G_pct": [float(x) for x in np.percentile(sigma_shot_G, [10, 25, 50, 75, 90])],
        "sigma_shot_RP_pct": [float(x) for x in np.percentile(sigma_shot_RP, [10, 25, 50, 75, 90])],
        "dv_reported_pct": [float(x) for x in np.percentile(lvm_dv, [10, 25, 50, 75, 90])],
        "dv_eff_RP_pct": [float(x) for x in np.percentile(dv_eff_RP, [10, 25, 50, 75, 90])],
        "corr_Nstars_vs_n_rvs": float(np.corrcoef(lvm_N, n_rvs_in_lvm)[0, 1]),
        "corr_Nstars_vs_neff_RP": float(np.corrcoef(lvm_N, neff_RP)[0, 1]),
        "corr_Nstars_vs_n_dr4_mem": float(np.corrcoef(lvm_N, n_dr4_mem)[0, 1]),
        "corr_Nstars_vs_area": float(np.corrcoef(lvm_N, lvm_bin_area)[0, 1]),
        "median_Nstars": float(np.median(lvm_N)),
        "median_n_rvs_per_Nstars": float(np.median(n_rvs_in_lvm / np.clip(lvm_N, 1, None))),
    }

    # ------------------------------------------------------------------
    # 3. LOS perspective verification + LVM vs RVS consistency
    # ------------------------------------------------------------------
    print("[3] Checking LOS perspective correction and LVM-RVS consistency...", flush=True)
    lvm_raw = Table.read(LVM_FITS)
    xE_lr, yN_lr = radec_to_east_north_arcsec(np.asarray(lvm_raw["RA"], float), np.asarray(lvm_raw["DEC"], float))
    pred_lr = los_perspective_term(xE_lr, yN_lr)
    diff_lr = np.asarray(lvm_raw["vlos"], float) - np.asarray(lvm_raw["vlos_corr"], float)
    inst_lr = np.char.strip(lvm_raw["Inst"].astype(str))
    persp_check = {}
    for inst in np.unique(inst_lr):
        m = inst_lr == inst
        A = np.column_stack([np.ones(m.sum()), pred_lr[m]])
        coef = np.linalg.lstsq(A, diff_lr[m], rcond=None)[0]
        resid = diff_lr[m] - A @ coef
        persp_check[str(inst)] = {
            "n": int(m.sum()),
            "intercept_kms": float(coef[0]),
            "slope": float(coef[1]),
            "rms_resid_kms": float(np.std(resid)),
        }

    # Compare RVS (perspective-corrected, centered on dipole v0) vs LVM in overlap bins
    # First fit dipole on RVS keep (all, 360-925", >=360", 360-2400") and LVM (all, >=362", <362")
    e_rvs_tot = np.hypot(rvs_keep["e_RVel"].values, 11.0)  # approximate intrinsic+meas weight for star dipole
    r_rvs = rvs_keep["r_arcsec"].values
    dipoles = {
        "lvm_all107_raw_dv": fit_los_dipole(lvm_x, lvm_y, lvm_v, lvm_dv),
        "lvm_all107_eff_RP": fit_los_dipole(lvm_x, lvm_y, lvm_v, dv_eff_RP),
        "lvm_outer71_eff_RP": fit_los_dipole(lvm_x[lvm_r >= 362], lvm_y[lvm_r >= 362], lvm_v[lvm_r >= 362], dv_eff_RP[lvm_r >= 362]),
        "lvm_inner36_eff_RP": fit_los_dipole(lvm_x[lvm_r < 362], lvm_y[lvm_r < 362], lvm_v[lvm_r < 362], dv_eff_RP[lvm_r < 362]),
        "rvs_all_uncorr": fit_los_dipole(rvs_keep["xE"].values, rvs_keep["yN"].values, rvs_keep["RVel"].values, e_rvs_tot),
        "rvs_all_persp_corr": fit_los_dipole(rvs_keep["xE"].values, rvs_keep["yN"].values, rvs_keep["RVel_corr"].values, e_rvs_tot),
        "rvs_360_925_uncorr": fit_los_dipole(
            rvs_keep["xE"].values[(r_rvs >= 360) & (r_rvs <= 925)],
            rvs_keep["yN"].values[(r_rvs >= 360) & (r_rvs <= 925)],
            rvs_keep["RVel"].values[(r_rvs >= 360) & (r_rvs <= 925)],
            e_rvs_tot[(r_rvs >= 360) & (r_rvs <= 925)],
        ),
        "rvs_360_925_persp_corr": fit_los_dipole(
            rvs_keep["xE"].values[(r_rvs >= 360) & (r_rvs <= 925)],
            rvs_keep["yN"].values[(r_rvs >= 360) & (r_rvs <= 925)],
            rvs_keep["RVel_corr"].values[(r_rvs >= 360) & (r_rvs <= 925)],
            e_rvs_tot[(r_rvs >= 360) & (r_rvs <= 925)],
        ),
        "rvs_ge360_persp_corr": fit_los_dipole(
            rvs_keep["xE"].values[r_rvs >= 360],
            rvs_keep["yN"].values[r_rvs >= 360],
            rvs_keep["RVel_corr"].values[r_rvs >= 360],
            e_rvs_tot[r_rvs >= 360],
        ),
        "rvs_360_2400_persp_corr": fit_los_dipole(
            rvs_keep["xE"].values[(r_rvs >= 360) & (r_rvs <= 2400)],
            rvs_keep["yN"].values[(r_rvs >= 360) & (r_rvs <= 2400)],
            rvs_keep["RVel_corr"].values[(r_rvs >= 360) & (r_rvs <= 2400)],
            e_rvs_tot[(r_rvs >= 360) & (r_rvs <= 2400)],
        ),
    }

    # Bin-by-bin comparison inside LVM bins (with >=3 RVS keep stars)
    v0_rvs = dipoles["rvs_all_persp_corr"]["v0_dipole"]
    v0_lvm = dipoles["lvm_all107_eff_RP"]["v0_dipole"]
    ov_m = n_rvs_in_lvm >= 3
    diff_iv = (lvm_v[ov_m] - v0_lvm) - (rvs_v_in_lvm[ov_m] - v0_rvs)
    diff_lw = (lvm_v[ov_m] - v0_lvm) - (rvs_v_in_lvm_lw[ov_m] - v0_rvs)
    # Note: LVM and RVS share giants (flux share ~50%), so covariance reduces their difference variance!
    # Still compare against independent variance sum and raw LVM dv.
    chi2_ov_raw = float(np.sum(diff_iv**2 / (lvm_dv[ov_m] ** 2 + rvs_ev_in_lvm[ov_m] ** 2)))
    chi2_ov_eff = float(np.sum(diff_iv**2 / (dv_eff_RP[ov_m] ** 2 + rvs_ev_in_lvm[ov_m] ** 2)))
    # Also correlate LVM vs RVS-in-LVM velocities!
    summary["lvm_vs_rvs_consistency"] = {
        "persp_unit_check": persp_check,
        "dipoles": dipoles,
        "lvm_bins_with_ge3_rvs": int(ov_m.sum()),
        "mean_diff_lvm_minus_rvs_iv_kms": float(np.mean(diff_iv)),
        "rms_diff_lvm_minus_rvs_iv_kms": float(np.sqrt(np.mean(diff_iv**2))),
        "rms_diff_lvm_minus_rvs_lw_kms": float(np.sqrt(np.mean(diff_lw**2))),
        "corr_lvm_vs_rvs_iv": float(np.corrcoef(lvm_v[ov_m], rvs_v_in_lvm[ov_m])[0, 1]),
        "corr_lvm_vs_rvs_lw": float(np.corrcoef(lvm_v[ov_m], rvs_v_in_lvm_lw[ov_m])[0, 1]),
        "chi2_per_bin_raw_dv": float(chi2_ov_raw / ov_m.sum()),
        "chi2_per_bin_eff_RP": float(chi2_ov_eff / ov_m.sum()),
    }

    # ------------------------------------------------------------------
    # 4. Model 012_002 error-model health (LVM shot-noise regression & RVS per-cell chi2)
    # ------------------------------------------------------------------
    print("[4] Analysing model 012_002 residuals for LVM and RVS...", flush=True)
    m012_path = OUTDIR / "model012_residuals.npz"
    if m012_path.exists():
        m012 = np.load(m012_path)
        # LVM: regress (v_data - mu_mod)^2 - dv^2 on 1/N_eff (RP and G)
        lvm_resid = m012["lvm_v_data"] - m012["lvm_mu_mod"]
        y_excess = lvm_resid**2 - lvm_dv**2
        # Normalize by sigma_basis^2 so slope should be ~1 if sigma_shot = sigma_basis / sqrt(N_eff)!
        x_inv_neff_rp = (lvm_sig_basis**2) / np.clip(neff_RP, 1.0, None)
        x_inv_neff_g = (lvm_sig_basis**2) / np.clip(neff_G, 1.0, None)
        x_inv_Nstars = (lvm_sig_basis**2) / np.clip(lvm_N, 1.0, None)

        def _linreg(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
            A = np.column_stack([np.ones(len(x)), x])
            c = np.linalg.lstsq(A, y, rcond=None)[0]
            r = y - A @ c
            s2 = float(np.sum(r**2) / max(len(x) - 2, 1))
            cov = s2 * np.linalg.pinv(A.T @ A)
            return {
                "intercept_kms2": float(c[0]),
                "e_intercept_kms2": float(np.sqrt(max(cov[0, 0], 0.0))),
                "slope": float(c[1]),
                "e_slope": float(np.sqrt(max(cov[1, 1], 0.0))),
                "r_corr": float(np.corrcoef(x, y)[0, 1]),
            }

        chi2_lvm_raw = float(np.sum((lvm_resid / lvm_dv) ** 2))
        chi2_lvm_eff_rp = float(np.sum((lvm_resid / dv_eff_RP) ** 2))
        chi2_lvm_eff_g = float(np.sum((lvm_resid / dv_eff_G) ** 2))
        # Empirical constant floor that yields chi2/N = 1
        emp_floor = float(np.sqrt(max(np.mean(lvm_resid**2 - lvm_dv**2), 0.0)))

        # RVS per-bin & per-cell breakdown
        rvs_chi2_cell = m012["rvs_chi2_cell"]  # (18, 26)
        rvs_chi2_bin = m012["rvs_chi2_bin"]  # (18,)
        rvs_vcent = m012["rvs_vcent"]
        rvs_losvd_d = m012["rvs_losvd_data"]
        rvs_dlosvd_d = m012["rvs_dlosvd_data"]
        rvs_mu_d = m012["rvs_mu_data"]
        rvs_mu_m = m012["rvs_mu_mod"]
        rvs_sig_d = m012["rvs_sig_data"]
        rvs_sig_m = m012["rvs_sig_mod"]
        rvs_x18 = np.asarray(rvs18_k["xbin"], float)
        rvs_y18 = np.asarray(rvs18_k["ybin"], float)
        rvs_r18 = np.hypot(rvs_x18, rvs_y18)
        rvs_n18 = np.asarray(rvs18_k["bin_flux"], float)
        rvs_dv_persp18 = los_perspective_term(rvs_x18, rvs_y18)

        # Check floor of dlosvd in RVS (tail cells vs core cells)
        dlosvd_floor = float(np.min(rvs_dlosvd_d))
        at_floor = rvs_dlosvd_d <= 1.05 * dlosvd_floor
        core_mask = np.abs(rvs_vcent[None, :] - rvs_mu_d[:, None]) <= 2.0 * rvs_sig_d[:, None]
        # Normalized mod_1d for direct comparison
        rvs_mod_norm = m012["rvs_mod_1d"] / np.clip(m012["rvs_mod_1d"].sum(axis=1, keepdims=True), 1e-12, None)
        # Per-bin table for RVS
        rvs_bin_rows = []
        for i in range(len(rvs18_k)):
            rvs_bin_rows.append(
                {
                    "bin": i + 1,
                    "r_arcsec": float(rvs_r18[i]),
                    "n_stars": int(rvs_n18[i]),
                    "v_data": float(rvs_mu_d[i]),
                    "v_mod": float(rvs_mu_m[i]),
                    "dv_persp": float(rvs_dv_persp18[i]),
                    "sig_data": float(rvs_sig_d[i]),
                    "sig_mod": float(rvs_sig_m[i]),
                    "chi2_total": float(rvs_chi2_bin[i]),
                    "chi2_per_cell": float(rvs_chi2_bin[i] / len(rvs_vcent)),
                    "chi2_core": float(rvs_chi2_cell[i, core_mask[i]].sum()),
                    "chi2_tail": float(rvs_chi2_cell[i, ~core_mask[i]].sum()),
                    "n_floor_cells": int(at_floor[i].sum()),
                    "chi2_floor_cells": float(rvs_chi2_cell[i, at_floor[i]].sum()),
                }
            )

        summary["model012_error_health"] = {
            "lvm": {
                "rms_resid_kms": float(np.sqrt(np.mean(lvm_resid**2))),
                "med_abs_resid_kms": float(np.median(np.abs(lvm_resid))),
                "rms_resid_inner36_kms": float(np.sqrt(np.mean(lvm_resid[inner36] ** 2))),
                "rms_resid_outer71_kms": float(np.sqrt(np.mean(lvm_resid[~inner36] ** 2))),
                "chi2_direct_raw_dv": chi2_lvm_raw,
                "chi2_per_bin_raw_dv": chi2_lvm_raw / n_lvm,
                "chi2_direct_eff_RP": chi2_lvm_eff_rp,
                "chi2_per_bin_eff_RP": chi2_lvm_eff_rp / n_lvm,
                "chi2_direct_eff_G": chi2_lvm_eff_g,
                "chi2_per_bin_eff_G": chi2_lvm_eff_g / n_lvm,
                "empirical_floor_kms": emp_floor,
                "reg_excess_vs_sigma2_over_neff_RP": _linreg(x_inv_neff_rp, y_excess),
                "reg_excess_vs_sigma2_over_neff_G": _linreg(x_inv_neff_g, y_excess),
                "reg_excess_vs_sigma2_over_Nstars": _linreg(x_inv_Nstars, y_excess),
            },
            "rvs": {
                "chi2_total": float(rvs_chi2_cell.sum()),
                "chi2_per_cell": float(rvs_chi2_cell.mean()),
                "chi2_core": float(rvs_chi2_cell[core_mask].sum()),
                "n_core_cells": int(core_mask.sum()),
                "chi2_core_per_cell": float(rvs_chi2_cell[core_mask].mean()),
                "chi2_tail": float(rvs_chi2_cell[~core_mask].sum()),
                "n_tail_cells": int((~core_mask).sum()),
                "chi2_tail_per_cell": float(rvs_chi2_cell[~core_mask].mean()),
                "dlosvd_min": dlosvd_floor,
                "n_at_floor": int(at_floor.sum()),
                "chi2_at_floor": float(rvs_chi2_cell[at_floor].sum()),
                "chi2_outside_r2400": float(rvs_chi2_bin[rvs_r18 > 2400].sum()),
                "n_bins_outside_r2400": int((rvs_r18 > 2400).sum()),
                "corr_resid_v_vs_dv_persp": float(np.corrcoef(rvs_mu_d - rvs_mu_m, rvs_dv_persp18)[0, 1]),
                "per_bin": rvs_bin_rows,
            },
        }
        plot_data["lvm_resid_012"] = lvm_resid
        plot_data["rvs_chi2_cell"] = rvs_chi2_cell
        plot_data["rvs_chi2_bin"] = rvs_chi2_bin
        plot_data["rvs_vcent"] = rvs_vcent
        plot_data["rvs_losvd_data"] = rvs_losvd_d
        plot_data["rvs_dlosvd_data"] = rvs_dlosvd_d
        plot_data["rvs_mod_norm"] = rvs_mod_norm
        plot_data["rvs_mu_data"] = rvs_mu_d
        plot_data["rvs_mu_mod"] = rvs_mu_m
        plot_data["rvs_sig_data"] = rvs_sig_d
        plot_data["rvs_sig_mod"] = rvs_sig_m
        plot_data["rvs_r18"] = rvs_r18
        plot_data["rvs_n18"] = rvs_n18
        plot_data["rvs_dv_persp18"] = rvs_dv_persp18
    else:
        emp_floor = 2.68

    # ------------------------------------------------------------------
    # 5. Fisher information on mean LOS velocity by radial annulus
    # ------------------------------------------------------------------
    print("[5] Computing Fisher information on mean LOS velocity per radial annulus...", flush=True)
    # Get actual mean-v errors for RVS-24, RVS-18, MUSE
    def _bayes_v_err(tbl: Table) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = np.hypot(np.asarray(tbl["xbin"], float), np.asarray(tbl["ybin"], float))
        n = np.asarray(tbl["bin_flux"], float)
        sig = np.asarray(tbl["sigma"], float)
        # Posterior uncertainty on mean v ~ sigma / sqrt(N) (and check vs LOSVD quadrature)
        if "dv" in tbl.colnames:
            dv = np.asarray(tbl["dv"], float)
        else:
            dv = sig / np.sqrt(np.clip(n, 1.0, None))
        return r, dv, n

    r_muse, dv_muse, n_muse = _bayes_v_err(muse_k)
    r_rvs18, dv_rvs18, n_rvs18 = _bayes_v_err(rvs18_k)
    r_rvs24, dv_rvs24, n_rvs24 = _bayes_v_err(rvs24_k)
    # For RVS-24 also pull actual posterior dmean from inv/rvs_blend/comparison_table.csv if present
    cmp_csv = W / "dr4std" / "inv" / "rvs_blend" / "comparison_table.csv"
    if cmp_csv.exists():
        cdf = pd.read_csv(cmp_csv)
        if len(cdf) == len(rvs24_k):
            dv_rvs24 = cdf["dmean_all"].values
            keep18_mask = r_rvs24 >= 360.0
            dv_rvs18 = dv_rvs24[keep18_mask]

    dv_lvm_emp = np.hypot(lvm_dv, emp_floor)
    annuli = [(0, 240), (240, 360), (360, 600), (600, 925), (925, 1800), (1800, 2700), (2700, 4500)]
    fisher_rows = []
    for r0, r1 in annuli:
        area_ann = float(np.pi * (r1**2 - r0**2) / 3600.0)  # arcmin^2
        row = {"r0": r0, "r1": r1, "annulus_area_arcmin2": area_ann}
        for tag, rr, err in [
            ("muse", r_muse, dv_muse),
            ("rvs18", r_rvs18, dv_rvs18),
            ("rvs24", r_rvs24, dv_rvs24),
            ("lvm_raw_dv", lvm_r, lvm_dv),
            ("lvm_eff_RP", lvm_r, dv_eff_RP),
            ("lvm_eff_emp", lvm_r, dv_lvm_emp),
        ]:
            m = (rr >= r0) & (rr < r1)
            info = float(np.sum(1.0 / err[m] ** 2)) if m.any() else 0.0
            row[f"{tag}_nbins"] = int(m.sum())
            row[f"{tag}_Iv"] = info
            row[f"{tag}_Iv_per_arcmin2"] = info / area_ann
        # Also star-level RVS keep Fisher info in annulus: sum 1/(sigma(r)^2 + e_i^2)
        mr_ann = (rvs_keep["r_arcsec"].values >= r0) & (rvs_keep["r_arcsec"].values < r1)
        if mr_ann.any():
            # smooth sigma estimate from RVS stars
            sig_est = max(rmad(rvs_keep["RVel_corr"].values[mr_ann]), 5.0)
            info_star = float(np.sum(1.0 / (sig_est**2 + rvs_keep["e_RVel"].values[mr_ann] ** 2)))
        else:
            info_star = 0.0
        row["rvs_keep_nstars"] = int(mr_ann.sum())
        row["rvs_keep_Iv_star"] = info_star
        fisher_rows.append(row)
    summary["fisher_info_by_annulus"] = fisher_rows

    # ------------------------------------------------------------------
    # 6. Inner 6 RVS bins: MUSE-RVS pairs and blending audit
    # ------------------------------------------------------------------
    print("[6] Auditing inner 6 RVS bins (MUSE-RVS overlap & G-G_RVS blending)...", flush=True)
    muse_all = pd.read_parquet(MUSE_ALL)
    muse_hq = muse_all[
        (muse_all["selection_hq_los"] == 1)
        & np.isfinite(muse_all["RAdeg"])
        & np.isfinite(muse_all["DEdeg"])
        & np.isfinite(muse_all["RVel"])
    ].reset_index(drop=True)
    c_rvs = SkyCoord(rvs_keep["RAdeg"].values * u.deg, rvs_keep["DEdeg"].values * u.deg)
    c_muse = SkyCoord(muse_hq["RAdeg"].values * u.deg, muse_hq["DEdeg"].values * u.deg)
    idx_m, sep_m, _ = c_rvs.match_to_catalog_sky(c_muse)
    match_mr = sep_m.arcsec < 0.5
    blend_by_r = []
    for r0, r1 in [(0, 180), (180, 360), (360, 600), (600, 925), (925, 1800), (1800, 4500)]:
        m = (rvs_keep["r_arcsec"].values >= r0) & (rvs_keep["r_arcsec"].values < r1)
        exc = rvs_keep["blend_exc"].values[m]
        blend_by_r.append(
            {
                "r0": r0,
                "r1": r1,
                "n": int(m.sum()),
                "med_blend_exc": float(np.nanmedian(exc)) if m.any() else np.nan,
                "frac_gt_0p4": float(np.mean(exc > 0.4)) if m.any() else np.nan,
                "frac_gt_0p6": float(np.mean(exc > 0.6)) if m.any() else np.nan,
                "n_muse_matches": int((m & match_mr).sum()),
            }
        )
    summary["rvs_inner_blending_and_muse_pairs"] = {
        "n_muse_hq_total": int(len(muse_hq)),
        "n_rvs_keep_muse_hq_pairs_lt_0p5as": int(match_mr.sum()),
        "n_pairs_r_lt_360": int((match_mr & (rvs_keep["r_arcsec"].values < 360.0)).sum()),
        "pairs_blend_exc": [float(x) for x in rvs_keep["blend_exc"].values[match_mr]],
        "pairs_dv_rvs_minus_muse": [
            float(rvs_keep["RVel"].values[i] - muse_hq["RVel"].values[idx_m[i]])
            for i in np.flatnonzero(match_mr)
        ],
        "blend_by_radius": blend_by_r,
    }

    # Save LVM & RVS per-bin arrays for plotting
    plot_data["lvm_x"] = lvm_x
    plot_data["lvm_y"] = lvm_y
    plot_data["lvm_r"] = lvm_r
    plot_data["lvm_v"] = lvm_v
    plot_data["lvm_dv"] = lvm_dv
    plot_data["lvm_sig_basis"] = lvm_sig_basis
    plot_data["lvm_Nstars"] = lvm_N
    plot_data["lvm_n_rvs"] = n_rvs_in_lvm
    plot_data["lvm_f_rvs_G"] = f_rvs_G
    plot_data["lvm_f_rvs_RP"] = f_rvs_RP
    plot_data["lvm_neff_G"] = neff_G
    plot_data["lvm_neff_RP"] = neff_RP
    plot_data["lvm_sigma_shot_RP"] = sigma_shot_RP
    plot_data["lvm_dv_eff_RP"] = dv_eff_RP
    plot_data["lvm_rvs_v_iv"] = rvs_v_in_lvm
    plot_data["lvm_rvs_ev_iv"] = rvs_ev_in_lvm
    plot_data["lvm_bin_in_rvs18"] = lvm_bin_in_rvs18
    plot_data["lvm_bin_in_rvs24"] = lvm_bin_in_rvs24
    plot_data["lvm_bin_in_muse"] = lvm_bin_in_muse
    plot_data["lvm_bin_in_hst"] = lvm_bin_in_hst
    plot_data["rvs24_x"] = np.asarray(rvs24_k["xbin"], float)
    plot_data["rvs24_y"] = np.asarray(rvs24_k["ybin"], float)
    plot_data["rvs24_r"] = r_rvs24
    plot_data["rvs24_v"] = np.asarray(rvs24_k["v"], float)
    plot_data["rvs24_sig"] = np.asarray(rvs24_k["sigma"], float)
    plot_data["rvs24_n"] = n_rvs24
    plot_data["rvs24_dv_persp"] = los_perspective_term(plot_data["rvs24_x"], plot_data["rvs24_y"])

    # ------------------------------------------------------------------
    # 7. PART B: Gaia DR4 Membership & Tidal Radius Audit
    # ------------------------------------------------------------------
    print("[7] Running Gaia DR4 Membership & Tidal Radius Audit...", flush=True)
    # 7a. Jacobi / tidal radius calculation
    # G = 4.30091e-3 pc Msun^-1 (km/s)^2
    G_PC = 4.30091e-3
    # Present R_GC ~ 6.4 kpc (Baumgardt & Vasiliev 2021 / Vasiliev & Baumgardt 2021),
    # pericentre r_peri ~ 1.35-1.60 kpc, apocentre r_apo ~ 7.0 kpc (e ~ 0.65), V_c ~ 220-235 km/s
    # Flat RC: r_J = (G M / (2 Omega^2))^(1/3), Omega = V_c / R_GC
    # Eccentric pericentre (King 1962 / Renaud 2011): r_J,peri = (G M / (Omega_p^2 * (3 + e) or 2*Omega_p^2))^(1/3)
    pc_per_arcsec = D_KPC * 1000.0 / ARCSEC_PER_RAD  # 0.0266357 pc/"
    jacobi = {}
    for M_cl in (3.5e6, 3.8e6, 4.0e6):
        row_j = {}
        for tag, R_kpc, Vc, fac in [
            ("present_R6p4_Vc220_flat2", 6.4, 220.0, 2.0),
            ("present_R6p4_Vc235_flat2", 6.4, 235.0, 2.0),
            ("present_R6p4_Vc235_kepler3", 6.4, 235.0, 3.0),
            ("peri_R1p5_Vc220_flat2", 1.5, 220.0, 2.0),
            ("peri_R1p5_Vc220_ecc3p65", 1.5, 220.0, 3.65),
        ]:
            omega = Vc / (R_kpc * 1000.0)  # (km/s)/pc
            r_pc = (G_PC * M_cl / (fac * omega**2)) ** (1.0 / 3.0)
            row_j[tag] = {
                "r_pc": float(r_pc),
                "r_arcsec": float(r_pc / pc_per_arcsec),
                "r_arcmin": float(r_pc / pc_per_arcsec / 60.0),
            }
        jacobi[f"M_{M_cl:.1e}"] = row_j
    summary["tidal_jacobi_radius"] = {
        "pc_per_arcsec_at_5p494kpc": float(pc_per_arcsec),
        "models": jacobi,
        "literature_reference": {
            "Harris2010_rt_arcsec": 2904.0,  # 48.4' King rt
            "deBoer2019_LIMEPY_rt_arcsec": 2820.0,  # ~47'
            "Baumgardt_Hilker2018_rt_pc_approx": 75.0,  # ~2816" at 5.494 kpc
            "OptionB_LIMEPY_doc17_rt_arcsec": 3630.0,
        },
    }

    # 7b. Membership & outlier audit for Gaia DR4 PM (veldist_input_dr4) & RVS (veldist_input_rvs)
    pm_df = pd.read_parquet(PM_IN)
    # Also load wide members_v2 + cone_flux for PM kinematics beyond 48' (out to 75'!)
    pm_r_edges = [3, 5, 8, 12, 16, 20, 25, 30, 36, 42, 48, 56, 65]  # arcmin
    pm_mem_rows = []
    for r0, r1 in zip(pm_r_edges[:-1], pm_r_edges[1:]):
        m_p = (pm_df["R_arcmin"] >= r0) & (pm_df["R_arcmin"] < r1)
        sub = pm_df[m_p]
        pm_mem_rows.append(
            {
                "r0_arcmin": r0,
                "r1_arcmin": r1,
                "r0_arcsec": r0 * 60,
                "r1_arcsec": r1 * 60,
                "n_pm_pack_input": int(len(sub)),
                "p_p05": float(np.percentile(sub["memberprob"], 5)) if len(sub) else np.nan,
                "p_p50": float(np.median(sub["memberprob"])) if len(sub) else np.nan,
                "exp_contam_frac": float(np.mean(1.0 - sub["memberprob"])) if len(sub) else np.nan,
                "med_ecut": float(np.median(sub["ecut"])) if len(sub) else np.nan,
            }
        )

    # Full wide DR4 PM kinematics (using members_v2.parquet pma_res, pmd_res + cone_flux quality cuts)
    # Apply same quality cuts as kinematics_cut.py (excluding only R ceiling so we see out to 75'!)
    mem_out = mem[(mem["R"] >= 3.0) & (mem["R"] <= 75.0) & (mem["P"] > 0.5)].merge(
        cone_flux[
            [
                "source_id",
                "pmra_error",
                "pmdec_error",
                "pmra_pmdec_corr",
                "ruwe",
                "ipd_frac_multi_peak",
                "blended",
                "visibility_periods_used",
                "unreliable_astrometry",
            ]
        ],
        on="source_id",
        how="inner",
    )
    cf_o = mem_out["astrometry_origin"].values == "crowded_field_source"
    ag_o = mem_out["astrometry_origin"].values == "all_source_astrometry"
    qual_o = (
        (mem_out["unreliable_astrometry"].values != 1)
        & ~(mem_out["ruwe"].values >= 1.4)
        & ~(mem_out["ipd_frac_multi_peak"].values > 10)
        & ~(mem_out["blended"].values > 0)
        & ~(mem_out["visibility_periods_used"].values < 10)
        & (cf_o | ag_o)
    )
    # Use approximate error scale s (1.12 CF, 1.5 AGIS outer; check sensitivity) and e < 0.15 mas/yr for clean outer kinematics
    # Better: match exact s from pm_df where available, and median outer s = 1.52 beyond 22'
    s_outer_med = float(np.median(pm_df.loc[pm_df["R_arcmin"] >= 22.0, "s"]))
    s_map = pm_df.set_index("source_id")["s"]
    s_raw = mem_out["source_id"].map(s_map).to_numpy(dtype=float)
    s_o = np.where(np.isfinite(s_raw), s_raw, np.where(cf_o, 1.12, s_outer_med))
    phi_o = np.arctan2(mem_out["y"].values, mem_out["x"].values)
    c_o, s_ph = np.cos(phi_o), np.sin(phi_o)
    vR_o = mem_out["pma_res"].values * c_o + mem_out["pmd_res"].values * s_ph
    vT_o = -mem_out["pma_res"].values * s_ph + mem_out["pmd_res"].values * c_o
    ca_o = s_o * mem_out["pmra_error"].values
    cd_o = s_o * mem_out["pmdec_error"].values
    rh_o = np.nan_to_num(mem_out["pmra_pmdec_corr"].values)
    Crr_o = ca_o**2 * c_o**2 + cd_o**2 * s_ph**2 + 2 * rh_o * ca_o * cd_o * c_o * s_ph
    Ctt_o = ca_o**2 * s_ph**2 + cd_o**2 * c_o**2 - 2 * rh_o * ca_o * cd_o * c_o * s_ph
    Crt_o = (cd_o**2 - ca_o**2) * c_o * s_ph + rh_o * ca_o * cd_o * (c_o**2 - s_ph**2)
    # Error cut: match veldist_input_dr4 inside 48', and s*e < 0.12 mas/yr (half outer sigma) beyond 48'
    in_pm_pack = mem_out["source_id"].isin(pm_df["source_id"]).values
    good_pm_wide = qual_o & (mem_out["P"].values > 0.9) & (in_pm_pack | ((mem_out["R"].values >= 45.0) & (np.sqrt(np.maximum(Crr_o, Ctt_o)) < 0.12)))

    pm_kin_edges = [3, 5, 7, 10, 13, 16, 20, 24, 29, 35, 42, 50, 60, 75]
    pm_rad_prof = []
    for r0, r1 in zip(pm_kin_edges[:-1], pm_kin_edges[1:]):
        m = good_pm_wide & (mem_out["R"].values >= r0) & (mem_out["R"].values < r1)
        m_p50 = qual_o & (mem_out["P"].values > 0.5) & (np.sqrt(np.maximum(Crr_o, Ctt_o)) < 0.15) & (mem_out["R"].values >= r0) & (mem_out["R"].values < r1)
        f = mle_2d_polar(vR_o[m], vT_o[m], Crr_o[m], Ctt_o[m], Crt_o[m])
        # Convert to km/s
        pm_rad_prof.append(
            {
                "r0_arcmin": r0,
                "r1_arcmin": r1,
                "r_mid_arcsec": float(np.sqrt(r0 * r1) * 60.0),
                "n": f["n"],
                "n_p50_check": int(m_p50.sum()),
                "frac_p05_09": float(((mem_out["P"].values[m_p50] < 0.9).mean())) if m_p50.sum() else np.nan,
                "sigR_kms": f["sigR"] * K_VEL,
                "e_sigR_kms": f["e_sigR"] * K_VEL,
                "sigT_kms": f["sigT"] * K_VEL,
                "e_sigT_kms": f["e_sigT"] * K_VEL,
                "sigT_over_sigR": float(f["sigT"] / f["sigR"]) if np.isfinite(f["sigR"]) and f["sigR"] > 0 else np.nan,
                "vR_kms": f["vR"] * K_VEL,
                "e_vR_kms": f["e_vR"] * K_VEL,
                "vT_kms": f["vT"] * K_VEL,
                "e_vT_kms": f["e_vT"] * K_VEL,
            }
        )

    # Azimuthal m=1 and m=2 harmonics of (vR, vT) in outer rings (tidal shear / streaming test!)
    pa_sky_o = np.degrees(np.arctan2(mem_out["x"].values, mem_out["y"].values)) % 360.0  # N through E
    pm_azim_rings = []
    for r0, r1 in [(10, 18), (18, 27), (27, 36), (36, 48), (48, 65)]:
        m = good_pm_wide & (mem_out["R"].values >= r0) & (mem_out["R"].values < r1)
        if m.sum() < 40:
            continue
        th = np.radians(pa_sky_o[m])
        # Fit vR(PA) = a0 + a1 cos PA + b1 sin PA + a2 cos 2PA + b2 sin 2PA (and same for vT)
        A = np.column_stack([np.ones(m.sum()), np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)])
        res_ring = {"r0_arcmin": r0, "r1_arcmin": r1, "n": int(m.sum())}
        for cname, vals, cvar in [("vR", vR_o[m] * K_VEL, (Crr_o[m] + 0.06) * K_VEL**2), ("vT", vT_o[m] * K_VEL, (Ctt_o[m] + 0.06) * K_VEL**2)]:
            w = 1.0 / cvar
            Aw = A * np.sqrt(w)[:, None]
            cov = np.linalg.pinv(Aw.T @ Aw)
            b = cov @ (Aw.T @ (vals * np.sqrt(w)))
            se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
            a1 = float(np.hypot(b[1], b[2]))
            e_a1 = float(np.sqrt(max((b[1]**2 * cov[1, 1] + b[2]**2 * cov[2, 2] + 2 * b[1] * b[2] * cov[1, 2]) / max(a1**2, 1e-12), 0.0)))
            a2 = float(np.hypot(b[3], b[4]))
            e_a2 = float(np.sqrt(max((b[3]**2 * cov[3, 3] + b[4]**2 * cov[4, 4] + 2 * b[3] * b[4] * cov[3, 4]) / max(a2**2, 1e-12), 0.0)))
            pa1 = float(np.degrees(np.arctan2(b[2], b[1])) % 360.0)
            pa2 = float((0.5 * np.degrees(np.arctan2(b[4], b[3]))) % 180.0)
            res_ring[cname] = {
                "m0_kms": float(b[0]),
                "e_m0": float(se[0]),
                "m1_amp_kms": a1,
                "e_m1": e_a1,
                "m1_pa_deg": pa1,
                "m2_amp_kms": a2,
                "e_m2": e_a2,
                "m2_pa_deg": pa2,
            }
        pm_azim_rings.append(res_ring)

    # 7c. RVS membership, outliers, and radial kinematics out to R_max = 72' (4,306")
    rvs_r_edges = [0, 3, 6, 9, 12, 16, 20, 25, 30, 38, 48, 72]
    rvs_rad_prof = []
    for r0, r1 in zip(rvs_r_edges[:-1], rvs_r_edges[1:]):
        ma = (rvs_df["R"] >= r0) & (rvs_df["R"] < r1) & (rvs_df["grvs"] <= 14.0)
        mk = (rvs_keep["R"] >= r0) & (rvs_keep["R"] < r1)
        mk9 = mk & (rvs_keep["P"] > 0.9)
        sub_k = rvs_keep[mk]
        sub_k9 = rvs_keep[mk9]
        f_all = mle_1d_gauss(sub_k["RVel_corr"].values, sub_k["e_RVel"].values)
        f_p9 = mle_1d_gauss(sub_k9["RVel_corr"].values, sub_k9["e_RVel"].values)
        dip = fit_los_dipole(sub_k["xE"].values, sub_k["yN"].values, sub_k["RVel_corr"].values, np.hypot(sub_k["e_RVel"].values, max(f_all["sig"] if np.isfinite(f_all["sig"]) else 8.0, 5.0))) if len(sub_k) >= 12 else {}
        rvs_rad_prof.append(
            {
                "r0_arcmin": r0,
                "r1_arcmin": r1,
                "r_mid_arcsec": float(np.sqrt(max(r0, 0.5) * r1) * 60.0),
                "n_grvs14_raw": int(ma.sum()),
                "n_clipped": int((ma & rvs_df["clipped"]).sum()),
                "n_rv_var": int((ma & rvs_df["rv_var"].fillna(False)).sum()),
                "n_keep": int(len(sub_k)),
                "n_keep_Pgt09": int(len(sub_k9)),
                "frac_keep_P_05_09": float((sub_k["P"] <= 0.9).mean()) if len(sub_k) else np.nan,
                "exp_contam_frac": float((1.0 - sub_k["P"]).mean()) if len(sub_k) else np.nan,
                "v_mean_kms": f_all["mu"],
                "e_v_mean_kms": f_all["e_mu"],
                "sig_los_kms": f_all["sig"],
                "e_sig_los_kms": f_all["e_sig"],
                "sig_los_Pgt09_kms": f_p9["sig"],
                "e_sig_los_Pgt09_kms": f_p9["e_sig"],
                "v_rot_kms": dip.get("v_rot_kms", np.nan),
                "e_v_rot_kms": dip.get("e_v_rot_kms", np.nan),
                "pa_kin_deg": dip.get("pa_kin_deg", np.nan),
                "e_pa_kin_deg": dip.get("e_pa_kin_deg", np.nan),
            }
        )

    # Check exact outer bin boundaries of Gaia PM pack (69 bins) and RVS-18 pack (18 bins)
    Xg, Yg, bg, _ = grids["gaia"]
    gaia_pack_bins = []
    for i in range(int(bg.max())):
        mi = bg == (i + 1)
        rr = np.hypot(Xg[mi], Yg[mi])
        gaia_pack_bins.append(
            {
                "bin": i + 1,
                "r_cen": float(np.hypot(gaia_pm_npz["xbin"][i], gaia_pm_npz["ybin"][i])),
                "r_pix_min": float(rr.min()),
                "r_pix_max": float(rr.max()),
                "nstar": int(gaia_pm_npz["nstarbin"][i]),
            }
        )
    Xr18, Yr18, br18, _ = grids["rvs18"]
    rvs_pack_bins = []
    for i in range(int(br18.max())):
        mi = br18 == (i + 1)
        rr = np.hypot(Xr18[mi], Yr18[mi])
        # Star-level P_mem in this RVS bin
        bid_star = map_points_to_bins(rvs_keep["xE"].values, rvs_keep["yN"].values, grids["rvs18"][3], br18)
        ms = bid_star == (i + 1)
        rvs_pack_bins.append(
            {
                "bin": i + 1,
                "r_cen": float(np.hypot(rvs18_k["xbin"][i], rvs18_k["ybin"][i])),
                "r_pix_min": float(rr.min()),
                "r_pix_max": float(rr.max()),
                "nstar": int(rvs18_k["bin_flux"][i]),
                "n_matched_keep": int(ms.sum()),
                "frac_P_lt_09": float((rvs_keep["P"].values[ms] < 0.9).mean()) if ms.any() else np.nan,
                "exp_contam_n": float((1.0 - rvs_keep["P"].values[ms]).sum()) if ms.any() else np.nan,
                "max_star_r_arcsec": float(rvs_keep["r_arcsec"].values[ms].max()) if ms.any() else np.nan,
            }
        )

    # 7d. DR4 Surface-Density Profile, MGE Residuals, Outer Gaussians, and Isophote b/a(R) & PA(R)
    print("[7d] Computing DR4 surface density, MGE residuals, and outer isophote shape/PA...", flush=True)
    # Use wide DR4 members (P sum) for G < 20 out to 6000" (100')
    mem_sd = mem[(mem["phot_g_mean_mag"] < 20.0) & np.isfinite(mem["P"])].copy()
    R_sd_as = mem_sd["R"].values * 60.0
    P_sd = mem_sd["P"].values
    # Sky PA (N through E): x is East, y is North
    pa_sd = np.arctan2(mem_sd["x"].values, mem_sd["y"].values)  # radians, N through E

    sd_edges = np.geomspace(200.0, 6000.0, 26)
    sd_rows = []
    for r0, r1 in zip(sd_edges[:-1], sd_edges[1:]):
        m = (R_sd_as >= r0) & (R_sd_as < r1)
        area = np.pi * (r1**2 - r0**2)  # arcsec^2
        sumP = float(P_sd[m].sum())
        errP = float(np.sqrt(np.sum(P_sd[m] ** 2)))
        n9 = int((P_sd[m] > 0.9).sum())
        r_mid = float(np.sqrt(r0 * r1))
        sd_rows.append(
            {
                "r0": float(r0),
                "r1": float(r1),
                "r_mid": r_mid,
                "sumP": sumP,
                "err_sumP": errP,
                "n_Pgt09": n9,
                "sigma_per_arcsec2": sumP / area,
                "e_sigma_per_arcsec2": errP / area,
            }
        )
    r_sd_mid = np.array([x["r_mid"] for x in sd_rows])
    sig_sd = np.array([x["sigma_per_arcsec2"] for x in sd_rows])
    # Evaluate MGE on same radii and tie normalization over 600-1500" (where completeness ~1 and inside r_t)
    mge_sb, mge_comp = eval_mge_circular_sb(mge_tbl, r_sd_mid)
    tie_m = (r_sd_mid >= 600.0) & (r_sd_mid <= 1500.0)
    scale_sd_to_mge = float(np.median(mge_sb[tie_m] / sig_sd[tie_m]))
    # Logarithmic slope d ln Sigma / d ln R
    dlnS = np.gradient(np.log(np.clip(sig_sd, 1e-12, None)), np.log(r_sd_mid))
    dlnM = np.gradient(np.log(np.clip(mge_sb, 1e-12, None)), np.log(r_sd_mid))
    for i, row in enumerate(sd_rows):
        row["sigma_tied_Lsun_pc2"] = float(sig_sd[i] * scale_sd_to_mge)
        row["e_sigma_tied_Lsun_pc2"] = float(row["e_sigma_per_arcsec2"] * scale_sd_to_mge)
        row["mge_Lsun_pc2"] = float(mge_sb[i])
        row["ratio_data_over_mge"] = float(sig_sd[i] * scale_sd_to_mge / mge_sb[i])
        row["dlnSigma_dlnR_data"] = float(dlnS[i])
        row["dlnSigma_dlnR_mge"] = float(dlnM[i])
        # Fraction of MGE SB from outermost Gaussian (sigma=1773") and outer two (867"+1773")
        row["mge_frac_g1773"] = float(mge_comp[-1, i] / mge_sb[i])
        row["mge_frac_g867_1773"] = float((mge_comp[-2, i] + mge_comp[-1, i]) / mge_sb[i])

    # Also evaluate MGE enclosed light fraction outside R (2D projected)
    I_m = np.asarray(mge_tbl["I"], float)
    s_m = np.asarray(mge_tbl["sigma"], float)
    q_m = np.asarray(mge_tbl["q"], float)
    L_each = 2.0 * np.pi * I_m * q_m * (s_m * pc_per_arcsec) ** 2
    L_tot = float(L_each.sum())
    mge_enc_outside = {}
    for Rc in (1200, 1800, 2100, 2400, 2700, 3000, 3600):
        # Approximate circular fraction outside Rc: exp(-Rc^2 / (2 s^2 q))
        frac_out = float(np.sum(L_each * np.exp(-(Rc**2) / (2.0 * s_m**2 * q_m))) / L_tot)
        mge_enc_outside[str(Rc)] = frac_out

    # Isophote m=2 ellipticity & PA from DR4 star counts (G<20, P-weighted) from 300" to 4800"
    iso_edges = [300, 450, 650, 900, 1200, 1600, 2000, 2500, 3100, 3800, 4800]
    iso_rows = []
    rng = np.random.default_rng(42)
    for r0, r1 in zip(iso_edges[:-1], iso_edges[1:]):
        m = (R_sd_as >= r0) & (R_sd_as < r1) & (P_sd > 0.5)
        w = P_sd[m]
        th = pa_sd[m]
        Wtot = float(w.sum())
        if Wtot < 30:
            continue
        c2 = float(np.sum(w * np.cos(2 * th)) / Wtot)
        s2 = float(np.sum(w * np.sin(2 * th)) / Wtot)
        # Note: standard Fourier amplitude a2 = 2*sqrt(c2^2 + s2^2) (since density ~ 1 + A2 cos(2(th - PA)) -> <cos 2th> = A2/2 cos 2PA)
        A2 = 2.0 * float(np.hypot(c2, s2))
        PA_iso = float((0.5 * np.degrees(np.arctan2(s2, c2))) % 180.0)
        # Local radial power-law slope n = -d ln Sigma / d ln R (approx via interpolation of dlnS)
        r_mid = float(np.sqrt(r0 * r1))
        n_slope = float(-np.interp(np.log(r_mid), np.log(r_sd_mid), dlnS))
        n_slope = max(n_slope, 1.0)
        # First-order relation: A2 = (n/2) * eps (for Sigma ~ R^-n on ellipse R_ell = R * (1 + eps/2 cos 2dth) -> eps = 2 A2 / n -> b/a = 1 - eps)
        # More accurately: A2_debiased = sqrt(max(A2^2 - 2*sig_A2^2, 0))
        sig_c2 = float(np.sqrt(np.sum((w * np.cos(2 * th)) ** 2)) / Wtot)
        sig_s2 = float(np.sqrt(np.sum((w * np.sin(2 * th)) ** 2)) / Wtot)
        sig_A2 = float(np.sqrt(2.0 * (sig_c2**2 + sig_s2**2)))
        # Bootstrap 200x for PA and A2 errors
        nb = 200
        idx_b = rng.integers(0, len(w), size=(nb, len(w)))
        wb = w[idx_b]
        c2b = np.sum(wb * np.cos(2 * th[idx_b]), axis=1) / np.sum(wb, axis=1)
        s2b = np.sum(wb * np.sin(2 * th[idx_b]), axis=1) / np.sum(wb, axis=1)
        A2b = 2.0 * np.hypot(c2b, s2b)
        PAb = (0.5 * np.degrees(np.arctan2(s2b, c2b))) % 180.0
        # Circular std of PA mod 180
        dPA = ((PAb - PA_iso + 90.0) % 180.0) - 90.0
        e_PA = float(np.std(dPA))
        e_A2 = float(np.std(A2b))
        eps = float(min(max(2.0 * A2 / n_slope, 0.0), 0.9))
        e_eps = float(2.0 * e_A2 / n_slope)
        iso_rows.append(
            {
                "r0": r0,
                "r1": r1,
                "r_mid": r_mid,
                "sumP": Wtot,
                "n_slope": n_slope,
                "A2": A2,
                "e_A2": e_A2,
                "snr_A2": float(A2 / max(e_A2, 1e-9)),
                "b_over_a": float(1.0 - eps),
                "e_b_over_a": e_eps,
                "pa_deg": PA_iso,
                "e_pa_deg": e_PA,
            }
        )

    # Also read gaia_dr4_inputs.npz s8_radial_table for direct comparison
    z_mge = np.load(MGE_INPUTS, allow_pickle=True)
    s8_tab = z_mge["s8_radial_table"]
    plot_data["s8_radial_table"] = s8_tab
    plot_data["sd_r_mid"] = r_sd_mid
    plot_data["sd_sigma_tied"] = np.array([x["sigma_tied_Lsun_pc2"] for x in sd_rows])
    plot_data["sd_e_sigma_tied"] = np.array([x["e_sigma_tied_Lsun_pc2"] for x in sd_rows])
    plot_data["sd_mge_sb"] = mge_sb
    plot_data["sd_mge_comp"] = mge_comp
    plot_data["sd_dlnS"] = dlnS
    plot_data["sd_dlnM"] = dlnM

    summary["gaia_dr4_membership_and_tidal"] = {
        "pm_membership_by_r": pm_mem_rows,
        "pm_radial_kinematics": pm_rad_prof,
        "pm_azimuthal_harmonics": pm_azim_rings,
        "rvs_radial_kinematics_and_membership": rvs_rad_prof,
        "gaia_pack_outermost_bins": sorted(gaia_pack_bins, key=lambda d: d["r_pix_max"], reverse=True)[:12],
        "rvs_pack_all18_bins": sorted(rvs_pack_bins, key=lambda d: d["r_cen"]),
        "surface_density_and_mge": sd_rows,
        "mge_enclosed_light_outside_R": mge_enc_outside,
        "mge_outer_gaussians": [
            {"sigma_arcsec": float(s_m[j]), "q": float(q_m[j]), "I": float(I_m[j]), "L_frac": float(L_each[j] / L_tot)}
            for j in range(len(s_m))
            if s_m[j] >= 90.0
        ],
        "isophotes_dr4_counts": iso_rows,
    }

    # ------------------------------------------------------------------
    # 8. Bonus: MUSE e_RVel calibration check vs APOGEE
    # ------------------------------------------------------------------
    print("[8] Running MUSE e_RVel calibration check vs APOGEE...", flush=True)
    ap_df = pd.read_parquet(APOGEE_IN)
    ap_ok = ap_df[
        np.isfinite(ap_df["VHELIO_AVG"])
        & np.isfinite(ap_df["RA"])
        & np.isfinite(ap_df["DEC"])
        & (ap_df["VERR"] > 0)
        & ((ap_df["NVISITS"] < 2) | (ap_df["VSCATTER"] < 1.0))
    ].reset_index(drop=True)
    # Match MUSE HQ LOS to APOGEE by position < 0.5" AND by gaia_id
    c_ap = SkyCoord(ap_ok["RA"].values * u.deg, ap_ok["DEC"].values * u.deg)
    idx_ma, sep_ma, _ = c_ap.match_to_catalog_sky(c_muse)
    m_pos = sep_ma.arcsec < 0.5
    dv_ma = muse_hq["RVel"].values[idx_ma[m_pos]] - ap_ok["VHELIO_AVG"].values[m_pos]
    em_ma = muse_hq["e_RVel"].values[idx_ma[m_pos]]
    ea_ma = ap_ok["VERR"].values[m_pos]
    ok_ma = np.isfinite(dv_ma) & (em_ma > 0) & (ea_ma > 0)
    dv_ma, em_ma, ea_ma = dv_ma[ok_ma], em_ma[ok_ma], ea_ma[ok_ma]
    # Clip 5-sigma outliers
    if len(dv_ma) >= 5:
        med_ma = float(np.median(dv_ma))
        good_ma = np.abs(dv_ma - med_ma) < 5.0 * max(rmad(dv_ma), 1.0)
        dv_c, em_c, ea_c = dv_ma[good_ma], em_ma[good_ma], ea_ma[good_ma]
        zp_ma = float(np.median(dv_c))
        z_ma = (dv_c - zp_ma) / np.hypot(em_c, ea_c)
        muse_apogee_cal = {
            "n_pos_matches_lt_0p5as": int(len(dv_ma)),
            "n_after_5sig_clip": int(len(dv_c)),
            "zp_muse_minus_apogee_kms": zp_ma,
            "e_zp_kms": float(1.2533 * rmad(dv_c) / np.sqrt(len(dv_c))),
            "rmad_dv_kms": rmad(dv_c),
            "med_e_muse_kms": float(np.median(em_c)),
            "med_e_apogee_kms": float(np.median(ea_c)),
            "rmad_z": rmad(z_ma),
            "std_z": float(np.std(z_ma)),
        }
    else:
        muse_apogee_cal = {"n_pos_matches_lt_0p5as": int(len(dv_ma))}
    # Also check MUSE HQ perspective correction + dipole
    xE_mu, yN_mu = radec_to_east_north_arcsec(muse_hq["RAdeg"].values, muse_hq["DEdeg"].values)
    dv_p_mu = los_perspective_term(xE_mu, yN_mu)
    e_mu_tot = np.hypot(muse_hq["e_RVel"].values, 15.0)
    muse_dip_uncorr = fit_los_dipole(xE_mu, yN_mu, muse_hq["RVel"].values, e_mu_tot)
    muse_dip_corr = fit_los_dipole(xE_mu, yN_mu, muse_hq["RVel"].values - dv_p_mu, e_mu_tot)
    summary["muse_audit"] = {
        "apogee_calibration": muse_apogee_cal,
        "persp_range_kms": [float(dv_p_mu.min()), float(dv_p_mu.max())],
        "persp_rms_kms": float(np.std(dv_p_mu)),
        "median_raw_kms": float(np.median(muse_hq["RVel"].values)),
        "dipole_uncorr": muse_dip_uncorr,
        "dipole_persp_corr": muse_dip_corr,
    }

    # Save JSON + NPZ
    with open(OUTDIR / "audit_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(OUTDIR / "audit_plot_data.npz", **plot_data)
    print(f"DONE in {time.perf_counter() - t0:.1f}s -> {OUTDIR / 'audit_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
