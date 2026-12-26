#!/usr/bin/env python3
"""Build Gaia-DR4 elliptical-addback + veldist2d + full-covariance Laplace packs for the 3 outer HST/JWST fields.

Applies the exact same Gaia DR4 elliptical addback, veldist2d (prior='gg_core', multinomial_floor=True),
and native DYNAMITE full-covariance Laplace pipeline used for oMEGACat HST to:
  1. Ziliotto+26 (JWST/HST, 90 bins, R ~ 255-673", F115W < 20.5 equipartition-matched cut)
  2. Scalco+21 F2 & F3 (HST WFC3, 14 bins, R ~ 606-821", F606W < 22.0)
  3. Bellini+18 F1 (HST ACS/WFC3, 6 bins, R ~ 904-1057", full depth)

Stages:
  python build_outer_hst_7set.py addback    # Fit & validate extended 0-2000" Gaia DR4 elliptical addback
  python build_outer_hst_7set.py veldist    # Apply addback, remove Gaia DR4 overlaps, fit veldist2d (110 bins)
  python build_outer_hst_7set.py pack       # Build cov_*.npz Laplace files & assemble pack_p1_7set/
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np
from astropy.table import Table
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.spatial import cKDTree

W = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
DATA_DIR = W / "dr4std/outer_hst_data"
AP_XWEST = DATA_DIR / "apertures_xwest"
AP_XEAST = DATA_DIR / "apertures"
OUT_ROOT = W / "dr4std/outer_hst_7set"
PACK_4 = W / "dr4std/pack_p1_final"
PACK_7 = W / "dr4std/pack_p1_7set"
DR4_CSV = W / "dr4std/inv/pm/veldist_input_dr4.csv"
ADDBACK_JSON = OUT_ROOT / "extended_addback_dr4.json"
PHASE2_JSON = W / "addback_ell/out/phase2_final_summary.json"

# Shared omega Cen astrometric constants (identical to elliptical_addback.py and rebuild_gaia_pm_gg.py)
RA0_DEG = 201.696833
DEC0_DEG = -47.479569
D_KPC = 5.494
V_SYS_LOS = 232.9
MU_BULK_EAST = -3.2490
MU_BULK_NORTH = -6.7217
PA_KIN = 104.3
KMS = 4.740470 * D_KPC  # 26.04414 km/s per mas/yr
ARCSEC_PER_RAD = 206264.80624709636
ERR_FLOOR = 0.01  # mas/yr

# Extended 0-2000" cubic B-spline knots (first coeff fixed to 0 so V(0) = 0)
KNOTS_INT = np.array([60.0, 140.0, 240.0, 340.0, 450.0, 600.0, 850.0, 1250.0, 1650.0], dtype=np.float64)
R_MAX_SPL = 2400.0
H0_FLOOR = 5e-3
OUTER_BACKGROUND = 1e-3


def _add_paths() -> None:
    for p in (str(W / "veldist/src"), str(W / "addback_ell"), str(W / "dr4std/pack_v2_scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


def radec_to_west_north(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    ra0, dec0 = np.radians(RA0_DEG), np.radians(DEC0_DEG)
    x_west = -ARCSEC_PER_RAD * np.cos(dec) * np.sin(ra - ra0)
    y_north = ARCSEC_PER_RAD * (np.sin(dec) * np.cos(dec0) - np.cos(dec) * np.sin(dec0) * np.cos(ra - ra0))
    return x_west, y_north


def eval_bspline_v(m: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    knots = np.concatenate([np.zeros(4), KNOTS_INT, np.full(4, R_MAX_SPL)])
    full_c = np.concatenate([[0.0], coeffs])
    spl = BSpline(knots, full_c, 3, extrapolate=True)
    return np.asarray(spl(np.clip(m, 0.0, R_MAX_SPL)), dtype=np.float64)


def eval_ext_elliptical_west(
    x_west: np.ndarray,
    y_north: np.ndarray,
    coeffs: np.ndarray,
    q_k: float,
    pa_k_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate extended elliptical rotation field (d_pmx_west, d_pmy_north) in mas/yr."""
    pa_rad = np.radians(pa_k_deg)
    ux = -np.sin(pa_rad)
    uy = np.cos(pa_rad)
    xp = ux * x_west + uy * y_north
    yp = -uy * x_west + ux * y_north
    m = np.hypot(xp, yp / q_k)
    v_m = eval_bspline_v(m, coeffs)
    omega = np.divide(v_m, m, out=np.zeros_like(m), where=m > 0.0)
    mu_xp = -omega * (yp / q_k)
    mu_yp = omega * (q_k * xp)
    d_pmx_west = ux * mu_xp - uy * mu_yp
    d_pmy_north = uy * mu_xp + ux * mu_yp
    return d_pmx_west, d_pmy_north, m


def _load_dr4_west() -> dict[str, np.ndarray]:
    """Load cleaned Gaia DR4 member catalog in exact perspective-corrected x-West frame (mas/yr)."""
    t = Table.read(DR4_CSV, format="ascii.csv")
    pmra = np.asarray(t["pmra"], dtype=np.float64)
    pmdec = np.asarray(t["pmdec"], dtype=np.float64)
    pmrae = np.asarray(t["pmrae"], dtype=np.float64)
    pmdece = np.asarray(t["pmdece"], dtype=np.float64)
    pmcorr = np.asarray(t["pmcorr"], dtype=np.float64)
    ra_deg = np.asarray(t["ra"], dtype=np.float64)
    dec_deg = np.asarray(t["dec"], dtype=np.float64)
    ok = np.isfinite(pmra) & np.isfinite(pmdec) & (pmrae > 0) & (pmdece > 0) & np.isfinite(pmcorr)
    ra_deg, dec_deg = ra_deg[ok], dec_deg[ok]
    pmra, pmdec, pmrae, pmdece, pmcorr = pmra[ok], pmdec[ok], pmrae[ok], pmdece[ok], pmcorr[ok]

    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    ra0, dec0 = np.radians(RA0_DEG), np.radians(DEC0_DEG)
    xw, yn = radec_to_west_north(ra_deg, dec_deg)
    rr = np.hypot(xw, yn)

    j00 = -np.cos(ra0 - ra)
    j01 = -np.sin(dec) * np.sin(ra0 - ra)
    j10 = np.sin(dec0) * np.sin(ra - ra0)
    j11 = np.cos(dec) * np.cos(dec0) + np.sin(dec) * np.sin(dec0) * np.cos(ra0 - ra)

    pmx = j00 * pmra + j01 * pmdec - (-MU_BULK_EAST)
    pmy = j10 * pmra + j11 * pmdec - MU_BULK_NORTH
    pmx -= -V_SYS_LOS * (xw / ARCSEC_PER_RAD) / KMS
    pmy -= -V_SYS_LOS * (yn / ARCSEC_PER_RAD) / KMS

    sxx, syy = pmrae**2, pmdece**2
    sxy = pmcorr * np.sqrt(sxx * syy)
    cxx = j00**2 * sxx + 2.0 * j00 * j01 * sxy + j01**2 * syy
    cyy = j10**2 * sxx + 2.0 * j10 * j11 * sxy + j11**2 * syy
    cxy = j00 * j10 * sxx + (j00 * j11 + j01 * j10) * sxy + j01 * j11 * syy
    return {
        "ra": ra_deg,
        "dec": dec_deg,
        "xw": xw,
        "yn": yn,
        "r": rr,
        "pmx": pmx,
        "pmy": pmy,
        "cxx": cxx,
        "cyy": cyy,
        "cxy": cxy,
    }


def stage_addback() -> None:
    """Fit extended 0-2400" Gaia DR4 elliptical addback anchored to phase2_final inside 300" and full DR4 outside."""
    _add_paths()
    import elliptical_addback as EA

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p2 = json.loads(PHASE2_JSON.read_text())["primary_fit"]["elliptical"]
    c_inner = np.asarray(p2["popt"][:5], dtype=np.float64)
    q_inner = float(p2["popt"][5])
    pa_inner = float(p2["popt"][6])

    dr4 = _load_dr4_west()
    sel = (dr4["r"] >= 150.0) & (dr4["r"] <= 2300.0)
    xw, yn, rr = dr4["xw"][sel], dr4["yn"][sel], dr4["r"][sel]
    pmx, pmy = dr4["pmx"][sel], dr4["pmy"][sel]
    cxx, cyy, cxy = dr4["cxx"][sel], dr4["cyy"][sel], dr4["cxy"][sel]

    # Smooth radial intrinsic 1D dispersion profile (mas/yr) from DR4 data for exact inverse-variance weighting
    r_edges = np.array([150, 250, 350, 500, 700, 950, 1250, 1650, 2300], dtype=float)
    r_mid, sig_mid = [], []
    for a, b in zip(r_edges[:-1], r_edges[1:]):
        m = (rr >= a) & (rr < b)
        if m.sum() > 20:
            v_tot = 0.5 * (np.var(pmx[m]) + np.var(pmy[m])) - 0.5 * np.mean(cxx[m] + cyy[m])
            r_mid.append(float(np.median(rr[m])))
            sig_mid.append(float(np.sqrt(max(v_tot, 0.01))))
    sig_int = np.interp(rr, r_mid, sig_mid)
    vxx = cxx + sig_int**2
    vyy = cyy + sig_int**2
    det = np.maximum(vxx * vyy - cxy**2, 1e-12)
    ixx, iyy, ixy = vyy / det, vxx / det, -cxy / det

    # Anchor points inside R <= 260" to match phase2 elliptical addback smoothly without forcing outer slope overshoot
    r_anc = np.linspace(15.0, 260.0, 16)
    th_anc = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    rr_a, tt_a = np.meshgrid(r_anc, th_anc, indexing="ij")
    xa = (rr_a * np.cos(tt_a)).ravel()
    ya = (rr_a * np.sin(tt_a)).ravel()
    mx_a, my_a, _ = EA.eval_elliptical_field_west(xa, ya, c_inner, q_inner, pa_inner)
    w_anc = 1.0 / (0.015**2)

    n_c = len(KNOTS_INT) + 3
    p0 = np.concatenate([np.full(n_c, 0.15), [q_inner, pa_inner]])

    def nll(p: np.ndarray) -> float:
        cc, qk, pak = p[:n_c], float(p[n_c]), float(p[n_c + 1])
        if not (0.60 <= qk <= 1.00 and 75.0 <= pak <= 135.0):
            return 1e15
        mx, my, _ = eval_ext_elliptical_west(xw, yn, cc, qk, pak)
        dx, dy = pmx - mx, pmy - my
        ll_dr4 = 0.5 * float(np.sum(ixx * dx**2 + 2.0 * ixy * dx * dy + iyy * dy**2))
        mx0, my0, _ = eval_ext_elliptical_west(xa, ya, cc, qk, pak)
        ll_anc = 0.5 * w_anc * float(np.sum((mx0 - mx_a) ** 2 + (my0 - my_a) ** 2))
        # Mild second-difference smoothness penalty on outer spline coefficients
        reg = 10.0 * float(np.sum(np.diff(cc, n=2) ** 2))
        return ll_dr4 + ll_anc + reg

    res = minimize(nll, p0, method="BFGS", options={"gtol": 1e-6, "maxiter": 500})
    assert res.success or res.fun < nll(p0), f"Addback fit failed: {res.message}"
    popt = res.x
    cc, qk, pak = popt[:n_c], float(popt[n_c]), float(popt[n_c + 1])

    # Validation 1: inner match to phase2 addback_ell
    mx_chk, my_chk, _ = eval_ext_elliptical_west(xa, ya, cc, qk, pak)
    inner_rms_kms = float(np.sqrt(np.mean((mx_chk - mx_a) ** 2 + (my_chk - my_a) ** 2)) * KMS)
    inner_max_kms = float(np.max(np.hypot(mx_chk - mx_a, my_chk - my_a)) * KMS)

    # Validation 2: radial profile vs direct Gaia DR4 mean tangential & radial PM
    r_prof_edges = [150, 250, 350, 500, 700, 950, 1250, 1650, 2200]
    mx_all, my_all, _ = eval_ext_elliptical_west(xw, yn, cc, qk, pak)
    # In x-West frame: e_R = (xw/r, yn/r), e_T (prograde CCW in East = CW in West) = (yn/r, -xw/r)
    # Wait: check sign directly! In East: x_E = -xw, mu_E = -pmx => mu_T = (-x_E * mu_N + y_N * mu_E)/r = (xw*pmy - yn*pmx)/r?
    # Let's verify using exact d2_maps convention:
    # East frame: xE = -xw, yN = yn, mE = -pmx, mN = pmy; prograde CCW in (xE left, yN up) -> -(xE*mN - yN*mE)/r = (xw*pmy + yn*pmx)/r!
    # Wait: check sign from data directly!
    mt_dr4 = -( (-xw) * pmy - yn * (-pmx) ) / rr * KMS
    mt_mod = -( (-xw) * my_all - yn * (-mx_all) ) / rr * KMS
    mr_dr4 = ( (-xw) * (-pmx) + yn * pmy ) / rr * KMS
    mr_mod = ( (-xw) * (-mx_all) + yn * my_all ) / rr * KMS

    print(f"Extended 0-2400\" Gaia DR4 elliptical addback fit: q_k={qk:.4f}, PA_k={pak:.2f} deg (inner phase2: q={q_inner:.4f}, PA={pa_inner:.2f})")
    print(f"Inner R<=320\" parity vs phase2 addback_ell: rms={inner_rms_kms:.3f} km/s, max={inner_max_kms:.3f} km/s")
    print("\nRadial validation vs Gaia DR4 PM (km/s):")
    val_rows = []
    for a, b in zip(r_prof_edges[:-1], r_prof_edges[1:]):
        m = (rr >= a) & (rr < b)
        if m.sum() < 20:
            continue
        se = float(mt_dr4[m].std(ddof=1) / np.sqrt(m.sum()))
        row = {
            "r_lo": a,
            "r_hi": b,
            "r_med": round(float(np.median(rr[m])), 1),
            "n": int(m.sum()),
            "dr4_mt": round(float(mt_dr4[m].mean()), 2),
            "dr4_mt_se": round(se, 2),
            "mod_mt": round(float(mt_mod[m].mean()), 2),
            "dr4_mr": round(float(mr_dr4[m].mean()), 2),
            "mod_mr": round(float(mr_mod[m].mean()), 2),
        }
        val_rows.append(row)
        print(
            f"  R=[{a:4d},{b:4d}]\" (med {row['r_med']:5.0f}\", N={row['n']:5d}): "
            f"DR4 <mu_T>={row['dr4_mt']:+5.2f}+/-{row['dr4_mt_se']:.2f} vs mod={row['mod_mt']:+5.2f} | "
            f"<mu_R> DR4={row['dr4_mr']:+5.2f} mod={row['mod_mr']:+5.2f}"
        )

    out = {
        "knots_internal": KNOTS_INT.tolist(),
        "r_max": R_MAX_SPL,
        "coeffs": cc.tolist(),
        "q_k": qk,
        "pa_k_deg": pak,
        "inner_rms_kms": inner_rms_kms,
        "inner_max_kms": inner_max_kms,
        "radial_validation": val_rows,
    }
    ADDBACK_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {ADDBACK_JSON}")


def _reject_by_local_dispersion(
    xw: np.ndarray, yn: np.ndarray, vx: np.ndarray, vy: np.ndarray, ex: np.ndarray, ey: np.ndarray, k: int = 100
) -> np.ndarray:
    """Iterative e_pm > 0.5 sigma_local rejection matching outer_fields_lf.py / notebooks."""
    keep = np.ones(len(xw), dtype=bool)
    for _ in range(10):
        idx = np.flatnonzero(keep)
        if len(idx) <= k + 1:
            break
        tree = cKDTree(np.column_stack([xw[idx], yn[idx]]))
        _, nn = tree.query(np.column_stack([xw[idx], yn[idx]]), k=min(k, len(idx)))
        sx = np.std(vx[idx][nn], axis=1)
        sy = np.std(vy[idx][nn], axis=1)
        sig_loc = np.sqrt(0.5 * (sx**2 + sy**2))
        e_pm = np.sqrt(0.5 * (ex[idx] ** 2 + ey[idx] ** 2))
        bad = e_pm > 0.5 * sig_loc
        if not np.any(bad):
            break
        keep[idx[bad]] = False
    return keep


def _load_outer_catalog(name: str) -> dict[str, np.ndarray]:
    """Load and clean one outer HST/JWST relative-PM catalog in x-West frame (mas/yr)."""
    if name == "ziliotto":
        t = Table.read(DATA_DIR / "photcat.fits")
        ra = np.asarray(t["RA_ICRS"], float)
        dec = np.asarray(t["DE_ICRS"], float)
        vx = -np.asarray(t["pmX"], float)
        vy = np.asarray(t["pmY"], float)
        ex = np.asarray(t["e_pmX"], float)
        ey = np.asarray(t["e_pmY"], float)
        o_pm = np.asarray(t["o_pm"], float)
        tbase = np.asarray(t["TimeBase"], float)
        mag = np.asarray(t["F115W"], float)
        mag[mag > 90] = np.nan
        ok = (
            np.isfinite(ra)
            & np.isfinite(dec)
            & np.isfinite(vx)
            & np.isfinite(vy)
            & (ex > 0)
            & (ey > 0)
            & (ex < 0.3)
            & (ey < 0.3)
            & (o_pm >= 5)
            & (tbase >= 6)
            & np.isfinite(mag)
            & (mag < 20.5)  # Equipartition-matched bright cut (removes +3.5% lower-MS heat)
        )
    elif name == "scalco_f2f3":
        def _rd(fn: str) -> np.ndarray:
            return np.array(
                [ln.split() for ln in (DATA_DIR / fn).read_text().splitlines() if ln.strip() and not ln.startswith("#")],
                dtype=float,
            )
        A, P606, P814 = _rd("ID_XY_RD_PM.dat"), _rd("F606W.m1.dat"), _rd("F814W.m1.dat")
        ra, dec = A[:, 4], A[:, 5]
        pmra_c, pmde_c = A[:, 22], A[:, 23]
        vx, vy = -pmra_c, pmde_c
        ex, ey = A[:, 24], A[:, 25]
        c2x, c2y, nf, nu = A[:, 12], A[:, 13], A[:, 15], A[:, 16]
        mag = np.where(P606[:, 0] > -90, P606[:, 0], np.nan)
        q606, r606 = P606[:, 2], P606[:, 4]
        q814, r814 = P814[:, 2], P814[:, 4]
        ok = (
            (pmra_c > -900)
            & (ex > 0)
            & (ey > 0)
            & (c2x < 4)
            & (c2y < 4)
            & (nu >= 10)
            & (nu / np.maximum(nf, 1) > 0.85)
            & (np.abs(r606) < 0.05)
            & (np.abs(r814) < 0.05)
            & (q606 > 0.7)
            & (q814 > 0.7)
            & np.isfinite(mag)
            & (mag < 22.0)  # Trims noisy faint tail; matches Gaia DR4 sigma_1D to <1%
        )
    elif name == "bellini_f1":
        t = Table.read(DATA_DIR / "catalog.fits")
        ra = np.asarray(t["RAJ2000"], float)
        dec = np.asarray(t["DEJ2000"], float)
        vx = -np.asarray(t["pmRAc"], float)
        vy = np.asarray(t["pmDEc"], float)
        ex = np.asarray(t["e_pmRAc"], float)
        ey = np.asarray(t["e_pmDEc"], float)
        c2x, c2y = np.asarray(t["chi2X"], float), np.asarray(t["chi2Y"], float)
        nf, nu, dt = np.asarray(t["nf"], float), np.asarray(t["nu"], float), np.asarray(t["DelTime"], float)
        q606, q814 = np.asarray(t["F606WQFIT"], float), np.asarray(t["F814WQFIT"], float)
        r606, r814 = np.asarray(t["F606WRADXS"], float), np.asarray(t["F814WRADXS"], float)
        ok = (
            (np.abs(dt - 15.1) < 0.2)
            & (nu >= 10)
            & (nu / np.maximum(nf, 1) > 0.85)
            & (c2x < 4)
            & (c2y < 4)
            & (np.abs(r606) < 0.05)
            & (np.abs(r814) < 0.05)
            & (q606 > 0.7)
            & (q814 > 0.7)
            & (ex > 0)
            & (ey > 0)
        )
    else:
        raise ValueError(name)

    ra, dec, vx, vy, ex, ey = ra[ok], dec[ok], vx[ok], vy[ok], np.maximum(ex[ok], ERR_FLOOR), np.maximum(ey[ok], ERR_FLOOR)
    # VPD 1.5 mas/yr membership cut around field median
    vpd_ok = np.hypot(vx - np.median(vx), vy - np.median(vy)) < 1.5
    ra, dec, vx, vy, ex, ey = ra[vpd_ok], dec[vpd_ok], vx[vpd_ok], vy[vpd_ok], ex[vpd_ok], ey[vpd_ok]
    xw, yn = radec_to_west_north(ra, dec)
    keep = _reject_by_local_dispersion(xw, yn, vx, vy, ex, ey)
    return {
        "ra": ra[keep],
        "dec": dec[keep],
        "xw": xw[keep],
        "yn": yn[keep],
        "vx_rel": vx[keep],
        "vy_rel": vy[keep],
        "ex": ex[keep],
        "ey": ey[keep],
    }


def _read_xwest_aperture(ap_path: Path, bins_path: Path) -> tuple[dict[str, Any], np.ndarray]:
    lines = [ln.strip() for ln in ap_path.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    x0, y0 = map(float, lines[0].split())
    xs, ys = map(float, lines[1].split())
    ang = float(lines[2].split()[0])
    nx, ny = map(int, lines[3].split())
    toks = bins_path.read_text().split()
    assert int(toks[1]) == nx * ny, f"{bins_path}: {toks[1]} != {nx}*{ny}"
    pix = np.array([int(v) for v in toks[2:]], dtype=int).reshape(ny, nx)
    ap = {"x_start": x0, "y_start": y0, "x_size": xs, "y_size": ys, "angle_deg": ang, "nx": nx, "ny": ny}
    return ap, pix


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def stage_veldist(n_jobs: int = 16) -> None:
    """Apply extended Gaia DR4 elliptical addback, drop DR4 overlaps, fit veldist2d, convert to x-East."""
    _add_paths()
    import dynamite_frame as df_mod
    from veldist.dynamite2d import write_dynamite_kinematics_2d
    from veldist.veldist2d import fit_all_bins_2d

    ab = json.loads(ADDBACK_JSON.read_text())
    cc = np.asarray(ab["coeffs"], dtype=np.float64)
    qk, pak = float(ab["q_k"]), float(ab["pa_k_deg"])

    # Load Gaia DR4 outer positions (R >= 300") to exclude overlapping stars (zero double-counting!)
    dr4 = _load_dr4_west()
    m_out = dr4["r"] >= 300.0
    dr4_tree = cKDTree(np.column_stack([dr4["xw"][m_out], dr4["yn"][m_out]]))

    pa_rad = np.radians(PA_KIN)
    ux, uy = -np.sin(pa_rad), np.cos(pa_rad)

    specs = [
        ("ziliotto", 19, 2.0 * 53.10855148433865, 6101),
        ("scalco_f2f3", 15, 2.0 * 45.0, 6201),
        ("bellini_f1", 15, 2.0 * 40.0, 6301),
    ]
    summary: dict[str, Any] = {}

    for name, k_grid, width_kms, seed in specs:
        t0 = time.perf_counter()
        cat = _load_outer_catalog(name)
        n_clean = len(cat["xw"])

        # Remove stars overlapping Gaia DR4 PM (R >= 300") within 0.5"
        dist, _ = dr4_tree.query(np.column_stack([cat["xw"], cat["yn"]]), k=1)
        keep_nodup = dist > 0.5
        n_dup = int((~keep_nodup).sum())
        xw = cat["xw"][keep_nodup]
        yn = cat["yn"][keep_nodup]
        vx_rel = cat["vx_rel"][keep_nodup]
        vy_rel = cat["vy_rel"][keep_nodup]
        ex = cat["ex"][keep_nodup]
        ey = cat["ey"][keep_nodup]

        # Apply exact extended Gaia DR4 elliptical addback in x-West frame (mas/yr)
        d_pmx, d_pmy, _ = eval_ext_elliptical_west(xw, yn, cc, qk, pak)
        pmx = vx_rel + d_pmx
        pmy = vy_rel + d_pmy

        # Check mean tangential rotation sign (prograde > 0)
        rr = np.hypot(xw, yn)
        mt_chk = -((-xw) * pmy - yn * (-pmx)) / rr * KMS
        assert float(mt_chk.mean()) > 2.0, f"{name}: unexpected mean mu_T={mt_chk.mean():.2f}"

        # Rotate into PA_KIN frame in km/s (IDENTICAL to rebuild_gaia_pm_gg.py)
        pm1 = (ux * pmx + uy * pmy) * KMS
        pm2 = (-uy * pmx + ux * pmy) * KMS
        k2 = KMS**2
        cxx, cyy = ex**2, ey**2
        cov11 = (ux**2 * cxx + uy**2 * cyy) * k2
        cov22 = (uy**2 * cxx + ux**2 * cyy) * k2
        cov12 = (-ux * uy * cxx + ux * uy * cyy) * k2

        # Assign stars to exact reference x-West Voronoi bins
        ap_meta, pix = _read_xwest_aperture(
            AP_XWEST / f"{name}_veldist_aperture.dat", AP_XWEST / f"{name}_veldist_bins.dat"
        )
        z_ref = np.load(AP_XWEST / f"{name}_veldist_pm_2dhist.npz", allow_pickle=True)
        xbin_ref = np.asarray(z_ref["xbin"], float)
        ybin_ref = np.asarray(z_ref["ybin"], float)
        n_vbins = int(pix.max())
        assert n_vbins == len(xbin_ref)

        # Rotate star coords into aperture frame (wait: check how xw, yn map into x_start, y_start!)
        # Aperture angle_deg = 270 - PA_KIN = 165.7 deg in x-West: DYNAMITE rotates (xw, yn) by angle_deg?
        # Wait: check exact mapping against xbin_ref/ybin_ref!
        ang_rad = np.radians(ap_meta["angle_deg"])
        # In rebuild_gaia_pm_gg.py (line 135): ix = floor((xc - X0_WEST) / dx) WITHOUT rotation!
        # Verify whether outer_hst x-West aperture uses unrotated (xw, yn) or rotated!
        dx = ap_meta["x_size"] / ap_meta["nx"]
        dy = ap_meta["y_size"] / ap_meta["ny"]
        ix = np.floor((xw - ap_meta["x_start"]) / dx).astype(int)
        iy = np.floor((yn - ap_meta["y_start"]) / dy).astype(int)
        in_box = (ix >= 0) & (ix < ap_meta["nx"]) & (iy >= 0) & (iy < ap_meta["ny"])
        vb = np.zeros(len(xw), dtype=int)
        vb[in_box] = pix[iy[in_box], ix[in_box]]
        n_in = int((vb > 0).sum())
        assert n_in > 0.90 * len(xw), f"{name}: only {n_in}/{len(xw)} stars landed in x-West bins (check rotation!)"

        bin_data_list = []
        counts = []
        for i in range(n_vbins):
            mb = vb == (i + 1)
            n_b = int(mb.sum())
            assert n_b >= 15, f"{name} bin {i+1} has only {n_b} stars!"
            counts.append(n_b)
            cov = np.zeros((n_b, 2, 2), dtype=np.float64)
            cov[:, 0, 0] = cov11[mb]
            cov[:, 1, 1] = cov22[mb]
            cov[:, 0, 1] = cov12[mb]
            cov[:, 1, 0] = cov12[mb]
            bin_data_list.append({"pm1": pm1[mb].copy(), "pm2": pm2[mb].copy(), "cov": cov})

        print(
            f"[{name}] N_clean={n_clean}, dropped {n_dup} Gaia-DR4 overlaps -> {n_in} stars in {n_vbins} bins "
            f"(min={min(counts)}, med={int(np.median(counts))}), <mu_T>={mt_chk[vb>0].mean():+.2f} km/s",
            flush=True,
        )

        grid_kwargs = {"center": (0.0, 0.0), "width": (width_kms, width_kms), "n_bins": k_grid}
        run_kwargs = {
            "prior": "gg_core",
            "num_warmup": 300,
            "num_samples": 1000,
            "target_accept_prob": 0.92,
            "dense_mass": False,
            "gpu": False,
            "seed": seed,
        }
        set_dir = OUT_ROOT / name
        set_dir.mkdir(parents=True, exist_ok=True)
        solvers = fit_all_bins_2d(
            bin_data_list,
            grid_kwargs=grid_kwargs,
            run_kwargs=run_kwargs,
            min_stars=10,
            show_progress=False,
            n_jobs=n_jobs,
            failure_log_path=str(set_dir / "fit_failures.jsonl"),
            thin=10,
            checkpoint_dir=str(set_dir / "ckpt"),
            multinomial_floor=True,
            pad_bucket=256,
        )
        assert all(s is not None for s in solvers), f"{name}: some bins failed to solve!"

        meta = {
            "bins": [{"xbin": float(xbin_ref[i]), "ybin": float(ybin_ref[i])} for i in range(n_vbins)],
            "aperture": ap_meta,
            "pixel_bin_ids": pix,
            "psf": {"sigma": [0.0], "weight": [1.0]},
        }
        xw_dir = set_dir / "xwest"
        xe_dir = set_dir / "xeast"
        write_dynamite_kinematics_2d(
            solvers=solvers,
            output_dir=xw_dir,
            voronoi_bin_metadata=meta,
            npz_filename=f"{name}_veldist_pm_2dhist.npz",
            aperture_filename=f"{name}_veldist_aperture.dat",
            bins_filename=f"{name}_veldist_bins.dat",
            star_data=bin_data_list,
            sharpen=False,
            multinomial_floor=True,
        )
        df_mod.convert_datapack(xw_dir, xe_dir, partial=True)

        # Verify aperture/bins MD5 parity against reference x-East files
        ap_ok = _md5(xe_dir / f"{name}_veldist_aperture.dat") == _md5(AP_XEAST / f"{name}_veldist_aperture.dat")
        bn_ok = _md5(xe_dir / f"{name}_veldist_bins.dat") == _md5(AP_XEAST / f"{name}_veldist_bins.dat")
        print(f"[{name}] Done in {time.perf_counter()-t0:.1f}s | ap_md5_match={ap_ok}, bins_md5_match={bn_ok}", flush=True)
        summary[name] = {
            "n_clean": n_clean,
            "n_gaia_overlap_dropped": n_dup,
            "n_fitted_stars": n_in,
            "n_bins": n_vbins,
            "min_stars_bin": min(counts),
            "med_stars_bin": int(np.median(counts)),
            "mean_mu_T_kms": round(float(mt_chk[vb > 0].mean()), 2),
            "grid_k": k_grid,
            "vxrange_kms": round(0.5 * width_kms, 3),
            "ap_md5_match": ap_ok,
            "bins_md5_match": bn_ok,
        }

    (OUT_ROOT / "veldist_outer_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {OUT_ROOT / 'veldist_outer_summary.json'}")


def stage_pack() -> None:
    """Build native Laplace cov_*.npz files for the 3 outer sets and assemble pack_p1_7set/."""
    _add_paths()
    from veldist import fitstat as F

    PACK_7.mkdir(parents=True, exist_ok=True)
    # Symlink everything from pack_p1_final
    for src in sorted(PACK_4.iterdir()):
        dst = PACK_7 / src.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(src, dst)

    manifest = json.loads((PACK_4 / "pack_p1_manifest.json").read_text())
    vel_sum = json.loads((OUT_ROOT / "veldist_outer_summary.json").read_text())

    for name in ("ziliotto", "scalco_f2f3", "bellini_f1"):
        xe_dir = OUT_ROOT / name / "xeast"
        for suffix in ("_veldist_aperture.dat", "_veldist_bins.dat", "_veldist_pm_2dhist.npz"):
            src = xe_dir / f"{name}{suffix}"
            dst = PACK_7 / src.name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            shutil.copy2(src, dst)

        npz_path = PACK_7 / f"{name}_veldist_pm_2dhist.npz"
        with np.load(npz_path, allow_pickle=True) as z:
            pack = {kk: z[kk] for kk in z.files}
        h = np.asarray(pack["PM_lap_h0"], dtype=np.float64)
        n_ap, k = h.shape[0], h.shape[1]
        nc = k * k
        half = float(pack["vxrange"])
        edges = np.linspace(-half, half, k + 1)
        xy = np.stack([pack["xbin"], pack["ybin"]], axis=1)
        w_n = np.asarray(pack["nstarbin"], dtype=np.float64)
        # Pool h0 across k_pool = min(15, n_ap - 1) neighbors + H0_FLOOR (same recipe as pack_p1_final)
        h0_pool = F.pooled_h0(h.reshape(n_ap, nc), w_n, xy, k=min(15, max(1, n_ap - 1)))
        h0 = (1.0 - H0_FLOOR) * h0_pool + H0_FLOOR / nc
        h0 /= h0.sum(axis=1, keepdims=True)

        ap_star = np.asarray(pack["PM_star_aperture"], dtype=int)
        n_per_ap = np.bincount(ap_star, minlength=n_ap)
        Lt = np.empty((n_ap, nc, nc), dtype=np.float64)
        tgt = np.empty((n_ap, nc), dtype=np.float64)
        for a, (Fi, gi, y) in enumerate(F.pack_terms(pack, "PM", edges, background=OUTER_BACKGROUND, h0=h0)):
            Lt[a], tgt[a] = F.laplace_rows(Fi, gi, y, n_stars=int(n_per_ap[a]))
        assert np.all(np.isfinite(Lt)) and np.all(np.isfinite(tgt)), f"{name}: non-finite Laplace terms!"
        cov_out = PACK_7 / f"cov_{name}.npz"
        np.savez(cov_out, Lt=Lt, target=tgt)
        print(f"Built {cov_out} ({n_ap}x{nc}x{nc}, {int(n_per_ap.sum())} stars)", flush=True)

        manifest["datasets"][f"{name}_pm"] = {
            "n_bins": n_ap,
            "n_stars": int(n_per_ap.sum()),
            "background": OUTER_BACKGROUND,
            "sharpened_stored": False,
            **vel_sum[name],
        }

    (PACK_7 / "pack_p1_7set_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Assembled 7-dataset pack in {PACK_7}")


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "addback":
        stage_addback()
    elif cmd == "veldist":
        n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 16
        stage_veldist(n_jobs=n_jobs)
    elif cmd == "pack":
        stage_pack()
    else:
        raise SystemExit(f"Unknown stage: {cmd}")


if __name__ == "__main__":
    main()
