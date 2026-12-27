#!/usr/bin/env python3
"""Rebuild the 3 outer HST/JWST PM datasets (Ziliotto, Scalco F2/F3, Bellini F1) with DR4 bulk PM (ocen_frame.json).

Re-fits the extended 0-2400" Gaia DR4 elliptical addback using the re-derived DR4 bulk PM
(-3.24807, -6.72920 mas/yr), applies it to the 3 outer catalogs (zero Gaia DR4 overlap),
runs veldist2d (prior='gg_core', multinomial_floor=True, sharpen=False), converts to x-East,
and embeds exact Power-Diagram bin polygons directly in the final x-East frame.
"""

from __future__ import annotations

import hashlib
import json
import os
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
FRAME_JSON = W / "dr4std/p1_v2/mge_inputs/ocen_frame.json"
OUT_ROOT = W / "dr4std/p1_v2/outer_hst_v2"
DATA_DIR = W / "dr4std/outer_hst_data"
AP_XWEST = DATA_DIR / "apertures_xwest"
AP_XEAST = DATA_DIR / "apertures"
DR4_CSV = W / "dr4std/inv/pm/veldist_input_dr4.csv"
PHASE2_JSON = W / "addback_ell/out/phase2_final_summary.json"
ADDBACK_JSON = OUT_ROOT / "extended_addback_dr4_v2.json"

ARCSEC_PER_RAD = 206264.80624709636
ERR_FLOOR = 0.01
KNOTS_INT = np.array([60.0, 140.0, 240.0, 340.0, 450.0, 600.0, 850.0, 1250.0, 1650.0], dtype=np.float64)
R_MAX_SPL = 2400.0


def _add_paths() -> None:
    for p in (str(W / "veldist/src"), str(W / "addback_ell"), str(W / "dr4std/pack_v2_scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324


def radec_to_west_north(
    ra_deg: np.ndarray, dec_deg: np.ndarray, ra0_deg: float, dec0_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    ra0, dec0 = np.radians(ra0_deg), np.radians(dec0_deg)
    x_west = -ARCSEC_PER_RAD * np.cos(dec) * np.sin(ra - ra0)
    y_north = ARCSEC_PER_RAD * (np.sin(dec) * np.cos(dec0) - np.cos(dec) * np.sin(dec0) * np.cos(ra - ra0))
    return x_west, y_north


def eval_bspline_v(m: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    knots = np.concatenate([np.zeros(4), KNOTS_INT, np.full(4, R_MAX_SPL)])
    full_c = np.concatenate([[0.0], coeffs])
    spl = BSpline(knots, full_c, 3, extrapolate=True)
    return np.asarray(spl(np.clip(m, 0.0, R_MAX_SPL)), dtype=np.float64)


def eval_ext_elliptical_west(
    x_west: np.ndarray, y_north: np.ndarray, coeffs: np.ndarray, q_k: float, pa_k_deg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pa_rad = np.radians(pa_k_deg)
    ux, uy = -np.sin(pa_rad), np.cos(pa_rad)
    xp = ux * x_west + uy * y_north
    yp = -uy * x_west + ux * y_north
    m = np.hypot(xp, yp / q_k)
    v_m = eval_bspline_v(m, coeffs)
    omega = np.divide(v_m, m, out=np.zeros_like(m), where=m > 0.0)
    mu_xp = -omega * (yp / q_k)
    mu_yp = omega * (q_k * xp)
    return ux * mu_xp - uy * mu_yp, uy * mu_xp + ux * mu_yp, m


def _load_dr4_west(frame: dict[str, Any]) -> dict[str, np.ndarray]:
    ra0_deg = float(frame["center"]["ra_deg"])
    dec0_deg = float(frame["center"]["dec_deg"])
    mu_east = float(frame["gaia_dr4_bulk_pm_masyr"]["mu_ra_cosdec"])
    mu_north = float(frame["gaia_dr4_bulk_pm_masyr"]["mu_dec"])
    v_sys = float(frame["v_sys_los_kms"])
    kms = 4.740470 * float(frame["distance_kpc"])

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
    ra0, dec0 = np.radians(ra0_deg), np.radians(dec0_deg)
    xw, yn = radec_to_west_north(ra_deg, dec_deg, ra0_deg, dec0_deg)
    rr = np.hypot(xw, yn)

    j00 = -np.cos(ra0 - ra)
    j01 = -np.sin(dec) * np.sin(ra0 - ra)
    j10 = np.sin(dec0) * np.sin(ra - ra0)
    j11 = np.cos(dec) * np.cos(dec0) + np.sin(dec) * np.sin(dec0) * np.cos(ra0 - ra)

    pmx = j00 * pmra + j01 * pmdec - (-mu_east)
    pmy = j10 * pmra + j11 * pmdec - mu_north
    pmx -= -v_sys * (xw / ARCSEC_PER_RAD) / kms
    pmy -= -v_sys * (yn / ARCSEC_PER_RAD) / kms

    sxx, syy = pmrae**2, pmdece**2
    sxy = pmcorr * np.sqrt(sxx * syy)
    cxx = j00**2 * sxx + 2.0 * j00 * j01 * sxy + j01**2 * syy
    cyy = j10**2 * sxx + 2.0 * j10 * j11 * sxy + j11**2 * syy
    cxy = j00 * j10 * sxx + (j00 * j11 + j01 * j10) * sxy + j01 * j11 * syy
    return {"xw": xw, "yn": yn, "r": rr, "pmx": pmx, "pmy": pmy, "cxx": cxx, "cyy": cyy, "cxy": cxy}


def _reject_by_local_dispersion(
    xw: np.ndarray, yn: np.ndarray, vx: np.ndarray, vy: np.ndarray, ex: np.ndarray, ey: np.ndarray, k: int = 100
) -> np.ndarray:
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


def _load_outer_catalog(name: str, frame: dict[str, Any]) -> dict[str, np.ndarray]:
    ra0_deg = float(frame["center"]["ra_deg"])
    dec0_deg = float(frame["center"]["dec_deg"])
    if name == "ziliotto":
        t = Table.read(DATA_DIR / "photcat.fits")
        ra, dec = np.asarray(t["RA_ICRS"], float), np.asarray(t["DE_ICRS"], float)
        vx, vy = -np.asarray(t["pmX"], float), np.asarray(t["pmY"], float)
        ex, ey = np.asarray(t["e_pmX"], float), np.asarray(t["e_pmY"], float)
        o_pm, tbase = np.asarray(t["o_pm"], float), np.asarray(t["TimeBase"], float)
        mag = np.asarray(t["F115W"], float)
        mag[mag > 90] = np.nan
        ok = (
            np.isfinite(ra) & np.isfinite(dec) & np.isfinite(vx) & np.isfinite(vy)
            & (ex > 0) & (ey > 0) & (ex < 0.3) & (ey < 0.3)
            & (o_pm >= 5) & (tbase >= 6) & np.isfinite(mag) & (mag < 20.5)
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
            (pmra_c > -900) & (ex > 0) & (ey > 0) & (c2x < 4) & (c2y < 4)
            & (nu >= 10) & (nu / np.maximum(nf, 1) > 0.85)
            & (np.abs(r606) < 0.05) & (np.abs(r814) < 0.05)
            & (q606 > 0.7) & (q814 > 0.7) & np.isfinite(mag) & (mag < 22.0)
        )
    elif name == "bellini_f1":
        t = Table.read(DATA_DIR / "catalog.fits")
        ra, dec = np.asarray(t["RAJ2000"], float), np.asarray(t["DEJ2000"], float)
        vx, vy = -np.asarray(t["pmRAc"], float), np.asarray(t["pmDEc"], float)
        ex, ey = np.asarray(t["e_pmRAc"], float), np.asarray(t["e_pmDEc"], float)
        c2x, c2y = np.asarray(t["chi2X"], float), np.asarray(t["chi2Y"], float)
        nf, nu, dt = np.asarray(t["nf"], float), np.asarray(t["nu"], float), np.asarray(t["DelTime"], float)
        q606, q814 = np.asarray(t["F606WQFIT"], float), np.asarray(t["F814WQFIT"], float)
        r606, r814 = np.asarray(t["F606WRADXS"], float), np.asarray(t["F814WRADXS"], float)
        ok = (
            (np.abs(dt - 15.1) < 0.2) & (nu >= 10) & (nu / np.maximum(nf, 1) > 0.85)
            & (c2x < 4) & (c2y < 4) & (np.abs(r606) < 0.05) & (np.abs(r814) < 0.05)
            & (q606 > 0.7) & (q814 > 0.7) & (ex > 0) & (ey > 0)
        )
    else:
        raise ValueError(name)

    ra, dec, vx, vy = ra[ok], dec[ok], vx[ok], vy[ok]
    ex, ey = np.maximum(ex[ok], ERR_FLOOR), np.maximum(ey[ok], ERR_FLOOR)
    vpd_ok = np.hypot(vx - np.median(vx), vy - np.median(vy)) < 1.5
    ra, dec, vx, vy, ex, ey = ra[vpd_ok], dec[vpd_ok], vx[vpd_ok], vy[vpd_ok], ex[vpd_ok], ey[vpd_ok]
    xw, yn = radec_to_west_north(ra, dec, ra0_deg, dec0_deg)
    keep = _reject_by_local_dispersion(xw, yn, vx, vy, ex, ey)
    return {
        "xw": xw[keep], "yn": yn[keep],
        "vx_rel": vx[keep], "vy_rel": vy[keep],
        "ex": ex[keep], "ey": ey[keep],
    }


def _read_aperture(ap_path: Path, bins_path: Path) -> tuple[dict[str, Any], np.ndarray]:
    lines = [ln.strip() for ln in ap_path.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    x0, y0 = map(float, lines[0].split())
    xs, ys = map(float, lines[1].split())
    ang = float(lines[2].split()[0])
    nx, ny = map(int, lines[3].split())
    toks = [t for ln in bins_path.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#") for t in ln.split()]
    pix = np.array([int(v) for v in toks[1:]], dtype=int).reshape(ny, nx)
    return {"x_start": x0, "y_start": y0, "x_size": xs, "y_size": ys, "angle_deg": ang, "nx": nx, "ny": ny}, pix


def embed_xeast_geometry(npz_path: Path, ap_path: Path, bins_path: Path) -> None:
    from veldist.binning import pack_polygons, recover_power_diagram

    z = dict(np.load(npz_path, allow_pickle=True))
    ap_meta, pix = _read_aperture(ap_path, bins_path)
    xe = np.linspace(ap_meta["x_start"], ap_meta["x_start"] + ap_meta["x_size"], ap_meta["nx"] + 1)
    ye = np.linspace(ap_meta["y_start"], ap_meta["y_start"] + ap_meta["y_size"], ap_meta["ny"] + 1)
    rec = recover_power_diagram(xe, ye, pix.T)
    ptr, xy = pack_polygons(rec["polygons"])
    z["poly_indptr"] = ptr
    z["poly_xy"] = xy
    z["bin_gen_xy"] = rec["gen_xy"]
    z["bin_rbin"] = rec["rbin"]
    z["footprint_verts"] = rec["footprint_verts"]
    z["footprint_codes"] = rec["footprint_codes"]
    z["poly_pixel_accuracy"] = np.array(rec["pixel_accuracy"], dtype=np.float64)
    np.savez(npz_path, **z)


def main() -> None:
    _add_paths()
    import dynamite_frame as df_mod  # noqa: E402
    import elliptical_addback as ea_mod  # noqa: E402
    from veldist.dynamite2d import write_dynamite_kinematics_2d  # noqa: E402
    from veldist.veldist2d import fit_all_bins_2d  # noqa: E402

    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    frame = json.loads(FRAME_JSON.read_text())
    kms = 4.740470 * float(frame["distance_kpc"])
    pa_kin = float(frame["pa_kin_deg"])
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. Fit extended 0-2400" elliptical addback with re-derived DR4 bulk PM
    p2 = json.loads(PHASE2_JSON.read_text())["primary_fit"]["elliptical"]
    c_inner = np.asarray(p2["popt"][:5], dtype=np.float64)
    q_inner, pa_inner = float(p2["popt"][5]), float(p2["popt"][6])

    dr4 = _load_dr4_west(frame)
    sel = (dr4["r"] >= 150.0) & (dr4["r"] <= 2300.0)
    xw_d, yn_d, rr_d = dr4["xw"][sel], dr4["yn"][sel], dr4["r"][sel]
    pmx_d, pmy_d = dr4["pmx"][sel], dr4["pmy"][sel]
    cxx_d, cyy_d, cxy_d = dr4["cxx"][sel], dr4["cyy"][sel], dr4["cxy"][sel]

    r_edges = np.array([150, 250, 350, 500, 700, 950, 1250, 1650, 2300], dtype=float)
    r_mid, sig_mid = [], []
    for a, b in zip(r_edges[:-1], r_edges[1:]):
        m = (rr_d >= a) & (rr_d < b)
        if m.sum() > 20:
            v_tot = 0.5 * (np.var(pmx_d[m]) + np.var(pmy_d[m])) - 0.5 * np.mean(cxx_d[m] + cyy_d[m])
            r_mid.append(float(np.median(rr_d[m])))
            sig_mid.append(float(np.sqrt(max(v_tot, 0.01))))
    sig_int = np.interp(rr_d, r_mid, sig_mid)
    vxx, vyy = cxx_d + sig_int**2, cyy_d + sig_int**2
    det = np.maximum(vxx * vyy - cxy_d**2, 1e-12)
    ixx, iyy, ixy = vyy / det, vxx / det, -cxy_d / det

    r_anc = np.linspace(15.0, 260.0, 16)
    th_anc = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    rr_a, tt_a = np.meshgrid(r_anc, th_anc, indexing="ij")
    xa, ya = (rr_a * np.cos(tt_a)).ravel(), (rr_a * np.sin(tt_a)).ravel()
    mx_a, my_a, _ = ea_mod.eval_elliptical_field_west(xa, ya, c_inner, q_inner, pa_inner)
    w_anc = 1.0 / (0.015**2)

    n_c = len(KNOTS_INT) + 3
    p0 = np.concatenate([np.full(n_c, 0.15), [q_inner, pa_inner]])

    def nll(p: np.ndarray) -> float:
        cc, qk, pak = p[:n_c], float(p[n_c]), float(p[n_c + 1])
        if not (0.60 <= qk <= 1.00 and 75.0 <= pak <= 135.0):
            return 1e15
        mx, my, _ = eval_ext_elliptical_west(xw_d, yn_d, cc, qk, pak)
        dx, dy = pmx_d - mx, pmy_d - my
        ll_dr4 = 0.5 * float(np.sum(ixx * dx**2 + 2.0 * ixy * dx * dy + iyy * dy**2))
        mx0, my0, _ = eval_ext_elliptical_west(xa, ya, cc, qk, pak)
        ll_anc = 0.5 * w_anc * float(np.sum((mx0 - mx_a) ** 2 + (my0 - my_a) ** 2))
        return ll_dr4 + ll_anc + 10.0 * float(np.sum(np.diff(cc, n=2) ** 2))

    res = minimize(nll, p0, method="BFGS", options={"gtol": 1e-6, "maxiter": 500})
    cc, qk, pak = res.x[:n_c], float(res.x[n_c]), float(res.x[n_c + 1])
    ADDBACK_JSON.write_text(
        json.dumps(
            {
                "mu_bulk_masyr": frame["gaia_dr4_bulk_pm_masyr"],
                "knots_internal": KNOTS_INT.tolist(),
                "r_max": R_MAX_SPL,
                "coeffs": cc.tolist(),
                "q_k": qk,
                "pa_k_deg": pak,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Extended addback v2 fit: q_k={qk:.4f}, PA_k={pak:.2f} deg", flush=True)

    # 2. Rebuild all 3 outer HST/JWST fields with veldist2d
    m_out = dr4["r"] >= 300.0
    dr4_tree = cKDTree(np.column_stack([dr4["xw"][m_out], dr4["yn"][m_out]]))
    pa_rad = np.radians(pa_kin)
    ux, uy = -np.sin(pa_rad), np.cos(pa_rad)

    specs = [
        ("ziliotto", 19, 2.0 * 53.10855148433865, 6101),
        ("scalco_f2f3", 15, 2.0 * 45.0, 6201),
        ("bellini_f1", 15, 2.0 * 40.0, 6301),
    ]
    summary: dict[str, Any] = {}
    for name, k_grid, width_kms, seed in specs:
        t0 = time.perf_counter()
        cat = _load_outer_catalog(name, frame)
        dist, _ = dr4_tree.query(np.column_stack([cat["xw"], cat["yn"]]), k=1)
        keep_nodup = dist > 0.5
        xw, yn = cat["xw"][keep_nodup], cat["yn"][keep_nodup]
        vx_rel, vy_rel = cat["vx_rel"][keep_nodup], cat["vy_rel"][keep_nodup]
        ex, ey = cat["ex"][keep_nodup], cat["ey"][keep_nodup]

        d_pmx, d_pmy, _ = eval_ext_elliptical_west(xw, yn, cc, qk, pak)
        pmx, pmy = vx_rel + d_pmx, vy_rel + d_pmy
        pm1 = (ux * pmx + uy * pmy) * kms
        pm2 = (-uy * pmx + ux * pmy) * kms
        k2 = kms**2
        cxx, cyy = ex**2, ey**2
        cov11 = (ux**2 * cxx + uy**2 * cyy) * k2
        cov22 = (uy**2 * cxx + ux**2 * cyy) * k2
        cov12 = (-ux * uy * cxx + ux * uy * cyy) * k2

        ap_meta, pix = _read_aperture(
            AP_XWEST / f"{name}_veldist_aperture.dat", AP_XWEST / f"{name}_veldist_bins.dat"
        )
        z_ref = np.load(AP_XWEST / f"{name}_veldist_pm_2dhist.npz", allow_pickle=True)
        xbin_ref, ybin_ref = np.asarray(z_ref["xbin"], float), np.asarray(z_ref["ybin"], float)
        n_vbins = int(pix.max())

        dx = ap_meta["x_size"] / ap_meta["nx"]
        dy = ap_meta["y_size"] / ap_meta["ny"]
        ix = np.floor((xw - ap_meta["x_start"]) / dx).astype(int)
        iy = np.floor((yn - ap_meta["y_start"]) / dy).astype(int)
        in_box = (ix >= 0) & (ix < ap_meta["nx"]) & (iy >= 0) & (iy < ap_meta["ny"])
        vb = np.zeros(len(xw), dtype=int)
        vb[in_box] = pix[iy[in_box], ix[in_box]]

        bin_data_list = []
        counts = []
        for i in range(n_vbins):
            mb = vb == (i + 1)
            n_b = int(mb.sum())
            counts.append(n_b)
            cov = np.zeros((n_b, 2, 2), dtype=np.float64)
            cov[:, 0, 0] = cov11[mb]
            cov[:, 1, 1] = cov22[mb]
            cov[:, 0, 1] = cov12[mb]
            cov[:, 1, 0] = cov12[mb]
            bin_data_list.append({"pm1": pm1[mb].copy(), "pm2": pm2[mb].copy(), "cov": cov})

        set_dir = OUT_ROOT / name
        set_dir.mkdir(parents=True, exist_ok=True)
        solvers = fit_all_bins_2d(
            bin_data_list,
            grid_kwargs={"center": (0.0, 0.0), "width": (width_kms, width_kms), "n_bins": k_grid},
            run_kwargs={
                "prior": "gg_core", "num_warmup": 300, "num_samples": 1000,
                "target_accept_prob": 0.92, "dense_mass": False, "gpu": False, "seed": seed,
            },
            min_stars=10,
            show_progress=False,
            n_jobs=n_jobs,
            failure_log_path=str(set_dir / "fit_failures.jsonl"),
            thin=10,
            checkpoint_dir=str(set_dir / "ckpt"),
            multinomial_floor=True,
            pad_bucket=256,
        )
        assert all(s is not None for s in solvers), f"{name}: solver failed!"

        meta = {
            "bins": [{"xbin": float(xbin_ref[i]), "ybin": float(ybin_ref[i])} for i in range(n_vbins)],
            "aperture": ap_meta,
            "pixel_bin_ids": pix,
            "psf": {"sigma": [0.0], "weight": [1.0]},
        }
        xw_dir, xe_dir = set_dir / "xwest", set_dir / "xeast"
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
        embed_xeast_geometry(
            xe_dir / f"{name}_veldist_pm_2dhist.npz",
            xe_dir / f"{name}_veldist_aperture.dat",
            xe_dir / f"{name}_veldist_bins.dat",
        )
        ap_ok = _md5(xe_dir / f"{name}_veldist_aperture.dat") == _md5(AP_XEAST / f"{name}_veldist_aperture.dat")
        bn_ok = _md5(xe_dir / f"{name}_veldist_bins.dat") == _md5(AP_XEAST / f"{name}_veldist_bins.dat")
        summary[name] = {
            "n_bins": n_vbins,
            "n_stars": int(sum(counts)),
            "ap_md5_match": ap_ok,
            "bins_md5_match": bn_ok,
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        print(f"[{name}] DONE in {summary[name]['wall_s']}s | ap={ap_ok}, bins={bn_ok}", flush=True)

    (OUT_ROOT / "outer_hst_v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("DONE outer HST v2:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
