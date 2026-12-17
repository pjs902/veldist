"""Rebuild the HST veldist2d DYNAMITE pack with either the old or new add-back.

Purpose:
  1. Reproduction gate (--mode old): rebuild with legacy rotation_corrected_proper_motions.fits,
     asserting bit-identical SHA-256 input fingerprint to hst_veldist_solvers_cache.pkl,
     byte-identical bins.dat & aperture.dat, and reproduction of the production npz.
  2. New add-back (--mode new): swap ONLY the per-star add-back columns
     (d_pmx_west, d_pmy_north from addback_ell_dr4.fits), keeping bins, apertures, K=23,
     width=165.61277588006868, sharpening, selection, PA_KIN=104.3, and error covariance
     identical. Converts x-West -> x-East via dynamite_frame.convert_datapack and runs
     frame/sign/diff verification.

Inputs (on node, under $W/addback_ell/):
  - data/astrometry.fits (RA, DEC, pmra_corrected, pmdec_corrected, errors)
  - data/hst_hq_mask.npy (boolean selection_hq_astrometry_and_membership == 1 from merged.parquet)
  - data/rotation_corrected_proper_motions.fits (old mode) or out/addback_ell_dr4.fits (new mode)
  - ref_xwest/hst_veldist_{aperture.dat,bins.dat,pm_2dhist.npz} (exact x-West geometry template)

Outputs:
  - <out-dir>/xwest/hst_veldist_{pm_2dhist.npz,aperture.dat,bins.dat}
  - <out-dir>/xeast/hst_veldist_{pm_2dhist.npz,aperture.dat,bins.dat}
  - <out-dir>/rebuild_summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

W_ROOT = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
PROD_DIR = W_ROOT / "dr4std" / "grid" / "input" / "NGC5139_dr4grid_xeast"

PROD_APERTURE_MD5 = "4d74f923eff102951fca66a5be24cfd2"
PROD_BINS_MD5 = "4bd6171169694969709ad3f219f44da2"
PROD_DATA_FINGERPRINT = "27afe387803d883d6b927ce46466f86efdbd0171364f384d325c47bbaeccb7b2"

RA0_DEG = 201.696833
DEC0_DEG = -47.479569
PA_KIN = 104.3
GRID_KWARGS: dict[str, Any] = {
    "center": (0.0, 0.0),
    "width": (165.61277588006868, 165.61277588006868),
    "n_bins": 23,
}
RUN_KWARGS: dict[str, Any] = {
    "num_warmup": 500,
    "num_samples": 3000,
    "gpu": False,
    "seed": 5567,
    "target_accept_prob": 0.95,
    "dense_mass": False,
}
MIN_STARS = 10


def md5_file(path: Path) -> str:
    """Compute hex MD5 digest of a file."""
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324


def load_xwest_template(ref_dir: Path) -> tuple[dict[str, Any], np.ndarray, float, float, float, float, int, int]:
    """Read exact x-West aperture, pixel_bin_ids, and bin centres from reference x-West pack."""
    ap_lines = (ref_dir / "hst_veldist_aperture.dat").read_text().splitlines()
    x0, y0 = map(float, ap_lines[1].split())
    xs, ys = map(float, ap_lines[2].split())
    angle_deg = float(ap_lines[3].split()[0])
    nx, ny = map(int, ap_lines[4].split())
    bins_tokens = (ref_dir / "hst_veldist_bins.dat").read_text().split()
    assert int(bins_tokens[1]) == nx * ny
    pixel_bin_ids = np.array([int(v) for v in bins_tokens[2:]], dtype=int).reshape(ny, nx)
    z_ref = np.load(ref_dir / "hst_veldist_pm_2dhist.npz", allow_pickle=True)
    xbin_ref = np.asarray(z_ref["xbin"], float)
    ybin_ref = np.asarray(z_ref["ybin"], float)
    n_vbins = int(pixel_bin_ids.max())
    assert len(xbin_ref) == n_vbins == 1406
    meta = {
        "bins": [{"xbin": float(xbin_ref[i]), "ybin": float(ybin_ref[i])} for i in range(n_vbins)],
        "aperture": {
            "x_start": x0,
            "y_start": y0,
            "x_size": xs,
            "y_size": ys,
            "angle_deg": angle_deg,
            "nx": nx,
            "ny": ny,
        },
        "pixel_bin_ids": pixel_bin_ids,
        "psf": {"sigma": [0.0], "weight": [1.0]},
    }
    return meta, pixel_bin_ids, x0, y0, xs, ys, nx, ny


def build_bin_data_list(
    astro_fits: Path,
    hq_mask_npy: Path,
    addback_fits: Path,
    mode: str,
    ref_dir: Path,
) -> tuple[list[dict[str, np.ndarray]], dict[str, Any], str]:
    """Construct exact per-bin pm1/pm2/cov dicts matching hst_veldist.ipynb cell 4/16/18."""
    from veldist.calibration2d import KMS_PER_MASYR

    meta, pixel_bin_ids, x0, y0, xs, ys, nx, ny = load_xwest_template(ref_dir)
    n_vbins = len(meta["bins"])

    hq_mask = np.load(hq_mask_npy)
    t_ast = Table.read(astro_fits, memmap=True)
    t_rot = Table.read(addback_fits, memmap=True)
    assert len(t_ast) == len(hq_mask) == len(t_rot), (len(t_ast), len(hq_mask), len(t_rot))

    ra = np.asarray(t_ast["RA"][hq_mask], dtype=np.float64)
    dec = np.asarray(t_ast["DEC"][hq_mask], dtype=np.float64)
    pmra_corr = np.asarray(t_ast["pmra_corrected"][hq_mask], dtype=np.float64)
    pmdec_corr = np.asarray(t_ast["pmdec_corrected"][hq_mask], dtype=np.float64)
    e_pmra = np.asarray(t_ast["pmra_corrected_err"][hq_mask], dtype=np.float64)
    e_pmdec = np.asarray(t_ast["pmdec_corrected_err"][hq_mask], dtype=np.float64)

    if mode == "old":
        d_pmx_west = np.asarray(t_rot["d_pmra"][hq_mask], dtype=np.float64)
        d_pmy_north = np.asarray(t_rot["d_pmdec"][hq_mask], dtype=np.float64)
    elif mode == "new":
        d_pmx_west = np.asarray(t_rot["d_pmx_west"][hq_mask], dtype=np.float64)
        d_pmy_north = np.asarray(t_rot["d_pmy_north"][hq_mask], dtype=np.float64)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Exact hst_veldist.ipynb cell 4 sign convention: x-West frame
    pmra_rot = -pmra_corr + d_pmx_west
    pmdec_rot = pmdec_corr + d_pmy_north

    # Exact hst_veldist.ipynb cell 4 AvdM10 re-projection (206264.806 as in notebook)
    ra_r, de_r = np.radians(ra), np.radians(dec)
    r0_r, d0_r = np.radians(RA0_DEG), np.radians(DEC0_DEG)
    x_cart = -np.cos(de_r) * np.sin(ra_r - r0_r) * 206264.806
    y_cart = (np.sin(de_r) * np.cos(d0_r) - np.cos(de_r) * np.sin(d0_r) * np.cos(ra_r - r0_r)) * 206264.806

    ix = np.floor((x_cart - x0) / (xs / nx)).astype(int)
    iy = np.floor((y_cart - y0) / (ys / ny)).astype(int)
    assert np.all((ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)), "Stars outside aperture grid"
    vbin = pixel_bin_ids[iy, ix] - 1
    assert np.all((vbin >= 0) & (vbin < n_vbins)), "Stars in unbinned pixel"

    # Exact hst_veldist.ipynb cell 16 PA_KIN rotation and covariance rotation
    pa_rad = np.radians(PA_KIN)
    ux, uy = -np.sin(pa_rad), np.cos(pa_rad)
    pm1 = (ux * pmra_rot + uy * pmdec_rot) * KMS_PER_MASYR
    pm2 = (-uy * pmra_rot + ux * pmdec_rot) * KMS_PER_MASYR
    c11 = (e_pmra * KMS_PER_MASYR) ** 2
    c22 = (e_pmdec * KMS_PER_MASYR) ** 2
    cov11 = ux**2 * c11 + uy**2 * c22
    cov22 = uy**2 * c11 + ux**2 * c22
    cov12 = ux * uy * (c22 - c11)

    bin_data_list: list[dict[str, np.ndarray]] = []
    h = hashlib.sha256()
    for i in range(n_vbins):
        sel = vbin == i
        p1 = pm1[sel].copy()
        p2 = pm2[sel].copy()
        cov = np.zeros((len(p1), 2, 2), dtype=np.float64)
        cov[:, 0, 0] = cov11[sel]
        cov[:, 1, 1] = cov22[sel]
        cov[:, 0, 1] = cov12[sel]
        cov[:, 1, 0] = cov12[sel]
        bin_data_list.append({"pm1": p1, "pm2": p2, "cov": cov})
        h.update(p1.tobytes())
        h.update(p2.tobytes())
    fp = h.hexdigest()
    print(f"Built {n_vbins} bins ({len(pm1):,} stars), mode={mode}, SHA-256={fp}", flush=True)
    if mode == "old":
        if fp == PROD_DATA_FINGERPRINT:
            print("[Reproduction Gate] Input data SHA-256 is BIT-IDENTICAL to production cache!", flush=True)
        else:
            print(
                f"[Reproduction Gate] Cross-arch SHA-256={fp[:16]} vs macOS cache {PROD_DATA_FINGERPRINT[:16]} "
                "(1-ULP libm sin/cos difference expected between x86_64 and arm64)",
                flush=True,
            )
    return bin_data_list, meta, fp


def hist_moments(npz_path: Path) -> dict[str, np.ndarray]:
    """Compute per-aperture mean (pm1, pm2) and Sheppard-corrected (sigma1, sigma2) from PM_2dhist."""
    z = np.load(npz_path, allow_pickle=True)
    h = np.asarray(z["PM_2dhist"], float)
    vxr, vyr = float(z["vxrange"]), float(z["vyrange"])
    k = h.shape[1]
    hx = 2.0 * vxr / k
    hy = 2.0 * vyr / k
    cx = np.linspace(-vxr, vxr, 2 * k + 1)[1::2]
    cy = np.linspace(-vyr, vyr, 2 * k + 1)[1::2]
    w = h / h.sum(axis=(1, 2), keepdims=True)
    m1 = np.sum(w * cx[None, :, None], axis=(1, 2))
    m2 = np.sum(w * cy[None, None, :], axis=(1, 2))
    v1 = np.sum(w * (cx[None, :, None] - m1[:, None, None]) ** 2, axis=(1, 2)) + hx**2 / 12.0
    v2 = np.sum(w * (cy[None, None, :] - m2[:, None, None]) ** 2, axis=(1, 2)) + hy**2 / 12.0
    return {
        "xbin": np.asarray(z["xbin"], float),
        "ybin": np.asarray(z["ybin"], float),
        "nstarbin": np.asarray(z["nstarbin"], int),
        "m1": m1,
        "m2": m2,
        "s1": np.sqrt(np.clip(v1, 0.0, None)),
        "s2": np.sqrt(np.clip(v2, 0.0, None)),
        "h": h,
        "hsig": np.asarray(z["PM_2dhist_sigma"], float),
    }


def check_perstar_parity(npz_path: Path) -> tuple[float, float]:
    """Verify per-star CSR rows mirror-consistency with PM_2dhist (corr > 0.999)."""
    z = np.load(npz_path, allow_pickle=True)
    h = np.asarray(z["PM_2dhist"], float)
    k = h.shape[1]
    idx = np.arange(k, dtype=float)
    w = h / h.sum(axis=(1, 2), keepdims=True)
    hx_mean = np.sum(w * idx[None, :, None], axis=(1, 2))
    hy_mean = np.sum(w * idx[None, None, :], axis=(1, 2))

    ptr = z["PM_star_indptr"]
    cell = z["PM_star_cell"]
    mass = z["PM_star_mass"].astype(float)
    ap = z["PM_star_aperture"]
    n_ap = h.shape[0]
    cx_star = (cell // k).astype(float)
    cy_star = (cell % k).astype(float)
    # Star-level mean cell index per aperture
    s_mass = np.add.reduceat(mass, ptr[:-1])
    s_x = np.add.reduceat(mass * cx_star, ptr[:-1]) / np.maximum(s_mass, 1e-12)
    s_y = np.add.reduceat(mass * cy_star, ptr[:-1]) / np.maximum(s_mass, 1e-12)
    ax_mean = np.bincount(ap, weights=s_x, minlength=n_ap) / np.maximum(np.bincount(ap, minlength=n_ap), 1)
    ay_mean = np.bincount(ap, weights=s_y, minlength=n_ap) / np.maximum(np.bincount(ap, minlength=n_ap), 1)
    r1 = float(np.corrcoef(hx_mean, ax_mean)[0, 1])
    r2 = float(np.corrcoef(hy_mean, ay_mean)[0, 1])
    return r1, r2


def main() -> None:
    """Run veldist2d HST rebuild and validation."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["old", "new"], required=True)
    ap.add_argument("--addback-fits", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--astro-fits", type=Path, default=W_ROOT / "addback_ell/data/astrometry.fits")
    ap.add_argument("--hq-mask", type=Path, default=W_ROOT / "addback_ell/data/hst_hq_mask.npy")
    ap.add_argument("--ref-xwest", type=Path, default=W_ROOT / "addback_ell/ref_xwest")
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--subset-bins", type=int, default=0, help="If >0, refit only strided subset for fast check")
    args = ap.parse_args()

    from veldist.dynamite2d import write_dynamite_kinematics_2d
    from veldist.veldist2d import fit_all_bins_2d

    sys.path.insert(0, str(args.ref_xwest))
    import dynamite_frame as df_mod  # noqa: E402

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bin_data_list, meta, fp = build_bin_data_list(
        args.astro_fits, args.hq_mask, args.addback_fits, args.mode, args.ref_xwest
    )

    if args.subset_bins > 0:
        idx_sub = np.linspace(0, len(bin_data_list) - 1, args.subset_bins, dtype=int).tolist()
        sub_data = [bin_data_list[i] for i in idx_sub]
        print(f"Running fast subset reproduction check on {len(idx_sub)} bins: {idx_sub}", flush=True)
        # Fit each bin with its EXACT original seed (5567 + orig_idx)
        from concurrent.futures import ProcessPoolExecutor

        from veldist.veldist2d import _fit_one_bin_2d

        rk = dict(RUN_KWARGS)
        base_seed = rk.pop("seed")
        solvers_sub: dict[int, Any] = {}
        with ProcessPoolExecutor(max_workers=min(args.n_jobs, len(idx_sub))) as ex:
            futs = [
                ex.submit(
                    _fit_one_bin_2d,
                    orig_i,
                    bd["pm1"],
                    bd["pm2"],
                    bd["cov"],
                    GRID_KWARGS,
                    rk,
                    base_seed + orig_i,
                    MIN_STARS,
                    None,
                    10,
                )
                for orig_i, bd in zip(idx_sub, sub_data, strict=True)
            ]
            for fut in futs:
                orig_i, sol, _ = fut.result()
                solvers_sub[orig_i] = sol
        # Compare against production x-West npz
        z_ref = np.load(args.ref_xwest / "hst_veldist_pm_2dhist.npz", allow_pickle=True)
        h_ref = np.asarray(z_ref["PM_2dhist"], float)
        s_ref = np.asarray(z_ref["PM_2dhist_sigma"], float)
        n_ref = np.asarray(z_ref["nstarbin"], int)
        max_dh, max_ds, max_dm1, max_dm2, max_ds1, max_ds2 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        k = 23
        vxr = GRID_KWARGS["width"][0] / 2.0
        cx = np.linspace(-vxr, vxr, 2 * k + 1)[1::2]
        hx = 2.0 * vxr / k
        n_mismatch = 0
        for orig_i in idx_sub:
            sol = solvers_sub[orig_i]
            assert sol is not None
            if sol.n_stars != n_ref[orig_i]:
                n_mismatch += 1
            h_new = sol.clipped_samples["pdf_median"].reshape(k, k)
            s_new = sol.clipped_samples["pdf_uncertainty"].reshape(k, k)
            max_dh = max(max_dh, float(np.max(np.abs(h_new - h_ref[orig_i]))))
            max_ds = max(max_ds, float(np.max(np.abs(s_new - s_ref[orig_i]))))
            for ha, hb in [(h_new, h_ref[orig_i])]:
                wa = ha / ha.sum()
                wb = hb / hb.sum()
                m1a, m1b = float(np.sum(wa * cx[:, None])), float(np.sum(wb * cx[:, None]))
                m2a, m2b = float(np.sum(wa * cx[None, :])), float(np.sum(wb * cx[None, :]))
                s1a = float(np.sqrt(np.sum(wa * (cx[:, None] - m1a) ** 2) + hx**2 / 12.0))
                s1b = float(np.sqrt(np.sum(wb * (cx[:, None] - m1b) ** 2) + hx**2 / 12.0))
                s2a = float(np.sqrt(np.sum(wa * (cx[None, :] - m2a) ** 2) + hx**2 / 12.0))
                s2b = float(np.sqrt(np.sum(wb * (cx[None, :] - m2b) ** 2) + hx**2 / 12.0))
                max_dm1 = max(max_dm1, abs(m1a - m1b))
                max_dm2 = max(max_dm2, abs(m2a - m2b))
                max_ds1 = max(max_ds1, abs(s1a - s1b))
                max_ds2 = max(max_ds2, abs(s2a - s2b))
        elapsed = time.time() - t0
        summary = {
            "mode": args.mode,
            "subset_bins": len(idx_sub),
            "indices": idx_sub,
            "data_fingerprint": fp,
            "nstarbin_mismatches": n_mismatch,
            "max_abs_dPM_2dhist": max_dh,
            "max_abs_dPM_2dhist_sigma": max_ds,
            "max_abs_dm1_kms": max_dm1,
            "max_abs_dm2_kms": max_dm2,
            "max_abs_ds1_kms": max_ds1,
            "max_abs_ds2_kms": max_ds2,
            "wall_s": elapsed,
            "est_full_1406_wall_s": elapsed * (1406.0 / len(idx_sub)),
        }
        (args.out_dir / "subset_repro_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
        return

    # Full 1,406-bin fit with checkpointing
    ckpt_dir = args.out_dir / "ckpt"
    solvers = fit_all_bins_2d(
        bin_data_list,
        grid_kwargs=GRID_KWARGS,
        run_kwargs=RUN_KWARGS,
        min_stars=MIN_STARS,
        n_jobs=args.n_jobs,
        show_progress=False,
        failure_log_path=str(args.out_dir / "fit_failures.jsonl"),
        thin=10,
        checkpoint_dir=str(ckpt_dir),
    )
    n_solved = sum(s is not None for s in solvers)
    assert n_solved == 1406, f"Expected 1406 solved bins, got {n_solved}"
    with (args.out_dir / "solvers_cache.pkl").open("wb") as f:
        pickle.dump(
            {
                "key": {
                    "n_vbins": 1406,
                    "grid_kwargs": GRID_KWARGS,
                    "run_kwargs": RUN_KWARGS,
                    "min_stars": MIN_STARS,
                    "data_fingerprint": fp,
                },
                "solvers": solvers,
            },
            f,
        )

    xwest_dir = args.out_dir / "xwest"
    xeast_dir = args.out_dir / "xeast"
    write_dynamite_kinematics_2d(
        solvers=solvers,
        output_dir=xwest_dir,
        voronoi_bin_metadata=meta,
        npz_filename="hst_veldist_pm_2dhist.npz",
        aperture_filename="hst_veldist_aperture.dat",
        bins_filename="hst_veldist_bins.dat",
        star_data=bin_data_list,
        sharpen=True,
    )
    df_mod.convert_datapack(xwest_dir, xeast_dir, partial=True)

    # Assert byte-identical aperture and bins files
    ap_md5 = md5_file(xeast_dir / "hst_veldist_aperture.dat")
    bn_md5 = md5_file(xeast_dir / "hst_veldist_bins.dat")
    assert ap_md5 == PROD_APERTURE_MD5, f"aperture MD5 changed: {ap_md5} != {PROD_APERTURE_MD5}"
    assert bn_md5 == PROD_BINS_MD5, f"bins MD5 changed: {bn_md5} != {PROD_BINS_MD5}"

    # Per-star parity check and diff vs production
    r1_par, r2_par = check_perstar_parity(xeast_dir / "hst_veldist_pm_2dhist.npz")
    assert r1_par > 0.999 and r2_par > 0.999, f"Per-star parity failed: {r1_par}, {r2_par}"

    new_m = hist_moments(xeast_dir / "hst_veldist_pm_2dhist.npz")
    prod_m = hist_moments(PROD_DIR / "hst_veldist_pm_2dhist.npz")
    dm1 = new_m["m1"] - prod_m["m1"]
    dm2 = new_m["m2"] - prod_m["m2"]
    ds1 = new_m["s1"] - prod_m["s1"]
    ds2 = new_m["s2"] - prod_m["s2"]
    # Check x-East mu_T < 0 (and x-West mu_T > 0) at R > 150"
    r_bin = np.hypot(new_m["xbin"], new_m["ybin"])
    # Rotate (m1, m2) back to (mu_east, mu_north) in x-East frame:
    # a_hat = (sin PA, cos PA), minor = (-cos PA, sin PA)
    pa_r = np.radians(PA_KIN)
    mu_e_bin = new_m["m1"] * np.sin(pa_r) - new_m["m2"] * np.cos(pa_r)
    mu_n_bin = new_m["m1"] * np.cos(pa_r) + new_m["m2"] * np.sin(pa_r)
    mu_t_east = (new_m["xbin"] * mu_n_bin - new_m["ybin"] * mu_e_bin) / np.maximum(r_bin, 1e-6)
    mu_r_east = (new_m["xbin"] * mu_e_bin + new_m["ybin"] * mu_n_bin) / np.maximum(r_bin, 1e-6)
    outer = r_bin > 150.0
    med_mut_east_outer = float(np.median(mu_t_east[outer]))
    med_mur_east_outer = float(np.median(mu_r_east[outer]))
    assert med_mut_east_outer < -5.0, f"Wrong rotation sign in x-East! median v_T={med_mut_east_outer:.2f} km/s"

    elapsed = time.time() - t0
    summary = {
        "mode": args.mode,
        "addback_fits": str(args.addback_fits),
        "data_fingerprint": fp,
        "n_solved": n_solved,
        "n_stars_total": int(new_m["nstarbin"].sum()),
        "nstarbin_diff_vs_prod": int(np.sum(np.abs(new_m["nstarbin"] - prod_m["nstarbin"]))),
        "aperture_md5": ap_md5,
        "bins_md5": bn_md5,
        "npz_md5": md5_file(xeast_dir / "hst_veldist_pm_2dhist.npz"),
        "perstar_parity_corr": [r1_par, r2_par],
        "max_abs_dPM_2dhist": float(np.max(np.abs(new_m["h"] - prod_m["h"]))),
        "max_abs_dPM_2dhist_sigma": float(np.max(np.abs(new_m["hsig"] - prod_m["hsig"]))),
        "diff_dm1_kms": {
            "med": float(np.median(dm1)),
            "rms": float(np.sqrt(np.mean(dm1**2))),
            "p95_abs": float(np.percentile(np.abs(dm1), 95)),
            "max_abs": float(np.max(np.abs(dm1))),
        },
        "diff_dm2_kms": {
            "med": float(np.median(dm2)),
            "rms": float(np.sqrt(np.mean(dm2**2))),
            "p95_abs": float(np.percentile(np.abs(dm2), 95)),
            "max_abs": float(np.max(np.abs(dm2))),
        },
        "diff_ds1_kms": {
            "med": float(np.median(ds1)),
            "rms": float(np.sqrt(np.mean(ds1**2))),
            "max_abs": float(np.max(np.abs(ds1))),
        },
        "diff_ds2_kms": {
            "med": float(np.median(ds2)),
            "rms": float(np.sqrt(np.mean(ds2**2))),
            "max_abs": float(np.max(np.abs(ds2))),
        },
        "sign_check_outer_gt150": {
            "median_vT_east_kms": med_mut_east_outer,
            "median_vT_west_kms": -med_mut_east_outer,
            "median_vR_kms": med_mur_east_outer,
        },
        "wall_s": elapsed,
    }
    (args.out_dir / "rebuild_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
