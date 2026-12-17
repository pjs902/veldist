#!/usr/bin/env python3
"""Reproducible builder for the omega Cen Gaia DR4 RVS 1D BayesLOSVD DYNAMITE input pack.

Replaces the interactive notebook ``gaia_dr4_rvs_veldist.ipynb`` with a deterministic
script that applies:
  1. Configurable sample cuts on ``veldist_input_rvs`` (``keep``, optional ``P >= p_min``,
     optional radial bounds ``rmin_arcsec``/``rmax_arcsec``, optional ``(G - G_RVS)``
     blending-excess ceiling, optional MUSE duplicate removal).
  2. Shared LOS perspective-rotation removal (``los_frame.los_perspective_from_radec``).
  3. Joint monopole + ring-wise rotation systemic-velocity fit (``los_frame.fit_systemic_velocity``).
  4. Veldist 1D BayesLOSVD inference on the shared velocity grid (``gaussian_core`` prior,
     4 chains x 3000 draws, ``num_warmup=500``, ``seed=5567``).
  5. Row-normalised LOSVD export, ``PSF = 0.0``, ``perspective_corrected = True``,
     and full provenance metadata.
  6. Optional x-West -> x-East conversion via ``dynamite_frame.convert_datapack``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import los_frame as lf  # noqa: E402


def _git_commit(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def load_rvs_catalog(
    path: Path,
    *,
    sample_col: str = "keep",
    p_min: float = 0.5,
    rmin_arcsec: float = 0.0,
    rmax_arcsec: float | None = None,
    max_blend_exc: float | None = None,
    drop_muse_catalog: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load RVS input table and apply science, membership, radial, and blend cuts."""
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    keep_bool = (
        df[sample_col].astype(str).str.lower().isin(("true", "1"))
        if df[sample_col].dtype == object
        else df[sample_col].astype(bool)
    )

    # Blending excess (G - G_RVS) - quad(bp_rp) calibrated on uncrowded R > 8' stars
    gg = df["phot_g_mean_mag"].to_numpy(dtype=float) - df["grvs"].to_numpy(dtype=float)
    bprp = df["bp_rp"].to_numpy(dtype=float)
    b_mask = np.isfinite(bprp) & np.isfinite(gg) & (df["R"].to_numpy(dtype=float) > 8.0)
    co = np.polyfit(bprp[b_mask], gg[b_mask], 2)
    bprp_fill = np.where(np.isfinite(bprp), bprp, float(np.nanmedian(bprp)))
    df = df.copy()
    df["blend_exc"] = gg - np.polyval(co, bprp_fill)

    x_w, y_n = lf.radec_to_tangent_arcsec(df["RAdeg"].to_numpy(float), df["DEdeg"].to_numpy(float), x_east=False)
    r_as = np.hypot(x_w, y_n)
    df["x_west"] = x_w
    df["y_north"] = y_n
    df["r_arcsec"] = r_as

    sel = keep_bool.to_numpy(dtype=bool, copy=True)
    counts = {"n_keep_raw": int(sel.sum())}
    sel &= df["P"].to_numpy(float) >= p_min
    counts["n_after_pmin"] = int(sel.sum())
    sel &= r_as >= rmin_arcsec
    if rmax_arcsec is not None:
        sel &= r_as <= rmax_arcsec
    counts["n_after_rcut"] = int(sel.sum())
    if max_blend_exc is not None:
        sel &= df["blend_exc"].to_numpy(float) < max_blend_exc
    counts["n_after_blend"] = int(sel.sum())

    cat = df.loc[sel].reset_index(drop=True)
    if drop_muse_catalog is not None:
        mu = (
            pd.read_parquet(drop_muse_catalog)
            if drop_muse_catalog.suffix == ".parquet"
            else pd.read_csv(drop_muse_catalog)
        )
        mu = mu[(mu["selection_hq_los"] == 1) & (mu["selection_hq_astrometry_and_membership"] == 1)]
        c_r = SkyCoord(cat["RAdeg"].to_numpy(float) * u.deg, cat["DEdeg"].to_numpy(float) * u.deg)
        c_m = SkyCoord(mu["RAdeg"].to_numpy(float) * u.deg, mu["DEdeg"].to_numpy(float) * u.deg)
        _, sep, _ = c_r.match_to_catalog_sky(c_m)
        dup = sep.arcsec < 0.5
        counts["n_dropped_muse_dup"] = int(dup.sum())
        cat = cat.loc[~dup].reset_index(drop=True)
    counts["n_final"] = int(len(cat))
    return cat, counts


def read_ref_rvs_grid(ref_dir: Path, *, use_all24: bool = True) -> dict[str, object]:
    """Read reference RVS aperture, bins.dat, and velocity grid (handling x-East or x-West)."""
    ap_file = ref_dir / "rvs_veldist_aperture.dat"
    if not ap_file.exists():
        ap_file = ref_dir / "veldist_aperture.dat"
    bn_file = ref_dir / ("rvs_veldist_bins_all24.dat.bak" if use_all24 else "rvs_veldist_bins.dat")
    if not bn_file.exists():
        bn_file = ref_dir / "rvs_veldist_bins.dat"
    if not bn_file.exists():
        bn_file = ref_dir / "veldist_bins.dat"
    kin_file = ref_dir / ("rvs_veldist_kinematics_all24.ecsv.bak" if use_all24 else "rvs_veldist_kinematics.ecsv")
    if not kin_file.exists():
        kin_file = ref_dir / "rvs_veldist_kinematics.ecsv"
    if not kin_file.exists():
        kin_file = ref_dir / "veldist_kinematics.ecsv"

    ap_lines = [ln.strip().split() for ln in ap_file.read_text().strip().splitlines()[1:] if ln.strip()]
    x0_in, y0 = float(ap_lines[0][0]), float(ap_lines[0][1])
    xs, ys = float(ap_lines[1][0]), float(ap_lines[1][1])
    ang = float(ap_lines[2][0])
    nx, ny = int(ap_lines[3][0]), int(ap_lines[3][1])
    toks = bn_file.read_text().split()
    ids_in = np.asarray(toks[2 : 2 + int(toks[1])], dtype=int).reshape(ny, nx)
    ref_tbl = Table.read(kin_file, format="ascii.ecsv")

    is_xeast = abs((ang - (lf.PA_KIN_DEG - 90.0) + 180.0) % 360.0 - 180.0) < 5.0
    if is_xeast:
        x0_w = -(x0_in + xs)
        ids_w = ids_in[:, ::-1].copy()
        xb_w = -np.asarray(ref_tbl["xbin"], dtype=float)
    else:
        x0_w = x0_in
        ids_w = ids_in.copy()
        xb_w = np.asarray(ref_tbl["xbin"], dtype=float)
    yb = np.asarray(ref_tbl["ybin"], dtype=float)
    return {
        "x0_w": x0_w,
        "y0": y0,
        "xs": xs,
        "ys": ys,
        "nx": nx,
        "ny": ny,
        "ids_w": ids_w,
        "xb_w": xb_w,
        "yb": yb,
        "n_bins": len(ref_tbl),
        "nvbins": int(ref_tbl.meta["nvbins"]),
        "dv": float(ref_tbl.meta["dv"]),
    }


def assign_and_filter_bins(
    cat: pd.DataFrame,
    ref: dict[str, object],
    *,
    rmin_bin_center: float = 0.0,
    rmax_bin_center: float | None = None,
    rmax_pixel: float | None = None,
    min_stars: int = 15,
) -> tuple[list[dict[str, np.ndarray]], np.ndarray, list[dict[str, float]], np.ndarray]:
    """Assign stars to reference Voronoi bins and mask dropped bins/pixels."""
    nx, ny = int(ref["nx"]), int(ref["ny"])
    dx = float(ref["xs"]) / nx
    dy = float(ref["ys"]) / ny
    x0_w, y0 = float(ref["x0_w"]), float(ref["y0"])
    ids_w = np.asarray(ref["ids_w"], dtype=int).copy()

    # Optional pixel-level outer radial mask (e.g. tidal equilibrium radius R_eq)
    if rmax_pixel is not None:
        xc = x0_w + (np.arange(nx) + 0.5) * dx
        yc = y0 + (np.arange(ny) + 0.5) * dy
        xg, yg = np.meshgrid(xc, yc, indexing="xy")
        ids_w[np.hypot(xg, yg) > rmax_pixel] = 0

    x_w = cat["x_west"].to_numpy(float)
    y_n = cat["y_north"].to_numpy(float)
    ix = np.floor((x_w - x0_w) / dx).astype(int)
    iy = np.floor((y_n - y0) / dy).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    bid = np.zeros(len(cat), dtype=int)
    bid[ok] = ids_w[iy[ok], ix[ok]]

    v_final = cat["v_final"].to_numpy(float)
    e_raw = cat["e_RVel"].to_numpy(float)
    xb_w = np.asarray(ref["xb_w"], dtype=float)
    yb = np.asarray(ref["yb"], dtype=float)
    n_orig = int(ref["n_bins"])

    bin_data: list[dict[str, np.ndarray]] = []
    bins_meta: list[dict[str, float]] = []
    remap = np.zeros(n_orig + 1, dtype=int)
    kept_orig: list[int] = []

    for i in range(n_orig):
        old_id = i + 1
        m = bid == old_id
        r_cen = float(np.hypot(xb_w[i], yb[i]))
        keep_bin = (
            int(m.sum()) >= min_stars
            and r_cen >= rmin_bin_center
            and (rmax_bin_center is None or r_cen <= rmax_bin_center)
            and bool(np.any(ids_w == old_id))
        )
        if not keep_bin:
            continue
        new_id = len(kept_orig) + 1
        remap[old_id] = new_id
        kept_orig.append(old_id)
        bin_data.append({"vel": v_final[m], "err": e_raw[m]})
        # Recompute star-mean bin centroid when pixels were truncated, else keep exact ref centroid
        if rmax_pixel is not None:
            bins_meta.append({"xbin": float(np.mean(x_w[m])), "ybin": float(np.mean(y_n[m]))})
        else:
            bins_meta.append({"xbin": float(xb_w[i]), "ybin": float(yb[i])})

    ids_out = remap[ids_w]
    return bin_data, ids_out, bins_meta, np.asarray(kept_orig, dtype=int)


def stamp_rvs_meta(
    ecsv_path: Path,
    sys_fit: lf.SystemicFitResult,
    args: argparse.Namespace,
    counts: dict[str, int],
    commit: str,
) -> None:
    """Normalise LOSVD rows and write perspective/cut provenance metadata."""
    tbl = Table.read(ecsv_path, format="ascii.ecsv")
    nvbins = int(tbl.meta["nvbins"])
    losvd = np.column_stack([np.asarray(tbl[f"losvd_{j}"], dtype=float) for j in range(nvbins)])
    dlosvd = np.column_stack([np.asarray(tbl[f"dlosvd_{j}"], dtype=float) for j in range(nvbins)])
    sums = losvd.sum(axis=1, keepdims=True)
    if not np.allclose(sums, 1.0, atol=1e-9):
        losvd = losvd / sums
        dlosvd = dlosvd / sums
        for j in range(nvbins):
            tbl[f"losvd_{j}"] = losvd[:, j]
            tbl[f"dlosvd_{j}"] = dlosvd[:, j]
    tbl.meta["PSF"] = {"sigma": [0.0], "weight": [1.0]}
    tbl.meta["perspective_corrected"] = True
    tbl.meta["losvd_rows_normalised"] = True
    tbl.meta["v_sys_kms"] = round(sys_fit.v_sys, 4)
    tbl.meta["v_sys_err_kms"] = round(sys_fit.e_v_sys, 4)
    tbl.meta["v_sys_median_kms"] = round(sys_fit.median_v, 4)
    tbl.meta["v_sys_method"] = f"joint_monopole_ring_dipole_{sys_fit.n_rings}rings"
    tbl.meta["los_frame_bulk_pm_masyr"] = [lf.MU_RA_BULK_MASYR, lf.MU_DEC_BULK_MASYR]
    tbl.meta["los_frame_d_kpc"] = lf.D_KPC
    tbl.meta["p_mem_min"] = float(args.p_min)
    tbl.meta["rmin_bin_center_arcsec"] = float(args.rmin_bin_center)
    tbl.meta["rmax_arcsec"] = float(args.rmax_arcsec) if args.rmax_arcsec is not None else -1.0
    tbl.meta["max_blend_exc"] = float(args.max_blend_exc) if args.max_blend_exc is not None else -1.0
    tbl.meta["star_counts"] = counts
    tbl.meta["source_catalog"] = str(args.input)
    tbl.meta["producer_script"] = "dynamite_dataprep/build_rvs_los_pack.py"
    tbl.meta["producer_commit"] = commit
    tbl.write(str(ecsv_path), format="ascii.ecsv", overwrite=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build perspective-corrected Gaia DR4 RVS 1D BayesLOSVD pack.")
    ap.add_argument("--input", type=Path, required=True, help="veldist_input_rvs (.parquet or .csv)")
    ap.add_argument("--ref-pack", type=Path, required=True, help="Reference pack dir for Voronoi bins & v-grid")
    ap.add_argument("--outdir", type=Path, required=True, help="Output directory (x-West intermediate)")
    ap.add_argument("--xeast-outdir", type=Path, default=None, help="Optional converted x-East output directory")
    ap.add_argument("--use-all24", action="store_true", default=True, help="Start from 24-bin reference map")
    ap.add_argument("--p-min", type=float, default=0.5, help="Minimum membership probability P")
    ap.add_argument("--rmin-arcsec", type=float, default=0.0, help="Star-level minimum radius [arcsec]")
    ap.add_argument("--rmax-arcsec", type=float, default=None, help="Star- and pixel-level maximum radius [arcsec]")
    ap.add_argument("--rmin-bin-center", type=float, default=360.0, help="Minimum bin-centroid radius [arcsec]")
    ap.add_argument("--rmax-bin-center", type=float, default=None, help="Maximum bin-centroid radius [arcsec]")
    ap.add_argument("--max-blend-exc", type=float, default=None, help="Optional max (G-G_RVS) blend excess [mag]")
    ap.add_argument("--drop-muse-catalog", type=Path, default=None, help="Drop RVS stars within 0.5'' of MUSE HQ")
    ap.add_argument("--min-stars", type=int, default=15, help="Minimum stars per kept bin")
    ap.add_argument("--n-rings", type=int, default=6, help="Number of radial rings for v_sys dipole fit")
    ap.add_argument("--num-warmup", type=int, default=500)
    ap.add_argument("--num-samples", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=5567)
    ap.add_argument("--export-stars", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cat, counts = load_rvs_catalog(
        args.input,
        p_min=args.p_min,
        rmin_arcsec=args.rmin_arcsec,
        rmax_arcsec=args.rmax_arcsec,
        max_blend_exc=args.max_blend_exc,
        drop_muse_catalog=args.drop_muse_catalog,
    )
    x_e = -cat["x_west"].to_numpy(float)
    y_n = cat["y_north"].to_numpy(float)
    dv_persp = lf.los_perspective_term(x_e, y_n)
    v_persp = cat["RVel"].to_numpy(float) - dv_persp
    sys_fit = lf.fit_systemic_velocity(x_e, y_n, v_persp, cat["e_RVel"].to_numpy(float), n_rings=args.n_rings)
    cat["v_final"] = v_persp - sys_fit.v_sys

    ref = read_ref_rvs_grid(args.ref_pack, use_all24=args.use_all24)
    bin_data, ids_out, bins_meta, kept_orig = assign_and_filter_bins(
        cat,
        ref,
        rmin_bin_center=args.rmin_bin_center,
        rmax_bin_center=args.rmax_bin_center,
        rmax_pixel=args.rmax_arcsec,
        min_stars=args.min_stars,
    )
    n_stars_kept = sum(len(b["vel"]) for b in bin_data)
    print(
        f"RVS cuts: {counts}; kept {len(bin_data)} bins ({n_stars_kept} stars), orig IDs={kept_orig.tolist()}",
        flush=True,
    )
    print(
        f"Perspective: [{dv_persp.min():+.3f}, {dv_persp.max():+.3f}] km/s (rms {np.std(dv_persp):.3f}); "
        f"v_sys = {sys_fit.v_sys:.3f} +/- {sys_fit.e_v_sys:.3f} km/s (median {sys_fit.median_v:.3f})",
        flush=True,
    )
    if args.dry_run:
        return

    import numpyro

    numpyro.set_host_device_count(4)
    import jax
    from veldist import fit_all_bins, write_dynamite_kinematics

    print(f"JAX devices: {jax.local_device_count()}", flush=True)
    nvbins, dv = int(ref["nvbins"]), float(ref["dv"])
    grid_kwargs = {"center": 0.0, "width": nvbins * dv, "n_bins": nvbins}
    run_kwargs = {
        "num_warmup": args.num_warmup,
        "num_samples": args.num_samples,
        "gpu": False,
        "seed": args.seed,
        "prior": "gaussian_core",
        "target_accept_prob": 0.95,
        "dense_mass": True,
        "num_chains": 4,
    }
    solvers = fit_all_bins(bin_data, grid_kwargs=grid_kwargs, run_kwargs=run_kwargs, min_stars=args.min_stars)
    n_ok = sum(s is not None for s in solvers)
    print(f"RVS veldist solved {n_ok}/{len(solvers)} bins", flush=True)
    if n_ok != len(solvers):
        msg = f"Expected all {len(solvers)} RVS bins to solve, got {n_ok}"
        raise RuntimeError(msg)

    meta = {
        "bins": bins_meta,
        "aperture": {
            "x_start": float(ref["x0_w"]),
            "y_start": float(ref["y0"]),
            "x_size": float(ref["xs"]),
            "y_size": float(ref["ys"]),
            "angle_deg": 270.0 - lf.PA_KIN_DEG,
            "nx": int(ref["nx"]),
            "ny": int(ref["ny"]),
        },
        "pixel_bin_ids": ids_out,
        "psf": {"sigma": [0.0], "weight": [1.0]},
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    write_kwargs: dict[str, object] = {
        "kin_filename": "rvs_veldist_kinematics.ecsv",
        "aperture_filename": "rvs_veldist_aperture.dat",
        "bins_filename": "rvs_veldist_bins.dat",
        "star_data": bin_data if args.export_stars else None,
    }
    try:
        write_dynamite_kinematics(solvers, args.outdir, meta, normalize_rows=True, **write_kwargs)
    except TypeError:
        write_dynamite_kinematics(solvers, args.outdir, meta, **write_kwargs)

    commit = _git_commit(HERE.parent)
    stamp_rvs_meta(args.outdir / "rvs_veldist_kinematics.ecsv", sys_fit, args, counts, commit)

    if args.xeast_outdir is not None:
        import shutil
        import dynamite_frame as df_mod

        df_mod.convert_datapack(args.outdir, args.xeast_outdir, partial=True, tol_deg=15.0)
        stars_src = args.outdir / "rvs_veldist_kinematics_stars.npz"
        if stars_src.is_file():
            shutil.copy2(stars_src, args.xeast_outdir / stars_src.name)
        print(f"Converted x-East RVS pack -> {args.xeast_outdir}", flush=True)


if __name__ == "__main__":
    main()
