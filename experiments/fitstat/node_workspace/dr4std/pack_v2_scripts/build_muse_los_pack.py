#!/usr/bin/env python3
"""Reproducible builder for the omega Cen MUSE 1D BayesLOSVD DYNAMITE input pack.

Replaces the interactive notebook ``muse_veldist_refit_20261031.ipynb`` with a
deterministic script that applies:
  1. Shared LOS perspective-rotation removal (``los_frame.los_perspective_from_radec``).
  2. Joint monopole + ring-wise rotation systemic-velocity fit (``los_frame.fit_systemic_velocity``).
  3. Veldist 1D BayesLOSVD inference on the validated shared velocity grid
     (``gaussian_core`` prior, 4 chains x 3000 draws, ``num_warmup=500``, ``seed=5567``).
  4. Row-normalised LOSVD export (``normalize_rows=True``), ``PSF = 0.0``,
     ``perspective_corrected = True``, and provenance metadata.
  5. Optional x-West -> x-East conversion via ``dynamite_frame.convert_datapack``.

Example (node):
  XLA_FLAGS=--xla_force_host_platform_device_count=4 \
  python build_muse_los_pack.py \
      --input $W/dr4std/inv/rvs/muse_all.csv \
      --ref-pack $W/dr4std/grid/input/NGC5139_dr4grid_xeast \
      --outdir $W/dr4std/pack_v2_work/muse_xwest \
      --xeast-outdir $W/dr4std/pack_v2_work/muse_xeast \
      --export-stars
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from astropy.table import Table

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


def load_muse_catalog(path: Path) -> pd.DataFrame:
    """Load MUSE catalog (CSV or Parquet) and apply HQ LOS + astrometry/membership cut."""
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    mask = (df["selection_hq_los"] == 1) & (df["selection_hq_astrometry_and_membership"] == 1)
    cat = df.loc[mask, ["RAdeg", "DEdeg", "RVel", "e_RVel"]].dropna().reset_index(drop=True)
    if len(cat) == 0:
        msg = f"No stars passed HQ LOS + astrometry/membership cut in {path}"
        raise ValueError(msg)
    return cat


def read_ref_pack_grid(ref_pack_dir: Path) -> dict[str, object]:
    """Read pixel map, bin centroids, and velocity grid from a reference x-East pack."""
    ap_lines = [
        ln.strip().split()
        for ln in (ref_pack_dir / "veldist_aperture.dat").read_text().strip().splitlines()[1:]
        if ln.strip()
    ]
    x0_e, y0 = float(ap_lines[0][0]), float(ap_lines[0][1])
    xs, ys = float(ap_lines[1][0]), float(ap_lines[1][1])
    ang = float(ap_lines[2][0])
    nx, ny = int(ap_lines[3][0]), int(ap_lines[3][1])
    toks = (ref_pack_dir / "veldist_bins.dat").read_text().split()
    ids_e = np.asarray(toks[2 : 2 + int(toks[1])], dtype=int).reshape(ny, nx)
    ref_tbl = Table.read(ref_pack_dir / "veldist_kinematics.ecsv", format="ascii.ecsv")

    # Convert reference pack to x-West if reference is x-East (angle ~ 14.3 deg)
    is_xeast = abs((ang - (lf.PA_KIN_DEG - 90.0) + 180.0) % 360.0 - 180.0) < 5.0
    if is_xeast:
        x0_w = -(x0_e + xs)
        ids_w = ids_e[:, ::-1].copy()
        xb_w = -np.asarray(ref_tbl["xbin"], dtype=float)
    else:
        x0_w = x0_e
        ids_w = ids_e.copy()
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
        "vcent": np.asarray(ref_tbl.meta["vcent"], dtype=float),
        "ref_flux": np.asarray(ref_tbl["bin_flux"], dtype=int),
    }


def assign_stars_to_ref_bins(x_west: np.ndarray, y_north: np.ndarray, ref: dict[str, object]) -> np.ndarray:
    """Assign stars (x-West, y-North) [arcsec] to 1-based Voronoi bin IDs using ref pixel map."""
    nx, ny = int(ref["nx"]), int(ref["ny"])
    dx = float(ref["xs"]) / nx
    dy = float(ref["ys"]) / ny
    x0_w, y0 = float(ref["x0_w"]), float(ref["y0"])
    ix = np.floor((x_west - x0_w) / dx).astype(int)
    iy = np.floor((y_north - y0) / dy).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ids_w = np.asarray(ref["ids_w"], dtype=int)
    bid = np.zeros(len(x_west), dtype=int)
    bid[ok] = ids_w[iy[ok], ix[ok]]
    return bid


def prepare_muse_data(
    cat: pd.DataFrame,
    ref: dict[str, object],
    *,
    n_rings: int = 6,
) -> tuple[list[dict[str, np.ndarray]], lf.SystemicFitResult, dict[str, float]]:
    """Perspective-correct MUSE RVs, fit v_sys, and group into per-bin arrays."""
    ra = cat["RAdeg"].to_numpy(dtype=float)
    dec = cat["DEdeg"].to_numpy(dtype=float)
    v_raw = cat["RVel"].to_numpy(dtype=float)
    e_raw = cat["e_RVel"].to_numpy(dtype=float)

    x_w, y_n = lf.radec_to_tangent_arcsec(ra, dec, x_east=False)
    x_e = -x_w
    dv_persp = lf.los_perspective_term(x_e, y_n)
    v_persp = v_raw - dv_persp
    sys_fit = lf.fit_systemic_velocity(x_e, y_n, v_persp, e_raw, n_rings=n_rings)
    v_final = v_persp - sys_fit.v_sys

    bid = assign_stars_to_ref_bins(x_w, y_n, ref)
    n_bins = int(ref["n_bins"])
    bin_data: list[dict[str, np.ndarray]] = []
    counts = np.zeros(n_bins, dtype=int)
    for i in range(n_bins):
        m = bid == (i + 1)
        counts[i] = int(m.sum())
        bin_data.append({"vel": v_final[m], "err": e_raw[m]})

    stats = {
        "n_total": int(len(cat)),
        "n_assigned": int((bid > 0).sum()),
        "n_unassigned": int((bid == 0).sum()),
        "persp_min": float(dv_persp.min()),
        "persp_max": float(dv_persp.max()),
        "persp_rms": float(np.std(dv_persp)),
        "max_count_diff_vs_ref": int(np.max(np.abs(counts - np.asarray(ref["ref_flux"], dtype=int)))),
    }
    return bin_data, sys_fit, stats


def stamp_kinematics_meta(
    ecsv_path: Path,
    sys_fit: lf.SystemicFitResult,
    source_path: Path,
    commit: str,
) -> None:
    """Ensure LOSVD rows are normalised and stamp perspective/provenance metadata."""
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
    tbl.meta["source_catalog"] = str(source_path)
    tbl.meta["producer_script"] = "dynamite_dataprep/build_muse_los_pack.py"
    tbl.meta["producer_commit"] = commit
    tbl.write(str(ecsv_path), format="ascii.ecsv", overwrite=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build perspective-corrected MUSE 1D BayesLOSVD pack.")
    ap.add_argument("--input", type=Path, required=True, help="MUSE catalog (.parquet or .csv)")
    ap.add_argument("--ref-pack", type=Path, required=True, help="Reference pack dir for Voronoi bins & v-grid")
    ap.add_argument("--outdir", type=Path, required=True, help="Output directory (x-West intermediate)")
    ap.add_argument("--xeast-outdir", type=Path, default=None, help="Optional converted x-East output directory")
    ap.add_argument("--n-rings", type=int, default=6, help="Number of radial rings for v_sys dipole fit")
    ap.add_argument("--num-warmup", type=int, default=500)
    ap.add_argument("--num-samples", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=5567)
    ap.add_argument("--export-stars", action="store_true", help="Also write veldist_kinematics_stars.npz")
    ap.add_argument("--dry-run", action="store_true", help="Print prep summary and exit before MCMC")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cat = load_muse_catalog(args.input)
    ref = read_ref_pack_grid(args.ref_pack)
    bin_data, sys_fit, stats = prepare_muse_data(cat, ref, n_rings=args.n_rings)
    print(
        f"MUSE prep: {stats['n_assigned']}/{stats['n_total']} assigned "
        f"(unassigned={stats['n_unassigned']}, max_dN_vs_ref={stats['max_count_diff_vs_ref']})",
        flush=True,
    )
    print(
        f"Perspective: [{stats['persp_min']:+.3f}, {stats['persp_max']:+.3f}] km/s (rms {stats['persp_rms']:.3f}); "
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
    solvers = fit_all_bins(bin_data, grid_kwargs=grid_kwargs, run_kwargs=run_kwargs, min_stars=10)
    n_ok = sum(s is not None for s in solvers)
    print(f"MUSE veldist solved {n_ok}/{len(solvers)} bins", flush=True)
    if n_ok != len(solvers):
        msg = f"Expected all {len(solvers)} MUSE bins to solve, got {n_ok}"
        raise RuntimeError(msg)

    xb_w = np.asarray(ref["xb_w"], dtype=float)
    yb = np.asarray(ref["yb"], dtype=float)
    meta = {
        "bins": [{"xbin": float(xb_w[i]), "ybin": float(yb[i])} for i in range(len(xb_w))],
        "aperture": {
            "x_start": float(ref["x0_w"]),
            "y_start": float(ref["y0"]),
            "x_size": float(ref["xs"]),
            "y_size": float(ref["ys"]),
            "angle_deg": 270.0 - lf.PA_KIN_DEG,
            "nx": int(ref["nx"]),
            "ny": int(ref["ny"]),
        },
        "pixel_bin_ids": np.asarray(ref["ids_w"], dtype=int),
        "psf": {"sigma": [0.0], "weight": [1.0]},
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    write_kwargs: dict[str, object] = {
        "kin_filename": "veldist_kinematics.ecsv",
        "aperture_filename": "veldist_aperture.dat",
        "bins_filename": "veldist_bins.dat",
        "star_data": bin_data if args.export_stars else None,
    }
    try:
        write_dynamite_kinematics(solvers, args.outdir, meta, normalize_rows=True, **write_kwargs)
    except TypeError:
        write_dynamite_kinematics(solvers, args.outdir, meta, **write_kwargs)

    commit = _git_commit(HERE.parent)
    stamp_kinematics_meta(args.outdir / "veldist_kinematics.ecsv", sys_fit, args.input, commit)

    if args.xeast_outdir is not None:
        import shutil
        import dynamite_frame as df_mod

        df_mod.convert_datapack(args.outdir, args.xeast_outdir, partial=True)
        stars_src = args.outdir / "veldist_kinematics_stars.npz"
        if stars_src.is_file():
            shutil.copy2(stars_src, args.xeast_outdir / stars_src.name)
        print(f"Converted x-East MUSE pack -> {args.xeast_outdir}", flush=True)


if __name__ == "__main__":
    main()
