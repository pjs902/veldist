#!/usr/bin/env python3
"""Rebuild the 1,406-bin elliptical Gaia-DR4 HST PM pack with prior='gg_core' + multinomial_floor.

Supports clean 2-way (or N-way) sharded execution writing disjoint atomic per-bin checkpoints
into a shared --ckpt-dir, followed by a fast --assemble-only pass that writes x-West and
x-East DYNAMITE packs and verifies every invariant (byte-identical aperture/bins MD5s,
per-star CSR parity > 0.999, outer rotation sign, and multinomial floor compliance).

Inputs (on node):
  --astro-fits   : $W/addback_ell/data/astrometry.fits
  --hq-mask      : $W/addback_ell/data/hst_hq_mask.npy
  --addback-fits : $W/addback_ell/out/addback_ell_dr4.fits  (elliptical DR4 add-back preserved)
  --ref-xwest    : $W/addback_ell/ref_xwest

Outputs:
  --ckpt-dir     : bin_{i:04d}.pkl atomic checkpoints
  --out-dir      : xwest/ + xeast/ (hst_veldist_{pm_2dhist.npz,aperture.dat,bins.dat}) + hst_gg_summary.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import sys
import time
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np
from astropy.table import Table

W_ROOT = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
PROD_APERTURE_MD5 = "4d74f923eff102951fca66a5be24cfd2"
PROD_BINS_MD5 = "4bd6171169694969709ad3f219f44da2"

RA0_DEG = 201.696833
DEC0_DEG = -47.479569
PA_KIN = 104.3
GRID_KWARGS: dict[str, Any] = {
    "center": (0.0, 0.0),
    "width": (165.61277588006868, 165.61277588006868),
    "n_bins": 23,
}
DEFAULT_SEED = 5567
MIN_STARS = 10


def md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324


def load_xwest_template(ref_dir: Path) -> tuple[dict[str, Any], np.ndarray, float, float, float, float, int, int]:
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


def build_hst_bin_data(
    astro_fits: Path,
    hq_mask_npy: Path,
    addback_fits: Path,
    ref_dir: Path,
) -> tuple[list[dict[str, np.ndarray]], dict[str, Any], str]:
    """Construct exact per-bin pm1/pm2/cov dicts with elliptical Gaia-DR4 add-back."""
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

    d_pmx_west = np.asarray(t_rot["d_pmx_west"][hq_mask], dtype=np.float64)
    d_pmy_north = np.asarray(t_rot["d_pmy_north"][hq_mask], dtype=np.float64)

    pmra_rot = -pmra_corr + d_pmx_west
    pmdec_rot = pmdec_corr + d_pmy_north

    ra_r, de_r = np.radians(ra), np.radians(dec)
    r0_r, d0_r = np.radians(RA0_DEG), np.radians(DEC0_DEG)
    x_cart = -np.cos(de_r) * np.sin(ra_r - r0_r) * 206264.806
    y_cart = (np.sin(de_r) * np.cos(d0_r) - np.cos(de_r) * np.sin(d0_r) * np.cos(ra_r - r0_r)) * 206264.806

    ix = np.floor((x_cart - x0) / (xs / nx)).astype(int)
    iy = np.floor((y_cart - y0) / (ys / ny)).astype(int)
    assert np.all((ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)), "Stars outside aperture grid"
    vbin = pixel_bin_ids[iy, ix] - 1
    assert np.all((vbin >= 0) & (vbin < n_vbins)), "Stars in unbinned pixel"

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
    print(f"Built {n_vbins} HST elliptical-DR4 bins ({len(pm1):,} stars), SHA-256={fp}", flush=True)
    return bin_data_list, meta, fp


def _ckpt_key(
    i: int,
    bd: dict[str, np.ndarray],
    run_kwargs: dict[str, Any],
    seed: int,
    thin: int,
    multinomial_floor: bool,
) -> str:
    h = hashlib.sha256()
    for k in ("pm1", "pm2", "cov"):
        h.update(np.ascontiguousarray(bd[k], dtype=float).tobytes())
    return repr((GRID_KWARGS, sorted(run_kwargs.items()), seed, MIN_STARS, thin, multinomial_floor, h.hexdigest()))


def check_perstar_parity_and_floor(npz_path: Path, expect_floor: bool) -> dict[str, float]:
    z = np.load(npz_path, allow_pickle=True)
    h = np.asarray(z["PM_2dhist"], float)
    s = np.asarray(z["PM_2dhist_sigma"], float)
    n_st = np.asarray(z["nstarbin"], float)
    k = h.shape[1]
    idx = np.arange(k, dtype=float)
    sc = h.sum(axis=(1, 2), keepdims=True)
    w = h / sc
    s_n = s / sc

    hx_mean = np.sum(w * idx[None, :, None], axis=(1, 2))
    hy_mean = np.sum(w * idx[None, None, :], axis=(1, 2))

    ptr = z["PM_star_indptr"]
    cell = z["PM_star_cell"]
    mass = z["PM_star_mass"].astype(float)
    ap = z["PM_star_aperture"]
    cx_star = (cell // k).astype(float)
    cy_star = (cell % k).astype(float)
    s_mass = np.add.reduceat(mass, ptr[:-1])
    s_x = np.add.reduceat(mass * cx_star, ptr[:-1]) / np.maximum(s_mass, 1e-12)
    s_y = np.add.reduceat(mass * cy_star, ptr[:-1]) / np.maximum(s_mass, 1e-12)
    ax_mean = np.bincount(ap, weights=s_x, minlength=h.shape[0]) / np.maximum(np.bincount(ap, minlength=h.shape[0]), 1)
    ay_mean = np.bincount(ap, weights=s_y, minlength=h.shape[0]) / np.maximum(np.bincount(ap, minlength=h.shape[0]), 1)
    r1 = float(np.corrcoef(hx_mean, ax_mean)[0, 1])
    r2 = float(np.corrcoef(hy_mean, ay_mean)[0, 1])

    n_bc = n_st[:, None, None]
    s_fl = np.sqrt(np.maximum(w, 1.0 / n_bc) / n_bc)
    min_floor_ratio = float(np.min(s_n / np.maximum(s_fl, 1e-30)))
    med_n_s2_over_h = float(np.median(n_bc * s_n**2 / np.maximum(w, 1e-30)))
    if expect_floor:
        assert min_floor_ratio >= 0.9999, f"Multinomial floor violated: min(s/s_fl)={min_floor_ratio:.6f}"

    # Check outer rotation sign in x-East (v_T < -5 km/s)
    vxr, vyr = float(z["vxrange"]), float(z["vyrange"])
    cx = np.linspace(-vxr, vxr, 2 * k + 1)[1::2]
    cy = np.linspace(-vyr, vyr, 2 * k + 1)[1::2]
    m1 = np.sum(w * cx[None, :, None], axis=(1, 2))
    m2 = np.sum(w * cy[None, None, :], axis=(1, 2))
    xb = np.asarray(z["xbin"], float)
    yb = np.asarray(z["ybin"], float)
    rb = np.hypot(xb, yb)
    pa_r = np.radians(PA_KIN)
    mu_e = m1 * np.sin(pa_r) - m2 * np.cos(pa_r)
    mu_n = m1 * np.cos(pa_r) + m2 * np.sin(pa_r)
    v_t = (xb * mu_n - yb * mu_e) / np.maximum(rb, 1e-6)
    med_vt_outer = float(np.median(v_t[rb > 150.0]))
    assert r1 > 0.999 and r2 > 0.999, f"Per-star parity failed: {r1:.5f}, {r2:.5f}"
    assert med_vt_outer < -5.0, f"Wrong x-East rotation sign: med v_T(R>150)={med_vt_outer:.2f}"
    return {
        "r1_parity": r1,
        "r2_parity": r2,
        "min_floor_ratio": min_floor_ratio,
        "med_N_s2_over_h": med_n_s2_over_h,
        "med_vT_outer_kms": med_vt_outer,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--astro-fits", type=Path, default=W_ROOT / "addback_ell/data/astrometry.fits")
    ap.add_argument("--hq-mask", type=Path, default=W_ROOT / "addback_ell/data/hst_hq_mask.npy")
    ap.add_argument("--addback-fits", type=Path, default=W_ROOT / "addback_ell/out/addback_ell_dr4.fits")
    ap.add_argument("--ref-xwest", type=Path, default=W_ROOT / "addback_ell/ref_xwest")
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="Shared per-bin checkpoint directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory (xwest/, xeast/, summary)")
    ap.add_argument("--prior", choices=("gg_core", "gaussian_core", "gmrf"), default="gg_core")
    ap.add_argument("--num-warmup", type=int, default=300)
    ap.add_argument("--num-samples", type=int, default=1000)
    ap.add_argument("--target-accept-prob", type=float, default=0.92)
    ap.add_argument("--pad-bucket", type=int, default=256)
    ap.add_argument("--thin", type=int, default=10)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--no-multinomial-floor", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--shard", type=int, default=0, help="0-based shard index")
    ap.add_argument("--n-shards", type=int, default=1, help="Total number of shards (e.g. 2 for 2-way split)")
    ap.add_argument("--assemble-only", action="store_true", help="Assemble all 1,406 checkpoints and write pack")
    ap.add_argument("--dry-run", action="store_true", help="Verify inputs and shard split, then exit")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    multinomial_floor = not args.no_multinomial_floor
    run_kwargs: dict[str, Any] = {
        "prior": args.prior,
        "num_warmup": int(args.num_warmup),
        "num_samples": int(args.num_samples),
        "target_accept_prob": float(args.target_accept_prob),
        "dense_mass": False,
        "gpu": False,
        "pad_bucket": int(args.pad_bucket),
    }

    t0 = time.perf_counter()
    bin_data_list, meta, fp = build_hst_bin_data(args.astro_fits, args.hq_mask, args.addback_fits, args.ref_xwest)
    n_vbins = len(bin_data_list)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        idx = list(range(args.shard, n_vbins, args.n_shards))
        print(
            f"[dry-run] shard={args.shard}/{args.n_shards}: {len(idx)} bins, "
            f"run_kwargs={run_kwargs}, multinomial_floor={multinomial_floor}",
            flush=True,
        )
        return

    if not args.assemble_only:
        from veldist.veldist2d import _fit_one_bin_2d

        indices = list(range(args.shard, n_vbins, args.n_shards))
        todo: list[tuple[int, str]] = []
        n_cached = 0
        for i in indices:
            key = _ckpt_key(i, bin_data_list[i], run_kwargs, args.seed + i, args.thin, multinomial_floor)
            cp = args.ckpt_dir / f"bin_{i:04d}.pkl"
            if cp.exists():
                with cp.open("rb") as f:
                    rec = pickle.load(f)
                if rec["key"] != key:
                    raise ValueError(f"{cp} key mismatch; use a fresh --ckpt-dir for new settings")
                n_cached += 1
            else:
                todo.append((i, key))
        print(
            f"[HST shard {args.shard}/{args.n_shards}] total={len(indices)}, cached={n_cached}, "
            f"todo={len(todo)}, n_jobs={args.n_jobs}, run_kwargs={run_kwargs}, floor={multinomial_floor}",
            flush=True,
        )
        fail_log = args.out_dir / f"fit_failures_shard{args.shard}.jsonl"
        fail_log.write_text("")
        if todo:
            ctx = mp.get_context("spawn")
            done = 0
            n_fail = 0
            t_fit = time.perf_counter()
            with ProcessPoolExecutor(max_workers=args.n_jobs, mp_context=ctx) as ex:
                futs = {
                    ex.submit(
                        _fit_one_bin_2d,
                        i,
                        bin_data_list[i]["pm1"],
                        bin_data_list[i]["pm2"],
                        bin_data_list[i]["cov"],
                        GRID_KWARGS,
                        run_kwargs,
                        args.seed + i,
                        MIN_STARS,
                        str(fail_log),
                        args.thin,
                        multinomial_floor,
                    ): (i, key)
                    for i, key in todo
                }
                for fut in as_completed(futs):
                    i, key = futs[fut]
                    _, solver, skipped = fut.result()
                    if solver is None and not skipped:
                        n_fail += 1
                    else:
                        tmp = args.ckpt_dir / f"bin_{i:04d}.pkl.tmp.{os.getpid()}"
                        with tmp.open("wb") as f:
                            pickle.dump({"key": key, "solver": solver, "skipped": skipped}, f)
                        os.replace(tmp, args.ckpt_dir / f"bin_{i:04d}.pkl")
                    done += 1
                    if done % 50 == 0 or done == len(todo):
                        dt = time.perf_counter() - t_fit
                        rate = done / max(dt, 1e-6)
                        eta = (len(todo) - done) / max(rate, 1e-6)
                        print(
                            f"  [shard {args.shard}] {done}/{len(todo)} done ({dt:.0f}s elapsed, "
                            f"{rate:.2f} bin/s, ETA {eta / 60:.1f} min, fail={n_fail})",
                            flush=True,
                        )
            assert n_fail == 0, f"Shard {args.shard} had {n_fail} failed bins (see {fail_log})"
        if args.n_shards > 1:
            print(
                f"[HST shard {args.shard}/{args.n_shards}] COMPLETE in {(time.perf_counter() - t0) / 60:.1f} min.",
                flush=True,
            )
            return

    # Assemble all 1,406 checkpoints and export x-West -> x-East
    from veldist.dynamite2d import write_dynamite_kinematics_2d

    sys.path.insert(0, str(args.ref_xwest))
    import dynamite_frame as df_mod  # noqa: E402

    solvers: list[Any] = []
    missing: list[int] = []
    for i in range(n_vbins):
        cp = args.ckpt_dir / f"bin_{i:04d}.pkl"
        if not cp.exists():
            missing.append(i)
            continue
        key = _ckpt_key(i, bin_data_list[i], run_kwargs, args.seed + i, args.thin, multinomial_floor)
        with cp.open("rb") as f:
            rec = pickle.load(f)
        if rec["key"] != key:
            raise ValueError(f"Checkpoint {cp} key mismatch during assembly")
        solvers.append(rec["solver"])
    assert not missing, f"Missing {len(missing)} checkpoints (first 10: {missing[:10]})"
    n_solved = sum(s is not None for s in solvers)
    assert n_solved == n_vbins, f"Expected {n_vbins} solved bins, got {n_solved}"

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
        multinomial_floor=multinomial_floor,
    )
    df_mod.convert_datapack(xwest_dir, xeast_dir, partial=True)

    ap_md5 = md5_file(xeast_dir / "hst_veldist_aperture.dat")
    bn_md5 = md5_file(xeast_dir / "hst_veldist_bins.dat")
    assert ap_md5 == PROD_APERTURE_MD5, f"aperture MD5 mismatch: {ap_md5}"
    assert bn_md5 == PROD_BINS_MD5, f"bins MD5 mismatch: {bn_md5}"
    checks = check_perstar_parity_and_floor(xeast_dir / "hst_veldist_pm_2dhist.npz", expect_floor=multinomial_floor)

    summary = {
        "prior": args.prior,
        "multinomial_floor": multinomial_floor,
        "run_kwargs": run_kwargs,
        "addback_fits": str(args.addback_fits),
        "data_fingerprint": fp,
        "n_solved": n_solved,
        "aperture_md5": ap_md5,
        "bins_md5": bn_md5,
        "npz_md5": md5_file(xeast_dir / "hst_veldist_pm_2dhist.npz"),
        "checks": checks,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "hst_gg_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
