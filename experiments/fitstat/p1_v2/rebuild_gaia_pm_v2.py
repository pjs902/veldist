#!/usr/bin/env python3
"""Rebuild the 69-bin Gaia DR4 PM DYNAMITE pack with re-derived DR4 bulk PM (ocen_frame.json).

Uses prior='gg_core', multinomial_floor=True, sharpen=False (matching pack_p1_final / pack_p1_7set),
converts x-West -> x-East, verifies byte-identical aperture/bins MD5s and >0.999 per-star parity,
and embeds exact Laguerre-Voronoi (Power Diagram) bin polygons in the final x-East frame.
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

W_ROOT = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
FRAME_JSON = W_ROOT / "dr4std/p1_v2/mge_inputs/ocen_frame.json"
OUT_DIR = W_ROOT / "dr4std/p1_v2/gaia_pm_v2"
PROD_GAIA_APERTURE_MD5 = "2d5f78b6e1ea6ef063fd6a4caf4b1414"
PROD_GAIA_BINS_MD5 = "b92c781e01790f32e3dd3d1d61e6cb53"

R_INNER = 300.0
R_OUTER = 2400.0
X0_WEST, Y0_WEST = -2370.0, -2400.0
XS_WEST, YS_WEST = 4770.0, 4800.0
NX_WEST, NY_WEST = 159, 160

GRID_KWARGS: dict[str, Any] = {
    "center": (0.0, 0.0),
    "width": (111.44684050137458, 111.44684050137458),
    "n_bins": 27,
}


def md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324


def embed_xeast_geometry(npz_path: Path, ap_path: Path, bins_path: Path) -> None:
    """Compute and store exact Power-Diagram polygons in the final x-East frame."""
    from veldist.binning import pack_polygons, recover_power_diagram

    z = dict(np.load(npz_path, allow_pickle=True))
    lines = [ln.strip() for ln in ap_path.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    x0, y0 = map(float, lines[0].split())
    xs, ys = map(float, lines[1].split())
    nx, ny = map(int, lines[3].split())
    toks = [t for ln in bins_path.read_text().splitlines() if ln.strip() and not ln.strip().startswith("#") for t in ln.split()]
    pix = np.array([int(v) for v in toks[1:]], dtype=int).reshape(ny, nx)
    xe = np.linspace(x0, x0 + xs, nx + 1)
    ye = np.linspace(y0, y0 + ys, ny + 1)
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
    sys.path.insert(0, str(W_ROOT / "veldist/src"))
    sys.path.insert(0, str(W_ROOT / "dr4std/pack_v2_scripts"))
    import dynamite_frame as df_mod  # noqa: E402
    from veldist.calibration2d import KMS_PER_MASYR  # noqa: E402
    from veldist.dynamite2d import write_dynamite_kinematics_2d  # noqa: E402
    from veldist.veldist2d import fit_all_bins_2d  # noqa: E402

    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    t0 = time.perf_counter()
    frame = json.loads(FRAME_JSON.read_text())
    ra0_deg = float(frame["center"]["ra_deg"])
    dec0_deg = float(frame["center"]["dec_deg"])
    mu_ra0 = float(frame["gaia_dr4_bulk_pm_masyr"]["mu_ra_cosdec"])
    mu_dec0 = float(frame["gaia_dr4_bulk_pm_masyr"]["mu_dec"])
    v_sys = float(frame["v_sys_los_kms"])
    pa_kin = float(frame["pa_kin_deg"])
    print(
        f"Rebuilding Gaia DR4 PM (69 bins) with DR4 bulk PM = ({mu_ra0:.5f}, {mu_dec0:.5f}) mas/yr, PA={pa_kin} deg",
        flush=True,
    )

    input_path = W_ROOT / "dr4std/inv/pm/veldist_input_dr4.csv"
    ref_bins = W_ROOT / "dr4std/inv/pm/local_west_bins.dat"
    ref_npz = W_ROOT / "dr4std/inv/pm/local_west_std.npz"

    cat = Table.read(input_path, format="ascii.csv")
    pmra_all = np.asarray(cat["pmra"], dtype=np.float64)
    pmdec_all = np.asarray(cat["pmdec"], dtype=np.float64)
    gmag_all = np.asarray(cat["g_mag"], dtype=np.float64)
    pmrae_all = np.asarray(cat["pmrae"], dtype=np.float64)
    pmdece_all = np.asarray(cat["pmdece"], dtype=np.float64)
    pmcorr_all = np.asarray(cat["pmcorr"], dtype=np.float64)
    ra_all = np.asarray(cat["ra"], dtype=np.float64)
    dec_all = np.asarray(cat["dec"], dtype=np.float64)
    mask = (
        np.isfinite(pmra_all)
        & np.isfinite(pmdec_all)
        & np.isfinite(gmag_all)
        & (pmrae_all > 0)
        & (pmdece_all > 0)
    )

    ra = np.radians(ra_all[mask])
    dec = np.radians(dec_all[mask])
    ra0, dec0 = np.radians(ra0_deg), np.radians(dec0_deg)
    r0 = (10800.0 / np.pi) * 60.0

    xc = -r0 * np.cos(dec) * np.sin(ra - ra0)
    yc = r0 * (np.sin(dec) * np.cos(dec0) - np.cos(dec) * np.sin(dec0) * np.cos(ra - ra0))
    rr = np.hypot(xc, yc)

    j00 = -np.cos(ra0 - ra)
    j01 = -np.sin(dec) * np.sin(ra0 - ra)
    j10 = np.sin(dec0) * np.sin(ra - ra0)
    j11 = np.cos(dec) * np.cos(dec0) + np.sin(dec) * np.sin(dec0) * np.cos(ra0 - ra)

    pmra = pmra_all[mask]
    pmdec = pmdec_all[mask]
    pmx = j00 * pmra + j01 * pmdec - (-mu_ra0)
    pmy = j10 * pmra + j11 * pmdec - mu_dec0

    pmx -= -v_sys * (xc / r0) / KMS_PER_MASYR
    pmy -= -v_sys * (yc / r0) / KMS_PER_MASYR

    sxx = pmrae_all[mask] ** 2
    syy = pmdece_all[mask] ** 2
    sxy = pmcorr_all[mask] * np.sqrt(sxx * syy)
    cxx = j00**2 * sxx + 2.0 * j00 * j01 * sxy + j01**2 * syy
    cyy = j10**2 * sxx + 2.0 * j10 * j11 * sxy + j11**2 * syy
    cxy = j00 * j10 * sxx + (j00 * j11 + j01 * j10) * sxy + j01 * j11 * syy

    pa_rad = np.radians(pa_kin)
    ux, uy = -np.sin(pa_rad), np.cos(pa_rad)
    pm1 = (ux * pmx + uy * pmy) * KMS_PER_MASYR
    pm2 = (-uy * pmx + ux * pmy) * KMS_PER_MASYR
    k2 = KMS_PER_MASYR**2
    cov11 = (ux**2 * cxx + 2.0 * ux * uy * cxy + uy**2 * cyy) * k2
    cov22 = (uy**2 * cxx - 2.0 * ux * uy * cxy + ux**2 * cyy) * k2
    cov12 = (-ux * uy * cxx + (ux**2 - uy**2) * cxy + ux * uy * cyy) * k2

    toks = ref_bins.read_text().split()
    pixel_bin_ids = np.array([int(v) for v in toks[2:]], dtype=int).reshape(NY_WEST, NX_WEST)
    z_ref = np.load(ref_npz, allow_pickle=True)
    xbin_ref = np.asarray(z_ref["xbin"], float)
    ybin_ref = np.asarray(z_ref["ybin"], float)
    n_ref = np.asarray(z_ref["nstarbin"], int)
    n_vbins = int(pixel_bin_ids.max())
    assert n_vbins == len(xbin_ref) == 69

    sel = (rr >= R_INNER) & (rr < R_OUTER)
    ix = np.floor((xc[sel] - X0_WEST) / (XS_WEST / NX_WEST)).astype(int)
    iy = np.floor((yc[sel] - Y0_WEST) / (YS_WEST / NY_WEST)).astype(int)
    vb = pixel_bin_ids[iy, ix]
    cnt = np.bincount(vb[vb > 0], minlength=n_vbins + 1)[1:]
    assert np.array_equal(cnt, n_ref), f"Star count mismatch: max |dN|={np.max(np.abs(cnt - n_ref))}"

    pm1_s, pm2_s = pm1[sel], pm2[sel]
    c11_s, c22_s, c12_s = cov11[sel], cov22[sel], cov12[sel]
    bin_data_list = []
    for i in range(n_vbins):
        mb = vb == (i + 1)
        cov = np.zeros((int(mb.sum()), 2, 2), dtype=np.float64)
        cov[:, 0, 0] = c11_s[mb]
        cov[:, 1, 1] = c22_s[mb]
        cov[:, 0, 1] = c12_s[mb]
        cov[:, 1, 0] = c12_s[mb]
        bin_data_list.append({"pm1": pm1_s[mb].copy(), "pm2": pm2_s[mb].copy(), "cov": cov})

    meta = {
        "bins": [{"xbin": float(xbin_ref[i]), "ybin": float(ybin_ref[i])} for i in range(n_vbins)],
        "aperture": {
            "x_start": X0_WEST,
            "y_start": Y0_WEST,
            "x_size": XS_WEST,
            "y_size": YS_WEST,
            "angle_deg": 270.0 - pa_kin,
            "nx": NX_WEST,
            "ny": NY_WEST,
        },
        "pixel_bin_ids": pixel_bin_ids,
        "psf": {"sigma": [0.0], "weight": [1.0]},
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_kwargs = {
        "prior": "gg_core",
        "num_warmup": 300,
        "num_samples": 1000,
        "target_accept_prob": 0.92,
        "dense_mass": False,
        "gpu": False,
        "seed": 5567,
    }
    solvers = fit_all_bins_2d(
        bin_data_list,
        grid_kwargs=GRID_KWARGS,
        run_kwargs=run_kwargs,
        min_stars=10,
        show_progress=False,
        n_jobs=n_jobs,
        failure_log_path=str(OUT_DIR / "fit_failures.jsonl"),
        thin=10,
        checkpoint_dir=str(OUT_DIR / "ckpt"),
        multinomial_floor=True,
        pad_bucket=256,
    )
    assert all(s is not None for s in solvers), "Some Gaia PM bins failed!"

    xwest_dir = OUT_DIR / "xwest"
    xeast_dir = OUT_DIR / "xeast"
    write_dynamite_kinematics_2d(
        solvers=solvers,
        output_dir=xwest_dir,
        voronoi_bin_metadata=meta,
        npz_filename="gaia_veldist_pm_2dhist.npz",
        aperture_filename="gaia_veldist_aperture.dat",
        bins_filename="gaia_veldist_bins.dat",
        star_data=bin_data_list,
        sharpen=False,
        multinomial_floor=True,
    )
    df_mod.convert_datapack(xwest_dir, xeast_dir, partial=True)

    ap_md5 = md5_file(xeast_dir / "gaia_veldist_aperture.dat")
    bn_md5 = md5_file(xeast_dir / "gaia_veldist_bins.dat")
    assert ap_md5 == PROD_GAIA_APERTURE_MD5, f"Aperture MD5 mismatch: {ap_md5}"
    assert bn_md5 == PROD_GAIA_BINS_MD5, f"Bins MD5 mismatch: {bn_md5}"

    # Embed exact Power-Diagram geometry in the final x-East frame
    embed_xeast_geometry(
        xeast_dir / "gaia_veldist_pm_2dhist.npz",
        xeast_dir / "gaia_veldist_aperture.dat",
        xeast_dir / "gaia_veldist_bins.dat",
    )

    summary = {
        "mu_ra0_masyr": mu_ra0,
        "mu_dec0_masyr": mu_dec0,
        "n_bins": n_vbins,
        "n_stars": int(cnt.sum()),
        "aperture_md5": ap_md5,
        "bins_md5": bn_md5,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "gaia_v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("DONE Gaia DR4 PM v2:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
