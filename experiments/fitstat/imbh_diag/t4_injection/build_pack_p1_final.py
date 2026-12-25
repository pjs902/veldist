#!/usr/bin/env python3
"""Build the clean unified Paper 1 full-covariance data pack (pack_p1_final).

Combines:
  - HST PM (F814W < 18.5 bright sample, 102,465 stars, 1,406 elliptical bins)
  - Gaia DR4 PM (30,035 stars, 69 bins, r >= 300")
  - MUSE LOS (24,925 stars, 166 bins)
  - Gaia DR4 RVS LOS (1,554 stars, 18 bins)
  - No LVM
  - MGEs: mge_refit_sea.ecsv (stellar mass), mge_refit_seg_sea.ecsv (F814W < 18.5 tracer),
    mge_plummer_a92_unit1e5.ecsv (flat-cored dark remnants), mge_sbh_cmc5e3.ecsv (CMC cusp),
    mge_cmc_no_centre.ecsv (hollow CMC).

Re-exports unsharpened CSR star rows (sharpen=False) + *_star_err for all 4 datasets,
extracts a common fitted-model expansion point h0 from the verified nearly-axisymmetric
2.0e4 Msun model (a5_lib61:2), and builds native DYNAMITE Kinematics.cov_file terms
(cov_hst.npz, cov_gaia.npz, cov_muse.npz, cov_rvs.npz) via veldist.fitstat.pack_terms.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.sparse import csr_matrix

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
T4N = W / "dr4std/imbh_diag/t4_injection"
PROD = W / "dr4std/pack_v2_gg_floor"
CUT185 = W / "dr4std/imbh_diag/t3_pack_nomember/cut18.5/pack"
MGE_DIR = W / "dr4std/imbh_diag/bright_tracer/mge"
OUT = W / "dr4std/pack_p1_final"

HST_BACKGROUND = 1e-3  # flat stray-star floor calibrated in tests A9/A13
H0_FLOOR = 5e-3  # small positive floor on expansion-point model histograms


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def _pack_csr(
    rows_list: list[np.ndarray],
    err_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack per-aperture dense star rows and errors into CSR arrays (unsharpened)."""
    ap_chunks, err_chunks, csr_chunks = [], [], []
    for a, (m, e) in enumerate(zip(rows_list, err_list, strict=True)):
        m = np.asarray(m, dtype=np.float64)
        e = np.asarray(e, dtype=np.float64)
        assert len(m) == len(e) > 0, (a, len(m), len(e))
        assert np.all(m >= 0.0) and np.all(np.isfinite(m)), f"invalid star rows in ap {a}"
        assert np.all(e > 0.0) and np.all(np.isfinite(e)), f"invalid star errors in ap {a}"
        ap_chunks.append(np.full(len(m), a, dtype=np.int32))
        err_chunks.append(e.astype(np.float32))
        csr_chunks.append(csr_matrix(m))
    from scipy.sparse import vstack

    M_all = vstack(csr_chunks, format="csr")
    ap = np.concatenate(ap_chunks)
    err = np.concatenate(err_chunks, axis=0)
    return (
        ap,
        M_all.indptr.astype(np.int64),
        M_all.indices.astype(np.int32),
        M_all.data.astype(np.float32),
        err,
    )


def _extract_model_h0() -> dict[str, np.ndarray]:
    """Extract normalized model histograms on all 4 datasets from verified a5_lib61:2 (2.0e4 Msun)."""
    import dynamite as dyn

    rdir = T4N / "linked_refit/resolve/fullreal_a5_lib61/orblib_000_002_ml02.35"
    cfg_path = rdir / "config.yaml"
    w_path = rdir / "NGC5139_output/models/orblib_000_002/ml02.35/orbit_weights.ecsv"
    c = dyn.config_reader.Configuration(
        str(cfg_path),
        reset_logging=True,
        user_logfile=False,
        reset_existing_output=False,
    )
    model = c.all_models.get_model_from_row(0)
    weights = np.asarray(Table.read(w_path)["weights"], dtype=np.float64)
    lib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    stars = c.system.get_unique_triaxial_visible_component()

    h0_map: dict[str, np.ndarray] = {}
    # Reuse already-contracted HST model histograms (avoids allocating 250 GB for 45k x 1406 x 529)
    h_hst = np.maximum(np.asarray(np.load(rdir / "hst_h.npy"), dtype=np.float64), 0.0)
    h_hst = h_hst / np.maximum(h_hst.sum(axis=1, keepdims=True), 1e-300)
    h0_map["hst_pm"] = (1.0 - H0_FLOOR) * h_hst + H0_FLOOR / h_hst.shape[1]
    print(f"h0[hst_pm]: shape={h0_map['hst_pm'].shape}, min={h0_map['hst_pm'].min():.3e}", flush=True)

    non_hst = [si for si, k in enumerate(stars.kinematic_data) if str(k.name) != "hst_pm"]
    lib.read_vel_histograms(kin_sets=non_hst, skip_density=False, dtype=np.float32)
    for si in non_hst:
        kins = stars.kinematic_data[si]
        vh = lib.vel_histograms[si]
        if len(vh.y[0, ..., 0].shape) == 1:
            vh.y[:, 0, :] = 0.0
            vh.y[:, -1, :] = 0.0
        orb_kins = np.asarray(
            kins.transform_orblib_to_observables(vh, c.settings.weight_solver_settings),
            dtype=np.float32,
        )
        h = np.tensordot(weights.astype(np.float32), orb_kins, axes=([0], [0])).astype(np.float64)
        h = h.reshape(int(kins.n_spatial_bins), -1)
        h = np.maximum(h, 0.0)
        h = h / np.maximum(h.sum(axis=1, keepdims=True), 1e-300)
        n_cells = h.shape[1]
        h0_map[str(kins.name)] = (1.0 - H0_FLOOR) * h + H0_FLOOR / n_cells
        print(f"h0[{kins.name}]: shape={h0_map[kins.name].shape}, min={h0_map[kins.name].min():.3e}", flush=True)
    return h0_map


def _build_hst(h0: np.ndarray) -> dict[str, object]:
    import t4
    from veldist import fitstat as F
    from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

    for fn in ("hst_veldist_aperture.dat", "hst_veldist_bins.dat"):
        shutil.copy2(CUT185 / fn, OUT / fn)
    with np.load(CUT185 / "hst_veldist_pm_2dhist.npz") as z:
        pack = {k: z[k] for k in z.files}
    half, k = float(pack["vxrange"]), int(pack["PM_2dhist"].shape[1])
    edges = np.linspace(-half, half, k + 1)
    grid = setup_grid_2d((0.0, 0.0), (2.0 * half, 2.0 * half), (k, k))

    st, members = t4.hst_stars("cut18.5")
    obs_xe = np.stack([st["pm1"], -st["pm2"]], axis=1)
    cov_xe = st["cov"] * np.array([[1.0, -1.0], [-1.0, 1.0]])
    rows, errs = [], []
    for idx in members:
        m = np.asarray(precompute_design_matrix_2d(*obs_xe[idx].T, cov_xe[idx], grid), dtype=np.float64)
        on = m.sum(axis=1) >= 1e-3
        rows.append(m[on])
        errs.append(np.sqrt(np.diagonal(cov_xe[idx], axis1=1, axis2=2))[on])

    ap, indptr, cell, mass, err = _pack_csr(rows, errs)
    pack["PM_star_aperture"] = ap
    pack["PM_star_indptr"] = indptr
    pack["PM_star_cell"] = cell
    pack["PM_star_mass"] = mass
    pack["PM_star_err"] = err
    pack["PM_star_sharpened"] = np.array(0, dtype=bool)
    np.savez(OUT / "hst_veldist_pm_2dhist.npz", **pack)

    n_ap, nc = len(rows), k * k
    Lt = np.empty((n_ap, nc, nc), dtype=np.float64)
    tgt = np.empty((n_ap, nc), dtype=np.float64)
    for a, (Fi, gi, y) in enumerate(F.pack_terms(pack, "PM", edges, background=HST_BACKGROUND, h0=h0)):
        Lt[a], tgt[a] = F.laplace_rows(Fi, gi, y, n_stars=len(rows[a]))
    assert np.all(np.isfinite(Lt)) and np.all(np.isfinite(tgt))
    np.savez(OUT / "cov_hst.npz", Lt=Lt, target=tgt)
    print(f"HST done: {n_ap} bins, {len(ap)} stars, cov_hst.npz {Lt.shape}", flush=True)
    return {"n_bins": n_ap, "n_stars": int(len(ap)), "background": HST_BACKGROUND, "sharpened_stored": False}


def _build_gaia(h0: np.ndarray) -> dict[str, object]:
    import rebuild_gaia_pm_gg as G
    from veldist import fitstat as F
    from veldist.veldist2d import precompute_design_matrix_2d, setup_grid_2d

    for fn in ("gaia_veldist_aperture.dat", "gaia_veldist_bins.dat"):
        shutil.copy2(PROD / fn, OUT / fn)
    with np.load(PROD / "gaia_veldist_pm_2dhist.npz") as z:
        pack = {k: z[k] for k in z.files}
    half, k = float(pack["vxrange"]), int(pack["PM_2dhist"].shape[1])
    edges = np.linspace(-half, half, k + 1)
    grid = setup_grid_2d((0.0, 0.0), (2.0 * half, 2.0 * half), (k, k))

    bins = G.build_gaia_bin_data(
        *(W / "dr4std/inv/pm" / f for f in ("veldist_input_dr4.csv", "local_west_bins.dat", "local_west_std.npz"))
    )[0]
    rows, errs = [], []
    for b in bins:
        cov = b["cov"] * np.array([[1.0, -1.0], [-1.0, 1.0]])
        m = np.asarray(precompute_design_matrix_2d(b["pm1"], -b["pm2"], cov, grid), dtype=np.float64)
        on = m.sum(axis=1) >= 1e-3
        rows.append(m[on])
        errs.append(np.sqrt(np.diagonal(cov, axis1=1, axis2=2))[on])

    ap, indptr, cell, mass, err = _pack_csr(rows, errs)
    pack["PM_star_aperture"] = ap
    pack["PM_star_indptr"] = indptr
    pack["PM_star_cell"] = cell
    pack["PM_star_mass"] = mass
    pack["PM_star_err"] = err
    pack["PM_star_sharpened"] = np.array(0, dtype=bool)
    np.savez(OUT / "gaia_veldist_pm_2dhist.npz", **pack)

    n_ap, nc = len(rows), k * k
    Lt = np.empty((n_ap, nc, nc), dtype=np.float64)
    tgt = np.empty((n_ap, nc), dtype=np.float64)
    for a, (Fi, gi, y) in enumerate(F.pack_terms(pack, "PM", edges, background=0.0, h0=h0)):
        Lt[a], tgt[a] = F.laplace_rows(Fi, gi, y, n_stars=len(rows[a]))
    assert np.all(np.isfinite(Lt)) and np.all(np.isfinite(tgt))
    np.savez(OUT / "cov_gaia.npz", Lt=Lt, target=tgt)
    print(f"Gaia done: {n_ap} bins, {len(ap)} stars, cov_gaia.npz {Lt.shape}", flush=True)
    return {"n_bins": n_ap, "n_stars": int(len(ap)), "background": 0.0, "sharpened_stored": False}


def _build_los(name: str, h0: np.ndarray) -> dict[str, object]:
    import t4
    from veldist import fitstat as F
    from veldist.veldist import precompute_design_matrix

    prefix = "" if name == "muse" else "rvs_"
    for fn in (f"{prefix}veldist_aperture.dat", f"{prefix}veldist_bins.dat", f"{prefix}veldist_kinematics.ecsv"):
        shutil.copy2(PROD / fn, OUT / fn)
    tbl = Table.read(OUT / f"{prefix}veldist_kinematics.ecsv")
    vcent = np.asarray(tbl.meta["vcent"], dtype=np.float64)
    dv = float(tbl.meta["dv"])
    edges = np.append(vcent - dv / 2.0, vcent[-1] + dv / 2.0)

    if name == "muse":
        bins = t4.muse_stars()[0]
    else:
        import build_rvs_los_pack as V

        cat = V.load_rvs_catalog(W / "dr4std/inv/rvs/rvs_in.csv", p_min=0.9, rmax_arcsec=2400.0)[0]
        x, y = -cat["x_west"].to_numpy(float), cat["y_north"].to_numpy(float)
        v = cat["RVel"].to_numpy(float) - V.lf.los_perspective_term(x, y)
        cat["v_final"] = v - V.lf.fit_systemic_velocity(x, y, v, cat["e_RVel"].to_numpy(float), n_rings=6).v_sys
        bins = V.assign_and_filter_bins(cat, V.read_ref_rvs_grid(PROD), rmin_bin_center=360.0, rmax_pixel=2400.0)[0]
    assert len(bins) == len(tbl), (len(bins), len(tbl))

    rows, errs = [], []
    for b in bins:
        m = np.asarray(precompute_design_matrix(b["vel"], b["err"], vcent, dv), dtype=np.float64)
        on = m.sum(axis=1) >= 1e-3
        rows.append(m[on])
        errs.append(np.asarray(b["err"], dtype=np.float64)[on])

    ap, indptr, cell, mass, err = _pack_csr(rows, errs)
    losvd = np.column_stack([np.asarray(tbl[f"losvd_{j}"], dtype=np.float64) for j in range(len(vcent))])
    star_dict = {
        "LOS_lap_h0": losvd,
        "LOS_star_aperture": ap,
        "LOS_star_indptr": indptr,
        "LOS_star_cell": cell,
        "LOS_star_mass": mass,
        "LOS_star_err": err,
        "LOS_star_sharpened": np.array(0, dtype=bool),
    }
    np.savez(OUT / f"{prefix}veldist_kinematics_stars.npz", **star_dict)

    pack = {
        **star_dict,
        "nstarbin": np.array([len(r) for r in rows], dtype=np.int32),
        "xbin": np.asarray(tbl["xbin"], dtype=np.float64),
        "ybin": np.asarray(tbl["ybin"], dtype=np.float64),
    }
    n_ap, nc = len(rows), len(vcent)
    Lt = np.empty((n_ap, nc, nc), dtype=np.float64)
    tgt = np.empty((n_ap, nc), dtype=np.float64)
    for a, (Fi, gi, y) in enumerate(F.pack_terms(pack, "LOS", edges, background=0.0, h0=h0)):
        Lt[a], tgt[a] = F.laplace_rows(Fi, gi, y, n_stars=len(rows[a]))
    assert np.all(np.isfinite(Lt)) and np.all(np.isfinite(tgt))
    np.savez(OUT / f"cov_{name}.npz", Lt=Lt, target=tgt)
    print(f"{name.upper()} done: {n_ap} bins, {len(ap)} stars, cov_{name}.npz {Lt.shape}", flush=True)
    return {"n_bins": n_ap, "n_stars": int(len(ap)), "background": 0.0, "sharpened_stored": False}


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    # Copy MGEs (refit SEA potential + bright tracer + Plummer flat core + CMC + hollow CMC)
    shutil.copy2(MGE_DIR / "mge_refit_sea.ecsv", OUT / "mge_refit_sea.ecsv")
    shutil.copy2(MGE_DIR / "mge_refit_seg_sea.ecsv", OUT / "mge_refit_seg_sea.ecsv")
    shutil.copy2(T4N / "mge_plummer_a92_unit1e5.ecsv", OUT / "mge_plummer_a92_unit1e5.ecsv")
    shutil.copy2(PROD / "mge_sbh_cmc5e3.ecsv", OUT / "mge_sbh_cmc5e3.ecsv")
    cmc = Table.read(OUT / "mge_sbh_cmc5e3.ecsv", format="ascii.ecsv")
    cmc[cmc["sigma"] > cmc["sigma"].min()].write(OUT / "mge_cmc_no_centre.ecsv", format="ascii.ecsv", overwrite=True)

    h0_map = _extract_model_h0()
    np.savez(OUT / "h0_expansion_model.npz", **h0_map)

    meta = {
        "expansion_model": "a5_lib61:2 (2.0e4 Msun nearly axisymmetric, fullreal certified)",
        "h0_floor": H0_FLOOR,
        "datasets": {
            "hst_pm": _build_hst(h0_map["hst_pm"]),
            "gaia_pm": _build_gaia(h0_map["gaia_pm"]),
            "veldist": _build_los("muse", h0_map["veldist"]),
            "rvs": _build_los("rvs", h0_map["rvs"]),
        },
        "mges": {
            "mge_pot": "mge_refit_sea.ecsv",
            "mge_lum": "mge_refit_seg_sea.ecsv",
            "sbh_flat": "mge_plummer_a92_unit1e5.ecsv",
            "sbh_cmc": "mge_sbh_cmc5e3.ecsv",
            "sbh_hollow": "mge_cmc_no_centre.ecsv",
        },
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    meta["files_md5"] = {p.name: _md5(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "pack_p1_manifest.json"}
    (OUT / "pack_p1_manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"=== PACK_P1_FINAL COMPLETE in {meta['wall_s']}s -> {OUT} ===", flush=True)


if __name__ == "__main__":
    main()
