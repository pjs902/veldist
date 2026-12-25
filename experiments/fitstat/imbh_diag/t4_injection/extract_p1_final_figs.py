#!/usr/bin/env python3
"""Post-grid extraction and scoring for Paper I final production grid (p1_grid_final).

Extracts all compact numerical summaries and figure inputs on the astronode using the
native DYNAMITE stack (zero monkey-patching) so lightweight local plotting scripts can
regenerate every Paper I figure and populate every table/manuscript value.

Usage:
  python extract_p1_final_figs.py [--stage all|summary|hists|orbits|holdout] [--cores 16]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from astropy.io import ascii
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
PACK = W / "dr4std/pack_p1_final"
ROOT = W / "dr4std/p1_grid_final"
OUT = ROOT / "extracted"

BATCH_META: dict[str, tuple[str, int]] = {
    "flat_g1": ("flat", 1),
    "flat_g2": ("flat", 2),
    "cmc_g1": ("cmc", 1),
    "cmc_g2": ("cmc", 2),
    "hollow_g1": ("hollow", 1),
    "flagship_flat": ("flat", 1),
    "flagship_cmc": ("cmc", 1),
}

KIN_ORDER = ("veldist", "hst_pm", "gaia_pm", "rvs")


def _set_env(cores: int) -> None:
    nt = str(max(1, int(cores)))
    for k, v in {
        "OMP_PROC_BIND": "false",
        "GOMP_SPINCOUNT": "0",
        "OMP_WAIT_POLICY": "PASSIVE",
        "OMP_NUM_THREADS": nt,
        "MKL_NUM_THREADS": nt,
        "OPENBLAS_NUM_THREADS": "1",
        "DYNAMITE_PM_FLOAT32": "1",
        "MKL_ENABLE_INSTRUCTIONS": "AVX512_E4",
        "MKL_THREADING_LAYER": "GNU",
    }.items():
        os.environ[k] = v
    t4_dir = Path(__file__).resolve().parent
    imbh_dir = t4_dir.parent
    extras = [t4_dir, imbh_dir, imbh_dir.parent, W / "veldist/src", W / "dynamite-prod", W / "dynamite_analysis-prod"]
    extras.extend(sorted(p for p in imbh_dir.iterdir() if p.is_dir()))
    for extra in extras:
        s = str(extra)
        if s not in sys.path:
            sys.path.insert(0, s)
    _ = cores


def _load_batch_models(batch: str) -> list[dict[str, Any]]:
    bdir = ROOT / batch
    ecsv = bdir / "NGC5139_output/all_models.ecsv"
    rows_json = bdir / "rows.json"
    if not ecsv.exists():
        return []
    tbl = Table.read(ecsv)
    labels = [r["label"] for r in json.loads(rows_json.read_text())] if rows_json.exists() else [f"row{i}" for i in range(len(tbl))]
    fam, grid = BATCH_META[batch]
    out: list[dict[str, Any]] = []
    for i, row in enumerate(tbl):
        done = bool(row["all_done"])
        d_str = str(row["directory"]).strip("/")
        ml_dir = bdir / "NGC5139_output/models" / d_str if d_str else None
        mod_dir = ml_dir.parent if ml_dir is not None else None
        out.append(
            {
                "batch": batch,
                "row": i,
                "label": labels[i] if i < len(labels) else f"row{i}",
                "family": fam,
                "grid": grid,
                "m_bh": float(row["m-bh"]),
                "m_bh_1e4": float(row["m-bh"]) / 1e4,
                "ml": float(row["ml"]),
                "mscale_sbh": float(row["mscale-sbh"]),
                "rscale_sbh": float(row["rscale-sbh"]),
                "q_stars": float(row["q-stars"]),
                "p_stars": float(row["p-stars"]),
                "u_stars": float(row["u-stars"]),
                "chi2": float(row["chi2"]),
                "kinchi2": float(row["kinchi2"]),
                "all_done": done,
                "directory": d_str,
                "mod_dir": str(mod_dir) if mod_dir is not None else "",
                "ml_dir": str(ml_dir) if ml_dir is not None else "",
            }
        )
    return out


def _contract_model_hists(bdir: Path, row_idx: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """Return (data_hists, err_hists, model_hists, per_set_chi2) for one finished model."""
    import dynamite as dyn

    cfg_path = bdir / "config.yaml"
    c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True, user_logfile=False, reset_existing_output=False)
    model = c.all_models.get_model_from_row(row_idx)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    w = np.asarray(ascii.read(Path(model.directory) / "orbit_weights.ecsv")["weights"], dtype=np.float64)
    stars = c.system.get_unique_triaxial_visible_component()
    kins = stars.kinematic_data
    all_prj = np.asarray(stars.mge_lum.get_projected_masses(nocalc=True), dtype=np.float64)
    ap_off = 0

    data_out: dict[str, np.ndarray] = {}
    err_out: dict[str, np.ndarray] = {}
    mod_out: dict[str, np.ndarray] = {}
    chi2_out: dict[str, float] = {}

    for ki, kobj in enumerate(kins):
        name = str(kobj.name)
        n_ap = int(kobj.n_spatial_bins)
        if name == "hst_pm":
            # Stream in 64-aperture chunks with hold_decompressed() so peak RAM stays < 12 GB
            m_chunks: list[np.ndarray] = []
            with orblib.hold_decompressed():
                for g0 in range(0, n_ap, 64):
                    g1 = min(g0 + 64, n_ap)
                    orblib.read_vel_histograms(
                        kin_sets=[ki],
                        skip_density=True,
                        dtype=np.float32,
                        ap_group=(g0, g1),
                    )
                    vh = orblib.vel_histograms[ki]
                    orb_kins = np.asarray(
                        kobj.transform_orblib_to_observables(vh, c.settings.weight_solver_settings),
                        dtype=np.float32,
                    )
                    n_orb = orb_kins.shape[0]
                    flat = orb_kins.reshape(n_orb, -1)
                    m_flat = np.zeros(flat.shape[1], dtype=np.float64)
                    for o0 in range(0, n_orb, 2048):
                        m_flat += w[o0 : o0 + 2048] @ np.asarray(flat[o0 : o0 + 2048], dtype=np.float64)
                    m_chunks.append(m_flat.reshape(g1 - g0, -1))
                    orblib.vel_histograms[ki] = None
            m_hist = np.vstack(m_chunks)
        else:
            orblib.read_vel_histograms(kin_sets=[ki], skip_density=(ki > 0), dtype=np.float32)
            vh = orblib.vel_histograms[ki]
            if len(vh.y[0, ..., 0].shape) == 1:
                vh.y[:, 0, :] = 0.0
                vh.y[:, -1, :] = 0.0
            orb_kins = np.asarray(
                kobj.transform_orblib_to_observables(vh, c.settings.weight_solver_settings),
                dtype=np.float32,
            )
            n_orb = orb_kins.shape[0]
            flat = orb_kins.reshape(n_orb, -1)
            m_flat = np.zeros(flat.shape[1], dtype=np.float64)
            for o0 in range(0, n_orb, 2048):
                m_flat += w[o0 : o0 + 2048] @ np.asarray(flat[o0 : o0 + 2048], dtype=np.float64)
            m_hist = m_flat.reshape(n_ap, -1)
            orblib.vel_histograms[ki] = None
        mod_out[name] = m_hist

        if name in ("veldist", "rvs"):
            ecsv = PACK / ("veldist_kinematics.ecsv" if name == "veldist" else "rvs_veldist_kinematics.ecsv")
            tbl = Table.read(ecsv)
            n_c = len(tbl.meta["vcent"])
            d_arr = np.column_stack([np.asarray(tbl[f"losvd_{j}"], float) for j in range(n_c)])
            e_arr = np.column_stack([np.asarray(tbl[f"dlosvd_{j}"], float) for j in range(n_c)])
        else:
            stem = "hst_veldist" if name == "hst_pm" else "gaia_veldist"
            with np.load(PACK / f"{stem}_pm_2dhist.npz") as z:
                d_arr = np.asarray(z["PM_2dhist"], float).reshape(n_ap, -1)
                e_arr = np.asarray(z["PM_2dhist_sigma"], float).reshape(n_ap, -1)
        data_out[name] = d_arr
        err_out[name] = e_arr

        # Exact native full-covariance Laplace -2 ln L for this dataset (matching weight_solvers.py:2549 & 3501)
        prj_mass = all_prj[ap_off : ap_off + n_ap]
        ap_off += n_ap
        cov_file = getattr(kobj, "cov_file", None)
        if cov_file:
            with np.load(PACK / cov_file) as cz:
                Lt = np.asarray(cz["Lt"], dtype=np.float64)
                tgt = np.asarray(cz["target"], dtype=np.float64).reshape(n_ap, -1)
            quad = 0.0
            for a in range(n_ap):
                if prj_mass[a] > 0.0:
                    res = (m_hist[a] / float(prj_mass[a])) @ Lt[a].T - tgt[a]
                    quad += float(res @ res)
            chi2_out[name] = quad
        else:
            chi2_out[name] = float("nan")
        orblib.vel_histograms[ki] = None
    return data_out, err_out, mod_out, chi2_out


def _hst_hist_only(bdir: Path, row_idx: int, max_ap: int = 260) -> np.ndarray:
    """Stream-contract HST 2D histograms (only apertures [0, max_ap) needed for R < 30\" scoring; < 12 GB RAM)."""
    import dynamite as dyn

    c = dyn.config_reader.Configuration(str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False)
    model = c.all_models.get_model_from_row(row_idx)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    w = np.asarray(ascii.read(Path(model.directory) / "orbit_weights.ecsv")["weights"], dtype=np.float64)
    kins = c.system.get_unique_triaxial_visible_component().kinematic_data
    ki_los = next(i for i, k in enumerate(kins) if str(k.name) == "veldist")
    ki = next(i for i, k in enumerate(kins) if str(k.name) == "hst_pm")
    kobj = kins[ki]
    n_ap_tot = int(kobj.n_spatial_bins)
    hi_ap = min(max_ap, n_ap_tot)

    # First read tiny 1D veldist with skip_density=False to populate n_orbs
    orblib.read_vel_histograms(kin_sets=[ki_los], skip_density=False, dtype=np.float32)
    orblib.vel_histograms[ki_los] = None

    m_out = np.zeros((n_ap_tot, 23 * 23), dtype=np.float64)
    with orblib.hold_decompressed():
        for g0 in range(0, hi_ap, 64):
            g1 = min(g0 + 64, hi_ap)
            orblib.read_vel_histograms(
                kin_sets=[ki],
                skip_density=True,
                dtype=np.float32,
                ap_group=(g0, g1),
            )
            vh = orblib.vel_histograms[ki]
            orb_kins = np.asarray(
                kobj.transform_orblib_to_observables(vh, c.settings.weight_solver_settings),
                dtype=np.float32,
            )
            n_orb = orb_kins.shape[0]
            flat = orb_kins.reshape(n_orb, -1)
            m_flat = np.zeros(flat.shape[1], dtype=np.float64)
            for o0 in range(0, n_orb, 2048):
                m_flat += w[o0 : o0 + 2048] @ np.asarray(flat[o0 : o0 + 2048], dtype=np.float64)
            m_out[g0:g1] = m_flat.reshape(g1 - g0, -1)
            orblib.vel_histograms[ki] = None
    return m_out


def stage_summary() -> list[dict[str, Any]]:
    """Collect all finished models, central score.py D contrasts, and best-fit parameters."""
    import score as sc

    all_rows: list[dict[str, Any]] = []
    for b in ("flat_g1", "flat_g2", "cmc_g1", "cmc_g2", "hollow_g1"):
        all_rows.extend(_load_batch_models(b))
    flag_rows = _load_batch_models("flagship_flat") + _load_batch_models("flagship_cmc")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "p1_grid_table.json").write_text(json.dumps(all_rows, indent=1) + "\n")
    (OUT / "p1_flagship_table.json").write_text(json.dumps(flag_rows, indent=1) + "\n")

    done_rows = [r for r in all_rows if r["all_done"] and np.isfinite(r["kinchi2"])]
    print(f"Summary: {len(done_rows)}/{len(all_rows)} main-grid models done; {sum(r['all_done'] for r in flag_rows)}/{len(flag_rows)} flagships done")

    # Compute central score.py D for the Grid 1 and Grid 2 canonical flat-core sequences vs CMC reference
    grid_scores: dict[str, dict[str, dict[str, float]]] = {
        "18.5_c0": {"grid1": {}, "grid2": {}},
        "19.5_c0": {"grid1": {}, "grid2": {}},
        "18.5_err": {"grid1": {}, "grid2": {}},
        "19.5_err": {"grid1": {}, "grid2": {}},
    }
    stars = sc.ring_stars(raw=True)
    mag = stars[3]
    for grid_id, flat_b, cmc_b in ((1, "flat_g1", "cmc_g1"), (2, "flat_g2", "cmc_g2")):
        gkey = f"grid{grid_id}"
        cmc_done = [r for r in done_rows if r["batch"] == cmc_b and r["label"] == "cmc_bh000_m100_ml230"]
        if not cmc_done:
            cmc_done = [r for r in done_rows if r["batch"] == cmc_b]
        flat_seq = [
            r
            for r in done_rows
            if r["batch"] == flat_b
            and r["row"] < 8  # FLAT_CORE_SEQ is rows 0..7
            and r["m_bh"] >= 1e3
        ]
        if not cmc_done or not flat_seq:
            continue
        ref = cmc_done[0]
        seq = [ref, *sorted(flat_seq, key=lambda r: r["m_bh"])]
        hs = [_hst_hist_only(ROOT / r["batch"], r["row"]) for r in seq]
        lnl = sc.star_lnl(stars, hs)
        for cut, ckey, ekey in ((18.5, "18.5_c0", "18.5_err"), (19.5, "19.5_c0", "19.5_err")):
            use = mag < cut
            d_val, d_err, _ = sc.d_table(lnl, use, centre=-0.075)
            for idx, r in enumerate(seq):
                m_key = "0" if idx == 0 else str(int(round(r["m_bh"])))
                grid_scores[ckey][gkey][m_key] = float(d_val[idx])
                grid_scores[ekey][gkey][m_key] = float(d_err[idx])
        print(f"Scored Grid {grid_id} central D (<18.5):", {k: round(v, 2) for k, v in grid_scores["18.5_c0"][gkey].items()})

    (OUT / "p1_grid_scores.json").write_text(json.dumps(grid_scores, indent=1) + "\n")

    # Best-fit potential summary for r2_mass_escape.py
    flat_done = [r for r in done_rows if r["family"] == "flat" and r["p_stars"] > 0.995]
    cmc_done = [r for r in done_rows if r["family"] == "cmc" and r["p_stars"] > 0.995]
    if flat_done and cmc_done:
        bf = min(flat_done, key=lambda r: r["kinchi2"])
        bc = min(cmc_done, key=lambda r: r["kinchi2"])
        pot_in = Path(bf["mod_dir"]) / "infil/parameters_pot.in"
        lines = pot_in.read_text().splitlines()
        n_g = int(lines[0].split()[0])
        inc_deg = float(lines[n_g + 2].split()[0])
        pot_summary = {
            "best_flat_label": bf["label"],
            "best_flat_batch": bf["batch"],
            "best_flat_kinchi2": bf["kinchi2"],
            "ml_flat": bf["ml"],
            "m_imbh": bf["m_bh"],
            "mscale_flat": bf["mscale_sbh"],
            "rscale_flat": bf["rscale_sbh"],
            "inc_deg": inc_deg,
            "best_cmc_label": bc["label"],
            "best_cmc_batch": bc["batch"],
            "best_cmc_kinchi2": bc["kinchi2"],
            "ml_cmc": bc["ml"],
            "mscale_cmc": bc["mscale_sbh"],
            "rscale_cmc": bc["rscale_sbh"],
        }
        (OUT / "pot_summary_p1_final.json").write_text(json.dumps(pot_summary, indent=1) + "\n")
    return all_rows


def stage_hists() -> None:
    """Extract data/err/model histograms and per-dataset fit statistics for best flat & CMC models."""
    flag_flat = [r for r in _load_batch_models("flagship_flat") if r["all_done"]]
    flag_cmc = [r for r in _load_batch_models("flagship_cmc") if r["all_done"]]
    if not flag_flat:
        flag_flat = [r for r in _load_batch_models("flat_g1") if r["all_done"]]
    if not flag_cmc:
        flag_cmc = [r for r in _load_batch_models("cmc_g1") if r["all_done"]]
    bf = min(flag_flat, key=lambda r: r["kinchi2"])
    bc = min(flag_cmc, key=lambda r: r["kinchi2"])
    print(f"Hists: flat={bf['batch']}:{bf['label']} (kinchi2={bf['kinchi2']:.2f}), cmc={bc['batch']}:{bc['label']} (kinchi2={bc['kinchi2']:.2f})")

    d_f, e_f, m_f, c_f = _contract_model_hists(ROOT / bf["batch"], bf["row"])
    _, _, m_c, c_c = _contract_model_hists(ROOT / bc["batch"], bc["row"])

    save: dict[str, Any] = {
        "flat_label": np.array(f"{bf['batch']}:{bf['label']}"),
        "cmc_label": np.array(f"{bc['batch']}:{bc['label']}"),
    }
    for s in KIN_ORDER:
        save[f"{s}|data"] = d_f[s]
        save[f"{s}|err"] = e_f[s]
        save[f"{s}|model|flat"] = m_f[s]
        save[f"{s}|model|cmc"] = m_c[s]
    np.savez_compressed(OUT / "model_hists_p1_final.npz", **save)

    fitstats = {
        "flat": {"label": bf["label"], "batch": bf["batch"], "kinchi2": bf["kinchi2"], "per_set": c_f},
        "cmc": {"label": bc["label"], "batch": bc["batch"], "kinchi2": bc["kinchi2"], "per_set": c_c},
    }
    (OUT / "p1_fitstats.json").write_text(json.dumps(fitstats, indent=1) + "\n")
    print("Wrote model_hists_p1_final.npz and p1_fitstats.json")


def stage_orbits() -> None:
    """Extract r4_lambdaz.npz and r5_beta.npz from flagship_flat full 3D qgrid intmoms.npz."""
    from dynamite_analysis.diagnostics import orbit_rlz_from_orbclass

    flag_flat = [r for r in _load_batch_models("flagship_flat") if r["all_done"]]
    if not flag_flat:
        print("Skipping orbits: flagship_flat not yet finished")
        return
    bf = min(flag_flat, key=lambda r: r["kinchi2"])
    bdir = ROOT / bf["batch"]
    cfg = yaml.safe_load((bdir / "config.yaml").read_text())
    orb_s = cfg["orblib_settings"]
    nE, nI2, nI3, dither = int(orb_s["nE"]), int(orb_s["nI2"]), int(orb_s["nI3"]), int(orb_s["dithering"])
    dist_mpc = float(cfg["system_attributes"]["distMPc"])

    mod_dir = Path(bf["mod_dir"])
    ml_dir = Path(bf["ml_dir"])
    intmoms = mod_dir / "datfil/intmoms.npz"
    if not intmoms.exists():
        import dynamite as dyn

        c = dyn.config_reader.Configuration(str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False)
        model = c.all_models.get_model_from_row(bf["row"])
        orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
        m_int, _ = orblib.read_orbit_intrinsic_moments(cache=True)
        del m_int
    assert intmoms.exists(), f"Missing {intmoms}"

    w = np.asarray(Table.read(ml_dir / "orbit_weights.ecsv")["weights"], dtype=float)
    r_orb, lz_orb, _ = orbit_rlz_from_orbclass(str(mod_dir) + "/", w, nE, nI2, nI3, dither, dist_mpc, return_L=True)
    n_orb = len(w)
    is_box = np.zeros(n_orb, bool)
    is_box[2 * nE * nI2 * nI3 :] = True
    wn = w / w.sum()

    # Counter-rotating & box fractions vs radius
    bulk = float(wn[(r_orb >= 180.0) & ~is_box] @ lz_orb[(r_orb >= 180.0) & ~is_box])
    bsign = 1.0 if bulk >= 0 else -1.0
    re = np.geomspace(0.2, 4000.0, 26)
    tube = ~is_box
    w_co = np.array([wn[tube & (r_orb >= a) & (r_orb < b) & (bsign * lz_orb > 0)].sum() for a, b in zip(re[:-1], re[1:])])
    w_ct = np.array([wn[tube & (r_orb >= a) & (r_orb < b) & (bsign * lz_orb < 0)].sum() for a, b in zip(re[:-1], re[1:])])
    w_bx = np.array([wn[is_box & (r_orb >= a) & (r_orb < b)].sum() for a, b in zip(re[:-1], re[1:])])
    with np.errstate(invalid="ignore", divide="ignore"):
        frac_tube = w_ct / (w_co + w_ct)

    np.savez(
        OUT / "r4_lambdaz.npz",
        weight=w,
        weight_norm=wn,
        lz=lz_orb,
        r_arcsec=r_orb,
        is_box=is_box,
        r_edges=re,
        w_co=w_co,
        w_counter=w_ct,
        w_box=w_bx,
        frac_counter_of_tubes=frac_tube,
        bulk_sign=bsign,
    )

    # Stream intmoms.npz in 400-orbit chunks for intrinsic cell moments
    t0 = time.time()
    with zipfile.ZipFile(intmoms) as zf, zf.open("intmoms.npy") as fh:
        ver = np.lib.format.read_magic(fh)
        shape, fortran, dtype = np.lib.format._read_array_header(fh, ver)
        assert not fortran
        per = int(np.prod(shape[1:]))
        n_cells = int(np.prod(shape[1:4]))
        S = np.zeros((n_cells, 13), dtype=np.float64)
        for i0 in range(0, shape[0], 400):
            k = min(400, shape[0] - i0)
            buf = fh.read(k * per * dtype.itemsize)
            blk = np.frombuffer(buf, dtype=dtype).reshape((k,) + shape[1:])
            d = blk[..., 0].reshape(k, -1)
            m = blk[..., 1:13].reshape(k, -1, 12)
            wd = w[i0 : i0 + k, None] * d
            S[:, 0] += wd.sum(0)
            S[:, 1:] += np.einsum("kc,kcm->cm", wd, m)
    S = S.reshape(shape[1:4] + (13,))
    g = np.load(mod_dir / "datfil/int_grid.npz")

    d = S[..., 0]
    ok = d > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        m = S[..., 1:] / d[..., None]
    x, y, z = m[..., 0], m[..., 1], m[..., 2]
    v1 = m[..., 3:6]
    v2 = np.empty(d.shape + (3, 3))
    v2[..., 0, 0], v2[..., 1, 1], v2[..., 2, 2] = m[..., 6], m[..., 7], m[..., 8]
    v2[..., 0, 1] = v2[..., 1, 0] = m[..., 9]
    v2[..., 1, 2] = v2[..., 2, 1] = m[..., 10]
    v2[..., 2, 0] = v2[..., 0, 2] = m[..., 11]
    R = np.hypot(x, y)
    rr = np.sqrt(R**2 + z**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        er = np.stack([x / rr, y / rr, z / rr], -1)
        et = np.stack([x * z / (R * rr), y * z / (R * rr), -R / rr], -1)
        ep = np.stack([-y / R, x / R, np.zeros_like(R)], -1)
    Nmat = np.stack([er, et, ep], -1)
    sig_c = v2 - v1[..., :, None] * v1[..., None, :]
    sig_s = np.einsum("...ia,...ij,...jb->...ab", Nmat, sig_c, Nmat)
    srr, sth, sph = sig_s[..., 0, 0], sig_s[..., 1, 1], sig_s[..., 2, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        beta_cell = 1.0 - 0.5 * (sth + sph) / srr
    beta_cell[~ok] = np.nan
    mass = np.where(ok, d, 0.0)

    def shellsum(a: np.ndarray) -> np.ndarray:
        return np.nansum(np.where(ok, a, 0.0) * mass, axis=(1, 2))

    with np.errstate(invalid="ignore", divide="ignore"):
        beta_r = 1.0 - 0.5 * (shellsum(sth) + shellsum(sph)) / shellsum(srr)
        r_mass = shellsum(rr) / mass.sum((1, 2))
    fin = ok & np.isfinite(beta_cell)
    wb = np.where(fin, mass, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta_mer = np.where(wb.sum(2) > 0, (np.where(fin, beta_cell, 0.0) * wb).sum(2) / wb.sum(2), np.nan)

    np.savez(
        OUT / "r5_beta.npz",
        r_edges=g["r"],
        r_prof_mass=r_mass,
        beta_r=beta_r,
        shell_mass=mass.sum((1, 2)),
        R_mer=np.nanmean(R, axis=2),
        z_mer=np.nanmean(z, axis=2),
        beta_mer=beta_mer,
        mass_mer=mass.sum(2),
    )
    orb_summary = {
        "model": f"{bf['batch']}:{bf['label']}",
        "beta_r_at_10": float(np.interp(10.0, r_mass[np.isfinite(r_mass)], beta_r[np.isfinite(r_mass)])),
        "beta_r_at_50": float(np.interp(50.0, r_mass[np.isfinite(r_mass)], beta_r[np.isfinite(r_mass)])),
        "beta_r_at_150": float(np.interp(150.0, r_mass[np.isfinite(r_mass)], beta_r[np.isfinite(r_mass)])),
        "beta_r_at_287": float(np.interp(287.0, r_mass[np.isfinite(r_mass)], beta_r[np.isfinite(r_mass)])),
        "beta_r_at_600": float(np.interp(600.0, r_mass[np.isfinite(r_mass)], beta_r[np.isfinite(r_mass)])),
        "beta_r_at_1200": float(np.interp(1200.0, r_mass[np.isfinite(r_mass)], beta_r[np.isfinite(r_mass)])),
        "total_co_frac": float(w_co.sum()),
        "total_counter_frac": float(w_ct.sum()),
        "total_box_frac": float(w_bx.sum()),
    }
    (OUT / "orbit_summary_p1_final.json").write_text(json.dumps(orb_summary, indent=1) + "\n")
    print(f"Wrote r4_lambdaz.npz & r5_beta.npz in {time.time() - t0:.1f}s | {orb_summary}")


def stage_holdout(cores: int) -> None:
    """Run native nohst, nogaia, and los-only holdout weight solves on flagship_flat."""
    import dynamite as dyn

    flag_flat = [r for r in _load_batch_models("flagship_flat") if r["all_done"]]
    if not flag_flat:
        flag_flat = [r for r in _load_batch_models("flat_g1") if r["all_done"]]
    bf = min(flag_flat, key=lambda r: r["kinchi2"])
    bdir = ROOT / bf["batch"]
    mod_src = Path(bf["mod_dir"])
    ml_src = Path(bf["ml_dir"])

    # Baseline joint histograms
    d_j, e_j, m_j, _ = _contract_model_hists(bdir, bf["row"])
    save: dict[str, Any] = {}
    for s in ("hst_pm", "gaia_pm"):
        save[f"{s}|data"] = d_j[s]
        save[f"{s}|err"] = e_j[s]
        save[f"{s}|model|joint"] = m_j[s]

    base_cfg = yaml.safe_load((bdir / "config.yaml").read_text())
    hold_root = OUT / "holdout_work"

    # Run each holdout variant by setting weight=0 (or removing excluded kinematic sets) in a lightweight shadow dir
    variants = {
        "nohst": ("veldist", "gaia_pm", "rvs"),
        "nogaia": ("veldist", "hst_pm", "rvs"),
        "los": ("veldist", "rvs"),
    }

    # Load full orbit histograms for hst_pm and gaia_pm once so we can contract any holdout weight vector
    c_full = dyn.config_reader.Configuration(str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False)
    m_full = c_full.all_models.get_model_from_row(bf["row"])
    orblib_full = dyn.orblib.LegacyOrbitLibrary(config=c_full, mod_dir=m_full.directory_noml, parset=m_full.parset)
    kins_full = c_full.system.get_unique_triaxial_visible_component().kinematic_data

    hold_weights: dict[str, np.ndarray] = {}
    for tag, keep_sets in variants.items():
        vdir = hold_root / tag
        out_v = vdir / "NGC5139_output"
        mod_v = out_v / "models" / mod_src.name
        ml_v = mod_v / ml_src.name
        wf_cached = vdir / "weights.npy"
        if wf_cached.exists():
            wv = np.asarray(np.load(wf_cached), dtype=np.float64)
            if np.isfinite(wv).all() and wv.sum() > 0.5:
                hold_weights[tag] = wv
                print(f"Holdout {tag}: reused cached weights.npy (sum={wv.sum():.4f}, nnz={(wv > 0).sum()})")
                continue
        if vdir.exists():
            shutil.rmtree(vdir)
        ml_v.mkdir(parents=True, exist_ok=True)
        # Symlink precomputed mass_aper.ecsv so Configuration doesn't recompute projected masses (~2m/variant)
        ma_src = bdir / "NGC5139_output/mass_aper.ecsv"
        if ma_src.exists():
            os.symlink(ma_src, out_v / "mass_aper.ecsv")
        # Symlink ONLY the precomputed intrinsic mass files (datfil/mass_qgrid*) needed by NNLS.__init__
        dat_v = mod_v / "datfil"
        dat_v.mkdir(parents=True, exist_ok=True)
        for mf in (mod_src / "datfil").glob("mass_*"):
            dst = dat_v / mf.name
            if not dst.exists():
                os.symlink(mf, dst)

        vc = yaml.safe_load(yaml.safe_dump(base_cfg, sort_keys=False))
        vc["io_settings"]["output_directory"] = str(out_v) + "/"
        vc["multiprocessing_settings"]["orblib_mkl_threads"] = min(16, int(cores))
        vc["multiprocessing_settings"]["total_cores"] = int(cores)
        # Zero out excluded kinematic sets via native cov_file (zero monkey-patching)
        zero_dir = vdir / "zero_cov"
        zero_dir.mkdir(parents=True, exist_ok=True)
        for kname, kcfg in vc["system_components"]["stars"]["kinematics"].items():
            if kname not in keep_sets and "cov_file" in kcfg:
                orig_cov = PACK / kcfg["cov_file"]
                z_cov = zero_dir / f"zero_{kname}.npz"
                with np.load(orig_cov) as cz:
                    np.savez(z_cov, Lt=np.zeros_like(cz["Lt"]), target=np.zeros_like(cz["target"]))
                kcfg["cov_file"] = str(z_cov)
        vcfg = vdir / "config.yaml"
        vcfg.write_text(yaml.safe_dump(vc, sort_keys=False))

        # Copy single-row all_models.ecsv with orblib_done=False (reusing verified orblib_full in-memory)
        tbl = Table.read(bdir / "NGC5139_output/all_models.ecsv")[bf["row"] : bf["row"] + 1]
        tbl["orblib_done"] = False
        tbl["weights_done"] = False
        tbl["all_done"] = False
        tbl.write(out_v / "all_models.ecsv", format="ascii.ecsv", overwrite=True)

        cv = dyn.config_reader.Configuration(str(vcfg), reset_logging=True, user_logfile=False, reset_existing_output=False)
        mv = cv.all_models.get_model_from_row(0)
        mv.get_weights(orblib=orblib_full)
        wv = np.asarray(mv.weights, dtype=np.float64)
        if not (np.isfinite(wv).all() and wv.sum() > 0.5):
            raise RuntimeError(f"Holdout {tag} solve failed: sum={wv.sum()}, kinchi2={mv.kinchi2}")
        np.save(wf_cached, wv)
        hold_weights[tag] = wv
        print(f"Holdout {tag}: solved weights (sum={wv.sum():.4f}, nnz={(wv > 0).sum()}, kinchi2={mv.kinchi2:.1f})")

    # Contract hst_pm and gaia_pm histograms for all 3 holdout weight vectors (chunked for hst_pm -> < 12 GB RAM)
    ki_los_f = next(i for i, k in enumerate(kins_full) if str(k.name) == "veldist")
    orblib_full.read_vel_histograms(kin_sets=[ki_los_f], skip_density=False, dtype=np.float32)
    orblib_full.vel_histograms[ki_los_f] = None
    for s in ("hst_pm", "gaia_pm"):
        ki = next(i for i, k in enumerate(kins_full) if str(k.name) == s)
        kobj = kins_full[ki]
        n_ap = int(kobj.n_spatial_bins)
        step = 64 if s == "hst_pm" else n_ap
        acc = {tag: [] for tag in hold_weights}
        with orblib_full.hold_decompressed():
            for g0 in range(0, n_ap, step):
                g1 = min(g0 + step, n_ap)
                orblib_full.read_vel_histograms(
                    kin_sets=[ki],
                    skip_density=True,
                    dtype=np.float32,
                    ap_group=(g0, g1) if s == "hst_pm" else None,
                )
                vh = orblib_full.vel_histograms[ki]
                orb_kins = np.asarray(
                    kobj.transform_orblib_to_observables(vh, c_full.settings.weight_solver_settings),
                    dtype=np.float32,
                )
                n_orb = orb_kins.shape[0]
                flat = orb_kins.reshape(n_orb, -1)
                for tag, wv in hold_weights.items():
                    m_flat = np.zeros(flat.shape[1], dtype=np.float64)
                    for o0 in range(0, n_orb, 2048):
                        m_flat += wv[o0 : o0 + 2048] @ np.asarray(flat[o0 : o0 + 2048], dtype=np.float64)
                    acc[tag].append(m_flat.reshape(g1 - g0, -1))
                orblib_full.vel_histograms[ki] = None
        for tag in hold_weights:
            save[f"{s}|model|{tag}"] = np.vstack(acc[tag])

    np.savez_compressed(OUT / "holdout_hists_p1_final.npz", **save)
    shutil.rmtree(hold_root, ignore_errors=True)
    print("Wrote holdout_hists_p1_final.npz")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "summary", "hists", "orbits", "holdout"), default="all")
    ap.add_argument("--cores", type=int, default=16)
    args = ap.parse_args()
    _set_env(args.cores)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "summary"):
        stage_summary()
    if args.stage in ("all", "hists"):
        stage_hists()
    if args.stage in ("all", "orbits"):
        stage_orbits()
    if args.stage in ("all", "holdout"):
        stage_holdout(args.cores)


if __name__ == "__main__":
    main()
