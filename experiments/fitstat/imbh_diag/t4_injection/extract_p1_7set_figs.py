#!/usr/bin/env python3
"""Post-grid extraction and scoring for the full 7-dataset Paper I production grid (p1_grid_7set).

Extracts all compact numerical summaries and figure inputs on the astronode using the
native DYNAMITE stack so lightweight local plotting scripts can regenerate every Paper I
figure (and the new GP posterior figures) and populate every manuscript table/value.

Usage:
  python extract_p1_7set_figs.py [--stage all|summary|hists|orbits] [--workers 8]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from astropy.io import ascii
from astropy.table import Table

W = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
PACK = W / "dr4std/pack_p1_7set"
ROOT = W / "dr4std/p1_grid_7set"
OUT = ROOT / "extracted"

BATCH_META: dict[str, tuple[str, int]] = {
    "flat_g1": ("flat", 1),
    "flat_g2": ("flat", 2),
    "flat_gp_sobol": ("flat", 1),
    "flat_gp_infill": ("flat", 1),
    "flat_gp_basin_a": ("flat", 1),
    "flat_gp_basin_b": ("flat", 1),
    "cmc_g1": ("cmc", 1),
    "cmc_g2": ("cmc", 2),
    "hollow_g1": ("hollow", 1),
    "flagship_flat": ("flat", 1),
    "flagship_cmc": ("cmc", 1),
}

KIN_ORDER = ("veldist", "hst_pm", "gaia_pm", "rvs", "ziliotto_pm", "scalco_pm", "bellini_pm")
PM_STEMS = {
    "hst_pm": "hst_veldist",
    "gaia_pm": "gaia_veldist",
    "ziliotto_pm": "ziliotto_veldist",
    "scalco_pm": "scalco_f2f3_veldist",
    "bellini_pm": "bellini_f1_veldist",
}


def _set_env(cores: int = 2) -> None:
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
    imbh_dir = W / "veldist/experiments/fitstat/imbh_diag"
    extras = [W / "dynamite-prod", W / "dynamite_analysis-prod", W / "veldist/src", imbh_dir]
    if imbh_dir.is_dir():
        extras.extend(sorted(p for p in imbh_dir.iterdir() if p.is_dir()))
    for extra in extras:
        s = str(extra)
        if s not in sys.path:
            sys.path.insert(0, s)


def _load_batch_models(batch: str) -> list[dict[str, Any]]:
    bdir = ROOT / batch
    ecsv = bdir / "NGC5139_output/all_models.ecsv"
    rows_json = bdir / "rows.json"
    if not ecsv.exists() or not rows_json.exists():
        return []
    t = Table.read(ecsv)
    recs = json.loads(rows_json.read_text())
    fam, grid_id = BATCH_META[batch]
    out_dir = bdir / "NGC5139_output"
    rows: list[dict[str, Any]] = []
    for idx, (r, rec) in enumerate(zip(t, recs, strict=True)):
        rel = str(r["directory"]).strip()
        wf = out_dir / "models" / rel / "orbit_weights.ecsv" if rel else None
        wmeta = Table.read(wf).meta if (wf is not None and wf.exists()) else {}
        mod_rel = rel.split("/")[0] if rel else ""
        rows.append(
            {
                "batch": batch,
                "family": fam,
                "grid": grid_id,
                "row": idx,
                "label": rec["label"],
                "m_bh": float(r["m-bh"]),
                "mscale_sbh": float(r["mscale-sbh"]),
                "rscale_sbh": float(r["rscale-sbh"]),
                "ml": float(r["ml"]),
                "q_stars": float(r["q-stars"]),
                "p_stars": float(r["p-stars"]),
                "u_stars": float(r["u-stars"]),
                "kinchi2": float(r["kinchi2"]),
                "chi2": float(r["chi2"]),
                "all_done": bool(r["all_done"]),
                "certified": bool(wmeta.get("certified", False)),
                "polish_gap": float(wmeta.get("polish_gap", np.nan)),
                "directory": rel,
                "mod_dir": str(out_dir / "models" / mod_rel) if mod_rel else "",
                "ml_dir": str(out_dir / "models" / rel) if rel else "",
            }
        )
    return rows


def _contract_model_hists(bdir: Path, row_idx: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """Return (data_hists, err_hists, model_hists, per_set_chi2) across all 7 datasets."""
    _set_env(2)
    import dynamite as dyn

    c = dyn.config_reader.Configuration(
        str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    model = c.all_models.get_model_from_row(row_idx)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    w = np.asarray(ascii.read(Path(model.directory) / "orbit_weights.ecsv")["weights"], dtype=np.float64)
    orblib.n_orbs = len(w)
    stars = c.system.get_unique_triaxial_visible_component()
    kins = stars.kinematic_data
    all_prj = np.asarray(stars.mge_lum.get_projected_masses(nocalc=True), dtype=np.float64)
    ap_off = 0

    data_out: dict[str, np.ndarray] = {}
    err_out: dict[str, np.ndarray] = {}
    mod_out: dict[str, np.ndarray] = {}
    chi2_out: dict[str, float] = {}

    with orblib.hold_decompressed():
        for ki, kobj in enumerate(kins):
            name = str(kobj.name)
            n_ap = int(kobj.n_spatial_bins)
            if name in PM_STEMS:
                m_chunks: list[np.ndarray] = []
                for g0 in range(0, n_ap, 64):
                    g1 = min(g0 + 64, n_ap)
                    orblib.read_vel_histograms(kin_sets=[ki], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                    vh = orblib.vel_histograms[ki]
                    orb_kins = np.asarray(
                        kobj.transform_orblib_to_observables(vh, c.settings.weight_solver_settings), dtype=np.float32
                    )
                    flat = orb_kins.reshape(orb_kins.shape[0], -1)
                    m_flat = np.zeros(flat.shape[1], dtype=np.float64)
                    for o0 in range(0, orb_kins.shape[0], 2048):
                        m_flat += w[o0 : o0 + 2048] @ np.asarray(flat[o0 : o0 + 2048], dtype=np.float64)
                    m_chunks.append(m_flat.reshape(g1 - g0, -1))
                    orblib.vel_histograms[ki] = None
                m_hist = np.vstack(m_chunks)
            else:
                orblib.read_vel_histograms(kin_sets=[ki], skip_density=True, dtype=np.float32)
                vh = orblib.vel_histograms[ki]
                if len(vh.y[0, ..., 0].shape) == 1:
                    vh.y[:, 0, :] = 0.0
                    vh.y[:, -1, :] = 0.0
                orb_kins = np.asarray(
                    kobj.transform_orblib_to_observables(vh, c.settings.weight_solver_settings), dtype=np.float32
                )
                flat = orb_kins.reshape(orb_kins.shape[0], -1)
                m_flat = np.zeros(flat.shape[1], dtype=np.float64)
                for o0 in range(0, orb_kins.shape[0], 2048):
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
                with np.load(PACK / f"{PM_STEMS[name]}_pm_2dhist.npz") as z:
                    d_arr = np.asarray(z["PM_2dhist"], float).reshape(n_ap, -1)
                    e_arr = np.asarray(z["PM_2dhist_sigma"], float).reshape(n_ap, -1)
            data_out[name] = d_arr
            err_out[name] = e_arr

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
    return data_out, err_out, mod_out, chi2_out


def _hst_hist_only(task: tuple[str, int]) -> np.ndarray:
    _set_env(1)
    import dynamite as dyn

    batch, row_idx = task
    bdir = ROOT / batch
    c = dyn.config_reader.Configuration(
        str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    model = c.all_models.get_model_from_row(row_idx)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    w = np.asarray(ascii.read(Path(model.directory) / "orbit_weights.ecsv")["weights"], dtype=np.float64)
    orblib.n_orbs = len(w)
    kins = c.system.get_unique_triaxial_visible_component().kinematic_data
    ki = next(i for i, k in enumerate(kins) if str(k.name) == "hst_pm")
    kobj = kins[ki]
    n_ap = min(260, int(kobj.n_spatial_bins))
    chunks: list[np.ndarray] = []
    with orblib.hold_decompressed():
        for g0 in range(0, n_ap, 64):
            g1 = min(g0 + 64, n_ap)
            orblib.read_vel_histograms(kin_sets=[ki], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
            vh = orblib.vel_histograms[ki]
            orb_kins = np.asarray(
                kobj.transform_orblib_to_observables(vh, c.settings.weight_solver_settings), dtype=np.float32
            )
            flat = orb_kins.reshape(orb_kins.shape[0], -1)
            m_flat = np.zeros(flat.shape[1], dtype=np.float64)
            for o0 in range(0, orb_kins.shape[0], 2048):
                m_flat += w[o0 : o0 + 2048] @ np.asarray(flat[o0 : o0 + 2048], dtype=np.float64)
            chunks.append(m_flat.reshape(g1 - g0, -1))
            orblib.vel_histograms[ki] = None
    h = np.maximum(np.vstack(chunks), 0.0)
    h /= np.maximum(h.sum(axis=1, keepdims=True), 1e-300)
    return h


def stage_summary(workers: int) -> None:
    _set_env(2)
    import score as sc

    all_rows: list[dict[str, Any]] = []
    for b in ("flat_g1", "flat_g2", "flat_gp_sobol", "flat_gp_infill", "flat_gp_basin_a", "flat_gp_basin_b", "cmc_g1", "cmc_g2", "hollow_g1"):
        all_rows.extend(_load_batch_models(b))
    flag_rows = _load_batch_models("flagship_flat") + _load_batch_models("flagship_cmc")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "p1_7set_grid_table.json").write_text(json.dumps(all_rows, indent=1) + "\n")
    (OUT / "p1_7set_flagship_table.json").write_text(json.dumps(flag_rows, indent=1) + "\n")

    done_rows = [r for r in all_rows if r["all_done"] and np.isfinite(r["kinchi2"])]
    print(f"Summary: {len(done_rows)}/{len(all_rows)} grid models done; {sum(r['all_done'] for r in flag_rows)}/{len(flag_rows)} flagships done", flush=True)

    # Central R<30" score.py D for canonical Grid 1 & Grid 2 sequences vs CMC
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
        flat_seq = [r for r in done_rows if r["batch"] == flat_b and r["row"] < 8 and r["m_bh"] >= 1e3]
        if not cmc_done or not flat_seq:
            continue
        seq = [cmc_done[0], *sorted(flat_seq, key=lambda r: r["m_bh"])]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            hs = list(ex.map(_hst_hist_only, [(r["batch"], r["row"]) for r in seq]))
        lnl = sc.star_lnl(stars, hs)
        for cut, ckey, ekey in ((18.5, "18.5_c0", "18.5_err"), (19.5, "19.5_c0", "19.5_err")):
            d_val, d_err, _ = sc.d_table(lnl, mag < cut, centre=-0.075)
            for idx, r in enumerate(seq):
                m_key = "0" if idx == 0 else str(int(round(r["m_bh"])))
                grid_scores[ckey][gkey][m_key] = float(d_val[idx])
                grid_scores[ekey][gkey][m_key] = float(d_err[idx])
        print(f"Scored Grid {grid_id} central D (<18.5): { {k: round(v, 2) for k, v in grid_scores['18.5_c0'][gkey].items()} }", flush=True)
    (OUT / "p1_7set_grid_scores.json").write_text(json.dumps(grid_scores, indent=1) + "\n")

    # Flagship potential summary (strictly uses flagship_flat:flag_bh300_ml230 & flagship_cmc, NOT unconstrained low-Q grid outlier)
    flag_flat_done = [r for r in flag_rows if r["all_done"] and r["family"] == "flat"]
    flag_cmc_done = [r for r in flag_rows if r["all_done"] and r["family"] == "cmc"]
    flat_done = [r for r in done_rows if r["family"] == "flat" and r["p_stars"] > 0.995]
    cmc_done = [r for r in done_rows if r["family"] == "cmc" and r["p_stars"] > 0.995]
    if (flag_flat_done or flat_done) and (flag_cmc_done or cmc_done):
        bf = min(flag_flat_done, key=lambda r: r["kinchi2"]) if flag_flat_done else min(flat_done, key=lambda r: r["kinchi2"])
        bc = min(flag_cmc_done, key=lambda r: r["kinchi2"]) if flag_cmc_done else min(cmc_done, key=lambda r: r["kinchi2"])
        min_q_flat = min(flat_done, key=lambda r: r["kinchi2"]) if flat_done else bf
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
            "q_flat": bf["q_stars"],
            "inc_deg": inc_deg,
            "best_cmc_label": bc["label"],
            "best_cmc_batch": bc["batch"],
            "best_cmc_kinchi2": bc["kinchi2"],
            "ml_cmc": bc["ml"],
            "mscale_cmc": bc["mscale_sbh"],
            "rscale_cmc": bc["rscale_sbh"],
            "min_q_grid_flat": {
                "label": min_q_flat["label"],
                "batch": min_q_flat["batch"],
                "kinchi2": min_q_flat["kinchi2"],
                "m_imbh": min_q_flat["m_bh"],
                "ml": min_q_flat["ml"],
                "mscale_sbh": min_q_flat["mscale_sbh"],
                "rscale_sbh": min_q_flat["rscale_sbh"],
                "q_stars": min_q_flat["q_stars"],
            },
        }
        (OUT / "pot_summary_p1_7set.json").write_text(json.dumps(pot_summary, indent=1) + "\n")
        print(f"Flagship flat: {bf['batch']}:{bf['label']} ({bf['kinchi2']:.2f}) | Flagship cmc: {bc['batch']}:{bc['label']} ({bc['kinchi2']:.2f}) | Min-Q grid: {min_q_flat['label']} ({min_q_flat['kinchi2']:.2f})", flush=True)


def stage_hists() -> None:
    _set_env(2)
    flag_flat = [r for r in _load_batch_models("flagship_flat") if r["all_done"]] or [r for r in _load_batch_models("flat_g1") if r["all_done"]]
    flag_cmc = [r for r in _load_batch_models("flagship_cmc") if r["all_done"]] or [r for r in _load_batch_models("cmc_g1") if r["all_done"]]
    bf = min(flag_flat, key=lambda r: r["kinchi2"])
    bc = min(flag_cmc, key=lambda r: r["kinchi2"])
    print(f"Hists: flat={bf['batch']}:{bf['label']} ({bf['kinchi2']:.2f}), cmc={bc['batch']}:{bc['label']} ({bc['kinchi2']:.2f})", flush=True)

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
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "model_hists_p1_7set.npz", **save)

    fitstats = {
        "flat": {"label": bf["label"], "batch": bf["batch"], "kinchi2": bf["kinchi2"], "per_set": c_f},
        "cmc": {"label": bc["label"], "batch": bc["batch"], "kinchi2": bc["kinchi2"], "per_set": c_c},
    }
    (OUT / "p1_7set_fitstats.json").write_text(json.dumps(fitstats, indent=1) + "\n")
    print("Wrote model_hists_p1_7set.npz and p1_7set_fitstats.json", flush=True)


def stage_orbits() -> None:
    _set_env(4)
    import dynamite as dyn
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
    mod_dir, ml_dir = Path(bf["mod_dir"]), Path(bf["ml_dir"])
    intmoms = mod_dir / "datfil/intmoms.npz"
    if not intmoms.exists():
        c = dyn.config_reader.Configuration(str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False)
        model = c.all_models.get_model_from_row(bf["row"])
        orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
        m_int, _ = orblib.read_orbit_intrinsic_moments(cache=True)
        del m_int
    assert intmoms.exists(), f"Missing {intmoms}"

    w = np.asarray(Table.read(ml_dir / "orbit_weights.ecsv")["weights"], dtype=float)
    r_orb, lz_orb, _ = orbit_rlz_from_orbclass(str(mod_dir) + "/", w, nE, nI2, nI3, dither, dist_mpc, return_L=True)
    is_box = np.zeros(len(w), bool)
    is_box[2 * nE * nI2 * nI3 :] = True
    wn = w / w.sum()
    bulk = float(wn[(r_orb >= 180.0) & ~is_box] @ lz_orb[(r_orb >= 180.0) & ~is_box])
    bsign = 1.0 if bulk >= 0 else -1.0
    re = np.geomspace(0.2, 4000.0, 26)
    tube = ~is_box
    w_co = np.array([wn[tube & (r_orb >= a) & (r_orb < b) & (bsign * lz_orb > 0)].sum() for a, b in zip(re[:-1], re[1:])])
    w_ct = np.array([wn[tube & (r_orb >= a) & (r_orb < b) & (bsign * lz_orb < 0)].sum() for a, b in zip(re[:-1], re[1:])])
    w_bx = np.array([wn[is_box & (r_orb >= a) & (r_orb < b)].sum() for a, b in zip(re[:-1], re[1:])])
    with np.errstate(invalid="ignore", divide="ignore"):
        frac_tube = w_ct / (w_co + w_ct)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT / "r4_lambdaz_7set.npz",
        weight=w, weight_norm=wn, lz=lz_orb, r_arcsec=r_orb, is_box=is_box,
        r_edges=re, w_co=w_co, w_counter=w_ct, w_box=w_bx, frac_counter_of_tubes=frac_tube, bulk_sign=bsign,
    )

    with zipfile.ZipFile(intmoms) as zf, zf.open("intmoms.npy") as fh:
        ver = np.lib.format.read_magic(fh)
        shape, fortran, dtype = np.lib.format._read_array_header(fh, ver)
        assert not fortran
        per = int(np.prod(shape[1:]))
        S = np.zeros((int(np.prod(shape[1:4])), 13), dtype=np.float64)
        for i0 in range(0, shape[0], 400):
            k = min(400, shape[0] - i0)
            blk = np.frombuffer(fh.read(k * per * dtype.itemsize), dtype=dtype).reshape((k,) + shape[1:])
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
    shellsum = lambda a: np.nansum(np.where(ok, a, 0.0) * mass, axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        beta_r = 1.0 - 0.5 * (shellsum(sth) + shellsum(sph)) / shellsum(srr)
        r_mass = shellsum(rr) / mass.sum((1, 2))
    fin = ok & np.isfinite(beta_cell)
    wb = np.where(fin, mass, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta_mer = np.where(wb.sum(2) > 0, (np.where(fin, beta_cell, 0.0) * wb).sum(2) / wb.sum(2), np.nan)
    np.savez(
        OUT / "r5_beta_7set.npz",
        r_edges=g["r"], r_prof_mass=r_mass, beta_r=beta_r, shell_mass=mass.sum((1, 2)),
        R_mer=np.nanmean(R, axis=2), z_mer=np.nanmean(z, axis=2), beta_mer=beta_mer, mass_mer=mass.sum(2),
    )
    ok_r = np.isfinite(r_mass) & np.isfinite(beta_r)
    orb_summary = {
        "model": f"{bf['batch']}:{bf['label']}",
        "beta_r_at_3": float(np.interp(3.0, r_mass[ok_r], beta_r[ok_r])),
        "beta_r_at_10": float(np.interp(10.0, r_mass[ok_r], beta_r[ok_r])),
        "beta_r_at_50": float(np.interp(50.0, r_mass[ok_r], beta_r[ok_r])),
        "beta_r_at_150": float(np.interp(150.0, r_mass[ok_r], beta_r[ok_r])),
        "beta_r_at_287": float(np.interp(287.0, r_mass[ok_r], beta_r[ok_r])),
        "beta_r_at_600": float(np.interp(600.0, r_mass[ok_r], beta_r[ok_r])),
        "beta_r_at_1200": float(np.interp(1200.0, r_mass[ok_r], beta_r[ok_r])),
        "total_co_frac": float(w_co.sum()),
        "total_counter_frac": float(w_ct.sum()),
        "total_box_frac": float(w_bx.sum()),
    }
    (OUT / "orbit_summary_p1_7set.json").write_text(json.dumps(orb_summary, indent=1) + "\n")
    print(f"Wrote orbits summary: {orb_summary}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "summary", "hists", "orbits"), default="all")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.perf_counter()
    if args.stage in ("all", "summary"):
        stage_summary(args.workers)
    if args.stage in ("all", "hists"):
        stage_hists()
    if args.stage in ("all", "orbits"):
        stage_orbits()
    print(f"extract_p1_7set_figs done ({args.stage}) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
