#!/usr/bin/env python3
"""Full 7-dataset Paper I Schwarzschild production grid & GP-posterior driver (p1_grid_7set).

Fits all 7 independent kinematic datasets (183,086 stars, 1,768 spatial bins, zero Gaia DR4 overlap):
  - MUSE LOS (veldist, 166 bins)
  - oMEGACat HST PM F814W < 18.5 (hst_pm, 1,406 bins)
  - Gaia DR4 PM (gaia_pm, 69 bins)
  - Gaia DR4 RVS LOS (rvs, 17 bins)
  - Ziliotto+26 JWST PM F115W < 20.5 + extended Gaia DR4 elliptical addback (ziliotto_pm, 90 bins)
  - Scalco+21 HST F2/F3 PM F606W < 22.0 + extended Gaia DR4 elliptical addback (scalco_pm, 14 bins)
  - Bellini+18 HST F1 PM + extended Gaia DR4 elliptical addback (bellini_pm, 6 bins)

Usage:
  python p1_grid_7set_driver.py <batch> [cores]
Batches:
  flat_g1        (20 models, Grid 1, canonical flat-cored Plummer sequence + nuisance + triax)
  flat_g2        (12 models, Grid 2, independent-seed replicas for orbit-grid jitter)
  cmc_g1         ( 6 models, Grid 1, no-IMBH CMC cusp + triaxial check)
  cmc_g2         ( 4 models, Grid 2, independent-seed CMC replicas)
  hollow_g1      ( 2 models, Grid 1, hollow-CMC + 1.63e4 / 2.5e4 IMBH)
  flagship_flat  ( 2 models, Grid 1, full 3D qgrid moments for r4_orbits / beta_r)
  flagship_cmc   ( 1 model,  Grid 1, full 3D qgrid moments)
  flat_gp_sobol  (24 models, Grid 1, 5D space-filling Sobol in (M_BH, M_sBH, a_sBH, M/L, q))
  flat_gp_infill (custom JSON rows written by select_7set_gp_infill.py into flat_gp_infill/infill_rows.json)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from astropy.table import Table
from scipy.stats.qmc import Sobol

W = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
PACK = W / "dr4std/pack_p1_7set"
G3_CFG = W / "dr4std/grid_v3/config_draft.yaml"
ROOT = W / "dr4std/p1_grid_7set"

GRID1 = {"nE": 33, "nI2": 23, "nI3": 20, "random_seed": 4243}
GRID2 = {"nE": 31, "nI2": 24, "nI3": 21, "random_seed": 4245}

ROUND0 = (0.4477, 0.998, 0.999)
TRIAX0 = (0.4477, 0.97537, 0.988)
CMC_M0 = 6.523120659834104
CMC_R0 = 1.4477069068614021

OUTER_KINS: dict[str, dict[str, Any]] = {
    "ziliotto_pm": {
        "weight": 1.0,
        "type": "ProperMotions",
        "datafile": "ziliotto_veldist_pm_2dhist.npz",
        "aperturefile": "ziliotto_veldist_aperture.dat",
        "binfile": "ziliotto_veldist_bins.dat",
        "cov_file": "cov_ziliotto.npz",
    },
    "scalco_pm": {
        "weight": 1.0,
        "type": "ProperMotions",
        "datafile": "scalco_f2f3_veldist_pm_2dhist.npz",
        "aperturefile": "scalco_f2f3_veldist_aperture.dat",
        "binfile": "scalco_f2f3_veldist_bins.dat",
        "cov_file": "cov_scalco_f2f3.npz",
    },
    "bellini_pm": {
        "weight": 1.0,
        "type": "ProperMotions",
        "datafile": "bellini_f1_veldist_pm_2dhist.npz",
        "aperturefile": "bellini_f1_veldist_aperture.dat",
        "binfile": "bellini_f1_veldist_bins.dat",
        "cov_file": "cov_bellini_f1.npz",
    },
}

# (label, m_bh, mscale, rscale, ml, (q, p, u))
FLAT_CORE_SEQ = [
    ("flat_bh000_ml230", 165.0, 1.5000, 40.0 / 92.0, 2.30, ROUND0),
    ("flat_bh100_ml230", 1.0e4, 1.3481, 34.3 / 92.0, 2.30, ROUND0),
    ("flat_bh150_ml230", 1.5e4, 1.3650, 40.0 / 92.0, 2.30, ROUND0),
    ("flat_bh200_ml230", 2.0e4, 1.4724, 51.0 / 92.0, 2.30, ROUND0),
    ("flat_bh250_ml230", 2.5e4, 1.6850, 64.0 / 92.0, 2.30, ROUND0),
    ("flat_bh300_ml230", 3.0e4, 1.9761, 80.0 / 92.0, 2.30, ROUND0),
    ("flat_bh400_ml225", 4.0e4, 2.3783, 100.0 / 92.0, 2.25, ROUND0),
    ("flat_bh500_ml228", 5.0e4, 2.0955, 100.0 / 92.0, 2.28, ROUND0),
]

# 5D GP Sobol design box (linear m_bh, linear mscale_sbh, linear rscale_sbh, ml, q)
GP_BOX: dict[str, tuple[float, float]] = {
    "m_bh": (165.0, 6.0e4),
    "mscale_sbh": (0.60, 5.20),
    "rscale_sbh": (0.35, 1.55),
    "ml": (2.15, 2.45),
    "q": (0.34, 0.54),
}


def _build_sobol_models(n: int = 24, seed: int = 20261226) -> list[tuple]:
    """Deterministic 5D scrambled Sobol design covering the full IMBH + dark-remnant + M/L + q basin."""
    sampler = Sobol(d=5, scramble=True, seed=seed)
    u = sampler.random(n)
    cols = ("m_bh", "mscale_sbh", "rscale_sbh", "ml", "q")
    models = []
    for i in range(n):
        vals = {}
        for j, name in enumerate(cols):
            lo, hi = GP_BOX[name]
            vals[name] = float(lo + u[i, j] * (hi - lo))
        mbh = round(vals["m_bh"], 1)
        ms = round(vals["mscale_sbh"], 4)
        rs = round(vals["rscale_sbh"], 4)
        ml = round(vals["ml"], 4)
        q = round(vals["q"], 4)
        models.append((f"gp_sobol_{i:02d}", mbh, ms, rs, ml, (q, 0.998, 0.999)))
    return models


def _build_basin_models(n: int = 24, seed: int = 20261227) -> list[tuple]:
    """Targeted 5D Sobol design aligned with the true low-Q diagonal valley in (M_sBH, a_sBH, ML, q, M_BH).

    Top 7-dataset models follow the enclosed-mass degeneracy ridge:
      ML  ~ 2.457 - 0.076 * mscale_sbh  (± 0.065, clipped to [2.05, 2.42])
      rs  ~ 0.345 + 0.273 * mscale_sbh  (± 0.26,  clipped to [0.45, 1.55])
    with q in [0.36, 0.49] and M_IMBH spanning [0.3, 5.5] x 10^4 Msun.
    """
    sampler = Sobol(d=5, scramble=True, seed=seed)
    u = sampler.random(n)
    models = []
    for i in range(n):
        mbh = round(float(3.0e3 + u[i, 0] * (5.5e4 - 3.0e3)), 1)
        ms = round(float(1.30 + u[i, 1] * (4.40 - 1.30)), 4)
        rs_center = 0.345 + 0.273 * ms
        rs = round(float(np.clip(rs_center + (u[i, 2] - 0.5) * 0.52, 0.45, 1.55)), 4)
        ml_center = 2.457 - 0.0759 * ms
        ml = round(float(np.clip(ml_center + (u[i, 3] - 0.5) * 0.13, 2.05, 2.42)), 4)
        q = round(float(0.36 + u[i, 4] * (0.49 - 0.36)), 4)
        models.append((f"gp_basin_{i:02d}", mbh, ms, rs, ml, (q, 0.998, 0.999)))
    return models


_BASIN_24 = _build_basin_models(24)


BATCHES: dict[str, dict[str, Any]] = {
    "flat_g1": {
        "grid": GRID1,
        "sbh_mge": "mge_plummer_a92_unit1e5.ecsv",
        "qgrid_light_only": True,
        "models": [
            *FLAT_CORE_SEQ,
            ("flat_bh200_ml220", 2.0e4, 1.4724, 51.0 / 92.0, 2.20, ROUND0),
            ("flat_bh200_ml240", 2.0e4, 1.4724, 51.0 / 92.0, 2.40, ROUND0),
            ("flat_bh300_ml220", 3.0e4, 1.9761, 80.0 / 92.0, 2.20, ROUND0),
            ("flat_bh300_ml240", 3.0e4, 1.9761, 80.0 / 92.0, 2.40, ROUND0),
            ("flat_bh200_m08_ml235", 2.0e4, 1.1779, 51.0 / 92.0, 2.35, ROUND0),
            ("flat_bh200_m12_ml225", 2.0e4, 1.7669, 51.0 / 92.0, 2.25, ROUND0),
            ("flat_bh300_m08_ml235", 3.0e4, 1.5809, 80.0 / 92.0, 2.35, ROUND0),
            ("flat_bh300_a100_ml225", 3.0e4, 2.6600, 100.0 / 92.0, 2.25, ROUND0),
            ("flat_bh200_q41_ml230", 2.0e4, 1.4724, 51.0 / 92.0, 2.30, (0.41, 0.998, 0.999)),
            ("flat_bh200_q50_ml230", 2.0e4, 1.4724, 51.0 / 92.0, 2.30, (0.50, 0.998, 0.999)),
            ("flat_bh200_p990_ml230", 2.0e4, 1.4724, 51.0 / 92.0, 2.30, (0.4477, 0.990, 0.995)),
            ("flat_bh300_triax_ml230", 3.0e4, 1.9761, 80.0 / 92.0, 2.30, TRIAX0),
        ],
    },
    "flat_g2": {
        "grid": GRID2,
        "sbh_mge": "mge_plummer_a92_unit1e5.ecsv",
        "qgrid_light_only": True,
        "models": [
            *FLAT_CORE_SEQ,
            ("flat_bh200_ml240", 2.0e4, 1.4724, 51.0 / 92.0, 2.40, ROUND0),
            ("flat_bh300_ml220", 3.0e4, 1.9761, 80.0 / 92.0, 2.20, ROUND0),
            ("flat_bh200_q41_ml230", 2.0e4, 1.4724, 51.0 / 92.0, 2.30, (0.41, 0.998, 0.999)),
            ("flat_bh300_triax_ml230", 3.0e4, 1.9761, 80.0 / 92.0, 2.30, TRIAX0),
        ],
    },
    "cmc_g1": {
        "grid": GRID1,
        "sbh_mge": "mge_sbh_cmc5e3.ecsv",
        "qgrid_light_only": True,
        "models": [
            ("cmc_bh000_m100_ml225", 165.0, CMC_M0, CMC_R0, 2.25, ROUND0),
            ("cmc_bh000_m100_ml230", 165.0, CMC_M0, CMC_R0, 2.30, ROUND0),
            ("cmc_bh000_m100_ml235", 165.0, CMC_M0, CMC_R0, 2.35, ROUND0),
            ("cmc_bh000_m085_ml230", 165.0, round(CMC_M0 * 0.85, 4), CMC_R0, 2.30, ROUND0),
            ("cmc_bh000_m070_ml235", 165.0, round(CMC_M0 * 0.70, 4), CMC_R0, 2.35, ROUND0),
            ("cmc_bh000_triax_ml230", 165.0, CMC_M0, CMC_R0, 2.30, TRIAX0),
        ],
    },
    "cmc_g2": {
        "grid": GRID2,
        "sbh_mge": "mge_sbh_cmc5e3.ecsv",
        "qgrid_light_only": True,
        "models": [
            ("cmc_bh000_m100_ml230", 165.0, CMC_M0, CMC_R0, 2.30, ROUND0),
            ("cmc_bh000_m085_ml230", 165.0, round(CMC_M0 * 0.85, 4), CMC_R0, 2.30, ROUND0),
            ("cmc_bh000_m070_ml235", 165.0, round(CMC_M0 * 0.70, 4), CMC_R0, 2.35, ROUND0),
            ("cmc_bh000_triax_ml230", 165.0, CMC_M0, CMC_R0, 2.30, TRIAX0),
        ],
    },
    "hollow_g1": {
        "grid": GRID1,
        "sbh_mge": "mge_cmc_no_centre.ecsv",
        "qgrid_light_only": True,
        "models": [
            ("hollow_bh163_ml230", 1.63e4, CMC_M0, CMC_R0, 2.30, ROUND0),
            ("hollow_bh250_ml230", 2.50e4, round(CMC_M0 * 0.85, 4), CMC_R0, 2.30, ROUND0),
        ],
    },
    "flagship_flat": {
        "grid": GRID1,
        "sbh_mge": "mge_plummer_a92_unit1e5.ecsv",
        "qgrid_light_only": False,
        "models": [
            ("flag_bh200_ml230", 2.0e4, 1.4724, 51.0 / 92.0, 2.30, ROUND0),
            ("flag_bh300_ml230", 3.0e4, 1.9761, 80.0 / 92.0, 2.30, ROUND0),
        ],
    },
    "flagship_cmc": {
        "grid": GRID1,
        "sbh_mge": "mge_sbh_cmc5e3.ecsv",
        "qgrid_light_only": False,
        "models": [
            ("flag_cmc0_ml230", 165.0, CMC_M0, CMC_R0, 2.30, ROUND0),
        ],
    },
    "flat_gp_sobol": {
        "grid": GRID1,
        "sbh_mge": "mge_plummer_a92_unit1e5.ecsv",
        "qgrid_light_only": True,
        "models": _build_sobol_models(32),
    },
    "flat_gp_infill": {
        "grid": GRID1,
        "sbh_mge": "mge_plummer_a92_unit1e5.ecsv",
        "qgrid_light_only": True,
        "models": None,  # Loaded from flat_gp_infill/infill_rows.json
    },
    "flat_gp_basin_a": {
        "grid": GRID1,
        "sbh_mge": "mge_plummer_a92_unit1e5.ecsv",
        "qgrid_light_only": True,
        "models": _BASIN_24[:12],
    },
    "flat_gp_basin_b": {
        "grid": GRID1,
        "sbh_mge": "mge_plummer_a92_unit1e5.ecsv",
        "qgrid_light_only": True,
        "models": _BASIN_24[12:],
    },
}

BOOK: dict[str, Any] = {
    "orblib_done": False,
    "weights_done": False,
    "all_done": False,
    "chi2": np.nan,
    "kinchi2": np.nan,
    "kinmapchi2": np.nan,
    "chi2_ext_added": 0.0,
    "directory": "",
    "time_modified": "",
    "which_iter": 0,
}


class _NoOpGen:
    status = {"stop": False}

    def generate(self, current_models=None):
        return


def _write_config(bdir: Path, spec: dict[str, Any], cores: int) -> Path:
    c = yaml.safe_load(G3_CFG.read_text())
    c["orblib_settings"].update(spec["grid"])
    out = bdir / "NGC5139_output"
    c["io_settings"]["input_directory"] = str(PACK) + "/"
    c["io_settings"]["output_directory"] = str(out) + "/"

    stars = c["system_components"]["stars"]
    stars["mge_pot"] = "mge_refit_sea.ecsv"
    stars["mge_lum"] = "mge_refit_seg_sea.ecsv"

    kin = stars["kinematics"]
    kin["hst_pm"]["cov_file"] = "cov_hst.npz"
    kin["gaia_pm"]["cov_file"] = "cov_gaia.npz"
    kin["veldist"]["cov_file"] = "cov_muse.npz"
    kin["rvs"]["cov_file"] = "cov_rvs.npz"
    kin.update(OUTER_KINS)

    sbh = c["system_components"]["sbh"]
    sbh["mge_pot"] = spec["sbh_mge"]
    sbh["parameters"]["rscale"]["par_generator_settings"]["lo"] = -0.5
    sbh["parameters"]["rscale"]["par_generator_settings"]["hi"] = 2.0
    sbh["parameters"]["mscale"]["par_generator_settings"]["hi"] = 10.0
    stars["parameters"]["q"]["par_generator_settings"]["lo"] = 0.15
    c["system_parameters"]["ml"]["par_generator_settings"]["lo"] = 1.5

    c["weight_solver_settings"].update({"nnls_solver": "mf_wseqp", "mf_wseqp_max_rounds": 100})
    mp = c["multiprocessing_settings"]
    mp["total_cores"] = mp["orblib_workers"] = int(cores)
    mp["ncpus"] = 2
    mp["ncpus_weights"] = 2
    mp["orblib_mkl_threads"] = min(16, int(cores))
    mp["qgrid_light_only"] = bool(spec["qgrid_light_only"])

    cfg_path = bdir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(c, sort_keys=False))
    return cfg_path


def run_batch(batch: str, cores: int) -> None:
    if batch not in BATCHES:
        raise SystemExit(f"Unknown batch {batch!r}; valid: {sorted(BATCHES)}")
    for key, val in {
        "OMP_PROC_BIND": "false",
        "GOMP_SPINCOUNT": "0",
        "OMP_WAIT_POLICY": "PASSIVE",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "DYNAMITE_PM_FLOAT32": "1",
        "MKL_ENABLE_INSTRUCTIONS": "AVX512_E4",
        "MKL_THREADING_LAYER": "GNU",
    }.items():
        os.environ[key] = val
    for p in (str(W / "dynamite-prod"), str(W / "veldist/src")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import dynamite as dyn

    spec = BATCHES[batch]
    bdir = ROOT / batch
    bdir.mkdir(parents=True, exist_ok=True)
    cfg_path = _write_config(bdir, spec, cores)

    if spec["models"] is None:
        infill_json = bdir / "infill_rows.json"
        if not infill_json.exists():
            raise SystemExit(f"Missing {infill_json}; run select_7set_gp_infill.py first.")
        recs = json.loads(infill_json.read_text())
    else:
        recs = []
        for item in spec["models"]:
            label, mbh, ms, rs, ml, (q, p, u) = item[:6]
            params = {
                "m-bh": float(mbh),
                "a-bh": 0.01,
                "mscale-sbh": float(ms),
                "rscale-sbh": float(rs),
                "c-dh": 5.0,
                "f-dh": 1e-6,
                "q-stars": float(q),
                "p-stars": float(p),
                "u-stars": float(u),
                "a-vesc": 0.0,
                "ml": float(ml),
            }
            recs.append({"label": label, "params": params})
    (bdir / "rows.json").write_text(json.dumps(recs, indent=1) + "\n")

    config = dyn.config_reader.Configuration(
        str(cfg_path),
        reset_logging=True,
        user_logfile=False,
        reset_existing_output=False,
    )
    tbl = config.all_models.table
    if len(tbl) == 0:
        for rec in recs:
            row = {col: rec["params"][col] for col in tbl.colnames if col in rec["params"]}
            row.update(BOOK)
            missing = set(tbl.colnames) - set(row)
            assert not missing, f"columns missing: {missing}"
            tbl.add_row(row)
        config.all_models.save()

    if not bool(np.all(np.asarray(config.all_models.table["all_done"], bool))):
        t0 = time.perf_counter()
        dyn.model_iterator.PooledModelIterator(
            config=config,
            par_generator=_NoOpGen(),
            do_dummy_run=False,
        ).run_iteration()
        print(f"{batch}: completed in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    t = config.all_models.table
    out_dir = Path(config.settings.io_settings["output_directory"])
    summary = []
    for idx, (r, rec) in enumerate(zip(t, recs, strict=True)):
        rel = str(r["directory"]).strip()
        wf = out_dir / "models" / rel / "orbit_weights.ecsv"
        wmeta = Table.read(wf).meta if wf.exists() else {}
        cert = bool(wmeta.get("certified", False))
        gap = float(wmeta.get("polish_gap", np.nan))
        orb_hash = (out_dir / "models" / rel.split("/")[0] / "datfil/orblib_input.sha256").exists()
        summary.append(
            {
                "row": idx,
                "label": rec["label"],
                "m_bh": float(r["m-bh"]),
                "mscale_sbh": float(r["mscale-sbh"]),
                "rscale_sbh": float(r["rscale-sbh"]),
                "ml": float(r["ml"]),
                "q": float(r["q-stars"]),
                "p": float(r["p-stars"]),
                "u": float(r["u-stars"]),
                "kinchi2": float(r["kinchi2"]),
                "chi2": float(r["chi2"]),
                "all_done": bool(r["all_done"]),
                "certified": cert,
                "polish_gap": gap,
                "orblib_hash": orb_hash,
                "directory": rel,
            }
        )
        print(
            f"  [{idx:02d}] {rec['label']:24s} mbh={r['m-bh']:7.0f} ms={r['mscale-sbh']:.2f} "
            f"rs={r['rscale-sbh']:.2f} ml={r['ml']:.2f} q={r['q-stars']:.3f} "
            f"kinchi2={r['kinchi2']:10.2f} cert={cert}",
            flush=True,
        )
    (bdir / "batch_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not all(s["all_done"] and s["certified"] and s["orblib_hash"] for s in summary):
        raise SystemExit(f"{batch}: NOT ALL MODELS CERTIFIED/COMPLETE")
    print(f"=== P1_GRID_7SET {batch} COMPLETE ({len(summary)}/{len(summary)} certified) ===", flush=True)


if __name__ == "__main__":
    run_batch(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 28)
