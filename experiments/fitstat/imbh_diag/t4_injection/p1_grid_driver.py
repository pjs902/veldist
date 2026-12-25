#!/usr/bin/env python3
"""Compact final Paper 1 Schwarzschild production grid driver (p1_grid_final).

Uses the clean unified stack end-to-end with zero monkey-patching:
  - dynamite master (AVX-512 C++20 DPRKN8 + mf_wseqp + native 1D+2D Kinematics.cov_file
    + fail-closed orblib_input.sha256 & solve_input_sha256)
  - pack_p1_final (F814W < 18.5 HST, Gaia DR4 PM, MUSE LOS, Gaia DR4 RVS, no LVM,
    unsharpened CSR star rows + *_star_err, native cov_*.npz from veldist.fitstat.pack_terms,
    mge_refit_sea.ecsv potential + mge_refit_seg_sea.ecsv bright tracer)

Usage:
  python p1_grid_driver.py <batch> [cores]
Batches:
  flat_g1          (20 models, Grid 1, flat-cored Plummer remnants)
  flat_g2          (12 models, Grid 2, matched independent-grid replicas)
  cmc_g1           ( 6 models, Grid 1, CMC cusp without BH + triaxial check)
  cmc_g2           ( 4 models, Grid 2, matched CMC replicas)
  hollow_g1        ( 2 models, Grid 1, hollow-CMC + 1.63e4 / 2.5e4 IMBH)
  flagship_moments ( 3 models, Grid 1, full 3D qgrid moments for r4_orbits / r12_holdout)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
PACK = W / "dr4std/pack_p1_final"
G3_CFG = W / "dr4std/grid_v3/config_draft.yaml"
ROOT = W / "dr4std/p1_grid_final"

GRID1 = {"nE": 33, "nI2": 23, "nI3": 20, "random_seed": 4243}
GRID2 = {"nE": 31, "nI2": 24, "nI3": 21, "random_seed": 4245}

ROUND0 = (0.4477, 0.998, 0.999)
TRIAX0 = (0.4477, 0.97537, 0.988)
CMC_M0 = 6.523120659834104
CMC_R0 = 1.4477069068614021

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

BATCHES: dict[str, dict] = {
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
    "q_sbh_probe": {
        "grid": GRID1,
        "sbh_mge": "mge_plummer_a92_unit1e5.ecsv",
        "qgrid_light_only": True,
        "models": [
            ("flat_bh300_q25_ml230", 3.0e4, 1.9761, 80.0 / 92.0, 2.30, (0.25, 0.998, 0.999)),
            ("flat_bh300_q30_ml230", 3.0e4, 1.9761, 80.0 / 92.0, 2.30, (0.30, 0.998, 0.999)),
            ("flat_bh300_q35_ml230", 3.0e4, 1.9761, 80.0 / 92.0, 2.30, (0.35, 0.998, 0.999)),
            ("flat_bh300_q38_ml230", 3.0e4, 1.9761, 80.0 / 92.0, 2.30, (0.38, 0.998, 0.999)),
            ("flat_bh300_q41_ml230", 3.0e4, 1.9761, 80.0 / 92.0, 2.30, (0.41, 0.998, 0.999)),
            ("flat_bh300_q35_a100_ml225", 3.0e4, 2.6600, 100.0 / 92.0, 2.25, (0.35, 0.998, 0.999)),
            ("flat_bh300_q35_a130_ml220", 3.0e4, 3.4000, 130.0 / 92.0, 2.20, (0.35, 0.998, 0.999)),
            ("flat_bh300_a130_ml220", 3.0e4, 3.4000, 130.0 / 92.0, 2.20, ROUND0),
        ],
    },
    "seg_ml_probe": {
        "grid": GRID1,
        "sbh_mge": "mge_plummer_a92_unit1e5.ecsv",
        "seg_mge": "mge_seg_limepy_d017.ecsv",
        "qgrid_light_only": True,
        "models": [
            ("seg_q35_a05_ml220", 3.0e4, 1.9761, 80.0 / 92.0, 2.20, (0.35, 0.998, 0.999), 0.5),
            ("seg_q35_a10_ml210", 3.0e4, 1.9761, 80.0 / 92.0, 2.10, (0.35, 0.998, 0.999), 1.0),
            ("seg_q35_a15_ml200", 3.0e4, 1.9761, 80.0 / 92.0, 2.00, (0.35, 0.998, 0.999), 1.5),
            ("seg_q45_a10_ml210", 3.0e4, 1.9761, 80.0 / 92.0, 2.10, ROUND0, 1.0),
            ("seg_q45_a15_ml200", 3.0e4, 1.9761, 80.0 / 92.0, 2.00, ROUND0, 1.5),
        ],
    },
    "seg_ml_probe_v2": {
        "grid": GRID1,
        "sbh_mge": "mge_plummer_a92_unit1e5.ecsv",
        "seg_mge": "mge_seg_limepy_d017.ecsv",
        "qgrid_light_only": True,
        "models": [
            ("seg_q38_a020_ml228", 3.0e4, 1.9761, 80.0 / 92.0, 2.28, (0.38, 0.998, 0.999), 0.20),
            ("seg_q38_a035_ml226", 3.0e4, 1.9761, 80.0 / 92.0, 2.26, (0.38, 0.998, 0.999), 0.35),
            ("seg_q38_a050_ml225", 3.0e4, 1.9761, 80.0 / 92.0, 2.25, (0.38, 0.998, 0.999), 0.50),
            ("seg_q38_a075_ml225", 3.0e4, 1.9761, 80.0 / 92.0, 2.25, (0.38, 0.998, 0.999), 0.75),
            ("seg_q45_a035_ml228", 3.0e4, 1.9761, 80.0 / 92.0, 2.28, ROUND0, 0.35),
        ],
    },
}

BOOK = {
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


def _write_config(bdir: Path, spec: dict, cores: int) -> Path:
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

    sbh = c["system_components"]["sbh"]
    sbh["mge_pot"] = spec["sbh_mge"]
    sbh["parameters"]["rscale"]["par_generator_settings"]["lo"] = -0.5
    sbh["parameters"]["rscale"]["par_generator_settings"]["hi"] = 2.0
    sbh["parameters"]["mscale"]["par_generator_settings"]["hi"] = 10.0
    stars["parameters"]["q"]["par_generator_settings"]["lo"] = 0.15
    c["system_parameters"]["ml"]["par_generator_settings"]["lo"] = 1.5
    if "seg_mge" in spec:
        c["system_components"]["seg"] = {
            "type": "MassSegregationMGE",
            "mge_pot": spec["seg_mge"],
            "include": True,
            "parameters": {
                "alpha": {
                    "par_generator_settings": {"lo": 0.0, "hi": 2.5, "step": 0.25, "minstep": 0.0},
                    "fixed": False,
                    "logarithmic": False,
                    "value": 1.0,
                    "LaTeX": r"\alpha_{\rm seg}",
                }
            },
        }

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
        msg = f"Unknown batch {batch!r}; valid: {sorted(BATCHES)}"
        raise SystemExit(msg)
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

    import dynamite as dyn

    spec = BATCHES[batch]
    bdir = ROOT / batch
    bdir.mkdir(parents=True, exist_ok=True)
    cfg_path = _write_config(bdir, spec, cores)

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
        if len(item) > 6:
            params["alpha-seg"] = float(item[6])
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
                "ml": float(r["ml"]),
                "q": float(r["q-stars"]),
                "p": float(r["p-stars"]),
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
            f"  [{idx:02d}] {rec['label']:24s} mbh={r['m-bh']:7.0f} ml={r['ml']:.2f} "
            f"kinchi2={r['kinchi2']:10.2f} chi2={r['chi2']:10.2f} cert={cert} gap={gap:.2e}",
            flush=True,
        )
    (bdir / "batch_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not all(s["all_done"] and s["certified"] and s["orblib_hash"] for s in summary):
        msg = f"{batch}: NOT ALL MODELS CERTIFIED/COMPLETE"
        raise SystemExit(msg)
    print(f"=== P1_GRID {batch} COMPLETE ({len(summary)}/{len(summary)} certified) ===", flush=True)


if __name__ == "__main__":
    run_batch(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 28)
