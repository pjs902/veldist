#!/usr/bin/env python3
"""Launch and manage the self-consistent p1_7set_v2 Schwarzschild grid on pack_p1_7set_v2.

Runs Wave 1 batches (flat_g1, flat_g2, flat_gp_sobol, cmc_g1, cmc_g2, cored_cmc_g1) on the
core-rounded 2D MGE (mge_pot_2d_v2.ecsv, q_min = 0.80301, i_min = 36.58 deg), Gaia DR4 bulk PM,
exact x-East Power-Diagram polygons, unified h0_expansion_model_v2.npz, and precomputed
mass_aper_v2.ecsv.

Usage:
  python run_p1_7set_v2_grid.py run <batch> <cores>
  python run_p1_7set_v2_grid.py status
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from astropy.table import Table

W = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
P1V2 = W / "dr4std/p1_v2"
PACK_V2 = P1V2 / "pack_p1_7set_v2"
GRID_V1 = W / "dr4std/p1_grid_7set"
GRID_V2 = P1V2 / "grid_7set_v2"
H0_CFG = P1V2 / "h0_flagship_run/config.yaml"

Q_MIN_OLD = 0.76621
BATCH_SPECS: dict[str, dict[str, Any]] = {
    "flat_g1": {"src": "flat_g1", "grid": 1, "sbh_mge": "mge_plummer_a92_unit1e5.ecsv", "light_only": True},
    "flat_g2": {"src": "flat_g2", "grid": 2, "sbh_mge": "mge_plummer_a92_unit1e5.ecsv", "light_only": True},
    "flat_gp_sobol": {"src": "flat_gp_sobol", "grid": 1, "sbh_mge": "mge_plummer_a92_unit1e5.ecsv", "light_only": True},
    "flat_gp_basin_a": {"src": "flat_gp_basin_a", "grid": 1, "sbh_mge": "mge_plummer_a92_unit1e5.ecsv", "light_only": True},
    "flat_gp_basin_b": {"src": "flat_gp_basin_b", "grid": 1, "sbh_mge": "mge_plummer_a92_unit1e5.ecsv", "light_only": True},
    "flat_gp_infill": {"src": None, "grid": 1, "sbh_mge": "mge_plummer_a92_unit1e5.ecsv", "light_only": True},
    "cmc_g1": {"src": "cmc_g1", "grid": 1, "sbh_mge": "mge_sbh_cmc5e3.ecsv", "light_only": True},
    "cmc_g2": {"src": "cmc_g2", "grid": 2, "sbh_mge": "mge_sbh_cmc5e3.ecsv", "light_only": True},
    "cored_cmc_g1": {"src": "hollow_g1", "grid": 1, "sbh_mge": "mge_cmc_no_centre.ecsv", "light_only": True},
    "ref_flat_3d": {"src": "flagship_flat", "grid": 1, "sbh_mge": "mge_plummer_a92_unit1e5.ecsv", "light_only": False},
    "ref_cmc_3d": {"src": "flagship_cmc", "grid": 1, "sbh_mge": "mge_sbh_cmc5e3.ecsv", "light_only": False},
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

    def generate(self, current_models=None) -> None:
        return


def _setup_env(cores: int) -> None:
    nt = str(max(1, int(cores)))
    for k, v in {
        "W": str(W),
        "OMP_PROC_BIND": "false",
        "GOMP_SPINCOUNT": "0",
        "OMP_WAIT_POLICY": "PASSIVE",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": nt,
        "DYNAMITE_PM_FLOAT32": "1",
        "MKL_ENABLE_INSTRUCTIONS": "AVX512_E4",
        "MKL_THREADING_LAYER": "GNU",
    }.items():
        os.environ[k] = v
    imbh_dir = W / "veldist/experiments/fitstat/imbh_diag"
    extras = [W / "dynamite-prod", W / "dynamite_analysis-prod", W / "veldist/src", imbh_dir]
    if imbh_dir.is_dir():
        extras.extend(sorted(p for p in imbh_dir.iterdir() if p.is_dir()))
    for p in extras:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def remap_q_stars(q_old: float, q_min_new: float) -> float:
    """Map legacy q_stars (q_min=0.76621) to new mge_pot_2d_v2 q_stars preserving inclination i."""
    cos2_i = (Q_MIN_OLD**2 - q_old**2) / max(1.0 - q_old**2, 1e-9)
    inc_deg = float(np.degrees(np.arccos(np.sqrt(np.clip(cos2_i, 0.0, 1.0)))))
    inc_clamped = float(np.clip(inc_deg, 38.0, 58.0))
    c2 = float(np.cos(np.radians(inc_clamped)) ** 2)
    q_new = float(np.sqrt(max((q_min_new**2 - c2) / (1.0 - c2), 0.05)))
    return round(q_new, 6)


def run_batch(batch: str, cores: int) -> None:
    if batch not in BATCH_SPECS:
        msg = f"Unknown batch {batch}; choose from {list(BATCH_SPECS)}"
        raise SystemExit(msg)
    _setup_env(cores)
    import dynamite as dyn

    spec = BATCH_SPECS[batch]
    bdir = GRID_V2 / batch
    out_dir = bdir / "NGC5139_output"
    bdir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy precomputed mass_aper_v2.ecsv so triaxmassbin is skipped cleanly!
    mass_dst = out_dir / "mass_aper.ecsv"
    if not mass_dst.exists():
        shutil.copy2(PACK_V2 / "mass_aper_v2.ecsv", mass_dst)

    m_pot = Table.read(PACK_V2 / "mge_pot_2d_v2.ecsv")
    q_min_new = float(np.min(m_pot["q"]))

    # Load source parameter table (from p1_grid_7set or infill_rows.json)
    src_name = spec["src"]
    infill_json = bdir / "infill_rows.json"
    rows_out: list[dict[str, Any]] = []
    if src_name is not None:
        src_tbl = Table.read(GRID_V1 / src_name / "NGC5139_output/all_models.ecsv")
        src_rows_f = GRID_V1 / src_name / "rows.json"
        src_recs = json.loads(src_rows_f.read_text()) if src_rows_f.exists() else []
        n_mods = len(src_tbl)
    else:
        src_tbl = None
        src_recs = json.loads(infill_json.read_text())
        n_mods = len(src_recs)

    cfg = yaml.safe_load(H0_CFG.read_text())
    cfg["io_settings"]["input_directory"] = str(PACK_V2) + "/"
    cfg["io_settings"]["output_directory"] = str(out_dir) + "/"
    cfg["system_components"]["stars"]["mge_pot"] = "mge_pot_2d_v2.ecsv"
    cfg["system_components"]["stars"]["mge_lum"] = "mge_lum_2d_v2.ecsv"
    cfg["system_components"]["sbh"]["mge_pot"] = spec["sbh_mge"]

    # Unlock parameter ranges cleanly so all pre-seeded rows validate
    cfg["system_components"]["stars"]["parameters"]["q"]["par_generator_settings"] = {"lo": 0.15, "hi": 0.78, "step": 0.04}
    cfg["system_components"]["stars"]["parameters"]["q"]["value"] = 0.56
    for comp in cfg["system_components"].values():
        for p in comp.get("parameters", {}).values():
            p["fixed"] = False
    for p in cfg["system_parameters"].values():
        p["fixed"] = False
    cfg["system_components"]["bh"]["parameters"]["a"]["fixed"] = True
    cfg["system_components"]["dh"]["parameters"]["c"]["fixed"] = True
    cfg["system_components"]["dh"]["parameters"]["f"]["fixed"] = True
    cfg["system_components"]["stars"]["parameters"]["u"]["fixed"] = True
    if "a" in cfg["system_components"].get("vesc", {}).get("parameters", {}):
        cfg["system_components"]["vesc"]["parameters"]["a"]["fixed"] = True

    if spec["grid"] == 2:
        cfg["orblib_settings"]["nE"] = 31
        cfg["orblib_settings"]["nI2"] = 24
        cfg["orblib_settings"]["nI3"] = 21
        cfg["orblib_settings"]["random_seed"] = 4245
    else:
        cfg["orblib_settings"]["nE"] = 33
        cfg["orblib_settings"]["nI2"] = 23
        cfg["orblib_settings"]["nI3"] = 20
        cfg["orblib_settings"]["random_seed"] = 4243

    cfg["parameter_space_settings"]["stopping_criteria"]["n_max_mods"] = n_mods
    cfg["parameter_space_settings"]["stopping_criteria"]["n_max_iter"] = 1
    cfg["multiprocessing_settings"]["total_cores"] = int(cores)
    cfg["multiprocessing_settings"]["orblib_workers"] = int(cores)
    cfg["multiprocessing_settings"]["orblib_mkl_threads"] = min(16, int(cores))
    cfg["multiprocessing_settings"]["ncpus"] = 1
    cfg["multiprocessing_settings"]["ncpus_weights"] = 1
    cfg["multiprocessing_settings"]["qgrid_light_only"] = bool(spec.get("light_only", True))

    cfg_path = bdir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    t0 = time.perf_counter()
    c = dyn.config_reader.Configuration(
        str(cfg_path), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    tbl = c.all_models.table
    if len(tbl) == 0:
        for i in range(n_mods):
            if src_tbl is not None:
                q_new = remap_q_stars(float(src_tbl["q-stars"][i]), q_min_new)
                row = {col: src_tbl[col][i] for col in tbl.colnames if col in src_tbl.colnames}
                row["q-stars"] = q_new
                lbl = src_recs[i]["label"] if i < len(src_recs) else f"{batch}_{i:02d}"
            else:
                rec = src_recs[i]
                row = {col: rec["params"][col] for col in tbl.colnames if col in rec["params"]}
                lbl = rec["label"]
            rows_out.append({"label": lbl, "params": {k: float(v) for k, v in row.items() if isinstance(v, (int, float, np.number))}})
            row.update(BOOK)
            tbl.add_row(row)
        c.all_models.save()
        (bdir / "rows.json").write_text(json.dumps(rows_out, indent=1) + "\n")
        print(f"[{batch}] Seeded {n_mods} models (q_min={q_min_new:.5f}, light_only={spec.get('light_only', True)})", flush=True)
    else:
        done = int(np.sum(np.asarray(tbl["all_done"], bool)))
        print(f"[{batch}] Resuming: {done}/{len(tbl)} models already done", flush=True)

    if not bool(np.all(np.asarray(c.all_models.table["all_done"], bool))):
        dyn.model_iterator.PooledModelIterator(
            config=c, par_generator=_NoOpGen(), do_dummy_run=False
        ).run_iteration()

    final_tbl = Table.read(out_dir / "all_models.ecsv")
    done = int(np.sum(np.asarray(final_tbl["all_done"], bool)))
    kmin = float(np.nanmin(np.asarray(final_tbl["kinchi2"], float)))
    print(
        f"[{batch}] COMPLETE: {done}/{len(final_tbl)} done, min kinchi2={kmin:.2f} in {(time.perf_counter() - t0) / 60.0:.1f} min",
        flush=True,
    )


def print_status() -> None:
    print(f"=== p1_7set_v2 grid status ({GRID_V2}) ===")
    for batch in BATCH_SPECS:
        f = GRID_V2 / batch / "NGC5139_output/all_models.ecsv"
        if not f.exists():
            print(f"  {batch:14s}: not started")
            continue
        t = Table.read(f)
        done = int(np.sum(np.asarray(t["all_done"], bool)))
        vals = np.asarray(t["kinchi2"], float)
        kmin = float(np.nanmin(vals)) if np.any(np.isfinite(vals)) else float("nan")
        print(f"  {batch:14s}: {done:2d}/{len(t):2d} done | min kinchi2 = {kmin:.2f}")


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "run":
        run_batch(sys.argv[2], int(sys.argv[3]))
    elif cmd == "status":
        print_status()
    else:
        msg = f"Unknown command: {cmd}"
        raise SystemExit(msg)


if __name__ == "__main__":
    main()
