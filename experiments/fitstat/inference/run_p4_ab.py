#!/usr/bin/env python3
"""Stage and integrate P4 orbit-grid A/B variants (P4a: 36x22x19 [0.0, 3.65]; P4b: 30x25x20 [0.1, 3.65]).

Runs bench_00 (M_BH=100, alpha=0) and bench_01 (M_BH=20k, alpha=0) in isolated
$W/dr4std/ab_proto/<tag>/ directories using $W/dynamite-v2.
Never touches $W/dynamite-turbo, $W/dr4std/grid/, or $W/dr4std/grid_v2/.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
sys.path.insert(0, str(W / "dynamite-v2"))

import dynamite as dyn  # noqa: E402

BASE_CFG = W / "dr4std/grid/config_turbo_v3.yaml"
BASE_INPUT = W / "dr4std/grid/input/NGC5139_dr4grid_xeast"
SEG_MGE_SRC = W / "dr4std/option_b_ml/mge_seg_limepy_d017.ecsv"
GOOLD26_SRC = W / "dr4std/inference/fast_stars_goold26.ecsv"

PARETO_WEIGHTS = {"veldist": 8.0, "hst_pm": 1.0, "lvm": 8.0, "gaia_pm": 4.0, "rvs": 8.0}

PRESETS = {
    "p4_a": {"nE": 36, "nI2": 22, "nI3": 19, "logrmin": 0.0, "logrmax": 3.65, "dithering": 3},
    "p4_b": {"nE": 30, "nI2": 25, "nI3": 20, "logrmin": 0.1, "logrmax": 3.65, "dithering": 3},
}

MODELS = [
    {
        "m-bh": 100.0,
        "alpha-seg": 0.0,
        "ml": 2.915,
        "mscale-sbh": 1.0,
        "rscale-sbh": 1.0,
        "q-stars": 0.4723,
        "p-stars": 0.9612,
        "u-stars": 0.9997,
    },
    {
        "m-bh": 20000.0,
        "alpha-seg": 0.0,
        "ml": 2.915,
        "mscale-sbh": 1.0,
        "rscale-sbh": 1.0,
        "q-stars": 0.4723,
        "p-stars": 0.9612,
        "u-stars": 0.9997,
    },
]


def stage_input(dst_input: Path) -> None:
    dst_input.mkdir(parents=True, exist_ok=True)
    for item in BASE_INPUT.iterdir():
        dst = dst_input / item.name
        if not dst.exists() and not dst.is_symlink():
            os.symlink(item, dst)
    shutil.copy2(SEG_MGE_SRC, dst_input / SEG_MGE_SRC.name)


def build_config(work_dir: Path, preset: dict, total_cores: int) -> Path:
    cfg = yaml.safe_load(BASE_CFG.read_text())
    cfg["system_components"]["bh"]["parameters"]["m"]["par_generator_settings"]["lo"] = 2.0
    cfg["system_components"]["bh"]["parameters"]["m"]["par_generator_settings"]["hi"] = 5.0
    cfg["system_components"]["sbh"]["parameters"]["mscale"]["par_generator_settings"]["lo"] = -0.60206
    cfg["system_components"]["sbh"]["parameters"]["mscale"]["par_generator_settings"]["hi"] = 0.30103
    cfg["system_components"]["sbh"]["parameters"]["rscale"]["par_generator_settings"]["lo"] = -0.07058
    cfg["system_components"]["sbh"]["parameters"]["rscale"]["par_generator_settings"]["hi"] = 0.30103
    cfg["system_components"]["seg"] = {
        "type": "MassSegregationMGE",
        "mge_pot": SEG_MGE_SRC.name,
        "include": True,
        "parameters": {
            "alpha": {
                "par_generator_settings": {"lo": 0.0, "hi": 2.0, "step": 0.25, "minstep": 0.05},
                "fixed": False,
                "value": 0.0,
                "logarithmic": False,
                "LaTeX": r"$\alpha_{\mathrm{seg}}$",
            }
        },
    }
    cfg["system_parameters"]["ml"]["par_generator_settings"]["lo"] = 2.1
    cfg["system_parameters"]["ml"]["par_generator_settings"]["hi"] = 3.4

    orb = cfg["orblib_settings"]
    orb.update(preset)
    orb["quad_nr"] = 40
    orb["quad_nth"] = 8
    orb["quad_nph"] = 8

    # Keep exact baseline solver settings (except fast admm_rho=0.3, tol=1e-7) so P4 isolates orbit grid!
    ws = cfg["weight_solver_settings"]
    ws.pop("ridge_lambda", None)
    ws["ridge_mode"] = "uniform_w"
    ws["ridge_mu"] = 100000.0
    ws["ridge_mu_cap"] = 10.0
    ws["intrinsic_mass_mode"] = "shell_plus_outer_polar"
    ws["intrinsic_core_r_arcsec"] = 15.0
    ws["intrinsic_shell_rel_err"] = 0.004
    ws["intrinsic_polar_floor_rel"] = 0.02
    ws["intrinsic_small_shell_thresh"] = 1.0e-6
    ws["intrinsic_small_shell_rel_err"] = 0.02
    ws["admm_tol"] = 1.0e-7
    ws["admm_alpha"] = 1.8
    ws["admm_rho"] = 0.3
    ws["admm_max_iters"] = 4000
    ws["dataset_weights"] = dict(PARETO_WEIGHTS)

    cfg["parameter_space_settings"]["generator_type"] = "SpecificModels"
    ef_args = cfg["parameter_space_settings"]["generator_settings"]["escape_feasibility"]["args"]
    if GOOLD26_SRC.exists():
        ef_args["fast_stars"] = str(GOOLD26_SRC)

    inp_dir = work_dir / "input"
    out_dir = work_dir / "NGC5139_output"
    stage_input(inp_dir)
    cfg["io_settings"]["input_directory"] = str(inp_dir) + "/"
    cfg["io_settings"]["output_directory"] = str(out_dir) + "/"
    cfg["legacy_settings"]["directory"] = str(W / "dynamite-v2/legacy_fortran")

    mp = cfg["multiprocessing_settings"]
    mp["total_cores"] = int(total_cores)
    mp["ncpus"] = 2
    mp["orblib_workers"] = int(total_cores)
    mp["orblib_mkl_threads"] = min(16, max(4, int(total_cores) // 2))
    mp["ncpus_weights"] = 2
    mp["keep_uncompressed_orblib"] = False

    cfg_path = work_dir / "config_p4.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS.keys()), required=True)
    p.add_argument("--total-cores", type=int, default=32)
    args = p.parse_args()

    work_dir = W / "dr4std/ab_proto" / args.preset
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = build_config(work_dir, PRESETS[args.preset], args.total_cores)
    print(f"[P4] Staged {args.preset} ({PRESETS[args.preset]}) at {cfg_path}")

    t0 = time.perf_counter()
    c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True, reset_existing_output=False)

    tbl = c.all_models.table
    if len(tbl) == 0:
        for k, spec in enumerate(MODELS):
            ps = c.parspace.get_parset()
            rd = {col: float(ps[col]) for col in ps.colnames}
            for key, val in spec.items():
                if key in rd:
                    rd[key] = float(val)
            ml_val = float(rd["ml"])
            dir_str = f"orblib_000_{k:03d}/ml{ml_val:05.2f}/"
            row_vals = []
            for colname in tbl.colnames:
                if colname in rd:
                    row_vals.append(rd[colname])
                elif colname == "which_iter":
                    row_vals.append(0)
                elif colname == "directory":
                    row_vals.append(dir_str)
                elif colname == "time_modified":
                    row_vals.append(str(np.datetime64("now", "s")))
                elif colname in ("orblib_done", "weights_done", "all_done"):
                    row_vals.append(False)
                else:
                    row_vals.append(tbl.columns[colname].dtype.type(None))
            tbl.add_row(row_vals)
        c.all_models.save()
        print(f"[P4] Seeded {len(MODELS)} models into all_models.ecsv", flush=True)

    class _NoOpGen:
        status = {"stop": False}

        def generate(self, current_models=None):
            return

    mi = dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOpGen(), do_dummy_run=False)
    mi.run_iteration()
    print(f"[P4] {args.preset} COMPLETE in {(time.perf_counter() - t0)/60.0:.2f} min")


if __name__ == "__main__":
    main()
