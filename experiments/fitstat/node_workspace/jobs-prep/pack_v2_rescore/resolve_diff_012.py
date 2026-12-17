#!/usr/bin/env python3
"""Re-solve best model 012_002 on Data Pack v2 and diff per-dataset chi2 vs old pack.

Implements doc 16 checklist item 7 ("Re-solve and diff"):
  - Uses dr4std/grid/config_turbo_v3.yaml verbatim except:
    * io_settings.input_directory -> --pack-dir
    * io_settings.output_directory -> --out-dir/NGC5139_output/
    * removes lvm kinematic block unless --include-lvm is passed
    * caps multiprocessing to --cores (default 16)
  - Runs the single best geometry orblib_012_002/ml02.91/ at seed 4242.
  - Evaluates exact per-dataset chi2 breakdown and diffs against
    $W/dr4std/diagnostics/best_012_002_fitstats.json (old pack: kinchi2 = 553,257.75).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
GRID = W / "dr4std" / "grid"
GRID_TABLE = GRID / "NGC5139_output" / "all_models.ecsv"
OLD_FITSTATS = W / "dr4std" / "diagnostics" / "best_012_002_fitstats.json"


class _NoOpGen:
    status = {"stop": False}

    def generate(self, current_models=None):
        return


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Re-solve 012_002 on Data Pack v2 and diff per-dataset chi2.")
    ap.add_argument("--pack-dir", type=Path, required=True, help="Data Pack v2 directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Isolated output directory")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--cores", type=int, default=16)
    ap.add_argument("--include-lvm", action="store_true")
    ap.add_argument("--baseline-json", type=Path, default=None, help="Optional prior resolve_diff JSON for incremental diff")
    ap.add_argument("--score-only", action="store_true", help="Score an already-solved --out-dir without re-running orblib/NNLS")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dyn = args.out_dir / "NGC5139_output"
    cfg_path = args.out_dir / "config_pack_v2.yaml"
    if not args.score_only:
        if (out_dyn / "all_models.ecsv").exists() and not args.dry_run:
            sys.exit(f"Refusing: {out_dyn / 'all_models.ecsv'} exists (pick a new --out-dir or pass --score-only)")
        args.out_dir.mkdir(parents=True, exist_ok=True)

        with open(GRID / "config_turbo_v3.yaml") as f:
            cfg = yaml.safe_load(f)

        cfg["orblib_settings"]["random_seed"] = int(args.seed)
        cfg["io_settings"]["input_directory"] = str(args.pack_dir.resolve()) + "/"
        cfg["io_settings"]["output_directory"] = str(out_dyn.resolve()) + "/"
        # Drop dead escape_feasibility block per doc 20
        cfg.get("parameter_space_settings", {}).get("generator_settings", {}).pop("escape_feasibility", None)
        # Remove LVM block if LVM was dropped from pack v2
        kins = cfg["system_components"]["stars"]["kinematics"]
        if not args.include_lvm and "lvm" in kins:
            del kins["lvm"]
        # Respect node core cap
        mp = cfg["multiprocessing_settings"]
        mp["total_cores"] = int(args.cores)
        mp["ncpus"] = 1
        mp["orblib_workers"] = int(args.cores)
        mp["orblib_mkl_threads"] = min(int(args.cores), 8)
        mp["ncpus_weights"] = 1
        mp["parallel_start_grid"] = False

        with open(cfg_path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        src = Table.read(GRID_TABLE)
        rel = "orblib_012_002/ml02.91/"
        m = np.where(src["directory"] == rel)[0]
        if len(m) != 1:
            sys.exit(f"Could not find unique {rel} in {GRID_TABLE}")
        row_src = src[m[0]]
        print(
            f"Prepared pack_v2 resolve_diff: pack={args.pack_dir}, out={args.out_dir}, "
            f"seed={args.seed}, cores={args.cores}, include_lvm={args.include_lvm}",
            flush=True,
        )
        if args.dry_run:
            return
    else:
        if not cfg_path.is_file() or not (out_dyn / "all_models.ecsv").is_file():
            sys.exit(f"--score-only requires existing {cfg_path} and {out_dyn / 'all_models.ecsv'}")

    sys.path.insert(0, str(W / "dynamite-turbo"))
    import dynamite as dyn
    from dynamite import weight_solvers as ws_mod

    os.chdir(args.out_dir)
    elapsed = 0.0
    if not args.score_only:
        c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True, reset_existing_output=False)
        pnames = [p.name for p in c.parspace]
        row = {p: float(row_src[p]) for p in pnames}
        row.update(
            {
                "which_iter": 0,
                "orblib_done": False,
                "weights_done": False,
                "all_done": False,
                "chi2": np.nan,
                "kinchi2": np.nan,
                "kinmapchi2": np.nan,
                "directory": "",
                "time_modified": "",
            }
        )
        c.all_models.table.add_row(row)
        c.all_models.save()

        t0 = time.perf_counter()
        dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOpGen(), do_dummy_run=False).run_iteration()
        elapsed = time.perf_counter() - t0

    # Reload completed all_models.ecsv cleanly
    c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=False, reset_existing_output=False)
    tbl_new = Table.read(out_dyn / "all_models.ecsv")
    r_new = tbl_new[0]
    print(
        f"Solved (elapsed={elapsed:.1f}s): kinchi2={float(r_new['kinchi2']):.2f}, chi2={float(r_new['chi2']):.2f}",
        flush=True,
    )

    # Exact per-dataset chi2 breakdown on the solved weights
    mod = c.all_models.get_model_from_row(0)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=mod.directory_noml, parset=mod.parset)
    ws = ws_mod.NNLS(config=c, model=mod)
    w_tbl = Table.read(out_dyn / "models" / str(r_new["directory"]).strip() / "orbit_weights.ecsv")
    w = np.asarray(w_tbl["weights"], dtype=np.float64)
    gp = ws.construct_gram_and_rhs_blockwise(orblib, rhs_only=True, chi2_w=w)
    chi2_by_tag = {str(k): float(v) for k, v in (gp.chi2_by_tag or {}).items()}
    stars = c.system.get_unique_triaxial_visible_component()
    set_names = [k.name for k in stars.kinematic_data]
    new_by_name = {name: float(chi2_by_tag.get(f"set{i}/", np.nan)) for i, name in enumerate(set_names)}
    new_by_name["intrinsic"] = float(chi2_by_tag.get("intrinsic/", np.nan))

    old = json.loads(OLD_FITSTATS.read_text()) if OLD_FITSTATS.exists() else {}
    old_tags = old.get("chi2_by_tag", {})
    old_order = ["veldist", "hst_pm", "lvm", "gaia_pm", "rvs"]
    old_by_name = {name: float(old_tags.get(f"set{i}/", np.nan)) for i, name in enumerate(old_order)}
    old_by_name["intrinsic"] = float(old_tags.get("intrinsic/", np.nan))
    delta_vs_old_by_name = {
        k: (new_by_name[k] - old_by_name[k]) if (k in new_by_name and k in old_by_name) else np.nan
        for k in sorted(set(new_by_name) | set(old_by_name))
    }

    diff = {
        "elapsed_s": elapsed,
        "pack_dir": str(args.pack_dir),
        "new_kinchi2": float(r_new["kinchi2"]),
        "new_chi2": float(r_new["chi2"]),
        "old_kinchi2": float(old.get("table_kinchi2", np.nan)),
        "old_chi2": float(old.get("table_chi2", np.nan)),
        "delta_vs_old_kinchi2": float(r_new["kinchi2"]) - float(old.get("table_kinchi2", np.nan)),
        "delta_vs_old_chi2": float(r_new["chi2"]) - float(old.get("table_chi2", np.nan)),
        "new_set_order": set_names,
        "new_chi2_by_tag": chi2_by_tag,
        "old_chi2_by_tag": old_tags,
        "new_chi2_by_name": new_by_name,
        "old_chi2_by_name": old_by_name,
        "delta_vs_old_by_name": delta_vs_old_by_name,
    }
    if args.baseline_json is not None and args.baseline_json.exists():
        base = json.loads(args.baseline_json.read_text())
        base_by_name = base.get("new_chi2_by_name", {})
        diff["baseline_json"] = str(args.baseline_json)
        diff["baseline_kinchi2"] = float(base.get("new_kinchi2", np.nan))
        diff["baseline_chi2"] = float(base.get("new_chi2", np.nan))
        diff["baseline_chi2_by_name"] = base_by_name
        diff["delta_vs_baseline_kinchi2"] = float(r_new["kinchi2"]) - float(base.get("new_kinchi2", np.nan))
        diff["delta_vs_baseline_chi2"] = float(r_new["chi2"]) - float(base.get("new_chi2", np.nan))
        diff["delta_vs_baseline_by_name"] = {
            k: float(new_by_name[k]) - float(base_by_name.get(k, np.nan))
            for k in new_by_name
        }
    out_json = args.out_dir / "resolve_diff_012.json"
    out_json.write_text(json.dumps(diff, indent=2))
    print(f"WROTE {out_json}", flush=True)
    print(json.dumps(diff, indent=2), flush=True)


if __name__ == "__main__":
    main()
