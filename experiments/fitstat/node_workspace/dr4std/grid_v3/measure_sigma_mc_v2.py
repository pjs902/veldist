#!/usr/bin/env python3
"""Measure 3-seed orbit-library noise sigma_mc on the exact locked Grid v3 stack.

Evaluates 3 independent orbit-library realisations (orblib_settings.random_seed in
{42, 4242, 1337} + tiny ml*(1 + eps) IC-phase jitter eps in {0, +1e-6, -1e-6}) at the
G1_012_002 (M_BH = 16.5k, alpha_seg = 0, ml = 2.72) basin anchor using config_draft.yaml:
  - $W/dynamite-prod (>= 670f2d4: forkserver + adelie OpenMP guard + exact mf_wseqp)
  - $W/dr4std/pack_v2_gg_floor (4 datasets, gg_core + multinomial_floor=True, NO LVM)
  - DPRKN8, fix1b (shell_plus_outer_polar), mf_wseqp (tol=1e-10), pearson_kl_mrad (lambda=0.50)
  - reuse_orblib_across_ml=false, DYNAMITE_PM_FLOAT32=1, OMP_PROC_BIND=false

Also serves as a live 3-model end-to-end smoke test of forkserver + MF-WSEQP certification
before launching the 252-model Grid v3 campaign.

Usage (via measure_sigma_mc_v2.sh / $W/launch.sh):
  ENV_mkl/bin/python -u measure_sigma_mc_v2.py --run-one --seed 42 --perturb 0.0 --cores 21
  ENV_mkl/bin/python -u measure_sigma_mc_v2.py --summarize
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
DEFAULT_CFG = W / "dr4std/grid_v3/config_draft.yaml"
DEFAULT_OUT_ROOT = W / "dr4std/grid_v3/sigma_mc_v2"
DEFAULT_GRID_TABLE = W / "dr4std/grid/NGC5139_output/all_models.ecsv"
ANCHOR_DIR = "orblib_012_002/ml02.91/"
ANCHOR_ML = 2.72
DEFAULT_SEEDS = (42, 4242, 1337)
DEFAULT_PERTURBS = (0.0, 1.0e-6, -1.0e-6)
FREE_AND_FIXED = ("m-bh", "a-bh", "mscale-sbh", "rscale-sbh", "c-dh", "f-dh", "q-stars", "p-stars", "u-stars", "a-vesc")


class _NoOpGen:
    status = {"stop": False}

    def generate(self, current_models=None):
        return


def load_g1_anchor(grid_table: Path) -> dict[str, float]:
    t = Table.read(grid_table)
    idx = np.where(np.asarray(t["directory"], dtype=str) == ANCHOR_DIR)[0]
    if len(idx) != 1:
        sys.exit(f"Expected 1 match for {ANCHOR_DIR} in {grid_table}, found {len(idx)}")
    row = t[int(idx[0])]
    return {c: float(row[c]) for c in FREE_AND_FIXED if c in t.colnames}


def run_one(args: argparse.Namespace) -> None:
    if os.environ.get("DYNAMITE_PM_FLOAT32") != "1":
        sys.exit("Refusing --run-one: DYNAMITE_PM_FLOAT32=1 must be set.")
    if os.environ.get("OMP_PROC_BIND", "").lower() != "false":
        sys.exit("Refusing --run-one: OMP_PROC_BIND=false must be set (prevents adelie Core-0 pinning).")

    seed_dir = args.out_root / f"seed_{args.seed}"
    out_dyn = seed_dir / "NGC5139_output"
    if (out_dyn / "all_models.ecsv").exists() or (out_dyn / "models").is_dir():
        sys.exit(f"Refusing: {out_dyn} already exists (remove stale output before re-running).")
    seed_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(args.config.read_text())
    cfg["orblib_settings"]["random_seed"] = int(args.seed)
    cfg["io_settings"]["output_directory"] = str(out_dyn) + "/"
    cfg["multiprocessing_settings"]["total_cores"] = int(args.cores)
    cfg["multiprocessing_settings"]["orblib_workers"] = int(args.cores)
    cfg["multiprocessing_settings"]["ncpus_weights"] = 1
    cfg["parameter_space_settings"]["reuse_orblib_across_ml"] = False
    cfg_path = seed_dir / "config_sigma_mc.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    anchor = load_g1_anchor(args.grid_table)
    ml_val = float(args.ml) * (1.0 + float(args.perturb))

    for p in (str(W / "dynamite_analysis-prod"), str(W / "dynamite-prod")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["OMP_PROC_BIND"] = "false"
    os.environ["GOMP_SPINCOUNT"] = "0"
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    os.environ["OMP_NUM_THREADS"] = "1"
    import dynamite as dyn  # noqa: PLC0415

    os.environ["OMP_PROC_BIND"] = "false"
    os.environ["GOMP_SPINCOUNT"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"

    os.chdir(seed_dir)
    c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True, reset_existing_output=False)
    pnames = [p.name for p in c.parspace]
    row = {p: anchor[p] if p in anchor else float(c.parspace.get_parameter_from_name(p).par_value) for p in pnames}
    row["ml"] = ml_val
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
    wall_min = (time.perf_counter() - t0) / 60.0
    tbl = Table.read(out_dyn / "all_models.ecsv")
    r0 = tbl[0]
    print(
        f"=== DONE seed={args.seed} perturb={args.perturb:+.1e} ml={ml_val:.8f} "
        f"kinchi2={float(r0['kinchi2']):.4f} chi2={float(r0['chi2']):.4f} "
        f"all_done={bool(r0['all_done'])} wall={wall_min:.1f}m ===",
        flush=True,
    )


def summarize(args: argparse.Namespace) -> None:
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rows = []
    for s in seeds:
        out_dyn = args.out_root / f"seed_{s}/NGC5139_output"
        ecsv = out_dyn / "all_models.ecsv"
        if not ecsv.is_file():
            sys.exit(f"Missing {ecsv}")
        r = Table.read(ecsv)[0]
        w_path = out_dyn / "models" / str(r["directory"]) / "orbit_weights.ecsv"
        meta = Table.read(w_path, format="ascii.ecsv").meta if w_path.is_file() else {}
        rows.append(
            {
                "seed": s,
                "ml": float(r["ml"]),
                "all_done": bool(r["all_done"]),
                "kinchi2": float(r["kinchi2"]),
                "chi2": float(r["chi2"]),
                "certified": bool(meta.get("certified", False)),
                "polish_gap": float(meta.get("polish_gap", np.nan)),
                "rounds": int(meta.get("rounds", -1)),
                "nnz": int(meta.get("nnz", -1)),
                "solve_s": float(meta.get("solve_s", np.nan)),
            }
        )

    kins = np.array([x["kinchi2"] for x in rows], dtype=float)
    n_cert = sum(1 for x in rows if x["certified"])
    sigma_mc = float(np.std(kins, ddof=1)) if len(kins) > 1 else float("nan")
    mean_kin = float(np.mean(kins))
    summary = {
        "anchor": "G1_012_002 (alpha_seg=0, ml=2.72)",
        "config": str(args.config),
        "n_seeds": len(rows),
        "n_certified": n_cert,
        "mean_kinchi2": mean_kin,
        "sigma_mc_ddof1": sigma_mc,
        "span_kinchi2": float(np.max(kins) - np.min(kins)),
        "seeds": rows,
        "recommended_grid_v3_arg": f"--sigma-mc {max(sigma_mc, 1.0):.2f}",
    }
    out_json = args.out_root / "sigma_mc_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")

    print("=== Grid v3 3-Seed sigma_mc Measurement (pack_v2_gg_floor, kl_lambda=0.50) ===")
    for x in rows:
        print(
            f"  seed={x['seed']:4d} ml={x['ml']:.7f} kinchi2={x['kinchi2']:10.3f} "
            f"chi2={x['chi2']:10.3f} certified={str(x['certified']):5s} "
            f"gap={x['polish_gap']:.2e} rounds={x['rounds']:2d} nnz={x['nnz']:4d}"
        )
    print(f"  mean(kinchi2) = {mean_kin:.3f} | span = {summary['span_kinchi2']:.3f} | sigma_mc (ddof=1) = {sigma_mc:.3f}")
    print(f"  certified = {n_cert}/{len(rows)} | wrote {out_json}")
    print(f"  Next: $W/launch.sh grid_v3_n12 \"bash $W/dr4std/grid_v3/run_grid_v3.sh {summary['recommended_grid_v3_arg']}\"")
    if n_cert != len(rows):
        sys.exit(f"WARNING: only {n_cert}/{len(rows)} solves certified!")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="3-seed sigma_mc measurement & forkserver smoke test on locked Grid v3 stack.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-one", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--grid-table", type=Path, default=DEFAULT_GRID_TABLE)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--ml", type=float, default=ANCHOR_ML)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--perturb", type=float, default=0.0)
    ap.add_argument("--cores", type=int, default=21)
    ap.add_argument("--seeds", default="42,4242,1337")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_one:
        run_one(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
