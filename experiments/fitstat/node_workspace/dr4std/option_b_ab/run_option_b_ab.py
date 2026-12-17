#!/usr/bin/env python3
"""Option-B mass-segregation A/B test (A4 gate for Grid v3 7-D vs 8-D).

Tests alpha_seg in {0.0, 0.5, 1.0} x 3 ml values (18 models total) at two anchor geometries:
  G1 (grid best):      orblib_012_002/ml02.91/  (M_BH = 16.5k, mscale = 1.97, rscale = 0.55)
  G2 (low-M_BH best):  orblib_100_006/ml02.91/  (M_BH = 3.2k,  mscale = 1.96, rscale = 0.72)

At each alpha, the 3 ml values are centred on ml_c(alpha) = ml_0 / (1 + 0.10 * alpha) with
step +/- 0.16, cleanly bracketing the degeneracy ridge between constant total mass
ml_0 / (1 + 0.15 * alpha) and constant core M/L ml_0.

Code & solver:
  - $W/dynamite-prod (feature/production, legacy_settings.directory = default)
  - Quadratic-KL regulariser (ridge_mode=pearson_kl_mrad, admm_rho=0.3, admm_polish_gap=1e-6)
  - Defaults to ridge_kl_lambda=10.0 and production intrinsic rows (override via CLI if Track 1
    selects another lambda or intrinsic_mass_mode).
  - No dataset weights, no DM, PSF = 0, no escape cut (vesc.weight = 0.0).

Pre-registered decision rule (sigma_mc ~ 250 per model -> sigma_Delta = sqrt(2)*250 ~ 354; kappa ~ 6):
  Let chi2*(g, alpha) = min_{ml} kinchi2(g, alpha, ml) and
      Delta_chi2(g, alpha) = chi2*(g, 0.0) - chi2*(g, alpha)  (positive = alpha > 0 improves fit).
  - ADOPT (Grid v3 becomes 8-D, alpha_seg in [0, 1.5]):
      (1) max_{alpha>0} Delta_chi2 >= 1000 at BOTH anchors (G1 and G2), OR >= 1500 at one
          anchor with >= 0 at the other; AND
      (2) winning ml*(alpha) is interior to [2.1, 3.4] and consistent with mass conservation
          (ml*(alpha) * (1 + 0.15 * alpha) within +/- 10% of ml*(0)); AND
      (3) improvement is not driven solely by Gaia diagonal chi2 while HST/MUSE/RVS degrade.
      (Prerequisite before Grid v3 launch: escape potential includes MassSegregationMGE.)
  - REJECT (keep Grid v3 7-D, alpha_seg = 0 fixed):
      max Delta_chi2 < 1000 at both anchors, OR improving one degrades the other by > 500,
      OR gain comes solely from Gaia diagonal chi2.
  - AMBIGUOUS: Delta_chi2 in [500, 1000] consistently at both anchors -> user review.

Usage (on node, via launch.sh only for --run):
  PYTHONPATH=$W/dynamite-prod ENV_mkl/bin/python run_option_b_ab.py --dry-run
  PYTHONPATH=$W/dynamite-prod ENV_mkl/bin/python run_option_b_ab.py --run
  ENV_mkl/bin/python run_option_b_ab.py --score
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
DEFAULT_DYN = W / "dynamite-prod"
DEFAULT_BASE_CFG = W / "dr4std/grid/config_turbo_v3.yaml"
DEFAULT_INPUT_DIR = W / "dr4std/grid_v3/input"
DEFAULT_SEG_ECSV = W / "dr4std/option_b_ml/mge_seg_limepy_d017.ecsv"
DEFAULT_OUT_DIR = W / "dr4std/option_b_ab"
GRID_TABLE = W / "dr4std/grid/NGC5139_output/all_models.ecsv"
LOWMBH_A_TABLE = W / "dr4std/lowmbh/A/NGC5139_output/all_models.ecsv"

ALPHAS = (0.0, 0.5, 1.0)
ML_OFFSETS = (-0.16, 0.0, 0.16)
ML_BOUNDS = (2.1, 3.4)
FREE_BASE = ["m-bh", "mscale-sbh", "rscale-sbh", "q-stars", "p-stars", "u-stars", "ml"]
FIXED_COPY = ["a-bh", "c-dh", "f-dh", "a-vesc"]
SIGMA_MC_DEFAULT = 250.0
KAPPA_DEFAULT = 6.0


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324


def load_anchor_row(table_path: Path, directory: str) -> dict[str, float]:
    t = Table.read(table_path)
    idx = np.where(np.asarray(t["directory"], dtype=str) == directory)[0]
    if len(idx) != 1:
        sys.exit(f"Expected 1 match for {directory} in {table_path}, found {len(idx)}")
    row = t[int(idx[0])]
    return {c: float(row[c]) for c in (*FREE_BASE, *FIXED_COPY) if c in t.colnames}


def build_points() -> list[dict]:
    anchors = [
        ("G1_012_002", load_anchor_row(GRID_TABLE, "orblib_012_002/ml02.91/")),
        ("G2_007_001_lowM", load_anchor_row(LOWMBH_A_TABLE, "orblib_100_006/ml02.91/")),
    ]
    pts: list[dict] = []
    for gname, base in anchors:
        ml0 = base["ml"]
        for alpha in ALPHAS:
            ml_c = ml0 / (1.0 + 0.10 * alpha)
            for idx_ml, dml in enumerate(ML_OFFSETS):
                ml_val = round(float(np.clip(ml_c + dml, ML_BOUNDS[0] + 0.01, ML_BOUNDS[1] - 0.01)), 4)
                pts.append(
                    {
                        **base,
                        "ml": ml_val,
                        "alpha-seg": float(alpha),
                        "_anchor": gname,
                        "_ml_slot": idx_ml,
                        "_tag": f"{gname}:a{alpha:.1f}:ml{ml_val:.3f}",
                    }
                )
    return pts


def check_prerequisites(dyn_dir: Path, input_dir: Path, seg_ecsv: Path) -> dict[str, str]:
    errors: list[str] = []
    if not dyn_dir.is_dir():
        errors.append(f"dynamite checkout missing: {dyn_dir}")
    else:
        for rel in (
            "dynamite/physical_system.py",
            "dynamite/weight_solvers.py",
            "legacy_fortran/orblib_new_mirror",
            "legacy_fortran/triaxmass",
            "legacy_fortran/triaxmassbin",
        ):
            if not (dyn_dir / rel).is_file():
                errors.append(f"missing in checkout: {dyn_dir / rel}")
        ps_txt = (dyn_dir / "dynamite/physical_system.py").read_text() if (dyn_dir / "dynamite/physical_system.py").is_file() else ""
        ws_txt = (dyn_dir / "dynamite/weight_solvers.py").read_text() if (dyn_dir / "dynamite/weight_solvers.py").is_file() else ""
        if "class MassSegregationMGE" not in ps_txt:
            errors.append("MassSegregationMGE missing in dynamite/physical_system.py")
        if "pearson_kl_mrad" not in ws_txt:
            errors.append("pearson_kl_mrad missing in dynamite/weight_solvers.py")

    if not seg_ecsv.is_file():
        errors.append(f"regenerated Option-B ECSV missing: {seg_ecsv}")
    in_seg = input_dir / seg_ecsv.name
    if not in_seg.is_file():
        errors.append(f"Option-B ECSV not staged in input dir: {in_seg}")
    elif seg_ecsv.is_file() and file_md5(in_seg) != file_md5(seg_ecsv):
        errors.append(f"Option-B ECSV mismatch: {in_seg} != {seg_ecsv} (re-stage input dir first)")

    lvm_file = input_dir / "lvm_kins.ecsv"
    if lvm_file.is_file():
        lvm = Table.read(lvm_file, format="ascii.ecsv")
        if lvm.meta.get("PSF", {}).get("sigma") != [0.0]:
            errors.append(f"LVM PSF sigma != [0.0] in {lvm_file}")

    if errors:
        sys.exit("Option-B A/B prerequisite gate FAILED:\n  - " + "\n  - ".join(errors))

    head = subprocess.run(["git", "-C", str(dyn_dir), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    branch = subprocess.run(["git", "-C", str(dyn_dir), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    return {
        "dynamite_dir": str(dyn_dir),
        "dynamite_branch": branch,
        "dynamite_commit": head,
        "seg_ecsv_md5": file_md5(seg_ecsv),
        "input_dir": str(input_dir),
    }


def make_config(args: argparse.Namespace, out_dir: Path) -> dict:
    cfg = yaml.safe_load(args.base_cfg.read_text())
    sc = cfg["system_components"]
    sc["bh"]["parameters"]["m"]["par_generator_settings"]["lo"] = 2.0
    sc["seg"] = {
        "type": "MassSegregationMGE",
        "mge_pot": args.seg_ecsv.name,
        "include": True,
        "parameters": {
            "alpha": {
                "par_generator_settings": {"lo": 0.0, "hi": 1.5, "step": 0.25, "minstep": 0.05},
                "fixed": False,
                "value": 0.0,
                "logarithmic": False,
                "LaTeX": r"$\alpha_{\mathrm{seg}}$",
            }
        },
    }
    if not (args.input_dir / "lvm_kins.ecsv").is_file():
        sc["stars"]["kinematics"].pop("lvm", None)

    cfg["system_parameters"]["ml"]["par_generator_settings"]["lo"] = ML_BOUNDS[0]
    cfg["system_parameters"]["ml"]["par_generator_settings"]["hi"] = ML_BOUNDS[1]

    ws = cfg["weight_solver_settings"]
    ws.pop("ridge_lambda", None)
    ws["ridge_mode"] = "pearson_kl_mrad"
    ws["ridge_kl_prior"] = "mass_radmass"
    ws["ridge_kl_prior_floor"] = 1.0e-5
    ws["ridge_kl_lambda"] = float(args.kl_lambda)
    ws["admm_rho"] = 0.3
    ws["admm_polish_gap"] = 1.0e-6
    if args.intrinsic_mass_mode != "legacy":
        ws["intrinsic_mass_mode"] = args.intrinsic_mass_mode
        ws["intrinsic_core_r_arcsec"] = 15.0
        ws["intrinsic_shell_rel_err"] = 0.004
        ws["intrinsic_polar_floor_rel"] = 0.02

    gs = cfg["parameter_space_settings"]["generator_settings"]
    gs.pop("escape_feasibility", None)
    gs["initial_guess"]["alpha-seg"] = 0.0

    cfg["io_settings"]["input_directory"] = str(args.input_dir) + "/"
    cfg["io_settings"]["output_directory"] = str(out_dir / "NGC5139_output") + "/"
    cfg["legacy_settings"]["directory"] = "default"
    cfg["multiprocessing_settings"]["total_cores"] = int(args.total_cores)
    cfg["multiprocessing_settings"]["orblib_workers"] = int(args.total_cores)
    return cfg


def run_dry(args: argparse.Namespace) -> None:
    pts = build_points()
    print(f"Option-B A/B plan: {len(pts)} models (2 anchors x 3 alpha x 3 ml)")
    print(f"  KL lambda={args.kl_lambda}, intrinsic_mass_mode={args.intrinsic_mass_mode}, input={args.input_dir}")
    for p in pts:
        print(f"  {p['_tag']:36s} M_BH={p['m-bh']:7.1f} msc={p['mscale-sbh']:.3f} rsc={p['rscale-sbh']:.3f} ml={p['ml']:.4f} alpha={p['alpha-seg']:.1f}")
    if args.check_gate:
        meta = check_prerequisites(args.dynamite_dir, args.input_dir, args.seg_ecsv)
        print("Gate PASS:", json.dumps(meta, indent=2))


def run_execute(args: argparse.Namespace) -> None:
    meta = check_prerequisites(args.dynamite_dir, args.input_dir, args.seg_ecsv)
    out_dir = args.out_dir
    out_dyn = out_dir / "NGC5139_output"
    if (out_dyn / "all_models.ecsv").exists() or (out_dyn / "models").is_dir():
        sys.exit(f"Refusing: {out_dyn} already contains all_models.ecsv or models/")
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(out_dir)

    cfg = make_config(args, out_dir)
    cfg_path = out_dir / "config_option_b_ab.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    sys.path.insert(0, str(args.dynamite_dir))
    import dynamite as dyn  # noqa: PLC0415

    c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True, reset_existing_output=False)
    pts = build_points()
    pnames = [p.name for p in c.parspace]
    for r in pts:
        row = {p: r[p] if p in r else float(c.parspace.get_parameter_from_name(p).par_value) for p in pnames}
        row.update(
            {
                "which_iter": 200,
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

    cols = ["tag", "anchor", "m-bh", "mscale-sbh", "rscale-sbh", "q-stars", "p-stars", "u-stars", "ml", "alpha-seg"]
    Table(
        rows=[[r["_tag"], r["_anchor"], r["m-bh"], r["mscale-sbh"], r["rscale-sbh"], r["q-stars"], r["p-stars"], r["u-stars"], r["ml"], r["alpha-seg"]] for r in pts],
        names=cols,
    ).write(out_dir / "points.ecsv", format="ascii.ecsv", overwrite=True)
    (out_dir / "run_meta.json").write_text(
        json.dumps(
            {
                **meta,
                "kl_lambda": float(args.kl_lambda),
                "intrinsic_mass_mode": args.intrinsic_mass_mode,
                "n_models": len(pts),
            },
            indent=2,
        )
        + "\n"
    )

    class _NoOpGen:
        status = {"stop": False}

        def generate(self, current_models=None):
            return

    t0 = time.perf_counter()
    dyn.model_iterator.PooledModelIterator(config=c, par_generator=_NoOpGen(), do_dummy_run=False).run_iteration()
    elapsed_min = (time.perf_counter() - t0) / 60.0
    print(f"=== DONE Option-B A/B ({len(pts)} models) in {elapsed_min:.1f} min ===", flush=True)
    score_results(args)


def _quad_min(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    coef = np.polyfit(xs, ys, 2)
    if coef[0] <= 0.0:
        j = int(np.argmin(ys))
        return float(xs[j]), float(ys[j])
    x_opt = float(-coef[1] / (2.0 * coef[0]))
    if xs.min() <= x_opt <= xs.max():
        return x_opt, float(np.polyval(coef, x_opt))
    j = int(np.argmin(ys))
    return float(xs[j]), float(ys[j])


def score_results(args: argparse.Namespace) -> None:
    out_dir = args.out_dir
    pts_tbl = Table.read(out_dir / "points.ecsv")
    mod_tbl = Table.read(out_dir / "NGC5139_output/all_models.ecsv")
    if len(pts_tbl) != len(mod_tbl):
        sys.exit(f"Row mismatch: points={len(pts_tbl)} vs all_models={len(mod_tbl)}")

    sigma_mc = float(args.sigma_mc)
    kappa = float(args.kappa)
    sigma_delta = float(np.sqrt(2.0) * sigma_mc)
    summary: dict = {"sigma_mc": sigma_mc, "sigma_delta": sigma_delta, "kappa": kappa, "anchors": {}}

    anchor_deltas: dict[str, float] = {}
    phys_ok = True
    for anchor in sorted(set(map(str, pts_tbl["anchor"]))):
        sub_idx = np.where(np.asarray(pts_tbl["anchor"], dtype=str) == anchor)[0]
        by_alpha: dict[str, dict] = {}
        for alpha in ALPHAS:
            idx = [i for i in sub_idx if abs(float(pts_tbl["alpha-seg"][i]) - alpha) < 1e-6]
            mls = np.array([float(pts_tbl["ml"][i]) for i in idx])
            chis = np.array([float(mod_tbl["kinchi2"][i]) for i in idx])
            j_best = int(np.argmin(chis))
            ml_q, chi_q = _quad_min(mls, chis)
            by_alpha[f"{alpha:.1f}"] = {
                "mls": mls.tolist(),
                "kinchi2s": chis.tolist(),
                "best_ml": float(mls[j_best]),
                "best_kinchi2": float(chis[j_best]),
                "quad_ml": ml_q,
                "quad_kinchi2": chi_q,
            }
        chi0 = by_alpha["0.0"]["best_kinchi2"]
        ml0 = by_alpha["0.0"]["best_ml"]
        best_a = max(("0.5", "1.0"), key=lambda a: chi0 - by_alpha[a]["best_kinchi2"])
        d_chi = chi0 - by_alpha[best_a]["best_kinchi2"]
        anchor_deltas[anchor] = d_chi
        ml_win = by_alpha[best_a]["best_ml"]
        mass_ratio = (ml_win * (1.0 + 0.15 * float(best_a))) / ml0
        interior = (ML_BOUNDS[0] + 0.05) <= ml_win <= (ML_BOUNDS[1] - 0.05)
        mass_cons = 0.90 <= mass_ratio <= 1.10
        if not (interior and mass_cons):
            phys_ok = False
        summary["anchors"][anchor] = {
            "by_alpha": by_alpha,
            "best_nonzero_alpha": float(best_a),
            "delta_chi2_best": float(d_chi),
            "delta_chi2_snr": float(d_chi / sigma_delta),
            "delta_nll_exact_est": float(d_chi / kappa),
            "mass_conservation_ratio": float(mass_ratio),
            "ml_interior": bool(interior),
        }

    vals = list(anchor_deltas.values())
    strong_both = all(v >= 1000.0 for v in vals)
    strong_one = (max(vals) >= 1500.0) and (min(vals) >= 0.0)
    degraded = min(vals) < -500.0
    if (strong_both or strong_one) and phys_ok and not degraded:
        verdict = "ADOPT_PENDING_PER_DATASET_CHECK"
    elif all(500.0 <= v < 1000.0 for v in vals) and phys_ok:
        verdict = "AMBIGUOUS_USER_REVIEW"
    else:
        verdict = "REJECT_KEEP_7D"

    summary["verdict"] = verdict
    summary["note"] = (
        "Before finalising ADOPT, inspect per-dataset chi2 breakdown to verify the improvement "
        "is not driven solely by Gaia diagonal chi2 while HST/MUSE/RVS degrade."
    )
    out_json = out_dir / "ab_scorecard.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== Option-B A/B Verdict: {verdict} ===")
    for anchor, info in summary["anchors"].items():
        print(
            f"  {anchor:16s}: best alpha={info['best_nonzero_alpha']:.1f}, "
            f"Delta_chi2={info['delta_chi2_best']:+.1f} ({info['delta_chi2_snr']:+.2f} sigma_Delta, "
            f"{info['delta_nll_exact_est']:+.1f} in -2lnL), mass_ratio={info['mass_conservation_ratio']:.3f}"
        )
    print(f"Wrote {out_json}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Option-B mass-segregation A/B test (18 models).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    ap.add_argument("--check-gate", action="store_true", help="Run prerequisite gate during --dry-run.")
    ap.add_argument("--dynamite-dir", type=Path, default=DEFAULT_DYN)
    ap.add_argument("--base-cfg", type=Path, default=DEFAULT_BASE_CFG)
    ap.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    ap.add_argument("--seg-ecsv", type=Path, default=DEFAULT_SEG_ECSV)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--kl-lambda", type=float, default=10.0)
    ap.add_argument("--intrinsic-mass-mode", choices=["legacy", "shell_plus_outer_polar"], default="legacy")
    ap.add_argument("--total-cores", type=int, default=64)
    ap.add_argument("--sigma-mc", type=float, default=SIGMA_MC_DEFAULT)
    ap.add_argument("--kappa", type=float, default=KAPPA_DEFAULT)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        run_dry(args)
    elif args.run:
        run_execute(args)
    else:
        score_results(args)


if __name__ == "__main__":
    main()
