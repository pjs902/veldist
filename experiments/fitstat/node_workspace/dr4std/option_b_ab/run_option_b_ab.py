#!/usr/bin/env python3
"""Option-B mass-segregation A/B test (A4 gate for Grid v3 7-D vs 8-D) on the locked stack.

Locked production stack (`pjs902/dynamite` `feature/production` @ `9da0f3d` +
`dynamite_analysis` `feature/production` @ `14d36ef`):
  - Engine: $W/dynamite-prod (fused AVX-512 libfast_orblib.so + libmf_nnls.so,
    DYNAMITE_PM_FLOAT32=1, defer_orblib_compress=true)
  - Integrator: orblib_settings.integrator = dprkn8 (Dense76 / FREE76)
  - 3D mass & solver: intrinsic_mass_mode = shell_plus_outer_polar (fix1b),
    nnls_solver = mf_wseqp (mf_wseqp_tol = 1e-10, mf_wseqp_precision = mixed),
    ridge_mode = pearson_kl_mrad, ridge_kl_lambda = <CLI --kl-lambda from Wave 3>
  - Data pack: $W/dr4std/pack_v2_gg_floor (4 datasets: HST PM elliptical DR4 add-back,
    Gaia DR4 PM, MUSE, Gaia DR4 RVS; NO LVM; unified gg_core + multinomial_floor=True).
    Never mutates the frozen pack: stages a symlinked input dir with canonical
    mge_seg_limepy_d017.ecsv copied alongside and verifies MANIFEST.ecsv MD5s.
  - Hard-locked exact physics: reuse_orblib_across_ml = false (all 18 models integrate fresh
    orbit libraries at sf = 1.0, avoiding cdf_regrid_matrix spline negative cell masses and
    linear smearing, which far exceed sigma_mc ~ 28; docs/ml-reuse-investigation.md).
    Minimum engine commit floor stays e17a5cf (clean mf_set_pm_rebin parity in production).

Design (18 fresh orbit-library models = 2 anchors x 3 alpha_seg {0.0, 0.5, 1.0} x 3 ml):
  G1_012_002:       M_BH = 16.5k, mscale = 1.97, rscale = 0.55, ml_0 = 2.91
  G2_007_001_lowM:  M_BH =  3.2k, mscale = 1.96, rscale = 0.72, ml_0 = 2.91
  At each alpha in {0.0, 0.5, 1.0}, ml in ml_0/(1 + 0.10*alpha) + {-0.16, 0.0, +0.16}.

Footprint on locked engine >= e17a5cf (18 x 6.6 ~ 119 core-h, DYNAMITE_PM_FLOAT32=1):
  18 models -> ~1.9 h on 64 cores (~1.2 h on 96 cores), ~75 GiB RSS, ~100 GB disk.

Usage (via run_option_b_ab.sh / $W/launch.sh):
  ENV_mkl/bin/python run_option_b_ab.py --dry-run --kl-lambda 0.45
  ENV_mkl/bin/python run_option_b_ab.py --run --kl-lambda <WAVE3_LAMBDA_REC>
  ENV_mkl/bin/python run_option_b_ab.py --score --sigma-mc <SIGMA_MC> --kappa <KAPPA>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
DEFAULT_DYN = W / "dynamite-prod"
DEFAULT_DA = W / "dynamite_analysis-prod"
DEFAULT_BASE_CFG = W / "dr4std/grid/config_turbo_v3.yaml"
DEFAULT_PACK_DIR = W / "dr4std/pack_v2_gg_floor"
DEFAULT_SEG_ECSV = W / "dr4std/option_b_ml/mge_seg_limepy_d017.ecsv"
DEFAULT_OUT_DIR = W / "dr4std/option_b_ab"
GRID_TABLE = W / "dr4std/grid/NGC5139_output/all_models.ecsv"
LOWMBH_A_TABLE = W / "dr4std/lowmbh/A/NGC5139_output/all_models.ecsv"

EXPECTED_DYN_BRANCH = "feature/production"
EXPECTED_DYN_COMMIT = "e17a5cf"
EXPECTED_DA_COMMIT = "14d36ef"

ALPHAS = (0.0, 0.5, 1.0)
ML_OFFSETS = (-0.16, 0.0, 0.16)
ML_BOUNDS = (2.1, 3.4)
FREE_BASE = ["m-bh", "mscale-sbh", "rscale-sbh", "q-stars", "p-stars", "u-stars", "ml"]
FIXED_COPY = ["a-bh", "c-dh", "f-dh", "a-vesc"]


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


def verify_pack_manifest(pack_dir: Path, errs: list[str]) -> int:
    ecsv_m = pack_dir / "MANIFEST.ecsv"
    json_m = pack_dir / "manifest.json"
    if ecsv_m.is_file():
        t = Table.read(ecsv_m, format="ascii.ecsv")
        checked = 0
        for row in t:
            fname = str(row["filename"])
            expected = str(row["md5"])
            fp = pack_dir / fname
            if not fp.is_file():
                errs.append(f"manifest file missing: {fp}")
            elif file_md5(fp) != expected:
                errs.append(f"manifest md5 mismatch for {fname}: {file_md5(fp)} != {expected}")
            else:
                checked += 1
        return checked
    if json_m.is_file():
        data = json.loads(json_m.read_text())
        entries = data.get("files", data) if isinstance(data, dict) else {}
        checked = 0
        for fname, val in entries.items():
            expected = val["md5"] if isinstance(val, dict) else str(val)
            fp = pack_dir / fname
            if not fp.is_file():
                errs.append(f"manifest file missing: {fp}")
            elif file_md5(fp) != expected:
                errs.append(f"manifest md5 mismatch for {fname}: {file_md5(fp)} != {expected}")
            else:
                checked += 1
        return checked
    errs.append(f"No MANIFEST.ecsv or manifest.json found in {pack_dir}")
    return 0


def check_prerequisites(
    dyn_dir: Path,
    da_dir: Path,
    pack_dir: Path,
    seg_ecsv: Path,
    *,
    expected_commit: str = EXPECTED_DYN_COMMIT,
) -> dict:
    errs: list[str] = []
    if not dyn_dir.is_dir():
        errs.append(f"dynamite checkout missing: {dyn_dir}")
    else:
        for rel in (
            "dynamite/physical_system.py",
            "dynamite/weight_solvers.py",
            "dynamite/libfast_orblib.so",
            "dynamite/libmf_nnls.so",
            "dynamite/libqp_gram.so",
            "legacy_fortran/orblib_new_mirror",
            "legacy_fortran/triaxmass",
            "legacy_fortran/triaxmassbin",
        ):
            if not (dyn_dir / rel).is_file():
                errs.append(f"missing in checkout: {dyn_dir / rel}")
        head = subprocess.run(
            ["git", "-C", str(dyn_dir), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "-C", str(dyn_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if branch != EXPECTED_DYN_BRANCH:
            errs.append(f"dynamite branch {branch!r} != {EXPECTED_DYN_BRANCH!r}")
        if expected_commit:
            anc = subprocess.run(
                ["git", "-C", str(dyn_dir), "merge-base", "--is-ancestor", expected_commit, "HEAD"],
                capture_output=True,
                check=False,
            )
            if anc.returncode != 0:
                errs.append(f"dynamite HEAD {head!r} does not contain required commit floor {expected_commit!r}")
        ps_txt = (dyn_dir / "dynamite/physical_system.py").read_text() if (dyn_dir / "dynamite/physical_system.py").is_file() else ""
        ws_txt = (dyn_dir / "dynamite/weight_solvers.py").read_text() if (dyn_dir / "dynamite/weight_solvers.py").is_file() else ""
        if "class MassSegregationMGE" not in ps_txt:
            errs.append("MassSegregationMGE missing in dynamite/physical_system.py")
        for tok in ("pearson_kl_mrad", "shell_plus_outer_polar", "mf_wseqp"):
            if tok not in ws_txt:
                errs.append(f"required token {tok!r} missing in dynamite/weight_solvers.py")
        lib_mf = dyn_dir / "dynamite/libmf_nnls.so"
        if lib_mf.is_file() and b"mf_set_pm_rebin" not in lib_mf.read_bytes():
            errs.append(f"mf_set_pm_rebin symbol missing in {lib_mf} (required for reuse_orblib_across_ml=true)")
        mf_py = dyn_dir / "dynamite/_mf_nnls.py"
        if not mf_py.is_file() or "mf_set_pm_rebin" not in mf_py.read_text():
            errs.append(f"mf_set_pm_rebin missing in {mf_py}")
    else_head = head if dyn_dir.is_dir() else "missing"
    else_branch = branch if dyn_dir.is_dir() else "missing"

    da_head = "missing"
    if not da_dir.is_dir():
        errs.append(f"dynamite_analysis checkout missing: {da_dir}")
    else:
        da_head = subprocess.run(
            ["git", "-C", str(da_dir), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
        esc_file = da_dir / "dynamite_analysis/escape.py"
        if not esc_file.is_file() or "MassSegregationMGE" not in esc_file.read_text():
            errs.append(f"Option-B escape-term fix missing in {esc_file}")

    if not seg_ecsv.is_file():
        errs.append(f"canonical Option-B ECSV missing: {seg_ecsv}")
    if not pack_dir.is_dir():
        errs.append(f"data pack dir missing: {pack_dir}")
        n_manifest = 0
    else:
        n_manifest = verify_pack_manifest(pack_dir, errs)
        if (pack_dir / "lvm_kins.ecsv").exists():
            errs.append(f"unexpected lvm_kins.ecsv in {pack_dir} (LVM is dropped in Pack v2)")
        for los_f in ("veldist_kinematics.ecsv", "rvs_veldist_kinematics.ecsv"):
            p = pack_dir / los_f
            if p.is_file():
                sigs = Table.read(p, format="ascii.ecsv").meta.get("PSF", {}).get("sigma", [0.0])
                if any(float(s) != 0.0 for s in sigs):
                    errs.append(f"non-zero PSF sigma={sigs} in {p}")

    if errs:
        sys.exit("Option-B A/B prerequisite gate FAILED:\n  - " + "\n  - ".join(errs))

    return {
        "dynamite_dir": str(dyn_dir),
        "dynamite_branch": else_branch,
        "dynamite_commit": else_head,
        "dynamite_analysis_dir": str(da_dir),
        "dynamite_analysis_commit": da_head,
        "pack_dir": str(pack_dir),
        "pack_manifest_files": n_manifest,
        "seg_ecsv_md5": file_md5(seg_ecsv),
    }


def stage_symlinked_input(pack_dir: Path, seg_ecsv: Path, dst_input: Path) -> Path:
    """Create a read-only-safe input directory linking pack_dir/* + copying canonical seg ECSV."""
    dst_input.mkdir(parents=True, exist_ok=True)
    for item in pack_dir.iterdir():
        if item.name == seg_ecsv.name:
            continue
        link = dst_input / item.name
        if link.is_symlink() or link.exists():
            if link.is_symlink() and link.resolve() == item.resolve():
                continue
            if link.is_symlink():
                link.unlink()
        if not link.exists():
            os.symlink(item, link)
    dst_seg = dst_input / seg_ecsv.name
    if dst_seg.is_symlink():
        dst_seg.unlink()
    shutil.copy2(seg_ecsv, dst_seg)
    assert file_md5(dst_seg) == file_md5(seg_ecsv)
    return dst_input


def make_config(args: argparse.Namespace, staged_input: Path, out_dir: Path) -> dict:
    cfg = yaml.safe_load(args.base_cfg.read_text())
    sc = cfg["system_components"]
    sc["bh"]["parameters"]["m"]["par_generator_settings"].update({"lo": 2.0, "hi": 5.0})
    sc["sbh"]["parameters"]["mscale"]["par_generator_settings"].update({"lo": -0.3, "hi": 1.0})
    sc["sbh"]["parameters"]["rscale"]["par_generator_settings"].update({"lo": -0.3, "hi": 0.5})
    sc["stars"]["kinematics"].pop("lvm", None)  # LVM dropped in Pack v2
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

    cfg["system_parameters"]["ml"]["par_generator_settings"].update({"lo": ML_BOUNDS[0], "hi": ML_BOUNDS[1]})
    cfg["orblib_settings"]["integrator"] = "dprkn8"

    ws = cfg["weight_solver_settings"]
    for k in ("ridge_lambda", "dataset_weights", "admm_rho", "admm_alpha", "admm_tol", "admm_free_p", "admm_precision", "admm_polish_gap"):
        ws.pop(k, None)
    ws["nnls_solver"] = "mf_wseqp"
    ws["mf_wseqp_tol"] = 1.0e-10
    ws["mf_wseqp_precision"] = "mixed"
    ws["ridge_mode"] = "pearson_kl_mrad"
    ws["ridge_kl_prior"] = "mass_radmass"
    ws["ridge_kl_prior_floor"] = 1.0e-5
    ws["ridge_kl_lambda"] = float(args.kl_lambda)
    ws["intrinsic_mass_mode"] = "shell_plus_outer_polar"
    ws["intrinsic_core_r_arcsec"] = 15.0
    ws["intrinsic_shell_rel_err"] = 0.004
    ws["intrinsic_polar_floor_rel"] = 0.02

    cfg["parameter_space_settings"]["reuse_orblib_across_ml"] = False
    gs = cfg["parameter_space_settings"]["generator_settings"]
    gs.pop("escape_feasibility", None)
    gs["initial_guess"]["alpha-seg"] = 0.0

    cfg["io_settings"]["input_directory"] = str(staged_input) + "/"
    cfg["io_settings"]["output_directory"] = str(out_dir / "NGC5139_output") + "/"
    cfg["legacy_settings"]["directory"] = "default"
    mp = cfg["multiprocessing_settings"]
    mp["total_cores"] = int(args.total_cores)
    mp["orblib_workers"] = int(args.total_cores)
    mp["defer_orblib_compress"] = True
    mp["qgrid_light_only"] = True
    return cfg


def run_dry(args: argparse.Namespace) -> None:
    pts = build_points()
    lam_txt = f"{args.kl_lambda}" if args.kl_lambda is not None else "<UNSET: pass --kl-lambda>"
    est_h = 18 * 6.6 / args.total_cores
    print(f"Option-B A/B plan (locked stack >= {args.expected_commit}: dprkn8 + fix1b + mf_wseqp + reuse_ml=false + PM_f32): {len(pts)} fresh models")
    print(f"  pack={args.pack_dir}, kl_lambda={lam_txt}, total_cores={args.total_cores}")
    print(f"  est wall: ~{est_h:.2f} h ({args.total_cores} c, 6.6 core-h/model), ~75 GiB RSS, ~100 GB disk")
    for p in pts:
        print(
            f"  {p['_tag']:36s} M_BH={p['m-bh']:7.1f} msc={p['mscale-sbh']:.3f} rsc={p['rscale-sbh']:.3f} "
            f"ml={p['ml']:.4f} alpha={p['alpha-seg']:.1f}"
        )
    if args.check_gate:
        meta = check_prerequisites(
            args.dynamite_dir, args.da_dir, args.pack_dir, args.seg_ecsv, expected_commit=args.expected_commit
        )
        print("Gate PASS:", json.dumps(meta, indent=2))


def run_execute(args: argparse.Namespace) -> None:
    if args.kl_lambda is None or args.kl_lambda <= 0.0:
        sys.exit("Refusing --run without a positive --kl-lambda (plug in Wave 3 lambda_rec).")
    if os.environ.get("DYNAMITE_PM_FLOAT32") != "1":
        sys.exit("Refusing --run: DYNAMITE_PM_FLOAT32=1 must be set (launch via run_option_b_ab.sh).")
    if os.environ.get("OMP_PROC_BIND", "").lower() != "false":
        sys.exit("Refusing --run: OMP_PROC_BIND=false must be set (prevents adelie/__init__.py from setting TRUE and pinning all orblib_new_mirror chunks to Core 0).")

    meta = check_prerequisites(
        args.dynamite_dir, args.da_dir, args.pack_dir, args.seg_ecsv, expected_commit=args.expected_commit
    )
    out_dir = args.out_dir
    out_dyn = out_dir / "NGC5139_output"
    if (out_dyn / "all_models.ecsv").exists() or (out_dyn / "models").is_dir():
        sys.exit(f"Refusing: {out_dyn} already contains all_models.ecsv or models/")
    out_dir.mkdir(parents=True, exist_ok=True)
    staged_in = stage_symlinked_input(args.pack_dir, args.seg_ecsv, out_dir / "input")
    os.chdir(out_dir)

    cfg = make_config(args, staged_in, out_dir)
    cfg_path = out_dir / "config_option_b_ab.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    for p in (str(args.da_dir), str(args.dynamite_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    # Guard against adelie/__init__.py setting OMP_PROC_BIND=TRUE / GOMP_SPINCOUNT=1000000 on import
    os.environ["OMP_PROC_BIND"] = "false"
    os.environ["GOMP_SPINCOUNT"] = "0"
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    os.environ["OMP_NUM_THREADS"] = "1"
    import dynamite as dyn  # noqa: PLC0415
    os.environ["OMP_PROC_BIND"] = "false"
    os.environ["GOMP_SPINCOUNT"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"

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
        rows=[
            [r["_tag"], r["_anchor"], r["m-bh"], r["mscale-sbh"], r["rscale-sbh"], r["q-stars"], r["p-stars"], r["u-stars"], r["ml"], r["alpha-seg"]]
            for r in pts
        ],
        names=cols,
    ).write(out_dir / "points.ecsv", format="ascii.ecsv", overwrite=True)
    (out_dir / "run_meta.json").write_text(
        json.dumps(
            {
                **meta,
                "integrator": "dprkn8",
                "nnls_solver": "mf_wseqp",
                "intrinsic_mass_mode": "shell_plus_outer_polar",
                "kl_lambda": float(args.kl_lambda),
                "reuse_orblib_across_ml": False,
                "pm_float32": True,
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
    if args.sigma_mc is not None and args.kappa is not None:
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
    if args.sigma_mc is None or args.kappa is None:
        sys.exit("Pass --sigma-mc and --kappa from Wave 3 validation to score under the floored chi2 scale.")
    out_dir = args.out_dir
    pts_tbl = Table.read(out_dir / "points.ecsv")
    mod_tbl = Table.read(out_dir / "NGC5139_output/all_models.ecsv")
    if len(pts_tbl) != len(mod_tbl):
        sys.exit(f"Row mismatch: points={len(pts_tbl)} vs all_models={len(mod_tbl)}")

    sigma_mc = float(args.sigma_mc)
    kappa = float(args.kappa)
    sigma_delta = float(np.sqrt(2.0) * sigma_mc)
    # Under fix1b + mf_wseqp + multinomial_floor, threshold scales cleanly with BOTH noise & exact likelihood:
    # >= max(3 * sigma_Delta, 10 * kappa) at both anchors (i.e. >= 3 sigma above noise AND >= 10 in -2 ln L)
    thr_both = max(3.0 * sigma_delta, 10.0 * kappa)
    thr_one = max(4.5 * sigma_delta, 15.0 * kappa)
    thr_ambig = max(2.0 * sigma_delta, 6.0 * kappa)
    thr_degrade = -max(1.5 * sigma_delta, 4.0 * kappa)

    summary: dict = {
        "sigma_mc": sigma_mc,
        "sigma_delta": sigma_delta,
        "kappa": kappa,
        "thresholds_chi2": {"both": thr_both, "one": thr_one, "ambig": thr_ambig, "degrade": thr_degrade},
        "anchors": {},
    }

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
        mass_ratio = (ml_win * (1.0 + 0.173 * float(best_a))) / ml0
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
    strong_both = all(v >= thr_both for v in vals)
    strong_one = (max(vals) >= thr_one) and (min(vals) >= 0.0)
    degraded = min(vals) < thr_degrade
    if (strong_both or strong_one) and phys_ok and not degraded:
        verdict = "ADOPT_PENDING_PER_DATASET_CHECK"
    elif all(thr_ambig <= v < thr_both for v in vals) and phys_ok:
        verdict = "AMBIGUOUS_USER_REVIEW"
    else:
        verdict = "REJECT_KEEP_7D"

    summary["verdict"] = verdict
    out_json = out_dir / "ab_scorecard.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== Option-B A/B Verdict: {verdict} (thr_both={thr_both:.1f}, thr_one={thr_one:.1f}) ===")
    for anchor, info in summary["anchors"].items():
        print(
            f"  {anchor:16s}: best alpha={info['best_nonzero_alpha']:.1f}, "
            f"Delta_chi2={info['delta_chi2_best']:+.1f} ({info['delta_chi2_snr']:+.2f} sigma_Delta, "
            f"{info['delta_nll_exact_est']:+.1f} in -2lnL), mass_ratio={info['mass_conservation_ratio']:.3f}"
        )
    print(f"Wrote {out_json}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Option-B mass-segregation A/B test (18 models, locked stack).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--score", action="store_true")
    ap.add_argument("--check-gate", action="store_true", help="Run prerequisite gate during --dry-run.")
    ap.add_argument("--dynamite-dir", type=Path, default=DEFAULT_DYN)
    ap.add_argument("--da-dir", type=Path, default=DEFAULT_DA)
    ap.add_argument("--expected-commit", default=EXPECTED_DYN_COMMIT)
    ap.add_argument("--base-cfg", type=Path, default=DEFAULT_BASE_CFG)
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--seg-ecsv", type=Path, default=DEFAULT_SEG_ECSV)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--kl-lambda", type=float, default=None, help="Scaled KL lambda_rec from Wave 3 validation.")
    ap.add_argument("--total-cores", type=int, default=64)
    ap.add_argument("--sigma-mc", type=float, default=None, help="Measured fix1b+mf_wseqp sigma_mc for --score.")
    ap.add_argument("--kappa", type=float, default=None, help="Measured floored kappa for --score.")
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
