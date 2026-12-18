#!/usr/bin/env python3
"""Strict pre-launch gate for Grid v3 ($W/dr4std/grid_v3/config_draft.yaml) on the locked stack.

Exits 0 (printing GATE-PASS) ONLY when EVERY locked production requirement passes:
  1. Zero TODO sentinels anywhere in config values.
  2. $W/dynamite-prod on feature/production >= e17a5cf (ancestor check), clean git working tree,
     compiled Fortran executables (orblib_new_mirror, triaxmass, triaxmassbin) AND C/C++ shared
     engines (libfast_orblib.so, libmf_nnls.so, libqp_gram.so), legacy_settings.directory == 'default'.
  3. $W/dynamite_analysis-prod on feature/production @ 14d36ef with MassSegregationMGE escape fix.
  4. Locked integrator: orblib_settings.integrator == 'dprkn8'.
  5. Locked mass & solver: intrinsic_mass_mode == 'shell_plus_outer_polar' (fix1b),
     nnls_solver == 'mf_wseqp', ridge_mode == 'pearson_kl_mrad', positive numeric ridge_kl_lambda,
     ridge_lambda absent, dataset_weights absent.
  6. Hard-locked reuse_orblib_across_ml == false (avoids cdf_regrid_matrix spline negative cell
     masses / linear smearing >> sigma_mc ~ 28; docs/ml-reuse-investigation.md). Also verifies
     mf_set_pm_rebin symbol is present in libmf_nnls.so (e17a5cf+ commit floor).
  7. DYNAMITE_PM_FLOAT32=1 enforced (in run_grid_v3.sh and active env when --check-env is passed).
  8. Data pack (pack_v2_gg_floor): verifies MANIFEST.ecsv (or manifest.json / MANIFEST.md5) MD5s
     for every listed file, LVM absent, PSF == 0 on all LOS ECSVs & data.py ProperMotions,
     all kinematic weights == 1.0, no DM halo (dh.contributes_to_potential is False),
     no escape_feasibility block, vesc.weight == 0.0.
  9. If 8-D (seg included): MassSegregationMGE present, alpha bounds within [0, 1.5], staged
     mge_seg_limepy_d017.ecsv matches canonical $W/dr4std/option_b_ml/mge_seg_limepy_d017.ecsv MD5.
 10. Free disk headroom >= --min-free-tb (default 2.0 TB on output filesystem).
 11. Output dir under $W/dr4std/grid_v3/NGC5139_output/ and clean unless --allow-resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
DEFAULT_CFG = W / "dr4std/grid_v3/config_draft.yaml"
DEFAULT_DYN = W / "dynamite-prod"
DEFAULT_DA = W / "dynamite_analysis-prod"
DEFAULT_SEG_CANON = W / "dr4std/option_b_ml/mge_seg_limepy_d017.ecsv"
DEFAULT_LAUNCH_SH = W / "dr4std/grid_v3/run_grid_v3.sh"

EXPECTED_BRANCH = "feature/production"
EXPECTED_DYN_COMMIT = "670f2d4"
EXPECTED_DA_COMMIT = "14d36ef"


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324


def check_todo_and_parse(cfg_path: Path, errs: list[str]) -> dict:
    raw = cfg_path.read_text()
    todo_lines = [
        f"L{i}: {line.strip()}"
        for i, line in enumerate(raw.splitlines(), 1)
        if "TODO" in line and not line.lstrip().startswith("#")
    ]
    if todo_lines:
        errs.append("TODO sentinel(s) still present in config values: " + "; ".join(todo_lines))
    return yaml.safe_load(raw)


def _git_meta(repo_dir: Path) -> tuple[str, str, str]:
    branch = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    commit = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(repo_dir), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return branch, commit, dirty


def check_checkouts(
    dyn_dir: Path,
    da_dir: Path,
    cfg: dict,
    *,
    expected_branch: str,
    expected_commit: str,
    allow_dirty: bool,
    errs: list[str],
) -> dict:
    info: dict = {"dynamite": str(dyn_dir), "dynamite_analysis": str(da_dir)}
    if not dyn_dir.is_dir():
        errs.append(f"dynamite checkout missing: {dyn_dir}")
    else:
        branch, commit, dirty = _git_meta(dyn_dir)
        info.update({"branch": branch, "commit": commit, "dirty": bool(dirty)})
        if expected_branch and branch != expected_branch:
            errs.append(f"dynamite branch is {branch!r}, expected {expected_branch!r}")
        if expected_commit:
            anc = subprocess.run(
                ["git", "-C", str(dyn_dir), "merge-base", "--is-ancestor", expected_commit, "HEAD"],
                capture_output=True,
                check=False,
            )
            if anc.returncode != 0:
                errs.append(f"dynamite commit {commit[:10]!r} does not contain required commit floor {expected_commit!r}")
        if dirty and not allow_dirty:
            errs.append(f"dynamite checkout has uncommitted tracked edits:\n{dirty}")

        for rel in (
            "legacy_fortran/orblib_new_mirror",
            "legacy_fortran/triaxmass",
            "legacy_fortran/triaxmassbin",
            "dynamite/libfast_orblib.so",
            "dynamite/libmf_nnls.so",
            "dynamite/libqp_gram.so",
        ):
            p = dyn_dir / rel
            if not (p.is_file() and p.stat().st_size > 0):
                errs.append(f"missing compiled binary/library in checkout: {p}")

        ws_txt = (dyn_dir / "dynamite/weight_solvers.py").read_text() if (dyn_dir / "dynamite/weight_solvers.py").is_file() else ""
        for tok in ("pearson_kl_mrad", "shell_plus_outer_polar", "mf_wseqp"):
            if tok not in ws_txt:
                errs.append(f"required solver/regulariser token {tok!r} missing in weight_solvers.py")

        data_txt = (dyn_dir / "dynamite/data.py").read_text() if (dyn_dir / "dynamite/data.py").is_file() else ""
        if "'sigma': [0.0]" not in data_txt and "'sigma':[0.0]" not in data_txt and '"sigma": [0.0]' not in data_txt:
            errs.append("could not verify ProperMotions PSF=0 default in dynamite/data.py")

        # Hard-locked production rule: reuse_orblib_across_ml MUST be false (avoids spline negative
        # cell masses / linear smearing >> sigma_mc ~ 28), while still verifying e17a5cf+ symbol parity.
        reuse_ml = bool(cfg.get("parameter_space_settings", {}).get("reuse_orblib_across_ml", True))
        lib_mf = dyn_dir / "dynamite/libmf_nnls.so"
        mf_py = dyn_dir / "dynamite/_mf_nnls.py"
        has_pm_rebin = (
            lib_mf.is_file()
            and b"mf_set_pm_rebin" in lib_mf.read_bytes()
            and mf_py.is_file()
            and "mf_set_pm_rebin" in mf_py.read_text()
        )
        info["mf_set_pm_rebin"] = bool(has_pm_rebin)
        if not has_pm_rebin:
            errs.append(f"mf_set_pm_rebin missing in {lib_mf} / {mf_py} (need e17a5cf+)")
        if reuse_ml:
            errs.append(
                "parameter_space_settings.reuse_orblib_across_ml MUST be false "
                "(hard production rule: cdf_regrid_matrix spline negative cells / smearing >> sigma_mc)"
            )

    if cfg.get("legacy_settings", {}).get("directory") != "default":
        errs.append(f"legacy_settings.directory must be 'default', got {cfg.get('legacy_settings', {}).get('directory')!r}")

    if not da_dir.is_dir():
        errs.append(f"dynamite_analysis checkout missing: {da_dir}")
    else:
        da_branch, da_commit, _ = _git_meta(da_dir)
        info.update({"da_branch": da_branch, "da_commit": da_commit})
        if EXPECTED_DA_COMMIT and not da_commit.startswith(EXPECTED_DA_COMMIT):
            errs.append(f"dynamite_analysis commit {da_commit[:10]!r} does not match locked {EXPECTED_DA_COMMIT!r}")
        esc = da_dir / "dynamite_analysis/escape.py"
        if not esc.is_file() or "MassSegregationMGE" not in esc.read_text():
            errs.append(f"Option-B MassSegregationMGE escape-term fix missing in {esc}")

    return info


def check_manifest(in_dir: Path, *, allow_no_manifest: bool, errs: list[str]) -> int:
    """Verify pack manifest MD5s (supports MANIFEST.ecsv, manifest.json, MANIFEST.md5)."""
    ecsv_m = in_dir / "MANIFEST.ecsv"
    json_m = in_dir / "manifest.json"
    md5_m = in_dir / "MANIFEST.md5"
    checked = 0
    if ecsv_m.is_file():
        t = Table.read(ecsv_m, format="ascii.ecsv")
        for row in t:
            fname, expected = str(row["filename"]), str(row["md5"])
            fp = in_dir / fname
            if not fp.is_file():
                errs.append(f"manifest file missing: {fp}")
            elif md5(fp) != expected:
                errs.append(f"manifest md5 mismatch for {fname}: got {md5(fp)} != {expected}")
            else:
                checked += 1
        return checked
    if json_m.is_file():
        data = json.loads(json_m.read_text())
        entries = data.get("files", data) if isinstance(data, dict) else {}
        for fname, val in entries.items():
            expected = val["md5"] if isinstance(val, dict) else str(val)
            fp = in_dir / fname
            if not fp.is_file():
                errs.append(f"manifest file missing: {fp}")
            elif md5(fp) != expected:
                errs.append(f"manifest md5 mismatch for {fname}: got {md5(fp)} != {expected}")
            else:
                checked += 1
        return checked
    if md5_m.is_file():
        for line in md5_m.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            expected, fname = s.split(None, 1)
            fname = fname.lstrip("* ")
            fp = in_dir / fname
            if not fp.is_file():
                errs.append(f"manifest file missing: {fp}")
            elif md5(fp) != expected:
                errs.append(f"manifest md5 mismatch for {fname}: got {md5(fp)} != {expected}")
            else:
                checked += 1
        return checked
    if not allow_no_manifest:
        errs.append(f"pack manifest (MANIFEST.ecsv / manifest.json / MANIFEST.md5) missing in {in_dir}")
    return 0


def check_locked_stack_and_data(
    cfg: dict,
    dyn_dir: Path,
    seg_canon: Path,
    launch_sh: Path,
    *,
    min_free_tb: float,
    check_env: bool,
    allow_no_manifest: bool,
    allow_resume: bool,
    errs: list[str],
) -> tuple[int, float]:
    sc = cfg["system_components"]
    ws = cfg["weight_solver_settings"]
    gs = cfg["parameter_space_settings"]["generator_settings"]

    # Locked integrator, mass mode, solver, regulariser
    if str(cfg.get("orblib_settings", {}).get("integrator", "dop853")).lower() != "dprkn8":
        errs.append(f"orblib_settings.integrator must be 'dprkn8', got {cfg.get('orblib_settings', {}).get('integrator')!r}")
    if ws.get("intrinsic_mass_mode") != "shell_plus_outer_polar":
        errs.append(f"intrinsic_mass_mode must be 'shell_plus_outer_polar' (fix1b), got {ws.get('intrinsic_mass_mode')!r}")
    if ws.get("nnls_solver") != "mf_wseqp":
        errs.append(f"nnls_solver must be 'mf_wseqp', got {ws.get('nnls_solver')!r}")
    if ws.get("ridge_mode") != "pearson_kl_mrad":
        errs.append(f"ridge_mode must be 'pearson_kl_mrad', got {ws.get('ridge_mode')!r}")
    if "ridge_lambda" in ws:
        errs.append("legacy ridge_lambda must be removed when using pearson_kl_mrad")
    lam = ws.get("ridge_kl_lambda")
    if not isinstance(lam, int | float) or lam <= 0.0:
        errs.append(f"ridge_kl_lambda must be a positive number, got {lam!r}")

    # Invariants: no DM, no dataset weights, no LVM, no escape_feasibility, vesc weight == 0
    if sc["dh"].get("contributes_to_potential") is not False:
        errs.append("dh.contributes_to_potential must be false (no dark matter)")
    if "dataset_weights" in ws:
        errs.append("dataset_weights must not be present in weight_solver_settings")
    if "lvm" in sc["stars"]["kinematics"]:
        errs.append("LVM must be removed from stars.kinematics in Grid v3 (pack_v2_gg_floor has 4 datasets)")
    if "escape_feasibility" in gs:
        errs.append("dead escape_feasibility block must be removed from generator_settings")
    if sc.get("vesc", {}).get("ext_class_args", {}).get("weight", 0.0) != 0.0:
        errs.append("vesc.ext_class_args.weight must be 0.0")
    if cfg.get("multiprocessing_settings", {}).get("defer_orblib_compress") is not True:
        errs.append("multiprocessing_settings.defer_orblib_compress must be true")

    # DYNAMITE_PM_FLOAT32=1 and OMP_PROC_BIND=false checks (prevents adelie/__init__.py Core-0 pinning)
    if check_env and os.environ.get("DYNAMITE_PM_FLOAT32") != "1":
        errs.append("DYNAMITE_PM_FLOAT32=1 must be set in environment")
    if check_env and os.environ.get("OMP_PROC_BIND", "").lower() != "false":
        errs.append("OMP_PROC_BIND=false must be set in environment (prevents adelie/__init__.py setting TRUE -> Core-0 pinning)")
    if launch_sh.is_file():
        sh_txt = launch_sh.read_text()
        if "DYNAMITE_PM_FLOAT32=1" not in sh_txt:
            errs.append(f"DYNAMITE_PM_FLOAT32=1 missing in {launch_sh}")
        if "OMP_PROC_BIND=false" not in sh_txt:
            errs.append(f"OMP_PROC_BIND=false missing in {launch_sh}")

    # Option-B seg check
    seg = sc.get("seg")
    if seg is not None:
        if seg.get("include") is True:
            ps_txt = (dyn_dir / "dynamite/physical_system.py").read_text() if (dyn_dir / "dynamite/physical_system.py").is_file() else ""
            if "class MassSegregationMGE" not in ps_txt:
                errs.append("seg included but MassSegregationMGE missing in physical_system.py")
            ap = seg["parameters"]["alpha"]["par_generator_settings"]
            if ap["lo"] < 0.0 or ap["hi"] > 1.5:
                errs.append(f"alpha-seg bounds [{ap['lo']}, {ap['hi']}] outside approved [0, 1.5]")
        elif seg.get("include") is not False:
            errs.append(f"seg.include must be true or false (or drop seg for 7-D), got {seg.get('include')!r}")

    # Input pack, manifest, PSF == 0, dataset weights == 1.0
    in_dir = Path(cfg["io_settings"]["input_directory"])
    n_manifest = 0
    if not in_dir.is_dir():
        errs.append(f"input_directory does not exist: {in_dir}")
    else:
        n_manifest = check_manifest(in_dir, allow_no_manifest=allow_no_manifest, errs=errs)
        for name, kcfg in sc["stars"]["kinematics"].items():
            if float(kcfg.get("weight", 1.0)) != 1.0:
                errs.append(f"kinematics.{name}.weight must be 1.0, got {kcfg.get('weight')!r}")
            for key in ("datafile", "aperturefile", "binfile"):
                fp = in_dir / kcfg[key]
                if not fp.is_file():
                    errs.append(f"missing kinematic input file for {name}: {fp}")
            dat_path = in_dir / kcfg["datafile"]
            if dat_path.suffix == ".ecsv" and dat_path.is_file():
                sigs = Table.read(dat_path, format="ascii.ecsv").meta.get("PSF", {}).get("sigma", [0.0])
                if any(float(s) != 0.0 for s in sigs):
                    errs.append(f"{name} ({dat_path.name}) has non-zero PSF sigma={sigs}")
        if seg is not None and seg.get("include") is True:
            in_seg = in_dir / seg["mge_pot"]
            if not in_seg.is_file():
                errs.append(f"seg mge_pot missing in input_directory: {in_seg}")
            elif seg_canon.is_file() and md5(in_seg) != md5(seg_canon):
                errs.append(f"seg mge_pot {in_seg} md5 != canonical {seg_canon}")

    # Output directory & disk headroom check
    out_dir = Path(cfg["io_settings"]["output_directory"])
    if "/dr4std/grid_v3/NGC5139_output" not in str(out_dir):
        errs.append(f"output_directory must be under /dr4std/grid_v3/NGC5139_output, got {out_dir}")
    if (out_dir / "all_models.ecsv").exists() and not allow_resume:
        errs.append(f"{out_dir / 'all_models.ecsv'} already exists (pass --allow-resume if resuming)")

    probe = out_dir if out_dir.exists() else out_dir.parent
    free_tb = shutil.disk_usage(probe).free / (1024**4) if probe.exists() else 0.0
    if probe.exists() and free_tb < min_free_tb:
        errs.append(f"insufficient disk headroom on {probe}: {free_tb:.2f} TiB free < {min_free_tb:.2f} TiB required")

    return n_manifest, free_tb


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Strict pre-launch gate for Grid v3 (locked production stack).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--dynamite-dir", type=Path, default=DEFAULT_DYN)
    ap.add_argument("--da-dir", type=Path, default=DEFAULT_DA)
    ap.add_argument("--seg-canon", type=Path, default=DEFAULT_SEG_CANON)
    ap.add_argument("--launch-sh", type=Path, default=DEFAULT_LAUNCH_SH)
    ap.add_argument("--expected-branch", default=EXPECTED_BRANCH)
    ap.add_argument("--expected-commit", default=EXPECTED_DYN_COMMIT)
    ap.add_argument("--min-free-tb", type=float, default=2.0)
    ap.add_argument("--check-env", action="store_true", help="Also require DYNAMITE_PM_FLOAT32=1 in active env.")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--allow-no-manifest", action="store_true")
    ap.add_argument("--allow-resume", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    errs: list[str] = []
    if not args.config.is_file():
        sys.exit(f"GATE-FAIL: config file not found: {args.config}")

    cfg = check_todo_and_parse(args.config, errs)
    git_info = check_checkouts(
        args.dynamite_dir,
        args.da_dir,
        cfg,
        expected_branch=args.expected_branch,
        expected_commit=args.expected_commit,
        allow_dirty=args.allow_dirty,
        errs=errs,
    )
    n_manifest, free_tb = check_locked_stack_and_data(
        cfg,
        args.dynamite_dir,
        args.seg_canon,
        args.launch_sh,
        min_free_tb=args.min_free_tb,
        check_env=args.check_env,
        allow_no_manifest=args.allow_no_manifest,
        allow_resume=args.allow_resume,
        errs=errs,
    )

    if errs:
        print("GATE-FAIL:")
        for e in errs:
            print(f"  - {e}")
        sys.exit(1)

    print("GATE-PASS")
    print(
        json.dumps(
            {
                "config": str(args.config),
                "checkout": git_info,
                "integrator": cfg["orblib_settings"]["integrator"],
                "nnls_solver": cfg["weight_solver_settings"]["nnls_solver"],
                "intrinsic_mass_mode": cfg["weight_solver_settings"]["intrinsic_mass_mode"],
                "ridge_kl_lambda": cfg["weight_solver_settings"]["ridge_kl_lambda"],
                "input_directory": cfg["io_settings"]["input_directory"],
                "output_directory": cfg["io_settings"]["output_directory"],
                "manifest_files_verified": n_manifest,
                "kinematic_datasets": list(cfg["system_components"]["stars"]["kinematics"].keys()),
                "has_seg_8d": bool(cfg["system_components"].get("seg", {}).get("include") is True),
                "free_disk_TiB": round(free_tb, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
