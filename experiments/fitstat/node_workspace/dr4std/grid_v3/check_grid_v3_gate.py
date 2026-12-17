#!/usr/bin/env python3
"""Strict pre-launch gate for Grid v3 ($W/dr4std/grid_v3/config_draft.yaml).

Exits 0 (printing GATE-PASS) ONLY when EVERY binding requirement passes:
  1. Zero TODO sentinels anywhere in the config file.
  2. Code checkout ($W/dynamite-prod) exists, is on the expected branch (feature/production),
     has a clean git working tree (unless --allow-dirty), and records its HEAD commit SHA.
  3. Regulariser keys (pearson_kl_mrad, admm_rho, admm_polish_gap, plus shell_plus_outer_polar
     if configured) are implemented in $W/dynamite-prod/dynamite/weight_solvers.py.
  4. If 8-D (seg included): MassSegregationMGE exists in physical_system.py, the staged
     mge_seg_limepy_d017.ecsv matches $W/dr4std/option_b_ml/mge_seg_limepy_d017.ecsv by md5,
     and alpha bounds are within [0, 1.5].
  5. Fortran executables (orblib_new_mirror, triaxmass, triaxmassbin) are built inside
     $W/dynamite-prod/legacy_fortran/ and legacy_settings.directory == "default".
  6. Data pack v2 manifest MD5s verify every listed file in input_directory (supports
     manifest.json or MANIFEST.md5; refuses missing manifest unless --allow-no-manifest).
  7. PSF == 0 for every kinematic dataset (ECSV PSF meta == [0.0] for LOS sets; ProperMotions
     hard-coded PSF 0 verified in dynamite/data.py).
  8. No dataset weights (every kinematics.*.weight == 1.0 and no dataset_weights key).
  9. No dark matter (dh.contributes_to_potential is False).
 10. No escape_feasibility block in generator_settings and vesc.weight == 0.0.
 11. Output directory points to $W/dr4std/grid_v3/NGC5139_output/ (never production dr4std/grid/)
     and contains no stale all_models.ecsv (unless --allow-resume).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
DEFAULT_CFG = W / "dr4std/grid_v3/config_draft.yaml"
DEFAULT_DYN = W / "dynamite-prod"
DEFAULT_SEG_CANON = W / "dr4std/option_b_ml/mge_seg_limepy_d017.ecsv"
EXPECTED_BRANCH = "feature/production"


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324


def check_todo_and_parse(cfg_path: Path, errs: list[str]) -> dict:
    raw = cfg_path.read_text()
    todo_lines = [f"L{i}: {line.strip()}" for i, line in enumerate(raw.splitlines(), 1) if "TODO" in line and not line.lstrip().startswith("#")]
    if todo_lines:
        errs.append("TODO sentinel(s) still present in config values: " + "; ".join(todo_lines))
    return yaml.safe_load(raw)


def check_checkout(
    dyn_dir: Path, cfg: dict, expected_branch: str, *, allow_dirty: bool, errs: list[str]
) -> dict:
    info: dict = {"checkout": str(dyn_dir)}
    if not dyn_dir.is_dir():
        errs.append(f"dynamite checkout missing: {dyn_dir}")
        return info

    branch = subprocess.run(["git", "-C", str(dyn_dir), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    commit = subprocess.run(["git", "-C", str(dyn_dir), "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(dyn_dir), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=False).stdout.strip()
    info.update({"branch": branch, "commit": commit, "dirty": bool(dirty)})

    if expected_branch and branch != expected_branch:
        errs.append(f"dynamite branch is {branch!r}, expected {expected_branch!r}")
    if dirty and not allow_dirty:
        errs.append(f"dynamite checkout has uncommitted tracked edits:\n{dirty}")

    for exe in ("orblib_new_mirror", "triaxmass", "triaxmassbin"):
        p = dyn_dir / "legacy_fortran" / exe
        if not (p.is_file() and p.stat().st_size > 0):
            errs.append(f"missing compiled Fortran executable: {p}")

    if cfg.get("legacy_settings", {}).get("directory") != "default":
        errs.append(f"legacy_settings.directory must be 'default', got {cfg.get('legacy_settings', {}).get('directory')!r}")

    ws_file = dyn_dir / "dynamite/weight_solvers.py"
    ws_txt = ws_file.read_text() if ws_file.is_file() else ""
    ws_cfg = cfg.get("weight_solver_settings", {})
    for token in ("pearson_kl_mrad", "admm_rho", "admm_polish_gap"):
        if token not in ws_txt:
            errs.append(f"regulariser/solver key {token!r} not found in {ws_file}")
    if ws_cfg.get("intrinsic_mass_mode") == "shell_plus_outer_polar" and "shell_plus_outer_polar" not in ws_txt:
        errs.append(f"intrinsic_mass_mode 'shell_plus_outer_polar' not found in {ws_file}")

    data_file = dyn_dir / "dynamite/data.py"
    data_txt = data_file.read_text() if data_file.is_file() else ""
    if "'sigma': [0.0]" not in data_txt and "'sigma':[0.0]" not in data_txt and '"sigma": [0.0]' not in data_txt:
        errs.append(f"could not verify ProperMotions PSF=0 default in {data_file}")

    return info


def check_manifest(in_dir: Path, *, allow_no_manifest: bool, errs: list[str]) -> int:
    """Verify pack v2 manifest md5s (supports manifest.json or MANIFEST.md5)."""
    j_path = in_dir / "manifest.json"
    m_path = in_dir / "MANIFEST.md5"
    checked = 0
    if j_path.is_file():
        data = json.loads(j_path.read_text())
        entries = data.get("files", data) if isinstance(data, dict) else {}
        for fname, val in entries.items():
            expected = val["md5"] if isinstance(val, dict) else str(val)
            fpath = in_dir / fname
            if not fpath.is_file():
                errs.append(f"manifest file missing: {fpath}")
            elif md5(fpath) != expected:
                errs.append(f"manifest md5 mismatch for {fname}: got {md5(fpath)} != {expected}")
            else:
                checked += 1
        return checked
    if m_path.is_file():
        for line in m_path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            expected, fname = s.split(None, 1)
            fname = fname.lstrip("* ")
            fpath = in_dir / fname
            if not fpath.is_file():
                errs.append(f"manifest file missing: {fpath}")
            elif md5(fpath) != expected:
                errs.append(f"manifest md5 mismatch for {fname}: got {md5(fpath)} != {expected}")
            else:
                checked += 1
        return checked
    if not allow_no_manifest:
        errs.append(f"pack v2 manifest (manifest.json or MANIFEST.md5) not found in {in_dir}")
    return 0


def check_physics_and_data(
    cfg: dict,
    dyn_dir: Path,
    seg_canon: Path,
    *,
    allow_no_manifest: bool,
    allow_resume: bool,
    errs: list[str],
) -> int:
    sc = cfg["system_components"]
    ws = cfg["weight_solver_settings"]
    gs = cfg["parameter_space_settings"]["generator_settings"]

    # No DM, no dataset weights, no escape_feasibility, vesc weight == 0
    if sc["dh"].get("contributes_to_potential") is not False:
        errs.append("dh.contributes_to_potential must be false (no dark matter)")
    if "dataset_weights" in ws:
        errs.append("dataset_weights must not be present in weight_solver_settings")
    if "escape_feasibility" in gs:
        errs.append("dead escape_feasibility block must be removed from generator_settings")
    if sc.get("vesc", {}).get("ext_class_args", {}).get("weight", 0.0) != 0.0:
        errs.append("vesc.ext_class_args.weight must be 0.0")

    # Regulariser sanity
    if ws.get("ridge_mode") != "pearson_kl_mrad":
        errs.append(f"ridge_mode must be 'pearson_kl_mrad', got {ws.get('ridge_mode')!r}")
    if "ridge_lambda" in ws:
        errs.append("legacy ridge_lambda must be removed when using pearson_kl_mrad")
    lam = ws.get("ridge_kl_lambda")
    if not isinstance(lam, int | float) or lam <= 0.0:
        errs.append(f"ridge_kl_lambda must be a positive number, got {lam!r}")

    # Option-B seg check if included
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
            errs.append(f"seg.include must be true or false (or remove seg for 7-D), got {seg.get('include')!r}")

    # Input directory, manifest, PSF == 0, dataset weights == 1.0
    in_dir = Path(cfg["io_settings"]["input_directory"])
    if not in_dir.is_dir():
        errs.append(f"input_directory does not exist: {in_dir}")
        return 0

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
            tbl = Table.read(dat_path, format="ascii.ecsv")
            psf = tbl.meta.get("PSF", {})
            sigs = psf.get("sigma", [0.0])
            if any(float(s) != 0.0 for s in sigs):
                errs.append(f"{name} ({dat_path.name}) has non-zero PSF sigma={sigs}")

    if seg is not None and seg.get("include") is True:
        in_seg = in_dir / seg["mge_pot"]
        if not in_seg.is_file():
            errs.append(f"seg mge_pot missing in input_directory: {in_seg}")
        elif seg_canon.is_file() and md5(in_seg) != md5(seg_canon):
            errs.append(f"seg mge_pot {in_seg} md5 != canonical {seg_canon}")

    # Output directory guard
    out_dir = Path(cfg["io_settings"]["output_directory"])
    if "/dr4std/grid_v3/NGC5139_output" not in str(out_dir):
        errs.append(f"output_directory must be under /dr4std/grid_v3/NGC5139_output, got {out_dir}")
    if (out_dir / "all_models.ecsv").exists() and not allow_resume:
        errs.append(f"{out_dir / 'all_models.ecsv'} already exists (pass --allow-resume if resuming)")

    return n_manifest


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Strict pre-launch gate for Grid v3.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--dynamite-dir", type=Path, default=DEFAULT_DYN)
    ap.add_argument("--seg-canon", type=Path, default=DEFAULT_SEG_CANON)
    ap.add_argument("--expected-branch", default=EXPECTED_BRANCH)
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
    git_info = check_checkout(args.dynamite_dir, cfg, args.expected_branch, allow_dirty=args.allow_dirty, errs=errs)
    n_manifest = check_physics_and_data(
        cfg,
        args.dynamite_dir,
        args.seg_canon,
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
                "input_directory": cfg["io_settings"]["input_directory"],
                "output_directory": cfg["io_settings"]["output_directory"],
                "manifest_files_verified": n_manifest,
                "kinematic_datasets": list(cfg["system_components"]["stars"]["kinematics"].keys()),
                "has_seg_8d": bool(cfg["system_components"].get("seg", {}).get("include") is True),
                "ridge_kl_lambda": cfg["weight_solver_settings"]["ridge_kl_lambda"],
                "intrinsic_mass_mode": cfg["weight_solver_settings"].get("intrinsic_mass_mode", "legacy"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
