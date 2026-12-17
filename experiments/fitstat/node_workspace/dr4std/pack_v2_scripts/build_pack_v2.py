#!/usr/bin/env python3
"""Deterministic, manifest-tracked builder for omega Cen Data Pack v2.

Replaces the ad hoc ``$W/dr4std/mkpack_grid.py`` script with a clean builder that:
  - Never modifies the production pack.
  - Copies ONLY the files read by the DYNAMITE config (no stale .bak / _v4 / _unsharpened files).
  - Supports one-argument swapping of HST PM files (``--hst-dir``) so the elliptical DR4
    add-back pack drops straight in without editing the builder.
  - Pins the canonical MGE (``mge_dr4_floor2.ecsv`` with corrected header and centre note).
  - Normalises BayesLOSVD rows to sum to 1 (scaling dlosvd identically) if not already normalised.
  - Writes ``MANIFEST.ecsv`` (filename, md5, size_bytes, role, source_path, producing_script, commit).
  - Runs ``check_pack_v2.verify_pack`` as a mandatory post-build gate.

Example:
    python build_pack_v2.py \
        --prod-pack $W/dr4std/grid/input/NGC5139_dr4grid_xeast \
        --muse-dir  $W/dr4std/pack_v2_work/muse_xeast \
        --rvs-dir   $W/dr4std/pack_v2_work/rvs_xeast \
        --mge-file  /path/to/numdens/mge/products/mge_dr4_floor2.ecsv \
        --out       $W/dr4std/pack_v2
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from astropy.table import Table

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_pack_v2 as cp  # noqa: E402


def _git_commit(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _copy_and_record(
    src: Path,
    dst: Path,
    role: str,
    producer: str,
    commit: str,
    rows: list[dict[str, object]],
) -> None:
    if not src.is_file():
        msg = f"Missing required source file for {role}: {src}"
        raise FileNotFoundError(msg)
    shutil.copy2(src, dst)
    rows.append(
        {
            "filename": dst.name,
            "md5": cp.md5_file(dst),
            "size_bytes": int(dst.stat().st_size),
            "role": role,
            "source_path": str(src.resolve()),
            "producing_script": producer,
            "commit": commit,
        }
    )


def _normalise_bayes_ecsv_inplace(path: Path) -> None:
    tbl = Table.read(path, format="ascii.ecsv")
    nvbins = int(tbl.meta["nvbins"])
    losvd = np.column_stack([np.asarray(tbl[f"losvd_{j}"], dtype=float) for j in range(nvbins)])
    dlosvd = np.column_stack([np.asarray(tbl[f"dlosvd_{j}"], dtype=float) for j in range(nvbins)])
    sums = losvd.sum(axis=1, keepdims=True)
    if not np.allclose(sums, 1.0, atol=1e-12):
        losvd = losvd / sums
        dlosvd = dlosvd / sums
        for j in range(nvbins):
            tbl[f"losvd_{j}"] = losvd[:, j]
            tbl[f"dlosvd_{j}"] = dlosvd[:, j]
    tbl.meta["losvd_rows_normalised"] = True
    tbl.meta["PSF"] = {"sigma": [0.0], "weight": [1.0]}
    tbl.write(str(path), format="ascii.ecsv", overwrite=True)


def _annotate_sbh_mge(src: Path, dst: Path) -> None:
    """Copy sBH MGE and append an accurate distance provenance comment (5.43 vs 5.494 kpc)."""
    tbl = Table.read(src, format="ascii.ecsv")
    comments = list(tbl.meta.get("comments", []))
    note = (
        "Distance note (Pack v2 audit, doc 16): surface density carried from D = 5.43 kpc with "
        "sigma fixed in arcsec; at Paper 1 D = 5.494 kpc this scales M_sBH,tot by (5.494/5.43)^2 = 1.0237 "
        "(+2.4%, absorbed by free mscale)."
    )
    if not any("Pack v2 audit" in str(c) for c in comments):
        comments.append(note)
    tbl.meta["comments"] = comments
    tbl.write(str(dst), format="ascii.ecsv", overwrite=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build manifest-tracked omega Cen Data Pack v2.")
    ap.add_argument("--prod-pack", type=Path, required=True, help="Production pack (read-only fallback)")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for pack v2")
    ap.add_argument(
        "--hst-dir", type=Path, default=None, help="Directory supplying HST PM files (default: --prod-pack)"
    )
    ap.add_argument(
        "--gaia-dir", type=Path, default=None, help="Directory supplying Gaia DR4 PM files (default: --prod-pack)"
    )
    ap.add_argument(
        "--muse-dir", type=Path, required=True, help="Directory supplying perspective-corrected MUSE x-East files"
    )
    ap.add_argument(
        "--rvs-dir", type=Path, required=True, help="Directory supplying perspective-corrected RVS x-East files"
    )
    ap.add_argument("--mge-file", type=Path, required=True, help="Canonical MGE ECSV file")
    ap.add_argument(
        "--sbh-mge-file", type=Path, default=None, help="sBH MGE file (default: prod-pack/mge_sbh_cmc5e3.ecsv)"
    )
    ap.add_argument("--seg-mge-file", type=Path, default=None, help="Optional Option-B mass-segregation MGE file")
    ap.add_argument(
        "--include-lvm", action="store_true", help="Include LVM GaussHermite set (default: dropped per Task 1)"
    )
    ap.add_argument("--lvm-dir", type=Path, default=None, help="Directory supplying LVM files if --include-lvm is set")
    ap.add_argument(
        "--include-stars", action="store_true", help="Also include per-star *_stars.npz sidecars for paper 2"
    )
    ap.add_argument("--overwrite", action="store_true", help="Replace existing --out directory")
    return ap.parse_args()


def _stage_output_dir(out_dir: Path, prod_pack: Path, *, overwrite: bool) -> None:
    if out_dir.resolve() == prod_pack.resolve():
        msg = "Refusing to overwrite production pack directory!"
        raise ValueError(msg)
    if out_dir.exists():
        if not overwrite:
            msg = f"Output directory already exists (pass --overwrite to rebuild): {out_dir}"
            raise FileExistsError(msg)
        # Remove only top-level pack files/symlinks; preserve any staging subdirs (e.g. pack_v2/hst/)
        for p in out_dir.iterdir():
            if p.is_file() or p.is_symlink():
                p.unlink()
    else:
        out_dir.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    _stage_output_dir(args.out, args.prod_pack, overwrite=args.overwrite)
    commit = _git_commit(HERE.parent)
    hst_dir = args.hst_dir or args.prod_pack
    gaia_dir = args.gaia_dir or args.prod_pack
    sbh_src = args.sbh_mge_file or (args.prod_pack / "mge_sbh_cmc5e3.ecsv")
    rows: list[dict[str, object]] = []

    # 1. HST PM (one-argument swap via --hst-dir)
    hst_prod = "hst_elliptical_addback" if args.hst_dir is not None else "hst_veldist.ipynb (production pack)"
    for fn in ("hst_veldist_pm_2dhist.npz", "hst_veldist_aperture.dat", "hst_veldist_bins.dat"):
        _copy_and_record(hst_dir / fn, args.out / fn, "hst_pm", hst_prod, commit, rows)

    # 2. Gaia DR4 PM
    gaia_prod = "gaia_dr4_pm_cut" if args.gaia_dir is not None else "gaia_dr4_veldist.ipynb + dr4_inner300.py"
    for fn in ("gaia_veldist_pm_2dhist.npz", "gaia_veldist_aperture.dat", "gaia_veldist_bins.dat"):
        _copy_and_record(gaia_dir / fn, args.out / fn, "gaia_pm", gaia_prod, commit, rows)

    # 3. MUSE 1D BayesLOSVD (perspective-corrected, v_sys fitted, row-normalised)
    for fn in ("veldist_kinematics.ecsv", "veldist_aperture.dat", "veldist_bins.dat"):
        dst = args.out / fn
        shutil.copy2(args.muse_dir / fn, dst)
        if fn.endswith(".ecsv"):
            _normalise_bayes_ecsv_inplace(dst)
        rows.append(
            {
                "filename": fn,
                "md5": cp.md5_file(dst),
                "size_bytes": int(dst.stat().st_size),
                "role": "muse_los",
                "source_path": str((args.muse_dir / fn).resolve()),
                "producing_script": "dynamite_dataprep/build_muse_los_pack.py",
                "commit": commit,
            }
        )
    if args.include_stars and (args.muse_dir / "veldist_kinematics_stars.npz").is_file():
        _copy_and_record(
            args.muse_dir / "veldist_kinematics_stars.npz",
            args.out / "veldist_kinematics_stars.npz",
            "muse_los_stars",
            "dynamite_dataprep/build_muse_los_pack.py",
            commit,
            rows,
        )

    # 4. Gaia DR4 RVS 1D BayesLOSVD (perspective-corrected, v_sys fitted, row-normalised)
    for fn in ("rvs_veldist_kinematics.ecsv", "rvs_veldist_aperture.dat", "rvs_veldist_bins.dat"):
        dst = args.out / fn
        shutil.copy2(args.rvs_dir / fn, dst)
        if fn.endswith(".ecsv"):
            _normalise_bayes_ecsv_inplace(dst)
        rows.append(
            {
                "filename": fn,
                "md5": cp.md5_file(dst),
                "size_bytes": int(dst.stat().st_size),
                "role": "rvs_los",
                "source_path": str((args.rvs_dir / fn).resolve()),
                "producing_script": "dynamite_dataprep/build_rvs_los_pack.py",
                "commit": commit,
            }
        )
    if args.include_stars and (args.rvs_dir / "rvs_veldist_kinematics_stars.npz").is_file():
        _copy_and_record(
            args.rvs_dir / "rvs_veldist_kinematics_stars.npz",
            args.out / "rvs_veldist_kinematics_stars.npz",
            "rvs_los_stars",
            "dynamite_dataprep/build_rvs_los_pack.py",
            commit,
            rows,
        )

    # 5. Optional LVM (omitted by default if Task 1 drops LVM)
    if args.include_lvm:
        lvm_dir = args.lvm_dir or args.prod_pack
        for fn in ("lvm_kins.ecsv", "lvm_aperture.dat", "lvm_bins.dat"):
            _copy_and_record(lvm_dir / fn, args.out / fn, "lvm_los", "LVM/combined_map/map.ipynb", commit, rows)

    # 6. Canonical MGE + sBH MGE (+ optional Option-B seg MGE)
    _copy_and_record(
        args.mge_file, args.out / "mge.ecsv", "mge_lum_pot", "numdens/mge/products/mge_dr4_floor2.ecsv", commit, rows
    )
    sbh_dst = args.out / "mge_sbh_cmc5e3.ecsv"
    _annotate_sbh_mge(sbh_src, sbh_dst)
    rows.append(
        {
            "filename": sbh_dst.name,
            "md5": cp.md5_file(sbh_dst),
            "size_bytes": int(sbh_dst.stat().st_size),
            "role": "mge_sbh",
            "source_path": str(sbh_src.resolve()),
            "producing_script": "build_pack_v2.py (annotated from production mge_sbh_cmc5e3.ecsv)",
            "commit": commit,
        }
    )
    if args.seg_mge_file is not None:
        _copy_and_record(args.seg_mge_file, args.out / args.seg_mge_file.name, "mge_seg", "option_b_ml", commit, rows)

    # 7. Write MANIFEST.ecsv and run verification gate
    mf = Table(rows)
    mf.meta["pack_version"] = "v2"
    mf.meta["builder_script"] = "dynamite_dataprep/build_pack_v2.py"
    mf.meta["builder_commit"] = commit
    mf.meta["include_lvm"] = bool(args.include_lvm)
    mf.meta["hst_source"] = str(hst_dir.resolve())
    mf.write(str(args.out / "MANIFEST.ecsv"), format="ascii.ecsv", overwrite=True)

    cp.verify_pack(args.out, canonical_mge=args.mge_file, expect_lvm=args.include_lvm)
    print(f"Built Data Pack v2 ({len(rows)} files + MANIFEST.ecsv) -> {args.out}")


if __name__ == "__main__":
    main()
