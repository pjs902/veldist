#!/usr/bin/env python3
"""Build a multinomial-floored DYNAMITE input pack (zero free parameters) for A/B testing.

Purpose:
  Creates an isolated input directory (symlinking all non-histogram files from the grid pack)
  where ALL 4 veldist histogram datasets (hst_pm, gaia_pm, veldist/MUSE, rvs) have their
  per-cell uncertainties floored at the independent multinomial sampling uncertainty:

      sigma_eff = max(sigma_veldist, sqrt(max(h, 1/N) / N))

  evaluated in normalised probability-mass space (h = H / sum(H), s = S / sum(H)) and scaled
  back by sum(H) so DYNAMITE's ProperMotions.normalise() recovers sigma_eff identically.

Inputs : --src (default $W/dr4std/grid/input/NGC5139_dr4grid_xeast)
Outputs: --dst (default $W/dr4std/multinomial_ab/input_mfloor) + mfloor_manifest.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
DEFAULT_SRC = W / "dr4std/grid/input/NGC5139_dr4grid_xeast"
DEFAULT_DST = W / "dr4std/multinomial_ab/input_mfloor"

TARGET_2D = ("hst_veldist_pm_2dhist.npz", "gaia_veldist_pm_2dhist.npz")
TARGET_1D = ("veldist_kinematics.ecsv", "rvs_veldist_kinematics.ecsv")


def apply_floor(h_raw: np.ndarray, s_raw: np.ndarray, n_stars: np.ndarray, mode: str = "max") -> tuple[np.ndarray, dict]:
    """Apply multinomial floor along trailing velocity axis(es) of (n_ap, ...)."""
    axes = tuple(range(1, h_raw.ndim))
    sc = np.sum(h_raw, axis=axes, keepdims=True)
    h = h_raw / sc
    s = s_raw / sc
    n_bc = n_stars.reshape((-1,) + (1,) * (h_raw.ndim - 1)).astype(np.float64)
    n_bc = np.maximum(n_bc, 1.0)
    if mode == "max":
        s_fl = np.sqrt(np.maximum(h, 1.0 / n_bc) / n_bc)
    elif mode == "mult":
        s_fl = np.sqrt(np.maximum(h * (1.0 - h), 1.0 / n_bc) / n_bc)
    elif mode == "quad":
        s_fl = np.sqrt(h * (1.0 - h) / n_bc + 1.0 / (n_bc**2))
    else:
        raise ValueError(mode)
    s_new = np.maximum(s, s_fl)
    inflated = s_fl > s
    stats = {
        "n_ap": int(h_raw.shape[0]),
        "n_cells_per_ap": int(np.prod(h_raw.shape[1:])),
        "frac_floored": round(float(inflated.mean()), 4),
        "med_ratio_all": round(float(np.median(s_new / np.maximum(s, 1e-30))), 3),
        "med_ratio_floored": round(float(np.median((s_new / np.maximum(s, 1e-30))[inflated])), 3) if inflated.any() else 1.0,
        "p95_ratio_all": round(float(np.percentile(s_new / np.maximum(s, 1e-30), 95)), 3),
        "med_N_s2_over_h_before": round(float(np.median((n_bc * s**2) / np.maximum(h, 1e-30))), 4),
        "med_N_s2_over_h_after": round(float(np.median((n_bc * s_new**2) / np.maximum(h, 1e-30))), 4),
    }
    return s_new * sc, stats


def build_pack(src: Path, dst: Path, mode: str = "max") -> dict:
    dst.mkdir(parents=True, exist_ok=True)
    skip = set(TARGET_2D) | set(TARGET_1D)
    for item in sorted(src.iterdir()):
        if item.name in skip:
            continue
        link = dst / item.name
        if link.exists() or link.is_symlink():
            link.unlink()
        os.symlink(item.resolve(), link)

    manifest = {"src": str(src), "dst": str(dst), "mode": mode, "datasets": {}}

    for fn in TARGET_2D:
        z = np.load(src / fn)
        data = {k: z[k] for k in z.files}
        h_raw = np.asarray(data["PM_2dhist"], dtype=np.float64)
        s_raw = np.asarray(data["PM_2dhist_sigma"], dtype=np.float64)
        n_stars = np.asarray(data["nstarbin"], dtype=np.float64)
        s_new, st = apply_floor(h_raw, s_raw, n_stars, mode=mode)
        data["PM_2dhist_sigma"] = s_new
        np.savez(dst / fn, **data)
        manifest["datasets"][fn] = st
        print(f"[mfloor] {fn}: {st}", flush=True)

    for fn in TARGET_1D:
        tbl = Table.read(src / fn)
        lcols = [c for c in tbl.colnames if c.startswith("losvd_")]
        dcols = [c for c in tbl.colnames if c.startswith("dlosvd_")]
        assert len(lcols) == len(dcols) and len(lcols) > 0, (fn, lcols, dcols)
        h_raw = np.column_stack([np.asarray(tbl[c], dtype=np.float64) for c in lcols])
        s_raw = np.column_stack([np.asarray(tbl[c], dtype=np.float64) for c in dcols])
        n_stars = np.asarray(tbl["bin_flux"], dtype=np.float64)
        s_new, st = apply_floor(h_raw, s_raw, n_stars, mode=mode)
        for j, c in enumerate(dcols):
            tbl[c] = s_new[:, j]
        tbl.write(dst / fn, format="ascii.ecsv", overwrite=True)
        manifest["datasets"][fn] = st
        print(f"[mfloor] {fn}: {st}", flush=True)

    (dst / "mfloor_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--dst", type=Path, default=DEFAULT_DST)
    ap.add_argument("--mode", choices=("max", "mult", "quad"), default="max")
    args = ap.parse_args()
    build_pack(args.src, args.dst, mode=args.mode)


if __name__ == "__main__":
    main()
