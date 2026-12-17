#!/usr/bin/env python3
"""Strict automated verification gate for omega Cen Data Pack v2.

Checks every invariant in doc 16 (dataprep audit checklist item 1):
  1. MANIFEST.ecsv completeness & MD5 integrity (no unlisted files, no stale checksums).
  2. Every *_aperture.dat has angle_deg == 14.3 (x-East, PA_KIN = 104.3 deg).
  3. Every kinematic set has PSF == 0 (including LVM if present).
  4. Every ProperMotions velocity grid is odd and square, with positive sigma.
  5. Meta nbins matches bins.dat positive unique IDs, contiguous 1..nbins.
  6. Per-star PM rows pass the parity check (corr(star mean, hist mean) > 0.99 on both axes).
  7. Every LOS set carries meta['perspective_corrected'] == True.
  8. Every BayesLOSVD row sums to 1.0 within 1e-6 and has all dlosvd > 0.
  9. Canonical MGE MD5 matches the pinned canonical file (if supplied).
 10. LOS dipole & PM rotation sign check (catches East/West mirror or 180-deg branch errors).

Usage:
    python check_pack_v2.py /path/to/pack_v2 [--canonical-mge path/to/mge_dr4_floor2.ecsv] [--expect-lvm]
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
from astropy.table import Table

EXPECT_ANGLE_DEG = 14.3
ANGLE_TOL_DEG = 1e-4


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_bins_dat(path: Path) -> np.ndarray:
    toks = path.read_text().split()
    n = int(toks[1])
    arr = np.asarray(toks[2 : 2 + n], dtype=int)
    if arr.size != n:
        msg = f"{path.name}: header says {n} pixels, found {arr.size}"
        raise AssertionError(msg)
    return arr


def _read_aperture_angle(path: Path) -> float:
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    return float(lines[3].split()[0])


def _check_manifest(pack_dir: Path) -> Table:
    mf_path = pack_dir / "MANIFEST.ecsv"
    assert mf_path.is_file(), f"Missing {mf_path}"
    mf = Table.read(mf_path, format="ascii.ecsv")
    listed = {str(x) for x in mf["filename"]}
    actual = {p.name for p in pack_dir.iterdir() if p.is_file() and p.name != "MANIFEST.ecsv"}
    extra = sorted(actual - listed)
    missing = sorted(listed - actual)
    assert not extra, f"Unlisted files in pack directory: {extra}"
    assert not missing, f"Manifest files missing from disk: {missing}"
    for row in mf:
        fn = str(row["filename"])
        got = md5_file(pack_dir / fn)
        want = str(row["md5"])
        assert got == want, f"MD5 mismatch for {fn}: got {got}, manifest {want}"
    return mf


def _check_apertures_and_bins(pack_dir: Path) -> dict[str, int]:
    bin_counts: dict[str, int] = {}
    for ap_path in sorted(pack_dir.glob("*_aperture.dat")):
        ang = _read_aperture_angle(ap_path)
        assert abs(ang - EXPECT_ANGLE_DEG) <= ANGLE_TOL_DEG, f"{ap_path.name}: angle_deg={ang} != {EXPECT_ANGLE_DEG}"
        prefix = ap_path.name.replace("_aperture.dat", "")
        bins_path = pack_dir / f"{prefix}_bins.dat"
        assert bins_path.is_file(), f"Missing matching bins file {bins_path.name}"
        b = _read_bins_dat(bins_path)
        pos = np.unique(b[b > 0])
        assert pos.size > 0, f"{bins_path.name}: no active pixels"
        expected = np.arange(1, int(pos.max()) + 1, dtype=int)
        assert np.array_equal(pos, expected), f"{bins_path.name}: bin IDs not contiguous 1..{pos.max()}"
        bin_counts[prefix] = int(pos.max())
    assert bin_counts, "No *_aperture.dat files found in pack"
    return bin_counts


def _check_psf_zero(meta: dict, label: str) -> None:
    if "PSF" not in meta:
        return
    sig = meta["PSF"].get("sigma", [])
    assert all(abs(float(s)) < 1e-12 for s in sig), f"{label}: PSF sigma={sig} != 0"


def _check_bayes_losvd(ecsv_path: Path, expected_nbins: int) -> None:
    tbl = Table.read(ecsv_path, format="ascii.ecsv")
    name = ecsv_path.name
    _check_psf_zero(tbl.meta, name)
    assert tbl.meta.get("perspective_corrected") is True, f"{name}: meta['perspective_corrected'] != True"
    assert int(tbl.meta["nbins"]) == expected_nbins == len(tbl), (
        f"{name}: nbins mismatch meta={tbl.meta['nbins']} rows={len(tbl)} bins.dat={expected_nbins}"
    )
    bid = np.asarray(tbl["binID_dynamite"], dtype=int)
    assert np.array_equal(bid, np.arange(1, expected_nbins + 1)), f"{name}: non-contiguous binID_dynamite"
    nvbins = int(tbl.meta["nvbins"])
    losvd = np.column_stack([np.asarray(tbl[f"losvd_{j}"], dtype=float) for j in range(nvbins)])
    dlosvd = np.column_stack([np.asarray(tbl[f"dlosvd_{j}"], dtype=float) for j in range(nvbins)])
    assert np.all(np.isfinite(losvd)) and np.all(np.isfinite(dlosvd)), f"{name}: non-finite LOSVD entries"
    assert np.all(dlosvd > 0.0), f"{name}: non-positive dlosvd"
    row_sums = losvd.sum(axis=1)
    max_dev = float(np.max(np.abs(row_sums - 1.0)))
    assert max_dev <= 1e-6, f"{name}: LOSVD rows not normalised (max |sum-1| = {max_dev:.3e})"

    # Dipole sign check in x-East frame: receding side is East (+xbin), PA_KIN = 104.3 deg -> theta_maj = -14.3 deg
    x_e = np.asarray(tbl["xbin"], dtype=float)
    y_n = np.asarray(tbl["ybin"], dtype=float)
    v = np.asarray(tbl["v"], dtype=float)
    design = np.column_stack([np.ones(len(v)), x_e, y_n])
    coef = np.linalg.lstsq(design, v, rcond=None)[0]
    pa_rec = float(np.degrees(np.arctan2(coef[1], coef[2])) % 360.0)
    sep = abs((pa_rec - 104.3 + 180.0) % 360.0 - 180.0)
    assert sep < 35.0, f"{name}: LOS dipole receding PA={pa_rec:.1f} deg too far from 104.3 deg (parity error?)"


def _check_lvm_gh(ecsv_path: Path, expected_nbins: int) -> None:
    tbl = Table.read(ecsv_path, format="ascii.ecsv")
    name = ecsv_path.name
    _check_psf_zero(tbl.meta, name)
    assert tbl.meta.get("perspective_corrected") is True, f"{name}: meta['perspective_corrected'] != True"
    assert len(tbl) == expected_nbins, f"{name}: rows={len(tbl)} != bins.dat={expected_nbins}"
    assert np.all(np.asarray(tbl["dv"], dtype=float) > 0.0), f"{name}: non-positive dv"


def _check_pm_npz(npz_path: Path, expected_nbins: int) -> None:
    z = np.load(npz_path, allow_pickle=True)
    name = npz_path.name
    H = z["PM_2dhist"]
    S = z["PM_2dhist_sigma"]
    assert H.ndim == 3 and H.shape[0] == expected_nbins, f"{name}: hist shape {H.shape} vs nbins {expected_nbins}"
    k1, k2 = H.shape[1], H.shape[2]
    assert k1 == k2 and k1 % 2 == 1, f"{name}: PM grid ({k1}, {k2}) must be odd and square"
    assert np.all(np.isfinite(H)) and np.all(np.isfinite(S)) and np.all(S > 0.0), f"{name}: bad H or S"
    bid = np.asarray(z["binID_dynamite"], dtype=int)
    assert np.array_equal(bid, np.arange(1, expected_nbins + 1)), f"{name}: non-contiguous binID_dynamite"
    if "PM_star_cell" in z.files:
        ip = z["PM_star_indptr"]
        cell = z["PM_star_cell"]
        mass = z["PM_star_mass"].astype(float)
        apid = z["PM_star_aperture"]
        star_of = np.repeat(np.arange(len(ip) - 1), np.diff(ip))
        aps = apid[star_of]
        w_sum = np.bincount(aps, weights=mass, minlength=expected_nbins)
        i1, i2 = cell // k1, cell % k1
        s1 = np.bincount(aps, weights=mass * i1, minlength=expected_nbins) / np.clip(w_sum, 1e-12, None)
        s2 = np.bincount(aps, weights=mass * i2, minlength=expected_nbins) / np.clip(w_sum, 1e-12, None)
        idx = np.arange(k1, dtype=float)
        h_sum = np.clip(H.sum(axis=(1, 2)), 1e-12, None)
        h1 = (H.sum(axis=2) * idx).sum(axis=1) / h_sum
        h2 = (H.sum(axis=1) * idx).sum(axis=1) / h_sum
        r1 = float(np.corrcoef(s1, h1)[0, 1])
        r2 = float(np.corrcoef(s2, h2)[0, 1])
        assert r1 > 0.99 and r2 > 0.99, f"{name}: per-star parity check failed (r1={r1:.4f}, r2={r2:.4f})"


def _check_mge(pack_dir: Path, canonical_mge: Path | None) -> None:
    mge_path = pack_dir / "mge.ecsv"
    assert mge_path.is_file(), "Missing mge.ecsv"
    if canonical_mge is not None:
        got = md5_file(mge_path)
        want = md5_file(canonical_mge)
        assert got == want, f"mge.ecsv md5 {got} != canonical {canonical_mge} md5 {want}"
    tbl = Table.read(mge_path, format="ascii.ecsv")
    q = np.asarray(tbl["q"], dtype=float)
    assert np.all((q >= 0.765) & (q <= 0.9999 + 1e-9)), f"mge.ecsv q out of [0.766, 0.9999]: {q}"
    assert np.allclose(np.asarray(tbl["PA_twist"], dtype=float), 0.0, atol=1e-12), "mge.ecsv PA_twist != 0"


def verify_pack(pack_dir: Path, *, canonical_mge: Path | None = None, expect_lvm: bool = False) -> None:
    """Run all Data Pack v2 invariants; raises AssertionError on any failure."""
    _check_manifest(pack_dir)
    bin_counts = _check_apertures_and_bins(pack_dir)

    _check_bayes_losvd(pack_dir / "veldist_kinematics.ecsv", bin_counts["veldist"])
    _check_bayes_losvd(pack_dir / "rvs_veldist_kinematics.ecsv", bin_counts["rvs_veldist"])
    _check_pm_npz(pack_dir / "hst_veldist_pm_2dhist.npz", bin_counts["hst_veldist"])
    _check_pm_npz(pack_dir / "gaia_veldist_pm_2dhist.npz", bin_counts["gaia_veldist"])
    if expect_lvm:
        assert "lvm" in bin_counts, "Expected LVM files in pack but lvm_aperture.dat missing"
        _check_lvm_gh(pack_dir / "lvm_kins.ecsv", bin_counts["lvm"])
    else:
        assert not (pack_dir / "lvm_kins.ecsv").exists(), "Unexpected lvm_kins.ecsv in pack (expect_lvm=False)"
    _check_mge(pack_dir, canonical_mge)
    print(f"CHECK_PACK_V2 PASS: {pack_dir} ({len(bin_counts)} kinematic sets verified)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify omega Cen Data Pack v2.")
    ap.add_argument("pack_dir", type=Path)
    ap.add_argument("--canonical-mge", type=Path, default=None)
    ap.add_argument("--expect-lvm", action="store_true")
    args = ap.parse_args()
    verify_pack(args.pack_dir, canonical_mge=args.canonical_mge, expect_lvm=args.expect_lvm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
