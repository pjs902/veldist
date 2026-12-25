"""Build a parametric-bootstrap (mock) copy of pack_v3_bright_core.

Every real star keeps its aperture, position and error covariance. Its true velocity is drawn
from the truth model's normalised cell masses h_a / sum(h_a) of that aperture (uniform in the
cell), the star's own Gaussian error is added, and the kernel row is rebuilt by the REAL builder
(build_pack_v3_bright_core.py): its _build_exact_2d_csr / _build_exact_1d_csr are wrapped so only
the velocities are replaced, then its main() runs unchanged into the mock directory. So HST, MUSE
and Gaia PM share the builder's binning, kernel, truncation and histogram code exactly.
Only RVS needs special handling (raw v, err are not available): see _mock_rvs.

Usage (node, ENV_mkl python, small memory, a few minutes):
  python make_mock_pack.py --h-npz truth_h.npz --seed 1 --out PACKDIR
  python make_mock_pack.py --truth-model-dir D --config C --workdir SCR --seed 1 --out PACKDIR
(the second form captures h itself; cache it with capture_model_h.py to reuse across seeds).
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import shutil
import types

import numpy as np
from astropy.table import Table

from mock_draw import mock_los_velocities, mock_pm_bins, recover_gaussian_1d

PACK_SCRIPTS = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/pack_v3_scripts")
REAL_PACK = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/pack_v3_bright_core")


def load_builder(path: Path = PACK_SCRIPTS / "build_pack_v3_bright_core.py") -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("bld_v3", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mock_rvs(build1d, h: np.ndarray, seed: int, pack: Path, out: Path) -> dict[str, int]:
    """RVS: invert each real kernel row to (v, err), redraw v from h, rebuild with the builder's 1D code."""
    tbl = Table.read(pack / "rvs_veldist_kinematics.ecsv")
    vcent = np.asarray(tbl.meta["vcent"], dtype=np.float64)
    dv = float(tbl.meta["dv"])
    z = np.load(pack / "stars_xeast" / "rvs_veldist_kinematics_stars.npz")
    ap, ptr, cell, mass = z["LOS_star_aperture"], z["LOS_star_indptr"], z["LOS_star_cell"], z["LOS_star_mass"]
    rec = [recover_gaussian_1d(cell[ptr[i] : ptr[i + 1]], mass[ptr[i] : ptr[i + 1]], vcent, dv) for i in range(len(ap))]
    err = np.array([r[1] for r in rec])
    fitted = np.array([r[2] for r in rec])
    v = mock_los_velocities(ap, err, h, vcent, dv, np.random.default_rng([seed, 3]))
    stars, losvd, elosvd, nstar = build1d(ap, v, err, vcent, dv, len(tbl))  # noqa: SLF001
    for j in range(losvd.shape[1]):
        tbl[f"losvd_{j}"] = losvd[:, j]
        tbl[f"dlosvd_{j}"] = elosvd[:, j]
    tbl["bin_flux"] = nstar.astype(np.float64)
    tbl.write(out / "rvs_veldist_kinematics.ecsv", format="ascii.ecsv", overwrite=True)
    np.savez_compressed(out / "stars_xeast" / "rvs_veldist_kinematics_stars.npz", **stars)
    return {"rvs_stars": len(ap), "rvs_moment_estimate_rows": int((~fitted).sum())}


def build_mock_pack(h: dict[str, np.ndarray], seed: int, out: Path, real_pack: Path = REAL_PACK) -> dict[str, int]:
    out = out.resolve()
    if out == real_pack.resolve():
        msg = "refusing to overwrite the real pack"
        raise ValueError(msg)
    bld = load_builder()
    bld.OUT_DIR, bld.STAR_DIR = out, out / "stars_xeast"
    orig2d, orig1d = bld._build_exact_2d_csr, bld._build_exact_1d_csr  # noqa: SLF001
    pm_order = iter(["hst_pm", "gaia_pm"])  # call order inside the builder's main()

    def wrap2d(bins, width, n_bins, *, flip_vx=False):  # noqa: ANN001, ANN202
        name = next(pm_order)
        rng = np.random.default_rng([seed, 1 if name == "hst_pm" else 2])
        return orig2d(
            mock_pm_bins(bins, h[name], width, n_bins, flip_vx=flip_vx, rng=rng), width, n_bins, flip_vx=flip_vx
        )

    def wrap1d(ap, v, e, vcent, dv, n_ap):  # noqa: ANN001, ANN202
        v_new = mock_los_velocities(ap, e, h["veldist"], vcent, dv, np.random.default_rng([seed, 0]))
        return orig1d(ap, v_new, e, vcent, dv, n_ap)

    bld._build_exact_2d_csr, bld._build_exact_1d_csr = wrap2d, wrap1d  # noqa: SLF001
    bld.main()
    info = _mock_rvs(orig1d, h["rvs"], seed, real_pack, out)
    for f in real_pack.rglob("*"):  # every pack file the builder does not write is copied unchanged
        dst = out / f.relative_to(real_pack)
        if f.is_file() and not dst.exists():
            shutil.copy2(f, dst)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--h-npz")
    ap.add_argument("--truth-model-dir")
    ap.add_argument("--config")
    ap.add_argument("--workdir")
    a = ap.parse_args()
    if a.h_npz:
        h = dict(np.load(a.h_npz))
    else:
        from capture_model_h import capture_h  # noqa: PLC0415

        h = capture_h(a.config, Path(a.truth_model_dir), Path(a.workdir), 8)
        np.savez_compressed(Path(a.out).with_suffix(".h.npz"), **h)
    print(build_mock_pack(h, a.seed, Path(a.out)))


if __name__ == "__main__":
    main()
