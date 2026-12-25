"""Smoke-test truth: per-aperture summed real kernels of the pack (stand-in for solver h; no solver needed).

python proxy_h_from_pack.py OUT.npz
"""

from __future__ import annotations

import sys

import numpy as np

from make_mock_pack import REAL_PACK


def proxy_h() -> dict[str, np.ndarray]:
    out = {}
    for name, f, pre in (
        ("hst_pm", "hst_veldist_pm_2dhist.npz", "PM"),
        ("gaia_pm", "gaia_veldist_pm_2dhist.npz", "PM"),
        ("veldist", "stars_xeast/veldist_kinematics_stars.npz", "LOS"),
        ("rvs", "stars_xeast/rvs_veldist_kinematics_stars.npz", "LOS"),
    ):
        z = np.load(REAL_PACK / f)
        ap, ptr = z[f"{pre}_star_aperture"], z[f"{pre}_star_indptr"]
        cell, mass = z[f"{pre}_star_cell"], z[f"{pre}_star_mass"]
        ncell = int(z["PM_2dhist"].shape[1]) ** 2 if pre == "PM" else int(cell.max()) + 1
        h = np.zeros((int(ap.max()) + 1, ncell))
        star = np.repeat(np.arange(len(ap)), np.diff(ptr))
        np.add.at(h, (ap[star], cell), mass)
        out[name] = h
    return out


if __name__ == "__main__":
    np.savez_compressed(sys.argv[1], **proxy_h())
