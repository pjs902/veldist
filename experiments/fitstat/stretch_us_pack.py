"""All-unsharpened stretched pack for the A-prime stretch ray (docs/ml-reuse-investigation.md, "A-prime stretch ray").

    python stretch_us_pack.py SHARP_REPLACE OUT_REPLACE UNSHARP_PY PROD_US_DIR

SHARP_REPLACE: an existing ml_stretch_pack.py output (the four replaced files + stretch_meta.npz; sharpened rows,
frozen s = 1 star set, stretched expansion points). Numpy only: runs on the node.
OUT_REPLACE gets the same four files with the star rows unsharpened (rows @ S^-1 via unsharpen_star_rows.py, the tool
that made the Gaia/MUSE _unsharpened files of the production us pack; HST reproduces its true unsharpened rows to
1.3e-6), the LVM file unchanged (no star rows) and a stretch_meta.npz whose E0 is recomputed on the unsharpened rows
(E0 = -2 sum ln(row . h0) depends on the rows; the Jacobian and h0 do not). Names are those the us config reads.
At s = 1 the HST round trip is checked against PROD_US_DIR's true unsharpened HST file (unsharpen_star_rows' CHECK).
"""
import subprocess
import shutil
import sys
from pathlib import Path

import numpy as np

sharp, out, unsharp_py, prod_us = map(Path, sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
FILES = (("hst_veldist_pm_2dhist.npz", "hst_veldist_pm_2dhist_unsharpened.npz", "PM", 2, "hst"),
         ("gaia_veldist_pm_2dhist.npz", "gaia_veldist_pm_2dhist_unsharpened.npz", "PM", 2, "gaia"),
         ("veldist_kinematics_stars.npz", "veldist_kinematics_stars_unsharpened.npz", "LOS", 1, "veldist"))
meta = dict(np.load(sharp / "stretch_meta.npz"))
S = float(meta["stretch"])


def e0(z, pre):
    ptr, cell, mass, ap = (z[f"{pre}_star_{k}"] for k in ("indptr", "cell", "mass", "aperture"))
    h0 = z[f"{pre}_lap_h0"].reshape(len(z[f"{pre}_lap_h0"]), -1)
    seg = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    p = np.bincount(seg, mass.astype(np.float64) * h0[ap[seg], cell], minlength=len(ptr) - 1)
    assert np.all(p > 0), (pre, int((p <= 0).sum()))
    return float(-2 * np.sum(np.log(p)))


for src, dst, pre, nd, key in FILES:
    cmd = [sys.executable, "-u", str(unsharp_py), str(sharp / src), str(out / dst), pre, str(nd)]
    if key == "hst" and S == 1.0:
        cmd.append(str(prod_us / dst))
    subprocess.run(cmd, check=True)
    z = np.load(out / dst)
    assert not bool(z[f"{pre}_star_sharpened"]) and np.isclose(float(z["stretch"]) if "stretch" in z else 1.0, S)
    old = meta[f"e0_{key}"]
    meta[f"e0_{key}"] = e0(z, pre)
    print(f"{key}: E0 sharpened {old:.1f} -> unsharpened {meta[f'e0_{key}']:.1f}", flush=True)
shutil.copyfile(sharp / "lvm_kins.ecsv", out / "lvm_kins.ecsv")
np.savez(out / "stretch_meta.npz", **meta)
print(f"s = {S:.6f}; jacobian {sum(float(meta[k]) for k in meta if k.startswith('jac_')):.1f}")
