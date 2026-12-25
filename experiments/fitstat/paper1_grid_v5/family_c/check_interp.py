"""Inter-node check of the pfseq interpolation: fixed-structure solves at M_BH between nodes (checks/*.npz from
pf_solve_nodes.py --mbh) vs pfseq.shape(M_BH). Two structures (the bracketing nodes) per M_BH give the structure spread."""

import glob
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pfseq  # noqa: E402
from build_pfseq import DARK, R_AS, enc  # noqa: E402

band = (R_AS >= 0.3) & (R_AS <= 1000.0)
for f in sorted(glob.glob(str(HERE / "checks/base_m*_s*.npz"))):
    z = dict(np.load(f))
    z["r_as"] = z["r_pc"] / (float(z["d_pc"]) * np.pi / 648000.0)
    s = enc(z, DARK) / float(z["mcj"][DARK, -1].sum())
    _, p = pfseq.shape(float(z["mbh"]))
    d = p / s - 1
    print(
        f'{Path(f).stem:22s} max|interp/solve-1| 0.3-1000" {np.abs(d[band]).max():.3f}; at 1,3,10,30,100": '
        + " ".join(f"{np.interp(rr, R_AS, d):+.3f}" for rr in (1, 3, 10, 30, 100))
    )
