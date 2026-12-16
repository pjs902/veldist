"""D9: per-star (Laplace) rows for the DR4 Gaia veldist pack, K = 27 (the fitted grid), unsharpened and sharpened.

Re-runs omegaCen/dynamite_dataprep/gaia_dr4_veldist.ipynb cells 0..40. NOTHING IS FITTED: the cached solvers
(gaia_dr4_veldist_solvers_cache.pkl) are loaded and the cache key must match, otherwise this stops. The notebook's
write cell is redirected to OUT/<variant>/xwest with star_data=bin_data_list (+ sharpen=True for 'sharp'), then
dynamite_frame.convert_datapack -> OUT/<variant>/xeast (x-East, DYNAMITE frame; the statistic code reads pm1/pm2
in the pack's own frame, so use the xeast copy for DYNAMITE and the xwest copy for raw-data analyses).
Raw per-star data = bin_data_list (pm1, pm2, cov per bin, x-West km/s), also saved as OUT/raw_bins.pkl.

usage (cwd = omegaCen/dynamite_dataprep):  python export_stars_gaia_dr4.py OUTDIR
"""
import json
import os
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

OUT = Path(sys.argv[1]).resolve()
sys.path.insert(0, os.getcwd())
for k in ("DS_PM_MODE", "DS_GAIA_V2", "DS_GAIA_ESCALE"):
    os.environ.pop(k, None)
import dynamite_frame as f  # noqa: E402

cells = json.load(open("gaia_dr4_veldist.ipynb"))["cells"]


def run(sharpen):
    tag = "sharp" if sharpen else "plain"
    ns = {}
    for i, c in enumerate(cells[:41]):
        if c["cell_type"] != "code":
            continue
        src = "\n".join(ln for ln in "".join(c["source"]).splitlines() if not ln.lstrip().startswith(("%", "!")))
        if i == 39:
            old = "if solvers is None:"
            assert old in src
            src = src.replace(old, "assert solvers is not None, 'cache key mismatch: a refit would be needed'\nif False:")
        if i == 40:
            old = 'output_dir=f"NGC5139_input/{PREFIX}_veldist"'
            assert old in src
            src = src.replace(old, f"output_dir={str(OUT / tag / 'xwest')!r}, star_data=bin_data_list, sharpen={sharpen}")
        exec(compile(src, f"gaia_dr4_veldist.ipynb:cell{i}", "exec"), ns)
    assert ns["PREFIX"] == "gaia_dr4" and ns["grid_kwargs"]["n_bins"] == 27
    f.convert_datapack(OUT / tag / "xwest", OUT / tag / "xeast", partial=True)  # Gaia-only pack
    return ns


ns = run(False)
pickle.dump({"bins": ns["bin_data_list"], "K": 27, "frame": "x-West, PA-rotated pm1/pm2, km/s at 5.494 kpc"},
            open(OUT / "raw_bins.pkl", "wb"))
run(True)
print("done", OUT)
