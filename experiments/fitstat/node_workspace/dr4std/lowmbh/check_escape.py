"""Fast-star escape log P(bound) of the 24 low-M_BH points (information only; points are NOT filtered).
  cd $W/dr4std/lowmbh && PYTHONPATH=$W/dynamite-turbo $W/../ENV_mkl/bin/python check_escape.py
"""
import sys

import numpy as np
from astropy.table import Table

import run_lowmbh as rl

sys.path.insert(0, f"{rl.W}/dr4std/inference")
import active_gp_inference_v2 as ag  # noqa: E402
import dynamite as dyn  # noqa: E402

c = dyn.config_reader.Configuration(rl.GRID + "config_turbo_v3.yaml", reset_logging=False, reset_existing_output=False)
ad = ag.ParameterSpaceAdapter.from_dynamite_config(c, escape_mode="prior")
src = Table.read(rl.GRID_TABLE)
ok = rl.validator(c)
pts = rl.points_a(src) + rl.points_b(src, ok)[0]
best = [{p: float(r[p]) for p in rl.FREE} | {"_tag": "grid:" + d[:14]} for d in rl.ANCHORS for r in src[src["directory"] == d]]
pts = best + pts
theta = np.array([ad.row_to_theta(r) for r in pts])
lp = ad.log_escape_batch(theta)
print(f"log_p_propose = {ad.escape_feasibility.log_p_propose:.3f}")
for r, v in zip(pts, lp, strict=True):
    print(f"{r['_tag']:34s} M_BH={r['m-bh']:8.0f} log P(bound)={v:9.3f}")
