"""Dry-load the production config: read config + all kinematic sets (incl. per-star data), no orbits, no solve."""
import os
import sys

import numpy as np

import dynamite as dyn

cfg = sys.argv[1]
os.chdir(os.path.dirname(cfg))
c = dyn.config_reader.Configuration(cfg, reset_logging=True, user_logfile=False, reset_existing_output=False)
for k in c.system.get_unique_triaxial_visible_component().kinematic_data:
    st = getattr(k, "statistic", "diag")
    line = f"{k.name:10s} {type(k).__name__:14s} statistic={st:8s} n_ap={k.n_spatial_bins}"
    if st == "laplace":
        lap = k._lap
        n = len(lap["star_indptr"]) - 1
        line += f" stars={n} h0={np.shape(lap.get('h0', np.nan))}"
    print(line)
print("weight_solver_settings:", {s: c.settings.weight_solver_settings.get(s) for s in
                                  ("gram_blockwise", "pm_laplace_reexpand", "ridge_lambda")})
print("DRYLOAD OK")
