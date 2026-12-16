"""Standard-route (statistic 'diag') re-solve of one model in a private copy, for the DR4 paper-candidate smoke tests.
Same pattern as regrid_one.py (which is Laplace-only): load config, find the model row, check the library marker,
NNLS.solve with ignore_existing_weights, save weights and chi2.
    python diag_solve_one.py PRIV_CONFIG MODEL_DIRECTORY OUT.npz
"""
import sys
sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith")
import grid_env  # noqa: F401,E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import dynamite as dyn  # noqa: E402
from dynamite import weight_solvers as wsmod  # noqa: E402

cfg, mdir, out_path = sys.argv[1:4]
os.chdir(Path(cfg).parent)
c = dyn.config_reader.Configuration(cfg, reset_logging=True, user_logfile=False, reset_existing_output=False)
rows = [i for i, d in enumerate(c.all_models.table["directory"]) if d.rstrip("/") == mdir.rstrip("/")]
assert len(rows) == 1, mdir
row = c.all_models.table[rows[0]]
model = c.all_models.get_model_from_row(rows[0])
assert "/veldist-fitstat/dr4std/" in model.directory, model.directory  # private copies only
orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
assert orblib._orblib_marker_matches_parset()
kin = c.system.get_unique_triaxial_visible_component().kinematic_data
stat = {k.name: getattr(k, "statistic", "diag") for k in kin}
assert all(v == "diag" for v in stat.values()), stat
ws = wsmod.NNLS(config=c, model=model)
t0 = time.time()
res = ws.solve(orblib, ignore_existing_weights=True)
t_solve = time.time() - t0
w, chi2_tot, chi2_kin = res[:3]
extra = res[3] if len(res) > 3 else None
print(f"{mdir}: solve {t_solve / 3600:.2f} h; chi2_tot {chi2_tot:.2f} chi2_kin {chi2_kin:.2f}; per-set {extra}", flush=True)
np.savez(out_path, directory=mdir, params=str({k: float(row[k]) for k in row.colnames
                                                 if np.issubdtype(np.asarray(row[k]).dtype, np.number)}),
         w_new=np.asarray(w, float), chi2_tot=float(chi2_tot), chi2_kin=float(chi2_kin), per_set=str(extra),
         statistic=str(stat), t_solve=t_solve)
