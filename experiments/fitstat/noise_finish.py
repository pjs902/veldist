"""Finish a noise-replica library whose integration completed but whose intrinsic-mass step failed (the 1e-6-perturbed
parset np.allclose-matches its source row, so DYNAMITE wrote mass_radmass to the source row's orblib dir; noise/<name>/
models/<src orblib> is now a symlink to the new orblib). Runs the tail of LegacyOrbitLibrary.get_orblib.
    python noise_finish.py CONFIG MODEL_DIRECTORY
"""
import sys
sys.path.insert(0, "/nexus/posix0/MIA-astro-env/nneum/pesmith")
import grid_env  # noqa: F401,E402
import os, pathlib  # noqa: E402
from pathlib import Path  # noqa: E402
import dynamite as dyn  # noqa: E402
cfg, mdir = sys.argv[1:3]
os.chdir(Path(cfg).parent)
c = dyn.config_reader.Configuration(cfg, reset_logging=True, user_logfile=False, reset_existing_output=False)
rows = [i for i, d in enumerate(c.all_models.table["directory"]) if d.rstrip("/") == mdir.rstrip("/")]
assert len(rows) == 1, mdir
model = c.all_models.get_model_from_row(rows[0])
assert "/veldist-fitstat/noise/" in model.directory, model.directory
pm = c.all_models.get_model_from_parset(model.parset)
print("parset match:", pm.directory_noml, "->", os.path.realpath(pm.directory_noml), flush=True)
assert os.path.realpath(pm.directory_noml) == os.path.realpath(model.directory_noml), "symlink missing"
d = model.directory_noml + "datfil/"
# AllModels.update_model_table strips tube_done/box_done via the source row (no tube_box_done there): check the data, re-touch
assert all(os.path.getsize(d + f) > 1e9 for f in ("orblib_qgrid.dat.bz2", "orblibbox_qgrid.dat.bz2"))
for f in ("tube_done", "box_done"):
    pathlib.Path(d + f).touch()
orb = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
orb.stars.mge_lum.get_intrinsic_masses(pm, parallel=False)
pathlib.Path(d + "tube_box_done").touch()
open(d + "orblib_parset.md5", "w").write(orb._orblib_parset_hash())
assert orb._orblib_marker_matches_parset()
print("finished", mdir, sorted(os.listdir(d)), flush=True)
