"""Build datfil/intmoms.npz (+ int_grid.npz) for the PFIG_MODEL model in its shadow copy (dynamite cache),
and an ml subdir holding the weights PFIG_WEIGHTS (NPZ:KEY) as orbit_weights.ecsv, for orbit_props.py.
Usage: PFIG_MODEL=... PFIG_WEIGHTS=... python make_intmoms.py   (prints the shadow model dir)"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from common import *
import dynamite as dyn
from astropy.table import Table
c, i, _ = load_model(copy_walk=False)
model = c.all_models.get_model_from_row(i)
orb = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
md = os.path.abspath(model.directory_noml) + "/"
assert md.startswith(SHADOW), md
_f, _k = os.environ["PFIG_WEIGHTS"].split(":")
w = np.asarray(np.load(_f, allow_pickle=True)[_k], float)
sub = ML + "_prod"
os.makedirs(md + sub, exist_ok=True)
Table({"weights": w}).write(md + sub + "/orbit_weights.ecsv", overwrite=True)
t0 = time.time()
if not os.path.isfile(md + "datfil/intmoms.npz"):
    m, g = orb.read_orbit_intrinsic_moments(cache=True)
    print("intmoms", m.shape, f"{time.time() - t0:.0f} s", flush=True)
    del m
print("MODEL_DIR", md, "ML_SUB", sub, flush=True)
