#!/usr/bin/env python
"""Option B at alpha_seg = 0 on the production system (with sBH): parameters_pot.in and ALL other
infil files (parameters_lum.in, orblib.in, orblibbox.in, ...) must be byte-identical to the base
code's. Single core, ~1 min; writes only under runs/<outname>/ (must not exist).
  python seg_byte_check.py [outname] [prod_code_dir]
Default outname: seg_byte_check3; default prod_code_dir: $W/dynamite-prod.
"""
import copy
import filecmp
import os
import subprocess
import sys

import yaml

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
H = f"{W}/tmp/dyn_v3"
OUTD = f"{H}/runs/{sys.argv[1] if len(sys.argv) > 1 else 'seg_byte_check3'}"
PROD_CODE = sys.argv[2] if len(sys.argv) > 2 else f"{W}/dynamite-prod"
os.makedirs(OUTD, exist_ok=False)

base_cfg = yaml.safe_load(open(f"{W}/dr4std/grid/config_turbo_v3.yaml"))
# Use the same input_directory (grid_v3/input/, which has LVM PSF=0 and mge_seg_limepy_d017.ecsv)
# for base, prod_noseg, and prod_seg0 so only the code/seg component differs.
base_cfg["io_settings"]["input_directory"] = f"{W}/dr4std/grid_v3/input/"
seg_cfg = copy.deepcopy(base_cfg)
seg_cfg["system_components"]["seg"] = {
    "type": "MassSegregationMGE",
    "mge_pot": "mge_seg_limepy_d017.ecsv",
    "include": True,
    "parameters": {
        "alpha": {
            "par_generator_settings": {"lo": 0.0, "hi": 1.5, "step": 0.25, "minstep": 0.05},
            "fixed": False,
            "value": 0.0,
            "logarithmic": False,
            "LaTeX": "a",
        }
    },
}

CHILD = r'''
import logging
import os
import sys

code, cfg_path, out, with_seg = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
sys.path.insert(0, code)
import dynamite as dyn

c = dyn.config_reader.Configuration(
    cfg_path, reset_logging=True, user_logfile=out + "/log", reset_existing_output=False
)
ps = c.parspace.get_parset()
if with_seg:
    ps["alpha-seg"] = 0.0
ol = dyn.orblib.LegacyOrbitLibrary.__new__(dyn.orblib.LegacyOrbitLibrary)
ol.system = c.system
ol.stars = c.system.get_unique_triaxial_visible_component()
ol.parset = ps
ol.logger = logging.getLogger("x")
ol.settings = c.settings.orblib_settings
ol.mod_dir = out + "/"
# Attributes LegacyOrbitLibrary.__init__ sets that create_fortran_input_orblib reads
pm = [isinstance(k, dyn.kinematics.ProperMotions) for k in ol.stars.kinematic_data]
ol.n_hist1d, ol.n_hist2d = pm.count(False), pm.count(True)
ol.n_chunks = ol.n_box_chunks = ol.n_tube_chunks = 1
ol.LegacyWeightSolver = c.settings.weight_solver_settings.get("type") == "LegacyWeightSolver"
os.makedirs(out + "/infil", exist_ok=True)
ol.create_fortran_input_orblib(path=out + "/infil/")
print(sorted(os.listdir(out + "/infil")))
'''

for name, code, cfg, seg in (
    ("base", f"{H}/base", base_cfg, "0"),
    ("prod_noseg", PROD_CODE, base_cfg, "0"),
    ("prod_seg0", PROD_CODE, seg_cfg, "1"),
):
    d = f"{OUTD}/{name}"
    os.makedirs(d)
    cfg_run = copy.deepcopy(cfg)
    cfg_run["io_settings"]["output_directory"] = d + "/out/"
    p = f"{d}/config.yaml"
    with open(p, "w") as fh:
        yaml.safe_dump(cfg_run, fh, sort_keys=False)
    subprocess.run([sys.executable, "-c", CHILD, code, p, d, seg], check=True)

files = sorted(os.listdir(f"{OUTD}/base/infil"))
ok = True
for name in ("prod_noseg", "prod_seg0"):
    extra = sorted(set(os.listdir(f"{OUTD}/{name}/infil")) - set(files))
    for fn in files:
        same = filecmp.cmp(f"{OUTD}/base/infil/{fn}", f"{OUTD}/{name}/infil/{fn}", shallow=False)
        ok &= same
        print(f"{fn} {name} == base: {same}")
    if extra:
        ok = False
        print(f"{name}: files base did not write: {extra}")
print("ALL IDENTICAL" if ok else "DIFFERENCES FOUND")
sys.exit(0 if ok else 1)
