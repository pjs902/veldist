"""Shared helpers for the paper-figure extracts (best model of sBH_GP_grid_v4).

Everything is read-only on PM_grid: dynamite writes logs/tmp files next to the
config and decompresses orbit-library files into the model's datfil/, so we
work in a SHADOW grid under $W/paperfig/shadow (config copy pointing at the
real input pack; model dir with symlinks to the real big files).
"""
import os, re, shutil, sys, logging

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
GRID = "/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4"
DYNA = "/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite_analysis"
# PFIG_MODEL=orblib_XXX_YYY/mlZZ.ZZ:KINCHI2 selects another v4 model (outputs in out_<orblib>/, shadow_<orblib>/)
_sel = os.environ.get("PFIG_MODEL")
if _sel:
    _d, _k = _sel.split(":")
    ORBLIB, ML = _d.split("/")
    BEST_KINCHI2 = float(_k)
    OUT, SHADOW = f"{W}/paperfig/out_{ORBLIB}", f"{W}/paperfig/shadow_{ORBLIB}"
else:
    ORBLIB, ML = "orblib_002_002", "ml03.09"
    BEST_KINCHI2 = 512441.1985390055      # all_models.ecsv, checked in load_model
    OUT, SHADOW = f"{W}/paperfig/out", f"{W}/paperfig/shadow"
os.makedirs(OUT, exist_ok=True)
BEST_DIR = f"{ORBLIB}/{ML}/"
DIST_PC = 5494.0
PC_PER_ARCSEC = DIST_PC * 3.141592653589793 / 648000.0

sys.path.insert(0, DYNA)


def build_shadow(copy_walk=False):
    """Create/refresh the shadow grid; returns its path (use as cwd)."""
    out = f"{SHADOW}/NGC5139_output"
    mdir = f"{out}/models/{ORBLIB}"
    os.makedirs(f"{mdir}/{ML}", exist_ok=True)
    os.makedirs(f"{mdir}/datfil", exist_ok=True)
    shutil.copy(f"{GRID}/NGC5139_output/all_models.ecsv", f"{out}/all_models.ecsv")
    for f in ("config.yaml", "orbit_weights.ecsv"):
        shutil.copy(f"{GRID}/NGC5139_output/models/{ORBLIB}/{ML}/{f}", f"{mdir}/{ML}/{f}")
    src = f"{GRID}/NGC5139_output/models/{ORBLIB}"
    if not os.path.isdir(f"{mdir}/infil"):
        shutil.copytree(f"{src}/infil", f"{mdir}/infil")
    if not os.path.islink(f"{mdir}/interpolgrid"):
        os.symlink(f"{src}/interpolgrid", f"{mdir}/interpolgrid")
    for f in os.listdir(f"{src}/datfil"):
        dst = f"{mdir}/datfil/{f}"
        if os.path.lexists(dst):
            continue
        if f.endswith(".walk.npz"):
            # dynamite re-saves a walk cache that fails validation; never through a symlink
            if copy_walk:
                shutil.copy(f"{src}/datfil/{f}", dst)
        else:
            os.symlink(f"{src}/datfil/{f}", dst)
    txt = open(f"{GRID}/config.yaml").read()
    txt = re.sub(r'(input_directory:\s*)"[^"]*"', rf'\1"{GRID}/input/NGC5139_addback_input_xeast/"', txt)
    txt = re.sub(r'(output_directory:\s*)"[^"]*"', r'\1"NGC5139_output/"', txt)
    open(f"{SHADOW}/config.yaml", "w").write(txt)
    return SHADOW


def load_model(copy_walk=False):
    """(config, row index, Model with PHYSICAL dark masses) of the chosen best model."""
    import numpy as np
    cwd = build_shadow(copy_walk)
    os.chdir(cwd)
    logging.disable(logging.WARNING)
    import dynamite as dyn
    from dynamite_analysis.escape_chi2 import _model_with_physical_masses
    c = dyn.config_reader.Configuration("config.yaml", reset_logging=False,
                                        reset_existing_output=False)
    t = c.all_models.table
    i = int(np.where(np.asarray(t["directory"]) == BEST_DIR)[0][0])
    assert abs(float(t["kinchi2"][i]) / BEST_KINCHI2 - 1) < 1e-9, t["kinchi2"][i]
    return c, i, _model_with_physical_masses(c, i)
