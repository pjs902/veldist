#!/usr/bin/env python3
"""Read-only exact per-dataset chi2 breakdown for all-time best 012_002/ml02.91/."""
import json, logging, os, shutil, sys
import numpy as np
from astropy.table import Table

logging.disable(logging.WARNING)
W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
sys.path.insert(0, f"{W}/dynamite-turbo")
sys.path.insert(0, f"{W}/dr4std/diagnostics")

from gaia_anisotropy_feasibility import OUT, _stage_model, _write_cfg, _eval_weights_unweighted

tbl = Table.read(f"{OUT}/all_models.ecsv")
dir_to_row = {str(r["directory"]).strip(): i for i, r in enumerate(tbl)}
rel = "orblib_012_002/ml02.91/"
idx = dir_to_row[rel]
row = tbl[idx]
st, out_st = _stage_model(rel, "m1202")
try:
    cfg_p = os.path.join(st, "cfg_unw.yaml")
    _write_cfg(out_st, cfg_p, w_gaia=1.0)
    w = np.asarray(Table.read(os.path.join(OUT, "models", rel, "orbit_weights.ecsv"))["weights"], dtype=np.float64)
    res = _eval_weights_unweighted(cfg_p, idx, w, audit_basis=False)
finally:
    shutil.rmtree(st, ignore_errors=True)

res["directory"] = rel
res["table_kinchi2"] = float(row["kinchi2"])
res["table_chi2"] = float(row["chi2"])
res["params"] = {k: float(row[k]) for k in ("m-bh", "mscale-sbh", "rscale-sbh", "q-stars", "p-stars", "u-stars", "ml")}
out = f"{W}/dr4std/diagnostics/best_012_002_fitstats.json"
with open(out, "w") as f:
    json.dump(res, f, indent=2)
print("SAVED", out)
print("chi2_by_tag:", res["chi2_by_tag"])
print("kinchi2_sum:", res["kinchi2_sum"], "table_kinchi2:", res["table_kinchi2"], "mass_chi2:", res["mass_chi2"])
