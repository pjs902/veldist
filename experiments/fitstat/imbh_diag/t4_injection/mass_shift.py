#!/usr/bin/env python3
"""Doc 24, test A7: ratio of the mass targets new density (SEA refit, mge_refit_sea) / old density (Grid v3 MGE), per truth model.

Projected: mass_aper.ecsv of the prepared d3_sea tree over the Grid v3 one. Intrinsic: DYNAMITE's own integration of the new MGE at the
model's (p, q, u) over the mass_qgrid.ecsv of the Grid v3 model. Writes linked_refit/mass_shift_<name>.npz. Usage: run_relinked.sh masses7.
"""
import json
import os
import sys

import asimov
import numpy as np
import t4
import yaml
from astropy.table import Table

OUT = t4.HERE / "linked_refit"
SEA = t4.W / "dr4std/imbh_diag/bright_tracer/d3_sea"
G3 = t4.W / "dr4std/grid_v3/NGC5139_output"


def shift(name):
    sys.path[:0] = [str(t4.W / "dynamite_analysis-prod"), str(t4.W / "dynamite-prod")]
    import dynamite as dyn

    orb, ml = asimov.PAIR[name].rsplit("_", 1)
    rec = next(r for f in SEA.glob("part*/rows.json") for r in json.loads(f.read_text()) if r["grid_v3_directory"] == f"{orb}/{ml}/")
    run = OUT / f"a7_mass_{name}"
    (run / "out").mkdir(parents=True, exist_ok=True)
    c = yaml.safe_load((SEA / "part0/config.yaml").read_text())
    c["io_settings"]["output_directory"] = str(run / "out") + "/"
    (run / "config.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    old_p, new_p = (np.asarray(Table.read(d / "mass_aper.ecsv")["proj_mass"], float) for d in (G3, SEA / "part0/NGC5139_output"))
    (run / "out/mass_aper.ecsv").write_bytes((SEA / "part0/NGC5139_output/mass_aper.ecsv").read_bytes())
    cfg = dyn.config_reader.Configuration(str(run / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False)
    t = cfg.all_models.table
    row = {k: rec["params"][k] for k in t.colnames if k in rec["params"]}
    row.update({"orblib_done": False, "weights_done": False, "all_done": False, "chi2": np.nan, "kinchi2": np.nan, "kinmapchi2": np.nan,
                "directory": "m/ml/", "time_modified": "", "which_iter": 0})
    t.add_row(row)
    model = cfg.all_models.get_model_from_row(0)
    os.makedirs(model.directory_noml + "datfil", exist_ok=True)
    mge = cfg.system.get_unique_triaxial_visible_component().mge_lum
    new = np.asarray(mge.get_intrinsic_masses(model, use_cache=False, parallel=False)[1], float)
    old = np.asarray(Table.read(G3 / "models" / orb / "datfil/mass_qgrid.ecsv")["mass_qgrid"], float).reshape(new.shape)
    assert old.min() > 0 and new.min() > 0 and old_p.shape == new_p.shape
    np.savez(OUT / f"mass_shift_{name}.npz", intrinsic=new / old, projected=new_p / old_p)
    a, b = (x.ravel().reshape(40, 20, 20).sum((1, 2)) for x in (old, new))  # file order is (r, theta, phi)
    print(name, "sums old/new", old.sum(), new.sum(), "projected ratio", np.percentile(new_p / old_p, [0, 16, 50, 84, 100]).round(3))
    print("  shells new/old", (b / a).round(3), flush=True)


if __name__ == "__main__":
    for n in asimov.PAIR:
        shift(n)
