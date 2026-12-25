#!/usr/bin/env python3
"""Doc 21, test D3 setup: DYNAMITE configs for the 20 frozen Grid v3 parameter sets with the REFIT MGE as potential
(mge_pot = mge_lum = mge_refit.ecsv), cut18.5 HST pack, split into NPARTS output trees of 5 models (one job each).

Everything else is the Grid v3 config (config_draft.yaml): dprkn8, nE/nI2/nI3, mf_wseqp, pearson_kl_mrad 0.5,
shell_plus_outer_polar, qgrid_light_only true, reuse_orblib_across_ml false. Rows copy the Grid v3 parameters of
the model (m-bh, sBH mscale/rscale, q, p, u); the MGE differs and ml is multiplied by the per-model factor of
refit_results.json (ml_rescale), which keeps the Jeans dispersion profile: with ml frozen the refit's higher inner mass
would make every model too hot, whatever the tracer.
Writes d3/part<k>/config.yaml, d3/part<k>/input -> symlinks, d3/part<k>/rows.json (Grid v3 directory per row) and
d3/verify.json (DYNAMITE reads the refit as mge_pot and mge_lum; sBH and BH components unchanged).
Usage (node, ENV_mkl): python d3_setup.py [--cores 44]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
HERE = W / "dr4std/imbh_diag/bright_tracer"
T3D = W / "dr4std/imbh_diag/t3_pack_nomember"
G3_CFG = W / "dr4std/grid_v3/config_draft.yaml"
PACK = T3D / "cut18.5/pack"
TREE = os.environ.get("BTR_D3", "d3")
NPARTS = 4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, default=44)
    ap.add_argument("--tag", required=True, help="refit variant suffix: '' (c_s), _sea, _sea19, ...")
    a = ap.parse_args()
    refit = HERE / "mge" / f"mge_refit{a.tag}.ecsv"
    snap = Table.read(T3D / "grid_v3_selected_rows.ecsv")
    order = [i for i in np.argsort(np.asarray(snap["kinchi2"], float)) if bool(snap["all_done"][i])]
    imbh = [i for i in order if float(snap["m-bh"][i]) >= 2e4][:10]
    noimbh = [i for i in order if float(snap["m-bh"][i]) <= 1e3][:10]
    sel = imbh + noimbh  # same 20 as resolve_t3.select_models(10)
    assert len(sel) == 20
    mlr = json.loads((HERE / f"refit_results{a.tag}.json").read_text())
    assert mlr["kcorr"] == "none"
    mlr = mlr["ml_rescale"]["models"]
    verify = {"tag": a.tag}
    for k in range(NPARTS):
        part = HERE / TREE / f"part{k}"
        out = part / "NGC5139_output"
        if out.exists():
            sys.exit(f"{out} exists: refusing to overwrite a D3 tree")
        inp = part / "input"
        inp.mkdir(parents=True)
        for f in sorted(PACK.iterdir()):
            os.symlink(f.resolve(), inp / f.name)
        shutil.copy2(refit, inp / "mge_refit.ecsv")  # fixed names inside the tree, whatever the variant
        shutil.copy2(HERE / "mge" / f"mge_refit_seg{a.tag}.ecsv", part / "mge_refit_seg.ecsv")
        c = yaml.safe_load(G3_CFG.read_text())
        st = c["system_components"]["stars"]
        st["mge_pot"] = st["mge_lum"] = "mge_refit.ecsv"
        c["io_settings"]["input_directory"] = str(inp) + "/"
        c["io_settings"]["output_directory"] = str(out) + "/"
        c["system_parameters"]["ml"]["par_generator_settings"]["lo"] = 1.0  # rescaled ml may fall below the grid's 2.1
        mp = c["multiprocessing_settings"]
        mp["total_cores"] = mp["orblib_workers"] = a.cores
        mp["ncpus"], mp["ncpus_weights"] = 4, 2
        assert mp["qgrid_light_only"] is True and c["parameter_space_settings"]["reuse_orblib_across_ml"] is False
        (part / "config.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        rows = sel[k::NPARTS]
        recs = []
        for i in rows:
            recs.append({"grid_v3_directory": str(snap["directory"][i]).strip(), "grid_v3_row": int(snap["grid_v3_row"][i]),
                         "params": {cn: float(snap[cn][i]) for cn in snap.colnames
                                    if cn not in ("directory", "time_modified", "grid_v3_row") and snap[cn].dtype.kind in "fiub"}})
        for r in recs:
            m = mlr[r["grid_v3_directory"]]
            assert np.isclose(m["ml_grid_v3"], r["params"]["ml"])
            r["ml_grid_v3"], r["params"]["ml"] = m["ml_grid_v3"], m["ml_new"]
        (part / "rows.json").write_text(json.dumps(recs, indent=1))
        verify[f"part{k}"] = [r["grid_v3_directory"] for r in recs]
    # DYNAMITE-level check on part0: the refit is what mge_pot and mge_lum hold
    for p in (str(W / "dynamite_analysis-prod"), str(W / "dynamite-prod")):
        sys.path.insert(0, p)
    import dynamite as dyn

    cfg = dyn.config_reader.Configuration(str(HERE / TREE / "part0/config.yaml"), reset_logging=True, user_logfile=False,
                                          reset_existing_output=False)
    stars = cfg.system.get_unique_triaxial_visible_component()
    ref = Table.read(refit)
    verify["mge_pot_is_refit"] = bool(np.allclose(np.asarray(stars.mge_pot.data["sigma"]), np.asarray(ref["sigma"])))
    verify["mge_lum_is_refit"] = bool(np.allclose(np.asarray(stars.mge_lum.data["I"]), np.asarray(ref["I"])))
    verify["sbh_mge"] = str(cfg.system.get_sbh_component().mge_pot.datafile) if hasattr(cfg.system.get_sbh_component().mge_pot, "datafile") else "?"
    assert verify["mge_pot_is_refit"] and verify["mge_lum_is_refit"]
    (HERE / TREE / "verify.json").write_text(json.dumps(verify, indent=1))
    print(json.dumps(verify, indent=1), "\n=== D3 SETUP COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
