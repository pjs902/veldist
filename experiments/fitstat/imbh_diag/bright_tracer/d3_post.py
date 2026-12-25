#!/usr/bin/env python3
"""Doc 21, test D3 post-processing, after all d3/part<k> drivers finished:
  (a) refit pot + refit lum: decompose each solved model of the part trees (Grid v3 audit contractor via resolve_t3) ->
      results/d3_refit/<grid_v3 key>.json;
  (b) refit pot + segregation tracer: weight-only re-solve on the SAME refit orbit libraries with
      stars.mge_lum = mge_refit_seg.ecsv (tracer files recomputed, as resolve_bright.py), then decompose ->
      results/d3_seg/<grid_v3 key>.json.
Records follow the resolve_t3 format, so compare_bright.py reads them. --part = the d3/part<k> tree.
Usage (node, run_bright_tracer.sh d3post): python d3_post.py --part k   (one process per tree)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
HERE = W / "dr4std/imbh_diag/bright_tracer"
T3D = W / "dr4std/imbh_diag/t3_pack_nomember"
sys.path.insert(0, str(T3D))
import resolve_t3 as RT  # noqa: E402

SEG = "mge_refit_seg.ecsv"
TREE = os.environ.get("BTR_D3", "d3")
PARAMS = RT.PARAMS


def models(k: int):
    part = HERE / TREE / f"part{k}"
    t = Table.read(part / "NGC5139_output/all_models.ecsv")
    recs = json.loads((part / "rows.json").read_text())
    assert len(t) == len(recs)
    for i, rec in enumerate(recs):
        assert np.isclose(float(t["m-bh"][i]), rec["params"]["m-bh"]) and np.isclose(float(t["ml"][i]), rec["params"]["ml"])
    return [(part, i, rec, t[i]) for i, rec in enumerate(recs)]


def seg_input(part: Path) -> Path:
    inp = part / "input_seg"
    if not inp.exists():
        inp.mkdir()
        for f in sorted((part / "input").iterdir()):
            os.symlink(f.resolve(), inp / f.name)
        src = part / SEG if (part / SEG).exists() else HERE / "mge" / SEG  # trees set up before --tag have no copy
        shutil.copy2(src, inp / SEG)
    return inp


def solve_seg(part: Path, row, dyn) -> Path:
    rel = str(row["directory"]).strip().rstrip("/")
    orb_dir, ml_dir = rel.split("/")
    run_dir = HERE / f"resolve/{TREE}_seg" / f"{part.name}_{orb_dir}_{ml_dir}"
    if (run_dir / "solved.json").exists():
        return run_dir / "config.yaml"
    shutil.rmtree(run_dir, ignore_errors=True)
    out = run_dir / "NGC5139_output"
    mod = out / "models" / orb_dir
    (mod / "datfil").mkdir(parents=True)
    (mod / ml_dir).mkdir()
    src = part / "NGC5139_output/models" / orb_dir
    for p in os.listdir(src):
        if p not in ("datfil", ml_dir):
            os.symlink(src / p, mod / p)
    for p in os.listdir(src / "datfil"):
        if p not in ("mass_qgrid.ecsv", "mass_radmass.ecsv"):  # tracer-dependent: recomputed below
            os.symlink(src / "datfil" / p, mod / "datfil" / p)
    t1 = Table(rows=[row], names=row.colnames)
    t1["weights_done"] = False
    t1["all_done"] = False
    for k in ("chi2", "kinchi2", "kinmapchi2"):
        t1[k] = np.nan
    t1.write(out / "all_models.ecsv", format="ascii.ecsv", overwrite=True)
    cfg = yaml.safe_load((part / "config.yaml").read_text())
    cfg["io_settings"]["input_directory"] = str(seg_input(part)) + "/"
    cfg["io_settings"]["output_directory"] = str(out) + "/"
    cfg["system_components"]["stars"]["mge_lum"] = SEG
    cfg["multiprocessing_settings"]["ncpus"], cfg["multiprocessing_settings"]["ncpus_weights"] = 4, 1
    cp = run_dir / "config.yaml"
    cp.write_text(yaml.safe_dump(cfg, sort_keys=False))
    c = dyn.config_reader.Configuration(str(cp), reset_logging=True, user_logfile=str(run_dir / "dynamite"),
                                        reset_existing_output=False)
    stars = c.system.get_unique_triaxial_visible_component()
    assert len(stars.mge_lum.data) != len(stars.mge_pot.data) or not np.allclose(
        np.asarray(stars.mge_lum.data["I"]), np.asarray(stars.mge_pot.data["I"])), "segregation tracer not loaded"
    model = c.all_models.get_model_from_row(0)
    t0 = time.perf_counter()
    stars.mge_lum.get_intrinsic_masses(model, use_cache=False, parallel=False)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    model.get_weights(orblib=orblib)
    t1["chi2"], t1["kinchi2"], t1["weights_done"], t1["all_done"] = model.chi2, model.kinchi2, True, True
    t1.write(out / "all_models.ecsv", format="ascii.ecsv", overwrite=True)
    (run_dir / "solved.json").write_text(json.dumps({"wall_s": round(time.perf_counter() - t0, 1),
                                                     "kinchi2": float(model.kinchi2), "chi2": float(model.chi2)}))
    return cp


def record(rec, row, variant, dec, solved):
    return {"row": rec["grid_v3_row"], "directory": rec["grid_v3_directory"].rstrip("/").replace("/", "_"),
            "variant": variant, "params": {p: float(row[p]) for p in PARAMS}, "d3_directory": str(row["directory"]),
            "solved": solved, "decomp": dec}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True)
    a = ap.parse_args()
    if os.environ.get("DYNAMITE_PM_FLOAT32") != "1" or os.environ.get("OMP_PROC_BIND", "").lower() != "false":
        sys.exit("set DYNAMITE_PM_FLOAT32=1 and OMP_PROC_BIND=false (Grid v3 stack)")
    for p in (str(W / "dynamite_analysis-prod"), str(W / "dynamite-prod")):
        sys.path.insert(0, p)
    import dynamite as dyn

    todo = models(a.part)
    for part, i, rec, row in todo:
        assert bool(row["all_done"]), f"{part} row {i} not solved: run the D3 drivers first"
        key = rec["grid_v3_directory"].rstrip("/").replace("/", "_")
        fa = HERE / f"results/{TREE}_refit" / f"{key}.json"
        if not fa.exists():
            fa.parent.mkdir(parents=True, exist_ok=True)
            dec = RT.decompose(part / "config.yaml", i)
            fa.write_text(json.dumps(record(rec, row, f"{TREE}_refit", dec, {"kinchi2": float(row["kinchi2"])}), indent=1, default=float))
            print(f"[d3_refit] {key} m_bh={row['m-bh']:.0f} kin={dec['recon_kinchi2']:.2f} (table {row['kinchi2']:.2f})", flush=True)
        fb = HERE / f"results/{TREE}_seg" / f"{key}.json"
        if not fb.exists():
            fb.parent.mkdir(parents=True, exist_ok=True)
            cp = solve_seg(part, row, dyn)
            dec = RT.decompose(cp, 0)
            fb.write_text(json.dumps(record(rec, row, f"{TREE}_seg", dec, json.loads((cp.parent / "solved.json").read_text())),
                                     indent=1, default=float))
            print(f"[d3_seg] {key} m_bh={row['m-bh']:.0f} kin={dec['recon_kinchi2']:.2f}", flush=True)
    print(f"D3 post part {a.part} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
