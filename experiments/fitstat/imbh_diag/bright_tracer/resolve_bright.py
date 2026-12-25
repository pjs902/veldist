#!/usr/bin/env python3
"""Doc 21, task 4: weight-only re-solves of the 20 frozen Grid v3 models on the cut18.5 HST pack with the bright tracer
(stars.mge_lum = mge_bright18.5.ecsv; mge_pot unchanged, so the Grid v3 orbit libraries are reused as they are).

Same machinery as t3_pack_nomember/resolve_t3.py (its functions are imported, the file is not modified): the Grid v3
library is symlinked into a fresh tree; differences: (1) the tracer-dependent files are NOT reused - the symlinked
datfil/mass_qgrid.ecsv and mass_radmass.ecsv are removed and recomputed from the bright MGE at the model's viewing
angles, and mass_aper.ecsv is the bright one from make_bright_config.py; (2) the config is the bright one.
Results: results/<variant>/*.json (resolve_t3 format), then compare_bright.py.
Usage (node): run_bright_tracer.sh resolve   (3 parts x 16 MKL threads, ~25 GB each)
"""
from __future__ import annotations

import argparse
import json
import os
import resource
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

CUT = os.environ.get("BTR_CUT", "18.5")
VARIANT = f"cut18.5_btr{'' if CUT == '18.5' else CUT}"
INPUT = HERE / f"input_{VARIANT}"
BRIGHT = f"mge_bright{CUT}.ecsv"
MASS_APER = HERE / "verify/btr/NGC5139_output/mass_aper.ecsv"


def write_config(out: Path, run_dir: Path) -> Path:
    cfg = yaml.safe_load(RT.G3_CFG.read_text())
    cfg["io_settings"]["input_directory"] = str(INPUT) + "/"
    cfg["io_settings"]["output_directory"] = str(out) + "/"
    cfg["system_components"]["stars"]["mge_lum"] = BRIGHT
    assert cfg["system_components"]["stars"]["mge_pot"] == "mge.ecsv"
    cfg["multiprocessing_settings"]["ncpus_weights"] = 1
    p = run_dir / "config.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def solve(row_i: int, dyn) -> Path:
    t = RT.load_table()
    row = t[row_i]
    rel = str(row["directory"]).strip().rstrip("/")
    run_dir = HERE / "resolve" / VARIANT / rel.replace("/", "_")
    if (run_dir / "solved.json").exists():
        return run_dir / "config.yaml"
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    out = RT.link_library(row, run_dir)
    datfil = out / "models" / rel.split("/")[0] / "datfil"
    for f in ("mass_qgrid.ecsv", "mass_radmass.ecsv"):  # tracer-dependent: never reuse the MGE-tracer versions
        if (datfil / f).is_symlink() or (datfil / f).exists():
            (datfil / f).unlink()
    (out / "mass_aper.ecsv").unlink()
    shutil.copy2(MASS_APER, out / "mass_aper.ecsv")
    t1 = t[[row_i]]
    t1.remove_column("grid_v3_row")
    t1["weights_done"] = False
    t1["all_done"] = False
    for k in ("chi2", "kinchi2", "kinmapchi2"):
        t1[k] = np.nan
    t1.write(out / "all_models.ecsv", format="ascii.ecsv", overwrite=True)
    cfg_path = write_config(out, run_dir)
    c = dyn.config_reader.Configuration(str(cfg_path), reset_logging=True, user_logfile=str(run_dir / "dynamite"),
                                        reset_existing_output=False)
    stars = c.system.get_unique_triaxial_visible_component()
    ref = Table.read(MASS_APER)
    assert np.allclose(np.asarray(stars.mass_aper, float), np.asarray(ref[ref.colnames[0]], float)), "mass_aper not bright"
    model = c.all_models.get_model_from_row(0)
    t0 = time.perf_counter()
    stars.mge_lum.get_intrinsic_masses(model, use_cache=False, parallel=False)
    t_mass = time.perf_counter() - t0
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    model.get_weights(orblib=orblib)
    t1["chi2"], t1["kinchi2"], t1["weights_done"], t1["all_done"] = model.chi2, model.kinchi2, True, True
    t1.write(out / "all_models.ecsv", format="ascii.ecsv", overwrite=True)
    meta = Table.read(Path(model.directory) / "orbit_weights.ecsv").meta
    (run_dir / "solved.json").write_text(json.dumps({
        "wall_s": round(time.perf_counter() - t0, 1), "intrinsic_mass_s": round(t_mass, 1),
        "kinchi2": float(model.kinchi2), "chi2": float(model.chi2),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
        "meta": {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in meta.items()}}, indent=1))
    return cfg_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    if os.environ.get("DYNAMITE_PM_FLOAT32") != "1" or os.environ.get("OMP_PROC_BIND", "").lower() != "false":
        sys.exit("set DYNAMITE_PM_FLOAT32=1 and OMP_PROC_BIND=false (Grid v3 stack)")
    for f in (INPUT / BRIGHT, MASS_APER):
        if not f.exists():
            sys.exit(f"missing {f}: run make_bright_config.py (run_bright_tracer.sh prep) first")
    for p in (str(W / "dynamite_analysis-prod"), str(W / "dynamite-prod")):
        sys.path.insert(0, p)
    import dynamite as dyn

    t = RT.load_table()
    rows = RT.select_models(a.n)[a.part :: a.nparts]
    res_dir = HERE / "results" / VARIANT
    res_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        key = str(t["directory"][r]).strip().rstrip("/").replace("/", "_")
        f = res_dir / f"{key}.json"
        if f.exists():
            continue
        cfg = solve(r, dyn)
        dec = RT.decompose(cfg, 0)
        solved = json.loads((cfg.parent / "solved.json").read_text())
        rec = {"row": int(t["grid_v3_row"][r]), "directory": key, "variant": VARIANT,
               "params": {p: float(t[p][r]) for p in RT.PARAMS}, "grid_v3_kinchi2": float(t["kinchi2"][r]),
               "grid_v3_chi2": float(t["chi2"][r]), "solved": solved, "decomp": dec}
        f.write_text(json.dumps(rec, indent=1, default=float))
        print(f"[{VARIANT}] {key} m_bh={rec['params']['m-bh']:.0f} kin={dec['recon_kinchi2']:.2f} "
              f"hst={dec['datasets']['hst_pm']['chi2_kin']:.2f}", flush=True)
    print(f"[{VARIANT}] part {a.part}/{a.nparts} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
